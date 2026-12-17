import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from src.dataset_tools.preprocessing import FoldData, FoldPreprocessor
from src.models.base import TabularModel
from src.models.batchensemble import BatchEnsemble
from src.models.ensemble import (
    Ensemble,
    cka_matrix,
    cosine_similarity_matrix,
    similarity_matrix,
)
from src.models.sequential import SequentialEnsemble


def metrics_from_outputs(
    outputs: np.ndarray, fold_data: FoldData, is_classification: bool
) -> dict[str, float]:
    """Classification: accuracy, ROC-AUC, NLL from logits. Regression: RMSE, MAE, R^2 on the
    original target scale."""
    if is_classification:
        y = fold_data.y_eval
        n_classes = outputs.shape[-1]
        probs = softmax(outputs.astype(np.float64), axis=-1)
        if n_classes == 2:
            auc = roc_auc_score(y, probs[:, 1])
        else:
            auc = roc_auc_score(y, probs, multi_class="ovr", labels=list(range(n_classes)))
        return {
            "accuracy": float(accuracy_score(y, probs.argmax(axis=-1))),
            "roc_auc": float(auc),
            "nll": float(log_loss(y, probs, labels=list(range(n_classes)))),
        }
    inverse = fold_data.preprocessor.inverse_target
    y_true, y_pred = inverse(fold_data.y_eval), inverse(outputs.reshape(-1))
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def compute_metrics(model: TabularModel, fold_data: FoldData) -> dict[str, float]:
    return metrics_from_outputs(model.predict(fold_data.X_eval), fold_data, model.is_classification)


@torch.no_grad()
def _member_outputs_and_latents(
    model: TabularModel, X: np.ndarray, batch_size: int = 1024
) -> tuple[np.ndarray, list[np.ndarray] | None]:
    """(M, N, out) member outputs and, for additive ensembles, one (N, d_m) latent per member."""
    model.eval()
    device = next(model.parameters()).device
    X_t = torch.as_tensor(X, dtype=torch.float32, device=device)
    outs: list[torch.Tensor] = []
    lats: list[list[torch.Tensor]] = []
    for i in range(0, len(X_t), batch_size):
        xb = X_t[i : i + batch_size]
        if isinstance(model, Ensemble | SequentialEnsemble):
            latents, outputs = model.member_forward(xb)
            lats.append([z.cpu() for z in latents])
        elif isinstance(model, BatchEnsemble):
            outputs = model.member_outputs(xb)
        else:
            raise TypeError(f"{type(model).__name__} has no ensemble members")
        outs.append(outputs.cpu())
    latents_all = (
        [torch.cat([batch[m] for batch in lats]).numpy() for m in range(len(lats[0]))]
        if lats
        else None
    )
    return torch.cat(outs, dim=1).numpy(), latents_all


def ensemble_diagnostics(model: TabularModel, fold_data: FoldData) -> list[dict]:
    """Staged test metrics for the first m members and the functional norm of each member.

    Additive ensembles: Y^(m) = f_1 + nu * sum_{j=2..m} f_j over the active members.
    BatchEnsemble: mean of the first m members. Returns [] for single models.
    """
    if not isinstance(model, Ensemble | SequentialEnsemble | BatchEnsemble):
        return []
    member_outputs, _ = _member_outputs_and_latents(model, fold_data.X_eval)
    if isinstance(model, Ensemble | SequentialEnsemble):
        weights = model.active_member_weights.cpu().numpy()[:, None, None]
        staged = np.cumsum(weights * member_outputs, axis=0)
    else:
        counts = np.arange(1, len(member_outputs) + 1)[:, None, None]
        staged = np.cumsum(member_outputs, axis=0) / counts

    rows = []
    for m in range(len(member_outputs)):
        metrics = metrics_from_outputs(staged[m], fold_data, model.is_classification)
        norm = float(np.linalg.norm(member_outputs[m]) / np.sqrt(len(member_outputs[m])))
        rows.extend({"member": m + 1, "metric": k, "value": v} for k, v in metrics.items())
        rows.append({"member": m + 1, "metric": "member_output_norm", "value": norm})
    return rows


@torch.no_grad()
def similarity_matrices(model: TabularModel, X: np.ndarray) -> dict[str, np.ndarray]:
    """Pairwise CKA and squared functional cosine similarity between the members' centered
    penultimate representations on X (cosine: NaN for members of different widths). Returns {}
    for models without additive members."""
    if not isinstance(model, Ensemble | SequentialEnsemble):
        return {}
    _, latents = _member_outputs_and_latents(model, X)
    assert latents is not None
    if isinstance(model, Ensemble):
        Z = torch.as_tensor(np.stack(latents), dtype=torch.float64)
        Z = Z - Z.mean(dim=1, keepdim=True)
        return {
            "cka": cka_matrix(Z, Z).numpy(),
            "cosine": cosine_similarity_matrix(Z, Z).numpy(),
        }
    Zs = [torch.as_tensor(z, dtype=torch.float64) for z in latents]
    Zs = [z - z.mean(dim=0, keepdim=True) for z in Zs]
    return {
        "cka": similarity_matrix(Zs, "cka").numpy(),
        "cosine": similarity_matrix(Zs, "cosine").numpy(),
    }


def count_parameters(model: TabularModel) -> int:
    """Trainable parameters; for `SequentialEnsemble` those of the active members (its members
    are frozen after training)."""
    if isinstance(model, SequentialEnsemble):
        return sum(p.numel() for member in model._members() for p in member.parameters())
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------- metrics where ensembles usually help ----------
N_CALIBRATION_BINS = 15
NOISE_LEVELS = (0.1, 0.3)
MISSING_RATES = (0.1, 0.3)


def _prediction_candidates(model: TabularModel, X: np.ndarray) -> np.ndarray | None:
    """Per-member or per-stage predictions (M, N, out) on X, or None for single models."""
    if not isinstance(model, Ensemble | SequentialEnsemble | BatchEnsemble):
        return None
    member_outputs, _ = _member_outputs_and_latents(model, X)
    if isinstance(model, Ensemble | SequentialEnsemble):
        weights = model.active_member_weights.cpu().numpy()[:, None, None]
        return np.cumsum(weights * member_outputs, axis=0)
    return member_outputs


def disagreement_metrics(model: TabularModel, fold_data: FoldData) -> dict[str, float]:
    """Uncertainty estimates derived from member disagreement and their error-detection quality.

    Classification: mutual information across member/staged class distributions (`disagree_mi`)
    and its AUROC for detecting misclassified test samples (`disagree_auroc`).
    Regression: target-normalized member prediction spread (`disagree_std`) and its Spearman rank
    correlation with the ensemble's absolute test error (`disagree_spearman`).
    Returns {} for single models.
    """
    candidates = _prediction_candidates(model, fold_data.X_eval)
    if candidates is None:
        return {}
    if model.is_classification:
        member_probs = softmax(candidates.astype(np.float64), axis=-1)
        mean_probs = member_probs.mean(axis=0)
        eps = 1e-12
        total_ent = -(mean_probs * np.log(np.clip(mean_probs, eps, 1.0))).sum(axis=-1)
        cond_ent = (
            -(member_probs * np.log(np.clip(member_probs, eps, 1.0))).sum(axis=-1).mean(axis=0)
        )
        mi = np.maximum(total_ent - cond_ent, 0.0)
        ens_logits = (
            candidates[-1]
            if isinstance(model, Ensemble | SequentialEnsemble)
            else candidates.mean(axis=0)
        )
        incorrect = (ens_logits.argmax(axis=-1) != fold_data.y_eval).astype(float)
        if 0 < incorrect.sum() < len(incorrect):
            auroc = float(roc_auc_score(incorrect, mi)) if np.ptp(mi) > 0 else 0.5
        else:
            auroc = float("nan")
        return {"disagree_mi": float(mi.mean()), "disagree_auroc": auroc}

    inverse = fold_data.preprocessor.inverse_target
    y_true = inverse(fold_data.y_eval)
    member_preds = np.vstack([inverse(c.reshape(-1)) for c in candidates])
    ens_pred = (
        member_preds[-1]
        if isinstance(model, Ensemble | SequentialEnsemble)
        else member_preds.mean(axis=0)
    )
    spread = member_preds.std(axis=0)
    abs_err = np.abs(y_true - ens_pred)
    if np.ptp(spread) > 0 and np.ptp(abs_err) > 0:
        corr = float(np.asarray(spearmanr(spread, abs_err).statistic).item())
    else:
        corr = 0.0
    norm_spread = float((spread / fold_data.preprocessor.y_std).mean())
    return {"disagree_std": norm_spread, "disagree_spearman": corr}


def calibration_metrics(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Top-label expected calibration error (15 equal-width bins), multi-class Brier score and
    the AUROC of detecting misclassified samples by the max-probability confidence."""
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    bins = np.minimum((confidence * N_CALIBRATION_BINS).astype(int), N_CALIBRATION_BINS - 1)
    ece = 0.0
    for b in range(N_CALIBRATION_BINS):
        in_bin = bins == b
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    onehot = np.eye(probs.shape[1])[y]
    brier = float(((probs - onehot) ** 2).sum(axis=1).mean())
    if 0 < correct.sum() < len(correct):
        misclf_auroc = float(roc_auc_score(correct, confidence))
    else:
        misclf_auroc = float("nan")
    return {"ece": float(ece), "brier": brier, "misclf_auroc": misclf_auroc}


def corrupt_features(
    X_raw: pd.DataFrame,
    preprocessor: FoldPreprocessor,
    kind: str,
    level: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Test-time corruption in the raw feature space, then the fitted preprocessing.

    noise: Gaussian noise with `level` times the training standard deviation added to every
    numerical feature. missing: every feature value is independently set to missing with
    probability `level`; the fitted imputers then fill it (training median / `<UNK>`).
    """
    X = X_raw.copy()
    if kind == "noise":
        num = preprocessor.numerical
        if num:
            scale = preprocessor.numerical_scale()
            noise = rng.normal(size=(len(X), len(num))) * scale * level
            X[num] = X[num].to_numpy(dtype=float) + noise
    elif kind == "missing":
        mask = rng.random(X.shape) < level
        X = X.mask(mask)
    else:
        raise ValueError(f"Unknown corruption {kind!r}")
    return preprocessor.transform_features(X)


def extra_metrics(
    model: TabularModel, fold_data: FoldData, rng_key: tuple[int, ...]
) -> dict[str, float]:
    """Metrics added for the follow-up experiments: calibration and misclassification detection
    (classification) and the primary metric (plus accuracy) under test-time noise and missing
    values, `<metric>@noise<level>` / `<metric>@miss<level>`. Corruptions are seeded by
    `rng_key` (e.g. (fold, seed)), so every method sees the same corrupted test set."""
    out: dict[str, float] = {}
    if model.is_classification:
        logits = model.predict(fold_data.X_eval).astype(np.float64)
        out |= calibration_metrics(softmax(logits, axis=-1), fold_data.y_eval)
    out |= disagreement_metrics(model, fold_data)
    if fold_data.X_eval_raw is None:
        return out
    tracked = ("nll", "accuracy") if model.is_classification else ("rmse",)
    for kind, levels, tag in (("noise", NOISE_LEVELS, "noise"), ("missing", MISSING_RATES, "miss")):
        for k, level in enumerate(levels):
            rng = np.random.default_rng([*rng_key, 0 if kind == "noise" else 1, k])
            X = corrupt_features(fold_data.X_eval_raw, fold_data.preprocessor, kind, level, rng)
            metrics = metrics_from_outputs(model.predict(X), fold_data, model.is_classification)
            out |= {f"{name}@{tag}{level:g}": metrics[name] for name in tracked}
    return out
