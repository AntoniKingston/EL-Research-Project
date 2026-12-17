import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import optuna

from src.dataset_tools.preprocessing import FoldData
from src.model_tools.utils import RunContext, fold_score, set_seed, train_model
from src.models.base import TabularModel
from src.models.batchensemble import BatchEnsemble
from src.models.ensemble import Ensemble
from src.models.resnet import Resnet
from src.models.sequential import SequentialEnsemble
from src.models.tangos import Tangos
from src.run_tools.logging_setup import VERBOSE, set_stage

log = logging.getLogger(__name__)

STAGE1_MODEL = "single_resnet"
BACKBONE_KEYS = ("hidden_dim", "n_blocks", "dr")


def make_resnet(backbone: dict[str, Any], ctx: RunContext) -> Resnet:
    return Resnet(
        ctx.is_classification,
        ctx.input_dim,
        ctx.output_dim,
        backbone["hidden_dim"],
        backbone["n_blocks"],
        backbone["dr"],
    )


def suggest_optimization(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
        "wd": trial.suggest_float("wd", 1e-6, 1e-2, log=True),
    }


def _aggregate_refit_schedule(
    models: list[TabularModel], best_epochs: list[int]
) -> tuple[int, list[int], list[float], list[float], dict[str, Any]]:
    """Aggregates refit epochs, per-phase FLOP costs and refit attributes over inner splits."""
    first = models[0]
    if len(models) == 1:
        attrs = first.refit_attrs()
        phase_epochs = list(attrs.get("member_epochs", [first.best_epoch]))
        return (
            first.best_epoch,
            phase_epochs,
            list(first.phase_step_flops),
            list(first.phase_extra_flops),
            attrs,
        )

    first_attrs = first.refit_attrs()
    if "member_epochs" in first_attrs:
        schedules = [list(m.refit_attrs().get("member_epochs") or [m.best_epoch]) for m in models]
        n_members = max(1, round(float(np.median([len(s) for s in schedules]))))
        member_epochs = [
            max(1, int(np.median([s[i] for s in schedules if len(s) > i])))
            for i in range(n_members)
        ]
        step_flops = [
            next((m.phase_step_flops[i] for m in models if len(m.phase_step_flops) > i), 0.0)
            for i in range(n_members)
        ]
        extra_flops = [
            next((m.phase_extra_flops[i] for m in models if len(m.phase_extra_flops) > i), 0.0)
            for i in range(n_members)
        ]
        attrs = {**first_attrs, "member_epochs": member_epochs, "n_members": n_members}
        return sum(member_epochs), member_epochs, step_flops, extra_flops, attrs

    best_epoch = max(1, int(np.median(best_epochs)))
    return (
        best_epoch,
        [best_epoch],
        list(first.phase_step_flops),
        list(first.phase_extra_flops),
        first_attrs,
    )


class IModelManager(ABC):
    """Defines one method: its search space (`suggest`) and how to build it (`build`).

    Tuning and refitting are shared. `backbone` is the Stage 1 architecture
    (hidden_dim, n_blocks, dr); the Stage 1 manager tunes it itself and receives None.
    """

    def __init__(self, name: str):
        self.name = name

    @property
    def is_stage1(self) -> bool:
        return False

    @abstractmethod
    def suggest(self, trial: optuna.Trial, ctx: RunContext) -> dict[str, Any]:
        pass

    @abstractmethod
    def build(
        self, params: dict[str, Any], backbone: dict[str, Any] | None, ctx: RunContext, seed: int
    ) -> TabularModel:
        pass

    def optimization_params(self, params: dict[str, Any], ctx: RunContext) -> tuple[float, float]:
        return params["lr"], params["wd"]

    def hyperparameters_study(
        self,
        trial: optuna.Trial,
        ctx: RunContext,
        fold_data: FoldData | list[FoldData],
        backbone: dict[str, Any] | None,
        seed: int,
        should_stop: Callable[[], bool] | None = None,
        flop_budget: float | None = None,
    ) -> float:
        """Optuna objective: inner validation task loss.

        `fold_data` may be a list of inner splits (repeated inner validation): the objective is
        then the mean validation loss, the trial is reported and pruned on the first split only,
        and the refit epoch count is the median best epoch. User attributes stored on the trial:
        `best_epoch`, `flops` (all training FLOPs incl. validation passes), `step_flops` (FLOPs
        of one training step per phase), `phase_epochs` (refit epochs per phase) plus the
        model's own refit attributes (see `TabularModel.refit_attrs`).
        """
        splits = fold_data if isinstance(fold_data, list) else [fold_data]
        params = self.suggest(trial, ctx)
        set_stage(trial=trial.number, seed=seed)
        log.log(VERBOSE, "    trial %d (seed %d): %s", trial.number, seed, params)
        lr, wd = self.optimization_params(params, ctx)
        scores, best_epochs, flops = [], [], 0.0
        models: list[TabularModel] = []
        for r, split in enumerate(splits):
            set_seed(seed)
            splits_left = len(splits) - r
            split_budget = (
                None if flop_budget is None else max((flop_budget - flops) / splits_left, 0.0)
            )
            score, model = fold_score(
                lambda: self.build(params, backbone, ctx, seed),
                split,
                ctx,
                lr,
                wd,
                trial if r == 0 else None,
                should_stop,
                split_budget,
                flops,
            )
            scores.append(score)
            best_epochs.append(model.best_epoch)
            flops += model.flops
            models.append(model)
        best_epoch, phase_epochs, step_flops, extra_flops, refit_attrs = _aggregate_refit_schedule(
            models, best_epochs
        )
        trial.set_user_attr("best_epoch", best_epoch)
        trial.set_user_attr("flops", flops)
        trial.set_user_attr("step_flops", step_flops)
        trial.set_user_attr("extra_flops", extra_flops)
        trial.set_user_attr("n_train", len(splits[0].X_train))
        for key, value in refit_attrs.items():
            trial.set_user_attr(key, value)
        trial.set_user_attr("phase_epochs", phase_epochs)
        return float(np.mean(scores))

    def train_optimal_model(
        self,
        params: dict[str, Any],
        backbone: dict[str, Any] | None,
        ctx: RunContext,
        fold_data: FoldData,
        seed: int,
        epochs: int,
        checkpoint_path: str | Path | None = None,
        checkpoint_every: int = 0,
        should_stop: Callable[[], bool] | None = None,
        refit_attrs: dict[str, Any] | None = None,
        flop_budget: float | None = None,
    ) -> TabularModel:
        lr, wd = self.optimization_params(params, ctx)
        set_seed(seed)

        def build() -> TabularModel:
            model = self.build(params, backbone, ctx, seed)
            model.configure_refit(refit_attrs or {})
            return model

        return train_model(
            build,
            fold_data,
            ctx,
            lr,
            wd,
            epochs,
            checkpoint_path,
            checkpoint_every,
            should_stop,
            flop_budget,
        )


class SingleResnetManager(IModelManager):
    """Stage 1: tunes the backbone architecture with fixed optimization settings."""

    @property
    def is_stage1(self) -> bool:
        return True

    def suggest(self, trial: optuna.Trial, ctx: RunContext) -> dict[str, Any]:
        return {
            "hidden_dim": trial.suggest_categorical("hidden_dim", ctx.hidden_dims),
            "n_blocks": trial.suggest_int("n_blocks", 2, 4),
            "dr": trial.suggest_float("dr", 0.0, 0.5),
        }

    def optimization_params(self, params: dict[str, Any], ctx: RunContext) -> tuple[float, float]:
        return ctx.stage1_lr, ctx.stage1_wd

    def build(self, params, backbone, ctx, seed) -> TabularModel:
        return make_resnet(params, ctx)


class ResnetManager(IModelManager):
    """Stage 2 single-network baseline: the Stage 1 backbone with tuned optimization settings."""

    def suggest(self, trial: optuna.Trial, ctx: RunContext) -> dict[str, Any]:
        return suggest_optimization(trial)

    def build(self, params, backbone, ctx, seed) -> TabularModel:
        return make_resnet(backbone, ctx)


class TangosManager(IModelManager):
    def suggest(self, trial: optuna.Trial, ctx: RunContext) -> dict[str, Any]:
        return {
            **suggest_optimization(trial),
            "sparsity": trial.suggest_float("sparsity", 1e-4, 1e-1, log=True),
            "orthogonality": trial.suggest_float("orthogonality", 1e-3, 1.0, log=True),
        }

    def build(self, params, backbone, ctx, seed) -> TabularModel:
        return Tangos(make_resnet(backbone, ctx), params["sparsity"], params["orthogonality"])


class BatchEnsembleManager(IModelManager):
    def suggest(self, trial: optuna.Trial, ctx: RunContext) -> dict[str, Any]:
        return {
            **suggest_optimization(trial),
            "adapter_initialization": trial.suggest_categorical(
                "adapter_initialization", ["random_sign", "normal"]
            ),
        }

    def build(self, params, backbone, ctx, seed) -> TabularModel:
        return BatchEnsemble(
            make_resnet(backbone, ctx), ctx.ensemble_size, params["adapter_initialization"]
        )


class EnsembleResnetManager(IModelManager):
    """Additive ensemble; `mask` selects unregularized / symmetric / SFOvTSGM."""

    def __init__(self, name: str, mask: str, similarity_metric: str):
        super().__init__(name)
        self.mask = mask
        self.similarity_metric = similarity_metric

    def suggest(self, trial: optuna.Trial, ctx: RunContext) -> dict[str, Any]:
        params = {
            **suggest_optimization(trial),
            "additive_coef": trial.suggest_float("additive_coef", 0.05, 1.0, log=True),
        }
        if self.mask != "none":
            params["orthogonality_weight"] = trial.suggest_float(
                "orthogonality_weight", 1e-3, 10.0, log=True
            )
        return params

    def build(self, params, backbone, ctx, seed) -> TabularModel:
        return Ensemble(
            make_resnet(backbone, ctx),
            ctx.ensemble_size,
            self.mask,
            params.get("orthogonality_weight", 0.0),
            params["additive_coef"],
            self.similarity_metric,
            seed=seed,
        )


class SequentialEnsembleManager(IModelManager):
    """Sequentially boosted additive ensemble; `similarity_metric` None = no penalty."""

    MEMBER_WIDTHS = (0.25, 0.5, 1.0)

    def __init__(self, name: str, similarity_metric: str | None):
        super().__init__(name)
        self.similarity_metric = similarity_metric

    def suggest(self, trial: optuna.Trial, ctx: RunContext) -> dict[str, Any]:
        params = {
            **suggest_optimization(trial),
            "additive_coef": trial.suggest_float("additive_coef", 0.05, 1.0, log=True),
        }
        if self.similarity_metric is not None:
            params["orthogonality_weight"] = trial.suggest_float(
                "orthogonality_weight", 1e-3, 10.0, log=True
            )
        # The cosine penalty compares the k-th latent units, so members must be equally wide.
        if self.similarity_metric != "cosine":
            params["member_width"] = trial.suggest_categorical("member_width", self.MEMBER_WIDTHS)
        return params

    def build(self, params, backbone, ctx, seed) -> TabularModel:
        return SequentialEnsemble(
            make_resnet(backbone, ctx),
            ctx.ensemble_size,
            params.get("orthogonality_weight", 0.0),
            params["additive_coef"],
            self.similarity_metric,
            params.get("member_width", 1.0),
            seed=seed,
        )


# Unconstrained single-network reference of the compute-matched runs (see `budget`).
BUDGET_REFERENCE = "resnet_ref"

MODEL_REGISTRY: dict[str, Callable[[str], IModelManager]] = {
    STAGE1_MODEL: SingleResnetManager,
    "resnet": ResnetManager,
    BUDGET_REFERENCE: ResnetManager,
    "tangos": TangosManager,
    "batchensemble": BatchEnsembleManager,
    "ensemble_none": partial(EnsembleResnetManager, mask="none", similarity_metric="cosine"),
    "sym_cka": partial(EnsembleResnetManager, mask="symmetric", similarity_metric="cka"),
    "sym_cos": partial(EnsembleResnetManager, mask="symmetric", similarity_metric="cosine"),
    "sfo_cka": partial(EnsembleResnetManager, mask="lower_triangular", similarity_metric="cka"),
    "sfo_cos": partial(EnsembleResnetManager, mask="lower_triangular", similarity_metric="cosine"),
    "seq_none": partial(SequentialEnsembleManager, similarity_metric=None),
    "seq_cka": partial(SequentialEnsembleManager, similarity_metric="cka"),
    "seq_cos": partial(SequentialEnsembleManager, similarity_metric="cosine"),
}
