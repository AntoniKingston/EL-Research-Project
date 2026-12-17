"""Scale-free (standardized) comparisons that pool classification and regression datasets.

The losses of different datasets live on different scales, so the main analysis relies on
ranks and ratios. Here every loss is normalized by a fixed property of its dataset:

    RMSE, MAE  ->  divided by the standard deviation of the target (a constant predictor at the
                   mean has normalized RMSE 1),
    NLL        ->  divided by the entropy of the class prior (the prior predictor has 1),

so differences are in units of "fraction of the trivial predictor's loss" and can be
averaged and tested over all datasets. On top of that:

  * per-dataset effect sizes from the F x S (fold, seed)-paired results (same split, same seed),
  * a two-sided Wilcoxon signed-rank test over datasets on the normalized differences,
  * the Bayesian signed-rank test (Benavoli et al., 2017, JMLR 18(77)) with a region of
    practical equivalence (ROPE): P(method better), P(practically equivalent), P(worse).
"""

import json
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from src.analysis.aggregation import PRIMARY_METRIC
from src.analysis.statistics import holm, wilcoxon

NORMALIZED = {"nll": "entropy", "rmse": "std", "mae": "std"}
DEFAULT_ROPE = 0.01


def target_scales(run_dir: Path, datasets: list[str], data_dir: Path | None = None) -> pd.DataFrame:
    """Per dataset: target standard deviation (regression) or class-prior entropy in nats
    (classification), from the full (possibly subsampled) dataset of the run's config.
    Cached in `<run>/analysis/target_scales.csv`."""
    cache = run_dir / "analysis" / "target_scales.csv"
    if cache.exists():
        cached = pd.read_csv(cache)
        if set(datasets) <= set(cached["dataset"]):
            return cached[cached["dataset"].isin(datasets)].reset_index(drop=True)
    from src.config_readers.config_reader import ConfigReader

    reader = ConfigReader()
    raw = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    fp_path = run_dir / "config_fingerprint.json"
    if fp_path.exists():
        fp_datasets = json.loads(fp_path.read_text(encoding="utf-8")).get("datasets") or {}
        raw_datasets = dict(raw.get("datasets") or {})
        for name, spec in fp_datasets.items():
            raw_datasets[name] = {**spec, **(raw_datasets.get(name) or {})}
        if raw_datasets:
            raw["datasets"] = raw_datasets
    # A run directory copied from the cluster stores cluster paths: use the local project.
    local = {
        "data_dir": reader.project_root / "data",
        "openml_links": reader.project_root / "data" / "links.csv",
    }
    for key, fallback in local.items():
        if key in raw and not Path(reader.resolve_path(raw[key])).exists():
            raw[key] = str(fallback)
    if data_dir is not None:
        raw["data_dir"] = str(data_dir)
    raw["run_datasets"] = list(datasets)
    rows = []
    for manager in reader.get_dataset_managers(raw):
        dataset = manager.load(seed=int(raw.get("master_seed", 42)))
        if dataset.is_classification:
            prior = np.bincount(dataset.y) / len(dataset.y)
            prior = prior[prior > 0]
            rows.append(
                {
                    "dataset": dataset.name,
                    "kind": "entropy",
                    "scale": float(-(prior * np.log(prior)).sum()),
                }
            )
        else:
            rows.append({"dataset": dataset.name, "kind": "std", "scale": float(np.std(dataset.y))})
    table = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(cache, index=False)
    return table


def normalized_results(df: pd.DataFrame, scales: pd.DataFrame) -> pd.DataFrame:
    """Rows of the loss metrics in `NORMALIZED`, with `value` divided by the dataset scale."""
    sub = df[df["metric"].isin(NORMALIZED)].copy()
    scale = scales.set_index("dataset")["scale"]
    sub["value"] = sub["value"] / sub["dataset"].map(scale)
    return sub


def primary_normalized(norm: pd.DataFrame) -> pd.DataFrame:
    """Normalized primary loss (NLL / RMSE) per (dataset, fold, seed, method)."""
    return norm[norm["metric"] == norm["task"].map(PRIMARY_METRIC)]


def paired_effect_sizes(norm_primary: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Per (dataset, method): mean normalized difference to `reference` over the (fold, seed)
    pairs (negative = lower loss than the reference), its standard deviation and Cohen's
    d_z = mean / sd, plus a paired t-test p-value."""
    wide = norm_primary.pivot_table(
        index=["task", "dataset", "fold", "seed"], columns="method", values="value"
    )
    rows = []
    for key, group in wide.groupby(level=["task", "dataset"]):
        task, dataset = cast(tuple, key)
        for method in group.columns:
            if method == reference:
                continue
            diff = (group[method] - group[reference]).dropna().to_numpy()
            if len(diff) < 2:
                continue
            sd = float(diff.std(ddof=1))
            p = float(stats.ttest_rel(group[method], group[reference]).pvalue) if sd > 0 else 1.0
            rows.append(
                {
                    "task": task,
                    "dataset": dataset,
                    "method": method,
                    "reference": reference,
                    "n_pairs": len(diff),
                    "mean_diff": float(diff.mean()),
                    "sd_diff": sd,
                    "d_z": float(diff.mean() / sd) if sd > 0 else 0.0,
                    "p_ttest": p,
                }
            )
    return pd.DataFrame(rows)


def bayesian_signed_rank(
    diffs: np.ndarray,
    rope: float,
    prior_strength: float = 0.5,
    n_samples: int = 50_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bayesian signed-rank test (Benavoli et al., 2017) on per-dataset differences
    `diffs` = loss(method) - loss(reference). Returns the posterior probabilities
    (P(method better), P(within the ROPE), P(method worse)), i.e. how often the left, the
    ROPE or the right region of the Walsh averages has the largest Dirichlet-weighted mass.
    The prior is one pseudo-observation at 0 with weight `prior_strength`."""
    x = np.concatenate(([0.0], np.asarray(diffs, dtype=float)))
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.r_[prior_strength, np.ones(len(x) - 1)], n_samples)
    sums = x[:, None] + x[None, :]
    left = (sums < -2 * rope).astype(float)  # Walsh averages (x_i + x_j) / 2 < -rope
    right = (sums > 2 * rope).astype(float)
    within = 1.0 - left - right
    mass = np.stack(
        [np.einsum("si,ij,sj->s", weights, region, weights) for region in (left, within, right)],
        axis=1,
    )
    winner = np.bincount(mass.argmax(axis=1), minlength=3) / n_samples
    return float(winner[0]), float(winner[1]), float(winner[2])


def pooled_tests(
    norm_primary: pd.DataFrame, reference: str, rope: float = DEFAULT_ROPE
) -> pd.DataFrame:
    """Every method vs `reference` over all datasets (both tasks) on the normalized primary
    loss of the dataset means: mean difference, number of datasets with a lower loss,
    Wilcoxon p (Holm-adjusted over the methods) and the Bayesian signed-rank posteriors."""
    means = norm_primary.groupby(["dataset", "method"])["value"].mean().unstack()
    rows = []
    for method in means.columns:
        if method == reference:
            continue
        diff = (means[method] - means[reference]).dropna()
        _, p = wilcoxon(
            means.loc[diff.index, method].to_numpy(), means.loc[diff.index, reference].to_numpy()
        )
        better, equivalent, worse = bayesian_signed_rank(diff.to_numpy(), rope)
        rows.append(
            {
                "method": method,
                "reference": reference,
                "N": len(diff),
                "mean_diff": float(diff.mean()),
                "median_diff": float(diff.median()),
                "n_better": int((diff < 0).sum()),
                "p": p,
                "p_better": better,
                "p_rope": equivalent,
                "p_worse": worse,
                "rope": rope,
            }
        )
    table = pd.DataFrame(rows)
    if len(table):
        table["p_holm"] = holm(table["p"].to_numpy())
    return table
