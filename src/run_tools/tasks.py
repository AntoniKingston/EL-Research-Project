"""Units of work of an experiment run and their execution in a worker.

HPO(dataset, fold, method)       one Optuna study; Stage 2 studies need the Stage 1 selection.
REFIT(dataset, fold, method, s)  refit of the selected configuration with seed s, evaluated on
                                 the outer test fold.
EXTRA(dataset, fold, method, s)  re-runs a refit finished by an older code version to add the
                                 newer metrics (calibration, robustness, FLOPs); the refit is
                                 deterministic, so the primary metric is checked against the
                                 stored one.

A `TaskRunner` executes tasks in one process (the coordinator itself, or a worker process).
It writes only files owned by the task (its Optuna study, its `best_params` JSON, similarity
matrices, models, checkpoints) and returns result rows to the coordinator, the only writer of
the CSV files.
"""

import logging
import math
import shutil
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import optuna
import torch

from src.config_readers import ConfigReader, ExperimentConfig
from src.dataset_tools.dataset_service import DatasetService
from src.dataset_tools.domain import Dataset, DatasetSplits
from src.dataset_tools.preprocessing import FoldData, prepare_fold
from src.model_tools.evaluation import (
    compute_metrics,
    count_parameters,
    ensemble_diagnostics,
    extra_metrics,
    similarity_matrices,
)
from src.model_tools.model_manager import (
    MODEL_REGISTRY,
    STAGE1_MODEL,
    IModelManager,
    ResnetManager,
)
from src.model_tools.utils import OPTIMIZERS, RunContext
from src.models.base import TrainingInterrupted
from src.models.sequential import SequentialEnsemble
from src.run_tools.logging_setup import VERBOSE, set_stage
from src.run_tools.resume import (
    DONE_STATES,
    RunDirectory,
    StopController,
    load_study,
    n_done_trials,
    run_budgeted_study,
    run_study,
)

log = logging.getLogger(__name__)

HPO, REFIT, EXTRA = "hpo", "refit", "extra"
PRIMARY_METRICS = ("nll", "rmse")
# Relative tolerance of the primary-metric check of EXTRA tasks.
EXTRA_CHECK_RTOL = 1e-5


class TaskStopped(Exception):  # noqa: N818
    """The task was interrupted by a stop request; it is resumed by the next run."""


@dataclass(frozen=True, order=True)
class TaskKey:
    kind: str
    dataset: str
    fold: int
    method: str
    seed: int = -1

    def __str__(self) -> str:
        seed = f" seed={self.seed}" if self.seed >= 0 else ""
        return f"{self.kind} {self.dataset}/fold{self.fold}/{self.method}{seed}"


@dataclass
class Task:
    key: TaskKey
    deps: tuple[TaskKey, ...] = ()
    # Lower runs first.
    priority: tuple = ()
    payload: dict[str, Any] = field(default_factory=dict)


def study_name(dataset: str, fold: int, method: str) -> str:
    return f"{dataset}/fold{fold}/{method}"


def make_context(cfg: ExperimentConfig, dataset: Dataset, fold_data: FoldData, device: str):
    return RunContext(
        input_dim=fold_data.input_dim,
        output_dim=dataset.n_classes if dataset.is_classification else 1,
        is_classification=dataset.is_classification,
        device=device,
        optimizer=OPTIMIZERS[cfg.training.optimizer],
        batch_size=cfg.training.resolve_batch_size(len(dataset.y)),
        max_epochs=cfg.training.max_epochs,
        patience=cfg.training.patience,
        stage1_lr=cfg.hpo.stage1_lr,
        stage1_wd=cfg.hpo.stage1_wd,
        hidden_dims=cfg.hpo.hidden_dims,
        ensemble_size=cfg.hpo.ensemble_size,
    )


def method_managers(cfg: ExperimentConfig) -> dict[str, IModelManager]:
    """Configured methods plus the budget reference of compute-matched runs."""
    managers = {m.name: m for m in cfg.models}
    if cfg.budget is not None and cfg.budget.reference not in managers:
        managers[cfg.budget.reference] = MODEL_REGISTRY[cfg.budget.reference](cfg.budget.reference)
    return managers


def refit_flops_estimate(attrs: dict[str, Any], n_train: int, batch_size: int) -> float:
    """Training FLOPs of a refit of the trial with user attributes `attrs` on `n_train` rows:
    per phase, FLOPs of one step x steps per epoch x refit epochs, plus any one-off caching
    FLOPs (`extra_flops`, e.g. frozen predecessors in `SequentialEnsemble`)."""
    steps = max(n_train // batch_size, 1)
    step_flops = attrs.get("step_flops") or []
    epochs = attrs.get("phase_epochs") or [attrs.get("best_epoch", 0)]
    extra_flops = attrs.get("extra_flops") or []
    n_phases = min(len(step_flops), len(epochs))
    train_cost = sum(step_flops[i] * steps * epochs[i] for i in range(n_phases))
    cache_cost = sum(extra_flops[:n_phases])
    return float(train_cost + cache_cost)


def constant_predictor_loss(fold_data: FoldData, is_classification: bool) -> float:
    """Validation task loss of the best constant prediction fitted on the training split
    (class prior / training mean of the standardized target)."""
    if is_classification:
        y_train = fold_data.y_train.astype(int)
        n_classes = int(max(y_train.max(), fold_data.y_eval.max())) + 1
        prior = np.bincount(y_train, minlength=n_classes) / len(y_train)
        prior = np.clip(prior, 1e-12, None)
        return float(-np.log(prior[fold_data.y_eval.astype(int)]).mean())
    mean = float(np.mean(fold_data.y_train))
    return float(np.mean((fold_data.y_eval - mean) ** 2))


def threshold_fraction(
    trial: optuna.trial.FrozenTrial, constant_loss: float, threshold: float
) -> tuple[float, int]:
    """(rho, e*): e* is the first epoch whose validation loss closes `threshold` of the gap
    between the constant predictor and the trial's best loss; rho = e* / best epoch."""
    values = trial.intermediate_values
    best_epoch = int(trial.user_attrs.get("best_epoch", len(values)))
    if not values or best_epoch <= 0:
        return 1.0, best_epoch
    best = min(values.values())
    gap = constant_loss - best
    if gap <= 0:
        return 1.0, best_epoch
    for step in sorted(values):
        if (constant_loss - values[step]) / gap >= threshold:
            e_star = step + 1
            return min(e_star / best_epoch, 1.0), e_star
    return 1.0, best_epoch


class TaskRunner:
    """Executes tasks of one run; caches datasets and preprocessed folds of recent tasks."""

    DATASET_CACHE = 3
    FOLD_CACHE = 6

    def __init__(self, cfg: ExperimentConfig, device: str, stop: StopController):
        self.cfg = cfg
        self.device = device
        self.stop = stop
        self.run = RunDirectory(cfg.run_dir, coordinator=False)
        self.managers = method_managers(cfg)
        self.dataset_managers = {d.name: d for d in cfg.datasets}
        self._datasets: OrderedDict[str, tuple[Dataset, list[DatasetSplits]]] = OrderedDict()
        self._folds: OrderedDict[tuple, FoldData] = OrderedDict()

    @classmethod
    def from_config(cls, config_path: str, device: str, stop: StopController) -> "TaskRunner":
        return cls(ConfigReader().read_experiment_config(config_path), device, stop)

    # ---------- data ----------
    def dataset(self, name: str) -> tuple[Dataset, list[DatasetSplits]]:
        if name in self._datasets:
            self._datasets.move_to_end(name)
            return self._datasets[name]
        manager = self.dataset_managers[name]
        dataset = manager.load(seed=self.cfg.master_seed)
        splits = DatasetService.get_nested_splits(
            dataset.X,
            dataset.y,
            self.cfg.n_outer_folds,
            dataset.is_classification,
            self.cfg.master_seed,
            manager.max_train_samples,
        )
        self._datasets[name] = (dataset, splits)
        while len(self._datasets) > self.DATASET_CACHE:
            self._datasets.popitem(last=False)
        return dataset, splits

    def fold_data(self, name: str, fold: int, kind: str, repeat: int = 0) -> FoldData:
        key = (name, fold, kind, repeat)
        if key in self._folds:
            self._folds.move_to_end(key)
            return self._folds[key]
        dataset, splits = self.dataset(name)
        split = splits[fold]
        if kind == "outer":
            train_idx, eval_idx = split.outer_train_idx, split.outer_test_idx
        elif repeat == 0:
            train_idx, eval_idx = split.inner_train_idx, split.inner_val_idx
        else:
            train_idx, eval_idx = DatasetService.inner_split(
                split.outer_train_idx,
                dataset.y,
                dataset.is_classification,
                self.cfg.master_seed + 100 * repeat,
            )
        start = time.perf_counter()
        data = prepare_fold(dataset, train_idx, eval_idx)
        log.log(
            VERBOSE,
            "  %s fold %d %s%s split: train %s, eval %s (%.1f s)",
            name,
            fold,
            kind,
            f" repeat {repeat}" if repeat else "",
            data.X_train.shape,
            data.X_eval.shape,
            time.perf_counter() - start,
        )
        self._folds[key] = data
        while len(self._folds) > self.FOLD_CACHE:
            self._folds.popitem(last=False)
        return data

    # ---------- dispatch ----------
    def execute(self, task: Task) -> dict[str, Any]:
        key = task.key
        set_stage(dataset=key.dataset, fold=key.fold, phase=key.kind, method=key.method)
        start = time.perf_counter()
        log.info("  [start] %s", key)
        try:
            if key.kind == HPO:
                result = self.run_hpo(key)
            elif key.kind == REFIT:
                result = self.run_refit(key)
            elif key.kind == EXTRA:
                result = self.run_extra(key, task.payload)
            else:
                raise ValueError(f"Unknown task kind {key.kind}")
        except TrainingInterrupted as err:
            raise TaskStopped(str(err)) from err
        log.info("  [done] %s in %.1f s", key, time.perf_counter() - start)
        return result

    # ---------- HPO ----------
    def _n_trials(self, manager: IModelManager) -> int:
        return self.cfg.hpo.stage1_trials if manager.is_stage1 else self.cfg.hpo.stage2_trials

    def _backbone(self, dataset: str, fold: int) -> dict[str, Any]:
        selection = self.run.read_selection(dataset, fold, STAGE1_MODEL)
        if selection is None:
            raise RuntimeError(f"Stage 1 of {dataset}/fold{fold} is not finished")
        return selection["params"]

    def _is_budgeted(self, manager: IModelManager) -> bool:
        budget = self.cfg.budget
        return budget is not None and not manager.is_stage1 and manager.name != budget.reference

    def run_hpo(self, key: TaskKey) -> dict[str, Any]:
        manager = self.managers[key.method]
        dataset, _ = self.dataset(key.dataset)
        repeats = max(self.cfg.hpo.inner_repeats, 1)
        inner = [self.fold_data(key.dataset, key.fold, "inner", r) for r in range(repeats)]
        inner_arg: FoldData | list[FoldData] = inner if repeats > 1 else inner[0]
        ctx = make_context(self.cfg, dataset, inner[0], self.device)
        backbone = None if manager.is_stage1 else self._backbone(key.dataset, key.fold)
        study = load_study(
            self.run.study_url(key.dataset, key.fold, key.method),
            study_name(key.dataset, key.fold, key.method),
            self.cfg.hpo.pruner_warmup,
        )
        base_seed = self.cfg.master_seed + 1000 * key.fold
        log.info(
            "  [hpo] %s/fold%d/%s: %d trials done",
            key.dataset,
            key.fold,
            key.method,
            n_done_trials(study),
        )
        extra: dict[str, Any] = {}
        if self._is_budgeted(manager):
            assert self.cfg.budget is not None
            budget = self._budget(key, dataset, inner[0])
            extra |= budget
            if (
                self.cfg.budget.mode in ("threshold", "fraction")
                and self.cfg.budget.stop_single_early
                and isinstance(manager, ResnetManager)
            ):
                ctx.max_epochs = min(ctx.max_epochs, max(int(budget["threshold_epoch"]), 1))
            n_outer = len(self.fold_data(key.dataset, key.fold, "outer").X_train)
            steps_inner = max(len(inner[0].X_train) // ctx.batch_size, 1)
            steps_outer = max(n_outer // ctx.batch_size, 1)
            refit_per_hpo = steps_outer / (steps_inner * ((repeats + 1) // 2))

            def objective(trial: optuna.Trial, seed: int, flop_budget: float) -> float:
                return manager.hyperparameters_study(
                    trial, ctx, inner_arg, backbone, seed, self.stop.should_stop, flop_budget
                )

            finished = run_budgeted_study(
                study,
                objective,
                budget["budget"],
                self.cfg.budget.tolerance,
                self.cfg.budget.max_trials,
                base_seed,
                self.stop.should_stop,
                lambda t: refit_flops_estimate(t.user_attrs, n_outer, ctx.batch_size),
                budget["refit_share"] * budget["budget"],
                refit_per_hpo=refit_per_hpo,
            )
        else:

            def objective(trial: optuna.Trial, seed: int) -> float:
                return manager.hyperparameters_study(
                    trial, ctx, inner_arg, backbone, seed, self.stop.should_stop
                )

            finished = run_study(
                study, objective, self._n_trials(manager), base_seed, self.stop.should_stop
            )
        if not finished:
            raise TaskStopped(f"{key} stopped")

        best = study.best_trial
        trials = study.get_trials(deepcopy=False, states=DONE_STATES)
        hpo_flops = sum(float(t.user_attrs.get("flops", 0.0)) for t in trials)
        if "budget" in extra:
            assert self.cfg.budget is not None
            limit = (1.0 + self.cfg.budget.tolerance) * extra["budget"]
            extra["hpo_flops"] = hpo_flops
            extra["refit_flop_budget"] = max(limit - hpo_flops, 0.0)
        selection = {
            "params": best.params,
            "backbone": backbone,
            "best_epoch": int(best.user_attrs["best_epoch"]),
            "best_value": study.best_value,
            "user_attrs": dict(best.user_attrs),
            "n_trials": len(trials),
            "hpo_flops": hpo_flops,
            **extra,
        }
        self.run.write_json(self.run.best_params_path(key.dataset, key.fold, key.method), selection)
        log.info(
            "  [hpo] %s/fold%d/%s: best value %.4g (trial %d of %d, best_epoch %s)",
            key.dataset,
            key.fold,
            key.method,
            study.best_value,
            best.number,
            len(trials),
            best.user_attrs.get("best_epoch"),
        )
        return {}

    def _budget(self, key: TaskKey, dataset: Dataset, inner: FoldData) -> dict[str, float]:
        """FLOP budget of a compute-matched method on (dataset, fold), from the finished study
        of the unconstrained reference."""
        budget_cfg = self.cfg.budget
        assert budget_cfg is not None
        ref = load_study(
            self.run.study_url(key.dataset, key.fold, budget_cfg.reference),
            study_name(key.dataset, key.fold, budget_cfg.reference),
            self.cfg.hpo.pruner_warmup,
        )
        trials = ref.get_trials(deepcopy=False, states=DONE_STATES)
        best = ref.best_trial
        ctx_batch = self.cfg.training.resolve_batch_size(len(dataset.y))
        n_outer = len(self.fold_data(key.dataset, key.fold, "outer").X_train)
        hpo_ref = sum(float(t.user_attrs.get("flops", 0.0)) for t in trials)
        refit_ref = refit_flops_estimate(best.user_attrs, n_outer, ctx_batch)
        full = hpo_ref + refit_ref
        best_epoch_ref = max(int(best.user_attrs.get("best_epoch", 1)), 1)
        rho, e_star = 1.0, best_epoch_ref
        if budget_cfg.mode == "threshold":
            loss0 = constant_predictor_loss(inner, dataset.is_classification)
            rho_raw, e_star_raw = threshold_fraction(best, loss0, budget_cfg.threshold)
            if rho_raw < budget_cfg.min_rho:
                rho = budget_cfg.min_rho
                e_star = min(max(math.ceil(rho * best_epoch_ref), e_star_raw, 1), best_epoch_ref)
            else:
                rho, e_star = rho_raw, e_star_raw
        elif budget_cfg.mode == "fraction":
            rho = budget_cfg.fraction
            e_star = min(max(round(rho * best_epoch_ref), 1), best_epoch_ref)
        if not math.isfinite(full) or full <= 0:
            raise RuntimeError(f"{key}: the reference study has no FLOP records")
        return {
            "budget": rho * full,
            "budget_full": full,
            "rho": rho,
            "threshold_epoch": e_star,
            "refit_share": refit_ref / full,
        }

    # ---------- refits ----------
    def _selection(self, key: TaskKey) -> tuple[dict[str, Any], dict[str, Any] | None]:
        selection = self.run.read_selection(key.dataset, key.fold, key.method)
        if selection is None:
            raise RuntimeError(f"HPO of {key.dataset}/fold{key.fold}/{key.method} is unfinished")
        manager = self.managers[key.method]
        backbone = None if manager.is_stage1 else self._backbone(key.dataset, key.fold)
        return selection, backbone

    def _refit_model(self, key: TaskKey, checkpoint_tag: str = ""):
        manager = self.managers[key.method]
        selection, backbone = self._selection(key)
        dataset, _ = self.dataset(key.dataset)
        outer = self.fold_data(key.dataset, key.fold, "outer")
        ctx = make_context(self.cfg, dataset, outer, self.device)
        set_stage(seed=key.seed)
        epochs = int(selection["best_epoch"])
        log.log(
            VERBOSE,
            "  [refit] %s seed=%d: %d epochs, params %s",
            key.method,
            key.seed,
            epochs,
            selection["params"],
        )
        checkpoint = self.run.checkpoint_path(key.dataset, key.fold, key.method, key.seed)
        if checkpoint_tag:
            checkpoint = checkpoint.with_name(checkpoint.stem + checkpoint_tag + ".pt")
        start = time.perf_counter()
        model = manager.train_optimal_model(
            selection["params"],
            backbone,
            ctx,
            outer,
            key.seed,
            epochs,
            checkpoint_path=checkpoint,
            checkpoint_every=self.cfg.checkpoint.every_n_epochs,
            should_stop=self.stop.should_stop,
            refit_attrs=selection.get("user_attrs") or {},
            flop_budget=selection.get("refit_flop_budget"),
        )
        return model, selection, outer, time.perf_counter() - start

    def run_refit(self, key: TaskKey) -> dict[str, Any]:
        model, selection, outer, seconds = self._refit_model(key)
        metrics = compute_metrics(model, outer)
        metrics |= {
            "n_params": count_parameters(model),
            "epochs": len(model.loss_history["train_loss"]),
            "train_seconds": seconds,
            "train_flops": model.flops,
        }
        if "budget" in selection:
            metrics |= {
                "budget_flops": selection["budget"],
                "hpo_flops": selection["hpo_flops"],
                "total_flops": selection["hpo_flops"] + model.flops,
            }
        if isinstance(model, SequentialEnsemble):
            metrics["n_members"] = model.n_active
        metrics |= extra_metrics(model, outer, (key.fold, key.seed))

        if sims := similarity_matrices(model, outer.X_eval):
            path = self.run.similarity_path(key.dataset, key.fold, key.method, key.seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, cka=sims["cka"], cosine=sims["cosine"])
        if self.cfg.save_models:
            path = self.run.model_path(key.dataset, key.fold, key.method, key.seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), path)

        task = "classification" if model.is_classification else "regression"
        summary = ", ".join(
            f"{k}={v:.4g}"
            for k, v in metrics.items()
            if k in ("accuracy", "nll", "rmse", "r2", "epochs", "train_seconds")
        )
        log.info("  [refit] %s/fold%d/%s seed=%d: %s", *key_tuple(key), summary)
        return {
            "metric_rows": [{"task": task, "metric": k, "value": v} for k, v in metrics.items()],
            "diagnostic_rows": ensemble_diagnostics(model, outer),
        }

    def run_extra(self, key: TaskKey, payload: dict[str, Any]) -> dict[str, Any]:
        model, _, outer, _ = self._refit_model(key, checkpoint_tag="_extra")
        metrics = compute_metrics(model, outer)
        stored = payload.get("stored", {})
        mismatches = {
            name: (stored[name], metrics[name])
            for name in metrics
            if name in stored
            and not math.isclose(stored[name], metrics[name], rel_tol=EXTRA_CHECK_RTOL)
        }
        if mismatches:
            log.warning(
                "  [extra] %s: re-refit differs from the stored results %s", key, mismatches
            )
        new = {"train_flops": model.flops} | extra_metrics(model, outer, (key.fold, key.seed))
        if isinstance(model, SequentialEnsemble):
            new["n_members"] = model.n_active
        task = "classification" if model.is_classification else "regression"
        return {
            "metric_rows": [{"task": task, "metric": k, "value": v} for k, v in new.items()],
            "mismatch": bool(mismatches),
        }


def key_tuple(key: TaskKey) -> tuple[str, int, str, int]:
    return key.dataset, key.fold, key.method, key.seed


def copy_backbone_selections(cfg: ExperimentConfig, run: RunDirectory) -> int:
    """Copies the Stage 1 selections of `backbone_source` into the run (missing ones only)."""
    source = cfg.backbone_source
    if source is None:
        return 0
    source_run = RunDirectory(source, coordinator=False)
    copied = 0
    for dataset in cfg.datasets:
        for fold in range(cfg.n_outer_folds):
            src = source_run.best_params_path(dataset.name, fold, STAGE1_MODEL)
            dst = run.best_params_path(dataset.name, fold, STAGE1_MODEL)
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                copied += 1
    return copied


__all__ = [
    "EXTRA",
    "HPO",
    "PRIMARY_METRICS",
    "REFIT",
    "Task",
    "TaskKey",
    "TaskRunner",
    "TaskStopped",
    "copy_backbone_selections",
    "make_context",
    "method_managers",
    "study_name",
]
