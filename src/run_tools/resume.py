"""Crash/time-limit tolerant bookkeeping for an experiment run.

Resumable units: Optuna trial -> study (dataset, fold, method) -> refit (dataset, fold, method,
seed). Every study lives in its own SQLite file (so parallel workers never share a database),
a finished study is marked by its `best_params` JSON, finished refits by an append-only ledger,
and refit training state by per-unit checkpoints. Only the coordinator process appends to the
CSV files; a lock file keeps a second coordinator out of the run directory.
"""

import atexit
import csv
import hashlib
import json
import logging
import os
import shutil
import signal
import socket
import sys
import time
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import optuna
import pandas as pd
import yaml
from optuna.storages import RDBStorage
from optuna.trial import TrialState

from src.models.base import TrainingInterrupted
from src.run_tools.logging_setup import VERBOSE

log = logging.getLogger(__name__)

EXIT_CODE_INTERRUPTED = 3
# Config sections whose change would make previously stored results inconsistent.
GUARDED_KEYS = ("master_seed", "n_outer_folds", "training", "hpo", "budget")
# Training objective of the additive ensembles; fingerprints written before it was recorded
# belong to the former joint objective.
ENSEMBLE_TRAINING = "dynamic_boosting"
LEGACY_ENSEMBLE_TRAINING = "joint"
DATASET_GUARDED_KEYS = (
    "source",
    "link",
    "dataset_path",
    "label_column",
    "task_type",
    "categorical_columns",
    "max_samples",
    "base",
    "max_train_samples",
)
DONE_STATES = (TrialState.COMPLETE, TrialState.PRUNED)


class ConfigMismatchError(RuntimeError):
    pass


def _fingerprint(raw_config: dict[str, Any], dataset_specs: dict[str, dict]) -> dict[str, Any]:
    datasets = {
        name: {k: spec.get(k) for k in DATASET_GUARDED_KEYS if spec.get(k) is not None}
        for name, spec in dataset_specs.items()
    }
    return {
        "guarded": {k: raw_config.get(k) for k in GUARDED_KEYS},
        "datasets": datasets,
        "ensemble_training": ENSEMBLE_TRAINING,
    }


def _hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _merge_list(old: list | None, new: list | None) -> list:
    out = list(old or [])
    for item in new or []:
        if item not in out:
            out.append(item)
    return out


def _merge_raw_config(saved_cfg: dict[str, Any], raw_config: dict[str, Any]) -> dict[str, Any]:
    """Merges scope extensions (new datasets, models, seeds) into the stored config snapshot."""
    merged = {**saved_cfg, **raw_config}
    if saved_cfg.get("datasets") or raw_config.get("datasets"):
        merged["datasets"] = {
            **(saved_cfg.get("datasets") or {}),
            **(raw_config.get("datasets") or {}),
        }
    for key in ("run_datasets", "models", "refit_seeds"):
        if key in saved_cfg and key in raw_config:
            merged[key] = _merge_list(saved_cfg.get(key), raw_config.get(key))
        elif key in saved_cfg and key != "run_datasets":
            merged[key] = saved_cfg[key]
    return merged


def _append_csv(path: Path, rows: Iterable[dict], columns: tuple[str, ...]) -> None:
    rows = list(rows)
    if not rows:
        return
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())


class RunDirectory:
    """`results/<run_name>/`: config snapshot + guard, Optuna DB, result CSVs and ledger."""

    METRIC_COLUMNS = ("dataset", "task", "fold", "method", "seed", "metric", "value")
    DIAGNOSTIC_COLUMNS = ("dataset", "fold", "method", "seed", "member", "metric", "value")
    PROGRESS_COLUMNS = ("dataset", "fold", "method", "seed", "timestamp")

    def __init__(
        self,
        path: Path,
        raw_config: dict[str, Any] | None = None,
        dataset_specs: dict[str, dict] | None = None,
        fresh: bool = False,
        coordinator: bool = True,
    ):
        """`coordinator=False` (worker processes) only resolves paths: no config guard, no
        lock, no ledgers."""
        self.path = path
        self._done: set[tuple[str, int, str, int]] = set()
        self._extras_done: set[tuple[str, int, str, int]] = set()
        if not coordinator:
            return
        assert raw_config is not None and dataset_specs is not None
        if fresh and path.exists():
            backup = path.with_name(f"{path.name}.bak-{datetime.now():%Y%m%d-%H%M%S}")
            shutil.move(path, backup)
            log.info("--fresh: previous run moved to %s", backup)
        path.mkdir(parents=True, exist_ok=True)
        if (path / "optuna.db").exists():
            raise ConfigMismatchError(
                f"{path} still stores all studies in optuna.db; convert it once with "
                f"`python -m src.scripts.split_optuna_db --run {path}`"
            )
        self._guard(raw_config, dataset_specs)
        self._done = self._load_done()
        self._extras_done = self._load_keys(self.path / "extras.csv")

    # ---------- coordinator lock ----------
    def acquire_lock(self) -> None:
        """Refuses to run if another live coordinator holds the run directory."""
        lock = self.path / "run.lock"
        if lock.exists():
            info = lock.read_text().split()
            host, pid = [*info, "", "0"][:2]
            alive = True
            if host == socket.gethostname():
                try:
                    os.kill(int(pid), 0)
                except (ProcessLookupError, ValueError):
                    alive = False
                except PermissionError:
                    pass
            if alive:
                raise ConfigMismatchError(
                    f"{lock} is held by pid {pid} on {host}. If that process is gone, delete "
                    "the lock file."
                )
            log.warning("Removing stale lock of pid %s", pid)
        lock.write_text(f"{socket.gethostname()} {os.getpid()}\n")
        atexit.register(lambda: lock.unlink(missing_ok=True))

    # ---------- config guard ----------
    def _write_config_yaml(self, cfg: dict[str, Any]) -> None:
        cfg_path = self.path / "config.yaml"
        tmp = cfg_path.with_name("config.yaml.tmp")
        tmp.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        os.replace(tmp, cfg_path)

    def _guard(self, raw_config: dict[str, Any], dataset_specs: dict[str, dict]) -> None:
        current = _fingerprint(raw_config, dataset_specs)
        fp_path = self.path / "config_fingerprint.json"
        if not fp_path.exists():
            self._write_config_yaml(raw_config)
            self.write_json(fp_path, {**current, "hash": _hash(current)})
            return

        saved = json.loads(fp_path.read_text(encoding="utf-8"))
        problems = [
            f"{k}: {saved['guarded'].get(k)!r} -> {current['guarded'].get(k)!r}"
            for k in GUARDED_KEYS
            if saved["guarded"].get(k) != current["guarded"].get(k)
        ]
        for name in set(saved["datasets"]) & set(current["datasets"]):
            if saved["datasets"][name] != current["datasets"][name]:
                old, new = saved["datasets"][name], current["datasets"][name]
                problems.append(f"datasets.{name}: {old} -> {new}")
        saved_training = saved.get("ensemble_training", LEGACY_ENSEMBLE_TRAINING)
        if saved_training != ENSEMBLE_TRAINING:
            problems.append(
                f"ensemble_training: {saved_training!r} -> {ENSEMBLE_TRAINING!r} (purge the "
                "ensemble methods with `python -m src.scripts.purge_methods`)"
            )
        if problems:
            raise ConfigMismatchError(
                f"Config differs from the one stored in {self.path} in result-affecting "
                "settings:\n  " + "\n  ".join(problems) + "\nUse a new run_name or --fresh."
            )
        # Scope changes (new datasets/models/seeds) are fine; remember new dataset specs and
        # keep config.yaml synchronized so downstream analysis sees new dataset options.
        merged = {**saved["datasets"], **current["datasets"]}
        saved["datasets"] = merged
        self.write_json(fp_path, saved)
        cfg_path = self.path / "config.yaml"
        saved_cfg = (
            yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {} if cfg_path.exists() else {}
        )
        self._write_config_yaml(_merge_raw_config(saved_cfg, raw_config))

    # ---------- paths ----------
    def study_path(self, dataset: str, fold: int, method: str) -> Path:
        return self.path / "optuna" / dataset / f"fold{fold}" / f"{method}.db"

    def study_url(self, dataset: str, fold: int, method: str) -> str:
        path = self.study_path(dataset, fold, method)
        path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{path}"

    def unit_dir(self, dataset: str) -> Path:
        return self.path / dataset

    def checkpoint_path(self, dataset: str, fold: int, method: str, seed: int) -> Path:
        return self.path / "checkpoints" / dataset / f"{method}_f{fold}_s{seed}.pt"

    def splits_path(self, dataset: str) -> Path:
        return self.unit_dir(dataset) / "splits.npz"

    def similarity_path(self, dataset: str, fold: int, method: str, seed: int) -> Path:
        return self.unit_dir(dataset) / "similarity" / f"{method}_f{fold}_s{seed}.npz"

    def model_path(self, dataset: str, fold: int, method: str, seed: int) -> Path:
        return self.unit_dir(dataset) / "models" / f"{method}_f{fold}_s{seed}.pt"

    def best_params_path(self, dataset: str, fold: int, method: str) -> Path:
        return self.unit_dir(dataset) / "best_params" / f"{method}_f{fold}.json"

    def read_selection(self, dataset: str, fold: int, method: str) -> dict[str, Any] | None:
        """The finished study's selection (`best_params` JSON), or None if HPO is unfinished."""
        path = self.best_params_path(dataset, fold, method)
        return json.loads(path.read_text()) if path.exists() else None

    # ---------- ledger ----------
    @staticmethod
    def _load_keys(path: Path) -> set[tuple[str, int, str, int]]:
        if not path.exists():
            return set()
        df = pd.read_csv(path)
        rows = zip(df["dataset"], df["fold"], df["method"], df["seed"], strict=True)
        return {(str(d), int(f), str(m), int(s)) for d, f, m, s in rows}

    def _load_done(self) -> set[tuple[str, int, str, int]]:
        return self._load_keys(self.path / "progress.csv")

    def is_done(self, dataset: str, fold: int, method: str, seed: int) -> bool:
        return (dataset, fold, method, seed) in self._done

    def extras_done(self, dataset: str, fold: int, method: str, seed: int) -> bool:
        return (dataset, fold, method, seed) in self._extras_done

    def stored_metrics(self) -> pd.DataFrame:
        path = self.path / "metrics.csv"
        return load_results(path) if path.exists() else pd.DataFrame(columns=self.METRIC_COLUMNS)

    def record_extra(
        self, dataset: str, fold: int, method: str, seed: int, metric_rows: list[dict]
    ) -> None:
        """Appends metrics added to an already finished refit, then marks it in extras.csv."""
        key = {"dataset": dataset, "fold": fold, "method": method, "seed": seed}
        _append_csv(
            self.path / "metrics.csv", [{**key, **r} for r in metric_rows], self.METRIC_COLUMNS
        )
        self._mark_extras(dataset, fold, method, seed)

    def _mark_extras(self, dataset: str, fold: int, method: str, seed: int) -> None:
        key = {"dataset": dataset, "fold": fold, "method": method, "seed": seed}
        _append_csv(
            self.path / "extras.csv",
            [{**key, "timestamp": datetime.now().isoformat(timespec="seconds")}],
            self.PROGRESS_COLUMNS,
        )
        self._extras_done.add((dataset, fold, method, seed))

    def record_refit(
        self,
        dataset: str,
        fold: int,
        method: str,
        seed: int,
        metric_rows: list[dict],
        diagnostic_rows: list[dict],
    ) -> None:
        """Appends results first, then marks the unit done (both fsync'ed)."""
        key = {"dataset": dataset, "fold": fold, "method": method, "seed": seed}
        _append_csv(
            self.path / "metrics.csv", [{**key, **r} for r in metric_rows], self.METRIC_COLUMNS
        )
        _append_csv(
            self.path / "diagnostics.csv",
            [{**key, **r} for r in diagnostic_rows],
            self.DIAGNOSTIC_COLUMNS,
        )
        _append_csv(
            self.path / "progress.csv",
            [{**key, "timestamp": datetime.now().isoformat(timespec="seconds")}],
            self.PROGRESS_COLUMNS,
        )
        self._done.add((dataset, fold, method, seed))
        # A refit of the current code already computes every extra metric.
        self._mark_extras(dataset, fold, method, seed)

    def write_json(self, path: Path, obj: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(obj, indent=2, default=str))
        os.replace(tmp, path)


def load_results(path: str | Path) -> pd.DataFrame:
    """Reads metrics.csv / diagnostics.csv, dropping rows duplicated by a crash between the
    results write and the ledger write (the re-run's rows are kept)."""
    df = pd.read_csv(path)
    key = [c for c in df.columns if c not in ("value", "task")]
    return df.drop_duplicates(subset=key, keep="last").reset_index(drop=True)


# ---------- graceful stop ----------
class StopController:
    """Sets a stop flag on SIGTERM / SIGUSR1 (e.g. SLURM pre-timeout) / first Ctrl+C, or when
    the time budget is exceeded. A second Ctrl+C aborts immediately.

    In worker processes, `event` is the coordinator's shared stop event; setting the flag also
    sets the event and vice versa."""

    def __init__(self, time_budget_hours: float | None = None, event: Any = None):
        self.deadline = (
            time.monotonic() + time_budget_hours * 3600 if time_budget_hours is not None else None
        )
        self.event = event
        self.reason: str | None = None
        signals = [signal.SIGTERM, signal.SIGINT]
        if hasattr(signal, "SIGUSR1"):
            signals.append(signal.SIGUSR1)
        for sig in signals:
            signal.signal(sig, self._handle)

    def _handle(self, signum, frame) -> None:
        if self.reason is not None and signum == signal.SIGINT:
            raise KeyboardInterrupt
        self.reason = f"signal {signal.Signals(signum).name}"
        # print, not logging: logging is not safe inside a signal handler
        print(
            f"\n[stop] {self.reason} received; finishing the current epoch and checkpointing",
            flush=True,
        )

    def should_stop(self) -> bool:
        if self.reason is None and self.deadline is not None and time.monotonic() > self.deadline:
            self.reason = "time budget exhausted"
        if self.reason is None and self.event is not None and self.event.is_set():
            self.reason = "stop requested by the coordinator"
        if self.reason is not None and self.event is not None and not self.event.is_set():
            self.event.set()
        return self.reason is not None

    def exit(self) -> None:
        log.info("[stop] Stopped (%s). Re-run the same command to resume.", self.reason)
        sys.exit(EXIT_CODE_INTERRUPTED)


# ---------- Optuna ----------
def load_study(storage_url: str, name: str, warmup: int) -> optuna.Study:
    storage = RDBStorage(storage_url, engine_kwargs={"connect_args": {"timeout": 60}})
    study = optuna.create_study(
        study_name=name,
        storage=storage,
        direction="minimize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=warmup),
        load_if_exists=True,
    )
    # Single worker: anything still RUNNING belongs to a crashed process. Fail it and re-queue
    # its parameters so the same configuration is evaluated again.
    for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        storage.set_trial_state_values(trial._trial_id, TrialState.FAIL)
        study.enqueue_trial(trial.params, skip_if_exists=False)
    return study


def n_done_trials(study: optuna.Study) -> int:
    return len(study.get_trials(deepcopy=False, states=DONE_STATES))


def run_study(
    study: optuna.Study,
    objective: Callable[[optuna.Trial, int], float],
    n_trials: int,
    base_seed: int,
    should_stop: Callable[[], bool],
) -> bool:
    """Runs trials until `n_trials` are COMPLETE/PRUNED. Returns False if stopped early.

    Trial k (k = number of finished trials before it) uses sampler seed `base_seed + k` and
    model seed `base_seed + k`, so an interrupted-and-resumed study reproduces the trials of
    an uninterrupted one. `objective(trial, seed)` must return the validation loss.
    """
    while (done := n_done_trials(study)) < n_trials:
        if should_stop():
            return False
        study.sampler = optuna.samplers.TPESampler(seed=base_seed + done)
        try:
            study.optimize(lambda t, s=base_seed + done: objective(t, s), n_trials=1)
            _log_trial_end(study)
        except TrainingInterrupted:
            failed = study.get_trials(deepcopy=False, states=(TrialState.FAIL,))
            if failed:
                study.enqueue_trial(failed[-1].params, skip_if_exists=False)
            return False
    return True


def run_budgeted_study(
    study: optuna.Study,
    objective: Callable[[optuna.Trial, int, float], float],
    budget: float,
    tolerance: float,
    max_trials: int,
    base_seed: int,
    should_stop: Callable[[], bool],
    refit_estimate: Callable[[optuna.trial.FrozenTrial], float],
    refit_prior: float,
    refit_per_hpo: float = 1.25,
) -> bool:
    """Runs trials while the FLOP budget allows another one. Returns False if stopped early.

    The tuning FLOPs (`flops` user attribute of every finished trial, pruned ones included)
    plus a reserve for the final refit must stay within `(1 + tolerance) * budget`:
    a new trial starts only if the mean cost of the previous trials still fits, and each trial
    is capped so that both the incumbent best trial's refit (`reserve`) and this trial's own
    refit if it wins (`<= refit_per_hpo * trial_flops`) fit within `limit - spent`. All
    decisions depend only on stored trials, so a resumed study repeats them exactly.
    """
    limit = (1.0 + tolerance) * budget
    while True:
        trials = study.get_trials(deepcopy=False, states=DONE_STATES)
        if len(trials) >= max_trials:
            break
        spent = sum(float(t.user_attrs.get("flops", 0.0)) for t in trials)
        complete = [t for t in trials if t.state == TrialState.COMPLETE]
        reserve = refit_estimate(study.best_trial) if complete else refit_prior
        if trials and spent + spent / len(trials) + reserve > limit:
            break
        self_cap = (limit - spent) / (1.0 + max(refit_per_hpo, 0.0))
        remaining = min(limit - spent - reserve, self_cap) if complete else self_cap
        if trials and remaining <= 0:
            break
        if should_stop():
            return False
        done = len(trials)
        study.sampler = optuna.samplers.TPESampler(seed=base_seed + done)
        trial_budget = max(remaining, 0.0)
        try:
            study.optimize(
                lambda t, s=base_seed + done, r=trial_budget: objective(t, s, r), n_trials=1
            )
            _log_trial_end(study)
        except TrainingInterrupted:
            failed = study.get_trials(deepcopy=False, states=(TrialState.FAIL,))
            if failed:
                study.enqueue_trial(failed[-1].params, skip_if_exists=False)
            return False
    return True


def _log_trial_end(study: optuna.Study) -> None:
    if not log.isEnabledFor(VERBOSE):
        return
    trial = study.trials[-1]
    seconds = trial.duration.total_seconds() if trial.duration is not None else float("nan")
    value = trial.value if trial.state == TrialState.COMPLETE else None
    last_step = trial.last_step
    try:
        best = f"{study.best_value:.4g} (trial {study.best_trial.number})"
    except ValueError:
        best = "-"
    log.log(
        VERBOSE,
        "    trial %d %s: value %s, best_epoch %s, last epoch %s, %.1f s | study best %s",
        trial.number,
        trial.state.name,
        f"{value:.4g}" if value is not None else "-",
        trial.user_attrs.get("best_epoch", "-"),
        last_step + 1 if last_step is not None else "-",
        seconds,
        best,
    )
