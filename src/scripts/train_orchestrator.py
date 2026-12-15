"""Runs the experiment suite: per outer fold, two-stage Optuna HPO on the inner split, then
refits of every method on the outer training partition with each seed, evaluated on the outer
test fold. Re-running the same command resumes an interrupted run.

    uv run python -m src.scripts.train_orchestrator --config configs/experiment_config.yaml \\
        --workers 12

The work is split into independent tasks (one Optuna study per dataset, fold and method; one
refit per seed) that `--workers` processes execute in parallel on the GPU(s) in `--devices`.
The results do not depend on the number of workers.
"""

import argparse
import logging
import os
import platform
import socket
import sys
from typing import cast

import numpy as np
import optuna
import torch

from src.config_readers import ConfigReader, ExperimentConfig
from src.dataset_tools.dataset_service import DatasetService
from src.model_tools.model_manager import STAGE1_MODEL, IModelManager
from src.model_tools.utils import resolve_device
from src.run_tools.logging_setup import (
    add_log_file,
    dump_stacks_periodically,
    set_stage,
    setup_logging,
    start_heartbeat,
    timed,
)
from src.run_tools.resume import RunDirectory, StopController
from src.run_tools.scheduler import Coordinator, InlineExecutor, ProcessExecutor
from src.run_tools.tasks import (
    EXTRA,
    HPO,
    PRIMARY_METRICS,
    REFIT,
    Task,
    TaskKey,
    TaskRunner,
    copy_backbone_selections,
    method_managers,
)

STAGES = ("data", "hpo", "refit", "extra")

# Named explicitly: under `python -m` this module's __name__ is "__main__".
log = logging.getLogger("src.orchestrator")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/experiment_config.yaml")
    parser.add_argument("--datasets", nargs="*", help="subset of configured datasets")
    parser.add_argument("--models", nargs="*", help="subset of configured Stage 2 models")
    parser.add_argument(
        "--stages",
        default="hpo,refit",
        help="comma-separated subset of data,hpo,refit,extra; `data` alone only downloads/caches "
        "the datasets and writes the splits (run it on a node with internet access); `extra` "
        "re-runs refits finished by an older code version to add the newer metrics",
    )
    parser.add_argument(
        "--fresh", action="store_true", help="move the existing run directory aside and restart"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel worker processes (1: run every task in this process)",
    )
    parser.add_argument(
        "--devices",
        default=None,
        help="comma-separated devices the workers are spread over (default: the config's device)",
    )
    parser.add_argument(
        "--threads-per-worker",
        type=int,
        default=None,
        help="torch CPU threads of each worker (default 1; with --workers 1: torch's default)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="only list the pending tasks (per stage and method) and exit",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="-v: per-trial / per-refit progress; -vv: per-epoch losses and in-epoch heartbeat",
    )
    parser.add_argument(
        "--heartbeat-minutes",
        type=float,
        default=10.0,
        help="log the progress (coordinator) and the current stage, memory use and time since "
        "the last update (each worker) every N minutes (0 disables)",
    )
    parser.add_argument(
        "--dump-stacks-minutes",
        type=float,
        default=0.0,
        help="dump the Python stacks of all threads to stderr every N minutes (0 disables); "
        "SIGUSR2 dumps them on demand",
    )
    args = parser.parse_args()
    args.stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if unknown := set(args.stages) - set(STAGES):
        parser.error(f"unknown stages {unknown}; choose from {STAGES}")
    return args


def log_environment(args: argparse.Namespace, devices: list[str]) -> None:
    log.info(
        "host %s | SLURM job %s | pid %d | cwd %s",
        socket.gethostname(),
        os.environ.get("SLURM_JOB_ID", "-"),
        os.getpid(),
        os.getcwd(),
    )
    log.info(
        "python %s | torch %s | optuna %s | numpy %s",
        platform.python_version(),
        torch.__version__,
        optuna.__version__,
        np.__version__,
    )
    log.info(
        "devices %s | workers %d x %d torch threads | OMP_NUM_THREADS %s | SLURM_CPUS_PER_TASK %s",
        ",".join(devices),
        args.workers,
        args.threads_per_worker or (1 if args.workers > 1 else torch.get_num_threads()),
        os.environ.get("OMP_NUM_THREADS", "-"),
        os.environ.get("SLURM_CPUS_PER_TASK", "-"),
    )
    log.info(
        "config %s | stages %s | verbosity %d | heartbeat every %g min",
        args.config,
        ",".join(args.stages),
        args.verbose,
        args.heartbeat_minutes,
    )


# Relative cost of one training run, for longest-first scheduling.
def method_cost(name: str) -> float:
    if name.startswith(("ensemble_", "sym_", "sfo_", "seq_", "batchensemble")):
        return 8.0
    if name == "tangos":
        return 3.0
    return 1.0


def build_tasks(
    cfg: ExperimentConfig,
    run: RunDirectory,
    stages: list[str],
    datasets: dict[str, int],
    managers: dict[str, IModelManager],
    strict: bool = True,
) -> tuple[list[Task], set[TaskKey]]:
    """Tasks of the requested stages and the keys already finished (by earlier runs).
    With `backbone_source`, a missing Stage 1 selection is an error (`strict`) or a warning:
    the run must not tune its own backbone."""
    tasks: list[Task] = []
    missing_backbones: list[str] = []
    done: set[TaskKey] = set()
    budget = cfg.budget
    reference = budget.reference if budget is not None else None
    stored: dict[tuple, dict[str, float]] = {}
    if "extra" in stages:
        metrics = run.stored_metrics()
        for key, group in metrics.groupby(["dataset", "fold", "method", "seed"]):
            dataset, fold, method, seed = cast(tuple, key)
            stored[(str(dataset), int(fold), str(method), int(seed))] = {
                m: float(v)
                for m, v in zip(group["metric"], group["value"], strict=True)
                if m in (*PRIMARY_METRICS, "accuracy", "roc_auc", "mae", "r2")
            }

    refit_methods = [
        m
        for m in managers.values()
        if m.name != reference and not (m.is_stage1 and cfg.backbone_source is not None)
    ]
    for name, n_samples in datasets.items():
        for fold in range(cfg.n_outer_folds):
            stage1 = TaskKey(HPO, name, fold, STAGE1_MODEL)
            ref_key = TaskKey(HPO, name, fold, reference) if reference else None
            for manager in managers.values():
                key = TaskKey(HPO, name, fold, manager.name)
                if run.read_selection(name, fold, manager.name) is not None:
                    done.add(key)
                    continue
                if manager.is_stage1 and cfg.backbone_source is not None:
                    missing_backbones.append(f"{name}/fold{fold}")
                    continue
                if "hpo" not in stages:
                    continue
                if manager.is_stage1:
                    deps, rank = (), 0.0
                elif manager.name == reference:
                    deps, rank = (stage1,), 0.5
                else:
                    deps = (stage1, ref_key) if ref_key is not None else (stage1,)
                    rank = 1.0
                cost = n_samples * method_cost(manager.name)
                tasks.append(Task(key, deps, (rank, -cost)))

            for manager in refit_methods:
                hpo_deps = (TaskKey(HPO, name, fold, manager.name), stage1)
                cost = n_samples * method_cost(manager.name)
                for seed in cfg.seeds:
                    unit = (name, fold, manager.name, seed)
                    refit_key = TaskKey(REFIT, name, fold, manager.name, seed)
                    if run.is_done(*unit):
                        done.add(refit_key)
                        if "extra" in stages and not run.extras_done(*unit):
                            tasks.append(
                                Task(
                                    TaskKey(EXTRA, name, fold, manager.name, seed),
                                    hpo_deps,
                                    (3.0, -cost),
                                    {"stored": stored.get(unit, {})},
                                )
                            )
                    elif "refit" in stages:
                        tasks.append(Task(refit_key, hpo_deps, (2.0, -cost)))
    if missing_backbones:
        message = (
            f"{cfg.backbone_source} has no Stage 1 selection for {len(missing_backbones)} "
            f"dataset-folds ({', '.join(missing_backbones[:6])}"
            f"{', ...' if len(missing_backbones) > 6 else ''}); finish its Stage 1 HPO first"
        )
        if strict:
            raise SystemExit(message)
        log.warning(message)
        blocked = {k.split("/")[0] for k in missing_backbones}
        tasks = [task for task in tasks if task.key.dataset not in blocked]
    return tasks, done


def log_pending(tasks: list, done: set) -> None:
    counts: dict[tuple[str, str], int] = {}
    for task in tasks:
        key = (task.key.kind, task.key.method)
        counts[key] = counts.get(key, 0) + 1
    log.info("%d pending tasks (%d already done):", len(tasks), len(done))
    for (kind, method), n in sorted(counts.items()):
        log.info("  %-6s %-16s %5d", kind, method, n)


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)
    dump_stacks_periodically(args.dump_stacks_minutes)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    reader = ConfigReader()
    with timed(log, f"reading config {args.config}"):
        cfg = reader.read_experiment_config(args.config)
    unknown = set(args.datasets or ()) - {d.name for d in cfg.datasets}
    if unknown:
        raise SystemExit(f"--datasets {sorted(unknown)} not selected in {args.config}")
    dataset_managers = [d for d in cfg.datasets if not args.datasets or d.name in args.datasets]
    managers = {
        name: m
        for name, m in method_managers(cfg).items()
        if m.is_stage1
        or (cfg.budget is not None and name == cfg.budget.reference)
        or not args.models
        or name in args.models
    }

    with timed(log, f"opening run directory {cfg.run_dir}"):
        run = RunDirectory(
            cfg.run_dir, cfg.raw_config, reader.get_dataset_specs(cfg.raw_config), fresh=args.fresh
        )
    run.acquire_lock()
    log_path = add_log_file(run.path / "logs")
    stop = StopController(cfg.checkpoint.time_budget_hours)
    devices = (
        [d.strip() for d in args.devices.split(",")]
        if args.devices
        else [resolve_device(cfg.device)]
    )
    log.info("Run directory: %s | log file: %s", run.path, log_path)
    log_environment(args, devices)
    log.info("datasets: %s", ", ".join(d.name for d in dataset_managers))
    log.info("models: %s", ", ".join(managers))
    if n := copy_backbone_selections(cfg, run):
        log.info("copied %d Stage 1 selections from %s", n, cfg.backbone_source)

    sizes: dict[str, int] = {}
    for dataset_manager in dataset_managers:
        set_stage(dataset=dataset_manager.name, phase="data")
        with timed(log, f"loading dataset {dataset_manager.name}"):
            dataset = dataset_manager.load(seed=cfg.master_seed)
        splits = DatasetService.get_nested_splits(
            dataset.X,
            dataset.y,
            cfg.n_outer_folds,
            dataset.is_classification,
            cfg.master_seed,
            dataset_manager.max_train_samples,
        )
        DatasetService.save_splits(run.splits_path(dataset.name), splits)
        log.info(
            "=== %s (%s, n=%d, outer train %d, %d numerical + %d categorical features) ===",
            dataset.name,
            dataset.task_type,
            len(dataset.y),
            len(splits[0].outer_train_idx),
            len(dataset.numerical),
            len(dataset.categorical),
        )
        sizes[dataset.name] = len(splits[0].outer_train_idx)
        del dataset
    if not {"hpo", "refit", "extra"} & set(args.stages):
        log.info("Data stage finished.")
        return

    tasks, done = build_tasks(cfg, run, args.stages, sizes, managers, strict=not args.dry_run)
    if args.dry_run:
        log_pending(tasks, done)
        return
    if args.workers <= 1:
        if args.threads_per_worker:
            torch.set_num_threads(args.threads_per_worker)
        start_heartbeat(args.heartbeat_minutes)
        executor: InlineExecutor | ProcessExecutor = InlineExecutor(
            lambda: TaskRunner(cfg, devices[0], stop)
        )
        beat = 0.0  # the stage heartbeat above already reports progress
    else:
        executor = ProcessExecutor(
            args.workers,
            devices,
            str(reader.resolve_path(args.config)),
            args.threads_per_worker or 1,
            args.verbose,
            str(run.path / "logs"),
            args.heartbeat_minutes,
        )
        beat = args.heartbeat_minutes
    coordinator = Coordinator(tasks, done, executor, run, stop, beat)
    status = coordinator.run_all()
    if status == "stopped":
        stop.exit()
    if status == "failed":
        log.error("%d task(s) failed; see the log above", len(coordinator.failed))
        sys.exit(1)
    log.info("All requested units finished.")


if __name__ == "__main__":
    main()
