"""Converts a run directory from one `optuna.db` holding every study to one SQLite file per
study (`optuna/<dataset>/fold<k>/<method>.db`), as required by the parallel orchestrator.

    uv run python -m src.scripts.split_optuna_db --run results/main

The run directory is first copied to `<run>.bak-<timestamp>` (unless --no-backup). Every
study is copied with all its trials (parameters, values, intermediate values, user and system
attributes, states), each copy is checked against the original, and only then is
`optuna.db` moved to `optuna.db.migrated`.
"""

import argparse
import os
import shutil
from datetime import datetime
from pathlib import Path

import optuna

from src.run_tools.resume import RunDirectory

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", required=True, help="run directory, e.g. results/main")
    parser.add_argument("--no-backup", action="store_true", help="skip the backup copy")
    return parser.parse_args()


def trial_signature(trial: optuna.trial.FrozenTrial) -> tuple:
    return (
        trial.number,
        trial.state,
        trial.values,
        trial.params,
        trial.intermediate_values,
        trial.user_attrs,
    )


def main() -> None:
    args = parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_dir = Path(args.run)
    run_dir = run_dir if run_dir.is_absolute() else PROJECT_ROOT / run_dir
    db = run_dir / "optuna.db"
    if not db.exists():
        raise SystemExit(f"{db} not found (already converted?)")
    if not args.no_backup:
        backup = run_dir.with_name(f"{run_dir.name}.bak-{datetime.now():%Y%m%d-%H%M%S}")
        shutil.copytree(run_dir, backup)
        print(f"Backup: {backup}")

    source = f"sqlite:///{db}"
    run = RunDirectory(run_dir, coordinator=False)
    summaries = optuna.get_all_study_summaries(source, include_best_trial=False)
    for i, summary in enumerate(summaries, 1):
        dataset, fold_name, method = summary.study_name.split("/")
        fold = int(fold_name.removeprefix("fold"))
        target_path = run.study_path(dataset, fold, method)
        if target_path.exists():
            target_path.unlink()  # a partial copy of an interrupted conversion
        target = run.study_url(dataset, fold, method)
        optuna.copy_study(
            from_study_name=summary.study_name,
            from_storage=source,
            to_storage=target,
            to_study_name=summary.study_name,
        )
        original = optuna.load_study(study_name=summary.study_name, storage=source)
        copy = optuna.load_study(study_name=summary.study_name, storage=target)
        a = [trial_signature(t) for t in original.get_trials(deepcopy=False)]
        b = [trial_signature(t) for t in copy.get_trials(deepcopy=False)]
        if a != b:
            raise SystemExit(f"Copy of {summary.study_name} differs from the original")
        print(f"[{i}/{len(summaries)}] {summary.study_name}: {len(a)} trials")

    os.replace(db, db.with_name("optuna.db.migrated"))
    print(f"Converted {len(summaries)} studies; the old database is optuna.db.migrated")


if __name__ == "__main__":
    main()
