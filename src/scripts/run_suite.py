"""Runs several experiment configs one after another, as listed in a suite config.

    uv run python -m src.scripts.run_suite --config configs/full_suite.yaml --prepare
    uv run python -m src.scripts.run_suite --config configs/full_suite.yaml

Every run is a separate `train_orchestrator` process. Re-running the same command resumes the
suite: finished units are skipped. SIGTERM, SIGUSR1 and Ctrl+C are passed on to the current run,
which checkpoints; the suite then exits with code 3. A run with failed tasks does not prevent
the next runs from starting, but the suite exits with code 1 at the end.
"""

import argparse
import signal
import subprocess
import sys
from pathlib import Path

import yaml

from src.config_readers import ConfigReader
from src.run_tools.resume import EXIT_CODE_INTERRUPTED

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/full_suite.yaml", help="suite config")
    parser.add_argument("--workers", type=int, help="override the suite's number of workers")
    parser.add_argument("--devices", help="comma-separated devices, e.g. cuda:0,cuda:1")
    parser.add_argument(
        "--only", nargs="+", metavar="NAME", help="only these runs (config file names, no .yaml)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepare",
        action="store_true",
        help="only convert old run directories, download the datasets and write the splits",
    )
    mode.add_argument("--dry-run", action="store_true", help="only list the pending tasks")
    return parser.parse_args()


def load_runs(suite: dict, only: list[str] | None) -> list[dict]:
    runs = suite["runs"]
    for run in runs:
        path = PROJECT_ROOT / run["config"]
        if not path.is_file():
            raise SystemExit(f"run config {run['config']} not found")
        # The reader's default run_name is "main": never touch that run by accident.
        if not (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("run_name"):
            raise SystemExit(f"run config {run['config']} has no run_name")
    if only:
        names = {Path(run["config"]).stem for run in runs}
        if unknown := set(only) - names:
            raise SystemExit(f"unknown runs {sorted(unknown)}; choose from {sorted(names)}")
        runs = [run for run in runs if Path(run["config"]).stem in only]
    return runs


class SuiteRunner:
    """Starts one child process at a time and passes stop signals on to it."""

    def __init__(self) -> None:
        self.stop_signal: int | None = None
        self.child: subprocess.Popen | None = None
        for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
            signal.signal(sig, self._handle)

    def _handle(self, signum, frame) -> None:
        self.stop_signal = signum
        # A terminal's Ctrl+C already reaches the child, which shares the process group.
        if signum != signal.SIGINT and self.child is not None and self.child.poll() is None:
            self.child.send_signal(signum)

    def run(self, module: str, *arguments: str) -> int:
        command = [sys.executable, "-m", module, *arguments]
        print(f"[suite] {' '.join(command[1:])}", flush=True)
        self.child = subprocess.Popen(command, cwd=PROJECT_ROOT)
        if self.stop_signal is not None:  # arrived while the process was being created
            self.child.send_signal(self.stop_signal)
        return self.child.wait()


def prepare(runner: SuiteRunner, config: str) -> int:
    run_dir = ConfigReader().read_experiment_config(config).run_dir
    if (run_dir / "optuna.db").exists():
        code = runner.run("src.scripts.split_optuna_db", "--run", str(run_dir))
        if code or runner.stop_signal is not None:
            return code
    return runner.run("src.scripts.train_orchestrator", "--config", config, "--stages", "data")


def main() -> None:
    args = parse_args()
    suite_path = Path(args.config)
    if not suite_path.is_absolute():
        suite_path = PROJECT_ROOT / suite_path
    suite = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    runs = load_runs(suite, args.only)
    options = [
        "--workers",
        str(args.workers or suite.get("workers", 1)),
        "--threads-per-worker",
        str(suite.get("threads_per_worker", 1)),
        "-v",
    ]
    if args.devices:
        options += ["--devices", args.devices]
    if args.dry_run:
        options.append("--dry-run")

    (PROJECT_ROOT / "logs").mkdir(exist_ok=True)  # SLURM does not create it for --output
    runner = SuiteRunner()
    results: dict[str, str] = {}
    failed = False
    for i, run in enumerate(runs, 1):
        config = run["config"]
        print(f"\n[suite] ===== {i}/{len(runs)}: {config} =====", flush=True)
        if args.prepare:
            code = prepare(runner, config)
        else:
            stages = run.get("stages", "hpo,refit")
            code = runner.run(
                "src.scripts.train_orchestrator", "--config", config, "--stages", stages, *options
            )
        # A signal before the child installed its handlers kills it (negative exit code);
        # everything is resumable, so this counts as a stop too.
        stopped = code == EXIT_CODE_INTERRUPTED or (runner.stop_signal is not None and code != 0)
        if not stopped:
            failed |= code != 0
            results[config] = "finished" if code == 0 else f"FAILED (exit code {code})"
        if stopped or (runner.stop_signal is not None and i < len(runs)):
            results.setdefault(config, "stopped")
            print("[suite] Stopped. Re-run the same command to resume.", flush=True)
            sys.exit(EXIT_CODE_INTERRUPTED)

    print("\n[suite] Summary:")
    for config, status in results.items():
        print(f"[suite]   {config}: {status}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
