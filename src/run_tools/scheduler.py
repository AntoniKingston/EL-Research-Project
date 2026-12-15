"""Parallel execution of an experiment run: one coordinator, N worker processes.

The coordinator owns the task graph (HPO -> refits, see `src.run_tools.tasks`), dispatches
ready tasks (highest priority first) to idle workers and is the only process that appends to
the run's CSV files. Every task is deterministic given its key (seeds are derived from the
task, never from the order of execution), so the results do not depend on the number of
workers or on the scheduling order, and an interrupted run resumes with identical numbers.

With `workers <= 1` the tasks run in the coordinator process itself (`InlineExecutor`).
"""

import heapq
import logging
import multiprocessing as mp
import queue
import time
import traceback
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import torch

from src.run_tools.logging_setup import add_log_file, setup_logging, start_heartbeat
from src.run_tools.resume import RunDirectory, StopController
from src.run_tools.tasks import EXTRA, REFIT, Task, TaskKey, TaskRunner, TaskStopped

log = logging.getLogger(__name__)

DONE, FAILED, STOPPED, READY = "done", "failed", "stopped", "ready"
Message = tuple[str, int, TaskKey | None, Any]


# ---------- executors ----------
def execute_task(runner: TaskRunner, task: Task, wid: int) -> Message:
    """Runs one task and turns its outcome into a message for the coordinator."""
    try:
        return (DONE, wid, task.key, runner.execute(task))
    except TaskStopped as err:
        return (STOPPED, wid, task.key, str(err))
    # Any error of one task (bad data, CUDA OOM, a bug in one method) must be reported to the
    # coordinator, which marks the task and its dependants as failed and keeps the other tasks
    # running, instead of killing the worker process.
    except Exception:  # noqa: BLE001
        return (FAILED, wid, task.key, traceback.format_exc())


class InlineExecutor:
    """Runs each task synchronously in the coordinator process."""

    def __init__(self, runner_factory: Callable[[], TaskRunner]):
        self.runner = runner_factory()
        self._messages: list[Message] = []

    def idle_workers(self) -> int:
        # Results are recorded before the next task starts.
        return 0 if self._messages else 1

    def submit(self, task: Task) -> None:
        self._messages.append(execute_task(self.runner, task, 0))

    def poll(self, timeout: float) -> list[Message]:
        messages, self._messages = self._messages, []
        return messages

    def busy(self) -> dict[int, tuple[TaskKey, float]]:
        return {}

    def request_stop(self) -> None:
        pass

    def shutdown(self) -> None:
        pass


def _worker_main(
    wid: int,
    config_path: str,
    device: str,
    threads: int,
    verbosity: int,
    log_dir: str,
    heartbeat_minutes: float,
    task_queue: "mp.Queue",
    result_queue: "mp.Queue",
    stop_event: Any,
) -> None:
    from pathlib import Path

    import optuna

    setup_logging(verbosity, prefix=f"w{wid}")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    add_log_file(Path(log_dir), suffix=f"_w{wid}", prefix=f"w{wid}")
    start_heartbeat(heartbeat_minutes)
    torch.set_num_threads(threads)
    stop = StopController(event=stop_event)
    runner = TaskRunner.from_config(config_path, device, stop)
    log.debug("worker %d ready on %s", wid, device)
    result_queue.put((READY, wid, None, None))
    while True:
        task = task_queue.get()
        if task is None:
            break
        result_queue.put(execute_task(runner, task, wid))


class ProcessExecutor:
    """`n_workers` spawned worker processes, assigned round-robin to `devices`.

    Each worker has its own task queue, so the coordinator knows which task a worker holds and
    can report it as failed (and restart the worker) if the process dies.
    """

    def __init__(
        self,
        n_workers: int,
        devices: list[str],
        config_path: str,
        threads: int,
        verbosity: int,
        log_dir: str,
        heartbeat_minutes: float,
    ):
        self.ctx = mp.get_context("spawn")
        self.stop_event = self.ctx.Event()
        self.results: mp.Queue = self.ctx.Queue()
        self.args = (config_path, threads, verbosity, log_dir, heartbeat_minutes)
        self.devices = devices
        self.workers: dict[int, Any] = {}
        self.queues: dict[int, Any] = {}
        self.assigned: dict[int, tuple[TaskKey, float]] = {}
        self.idle: list[int] = []
        for wid in range(n_workers):
            self._spawn(wid)

    def _spawn(self, wid: int) -> None:
        config_path, threads, verbosity, log_dir, heartbeat = self.args
        task_queue = self.ctx.Queue()
        device = self.devices[wid % len(self.devices)]
        proc = self.ctx.Process(
            target=_worker_main,
            args=(
                wid,
                config_path,
                device,
                threads,
                verbosity,
                log_dir,
                heartbeat,
                task_queue,
                self.results,
                self.stop_event,
            ),
            name=f"worker-{wid}",
            daemon=False,
        )
        proc.start()
        self.workers[wid], self.queues[wid] = proc, task_queue
        log.info("worker %d started (pid %d, %s)", wid, proc.pid, device)

    def idle_workers(self) -> int:
        return len(self.idle)

    def submit(self, task: Task) -> None:
        wid = self.idle.pop(0)
        self.assigned[wid] = (task.key, time.monotonic())
        self.queues[wid].put(task)

    def poll(self, timeout: float) -> list[Message]:
        messages: list[Message] = []
        try:
            messages.append(self.results.get(timeout=timeout))
            while True:
                messages.append(self.results.get_nowait())
        except queue.Empty:
            pass
        out = []
        for kind, wid, key, data in messages:
            if kind == READY:
                self.idle.append(wid)
                continue
            self.assigned.pop(wid, None)
            self.idle.append(wid)
            out.append((kind, wid, key, data))
        # Dead workers: report their task as failed and start a replacement.
        for wid, proc in list(self.workers.items()):
            if proc.is_alive():
                continue
            proc.join()
            held = self.assigned.pop(wid, None)
            if wid in self.idle:
                self.idle.remove(wid)
            log.error("worker %d (pid %d) died with exit code %s", wid, proc.pid, proc.exitcode)
            if held is not None:
                out.append((FAILED, wid, held[0], f"worker died (exit code {proc.exitcode})"))
            if not self.stop_event.is_set():
                self._spawn(wid)
            else:
                del self.workers[wid]
        return out

    def busy(self) -> dict[int, tuple[TaskKey, float]]:
        return dict(self.assigned)

    def request_stop(self) -> None:
        self.stop_event.set()

    def shutdown(self) -> None:
        for wid, q in self.queues.items():
            if wid in self.workers:
                q.put(None)
        for proc in self.workers.values():
            proc.join(timeout=120)
            if proc.is_alive():
                log.warning("worker %s did not exit; terminating it", proc.name)
                proc.terminate()


# ---------- coordinator ----------
class Coordinator:
    """Runs `tasks` respecting their dependencies.

    `done` holds keys finished in earlier invocations. A task whose dependency is neither done
    nor pending (e.g. refits requested without their HPO stage) is skipped with a warning, as
    are the dependents of failed tasks.
    """

    def __init__(
        self,
        tasks: list[Task],
        done: set[TaskKey],
        executor: InlineExecutor | ProcessExecutor,
        run: RunDirectory,
        stop: StopController,
        heartbeat_minutes: float = 10.0,
    ):
        self.tasks = {t.key: t for t in tasks}
        self.done = set(done)
        self.executor = executor
        self.run = run
        self.stop = stop
        self.heartbeat_minutes = heartbeat_minutes
        self.failed: set[TaskKey] = set()
        self.skipped: set[TaskKey] = set()
        self.mismatches = 0
        self.dependents: dict[TaskKey, list[TaskKey]] = defaultdict(list)
        self.waiting: dict[TaskKey, int] = {}
        self.ready: list[tuple[tuple, int, TaskKey]] = []
        self._counter = 0

    def _push(self, key: TaskKey) -> None:
        self._counter += 1
        heapq.heappush(self.ready, (self.tasks[key].priority, self._counter, key))

    def _skip(self, key: TaskKey, reason: str) -> None:
        if key in self.skipped or key in self.done:
            return
        self.skipped.add(key)
        log.warning("  [skip] %s: %s", key, reason)
        for dep in self.dependents.get(key, []):
            self._skip(dep, f"depends on skipped {key}")

    def _prepare(self) -> None:
        for key, task in self.tasks.items():
            missing = 0
            for dep in task.deps:
                if dep in self.done:
                    continue
                if dep in self.tasks:
                    self.dependents[dep].append(key)
                    missing += 1
                else:
                    self._skip(key, f"{dep} is neither finished nor requested")
            self.waiting[key] = missing
        for key, missing in self.waiting.items():
            if missing == 0 and key not in self.skipped:
                self._push(key)

    def _handle(self, kind: str, key: TaskKey, data: Any) -> None:
        if kind == DONE:
            if key.kind == REFIT:
                self.run.record_refit(
                    key.dataset,
                    key.fold,
                    key.method,
                    key.seed,
                    data["metric_rows"],
                    data["diagnostic_rows"],
                )
            elif key.kind == EXTRA:
                self.run.record_extra(
                    key.dataset, key.fold, key.method, key.seed, data["metric_rows"]
                )
                self.mismatches += int(data.get("mismatch", False))
            self.done.add(key)
            for dep in self.dependents.get(key, []):
                self.waiting[dep] -= 1
                if self.waiting[dep] == 0 and dep not in self.skipped:
                    self._push(dep)
        elif kind == FAILED:
            self.failed.add(key)
            log.error("  [failed] %s\n%s", key, data)
            for dep in self.dependents.get(key, []):
                self._skip(dep, f"depends on failed {key}")
        elif kind == STOPPED:
            log.info("  [stopped] %s (resumes on the next run)", key)

    def _heartbeat(self, total: int) -> None:
        finished = sum(1 for k in self.tasks if k in self.done)
        busy = self.executor.busy()
        now = time.monotonic()
        running = ", ".join(
            f"w{w}: {k} ({(now - t) / 60:.0f} min)" for w, (k, t) in sorted(busy.items())
        )
        log.info(
            "[progress] %d/%d tasks done, %d failed, %d skipped, %d ready | %s",
            finished,
            total,
            len(self.failed),
            len(self.skipped),
            len(self.ready),
            running or "-",
        )

    def run_all(self) -> str:
        """Returns "finished", "stopped" or "failed"."""
        self._prepare()
        total = len(self.tasks)
        log.info("%d tasks to run (%d ready)", total - len(self.skipped), len(self.ready))
        stopping = False
        last_beat = time.monotonic()
        while True:
            if not stopping and self.stop.should_stop():
                stopping = True
                self.executor.request_stop()
                log.info("[stop] %s; waiting for running tasks to checkpoint", self.stop.reason)
            if not stopping and self.ready and self.executor.idle_workers() > 0:
                _, _, key = heapq.heappop(self.ready)
                self.executor.submit(self.tasks[key])
                if self.executor.idle_workers() > 0:
                    continue  # fill all idle workers before waiting for results
            for kind, _, key, data in self.executor.poll(timeout=1.0):
                assert key is not None
                self._handle(kind, key, data)
            if not self.executor.busy() and (stopping or not self.ready):
                break
            beat_due = time.monotonic() - last_beat > 60 * self.heartbeat_minutes
            if self.heartbeat_minutes > 0 and beat_due:
                last_beat = time.monotonic()
                self._heartbeat(total)
        self.executor.shutdown()
        self._heartbeat(total)
        if self.mismatches:
            log.warning("%d EXTRA re-refits differed from the stored results", self.mismatches)
        if stopping:
            return "stopped"
        return "failed" if self.failed else "finished"
