import logging
import math
import os
import random
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from src.run_tools.logging_setup import VERBOSE, set_stage

log = logging.getLogger(__name__)
# At DEBUG level, progress inside an epoch is logged at most this often.
IN_EPOCH_LOG_SECONDS = 60.0


class TrainingInterrupted(Exception):  # noqa: N818
    """Raised by `fit` when `should_stop()` fires; the epoch checkpoint has been saved."""


@dataclass
class _FitState:
    """Everything besides model/optimizer/RNG needed to resume one training phase."""

    epoch: int = 0
    best_loss: float = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    bad_epochs: int = 0
    best_epoch: int = 0
    loss_history: dict[str, list[float]] = field(
        default_factory=lambda: {"train_loss": [], "val_loss": []}
    )
    # FLOPs of this phase so far, and the measured cost of one training step / one validation
    # pass (measured on the first step and pass, see `TabularModel._run_phase`).
    flops: float = 0.0
    extra_flops: float = 0.0
    step_flops: float | None = None
    eval_flops: float | None = None
    budget_stopped: bool = False


@dataclass
class Phase:
    """One optimization run of `TabularModel._run_phase`.

    A plain model trains in a single phase; `SequentialEnsemble` trains one phase per member.
    `step_loss(idx)` returns the training loss of the mini-batch with row indices `idx`;
    `val_loss()` the monitored validation loss (None: no validation, no early stopping).
    """

    index: int
    parameters: Iterable[nn.Parameter]
    train_module: nn.Module
    step_loss: Callable[[torch.Tensor], torch.Tensor]
    val_loss: Callable[[], float] | None
    n: int
    epochs: int
    patience: int | None
    # One-off FLOPs spent before the phase (e.g. caching frozen members' outputs).
    extra_flops: float = 0.0


@dataclass
class FitContext:
    """Settings shared by all phases of one `fit` call plus the run-wide FLOP counter."""

    lr: float
    wd: float
    optimizer: Any
    batch_size: int
    device: torch.device
    on_epoch_end: Callable[[int, float], None] | None = None
    checkpoint_path: Path | None = None
    checkpoint_every: int = 0
    should_stop: Callable[[], bool] | None = None
    flop_budget: float | None = None
    resume: dict | None = None
    # FLOPs of completed phases (incl. their extra FLOPs) and epochs run in them.
    spent: float = 0.0
    epoch_offset: int = 0


def _capture_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),  # noqa: NPY002
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])  # noqa: NPY002
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_torch_save(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def count_flops(fn: Callable[[], Any]) -> tuple[Any, float]:
    """Runs `fn()` once under `FlopCounterMode` and returns (result, FLOPs).

    The counter only observes the operations (matrix multiplications and convolutions; cheap
    element-wise ops such as BatchNorm or ReLU are not counted), so the result is numerically
    identical to running `fn()` without it.
    """
    counter = FlopCounterMode(display=False)
    with counter:
        result = fn()
    return result, float(counter.get_total_flops())


class TabularModel(nn.Module):
    """Shared training / inference loop.

    Subclasses set `self.output_dim` and implement `forward(x)` returning the raw model output
    (logits for classification). Models with additional regularization override
    `training_loss`; validation always monitors the plain task loss. A single output column
    is squeezed to shape (B,). Models trained in several phases (`SequentialEnsemble`)
    override `fit` and reuse `_run_phase`.

    After `fit`: `best_epoch`, `loss_history`, `flops` (training FLOPs incl. validation passes),
    `phase_step_flops` (FLOPs of one training step per phase) and `flop_budget_exhausted`.
    """

    # False for models whose training step FlopCounterMode cannot observe (batched
    # autograd.grad in TANGOS); their FLOPs are reported as NaN.
    measure_flops = True

    def __init__(self, is_classification: bool):
        super().__init__()
        self.is_classification = is_classification
        self.best_epoch = 0
        self.loss_history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        self.flops = 0.0
        self.phase_step_flops: list[float] = []
        self.phase_extra_flops: list[float] = []
        self.flop_budget_exhausted = False

    def _format_output(self, out: torch.Tensor) -> torch.Tensor:
        return out.squeeze(-1) if out.shape[-1] == 1 else out

    def task_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.is_classification:
            return torch.nn.functional.cross_entropy(pred, target.long())
        return torch.nn.functional.mse_loss(pred.view_as(target), target.float())

    def training_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.task_loss(self._format_output(self(x)), y)

    def _to_tensors(self, X, y, device) -> tuple[torch.Tensor, torch.Tensor]:
        X_t = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device)
        y = np.asarray(y)
        y_dtype = torch.long if np.issubdtype(y.dtype, np.integer) else torch.float32
        y_t = torch.as_tensor(y, dtype=y_dtype, device=device)
        return X_t, y_t

    @torch.no_grad()
    def _predict_raw(self, X_t: torch.Tensor, batch_size: int) -> torch.Tensor:
        self.eval()
        outs = [self(X_t[i : i + batch_size]) for i in range(0, len(X_t), batch_size)]
        return self._format_output(torch.cat(outs))

    # ---------- refit schedule ----------
    def refit_attrs(self) -> dict[str, Any]:
        """Extra results of an HPO fit that the refit needs (stored as trial user attributes),
        e.g. the per-member epochs of `SequentialEnsemble`."""
        return {}

    def configure_refit(self, attrs: dict[str, Any]) -> None:
        """Receives the selected trial's user attributes before the refit `fit`."""

    # ---------- training ----------
    def _make_context(self, checkpoint_path, **kwargs) -> FitContext:
        ctx = FitContext(
            device=next(self.parameters()).device,
            checkpoint_path=Path(checkpoint_path) if checkpoint_path is not None else None,
            **kwargs,
        )
        if ctx.checkpoint_path is not None and ctx.checkpoint_path.exists():
            ctx.resume = torch.load(
                ctx.checkpoint_path, map_location=ctx.device, weights_only=False
            )
        return ctx

    def _fit_progress(self) -> dict[str, Any]:
        """Model-specific state of completed phases, stored in every checkpoint."""
        return {}

    def _restore_fit_progress(self, progress: dict[str, Any]) -> None:
        pass

    def fit(
        self,
        X_train,
        y_train,
        *,
        epochs: int,
        lr: float,
        wd: float,
        optimizer,
        batch_size: int,
        X_val=None,
        y_val=None,
        patience: int | None = None,
        on_epoch_end: Callable[[int, float], None] | None = None,
        checkpoint_path: str | Path | None = None,
        checkpoint_every: int = 0,
        should_stop: Callable[[], bool] | None = None,
        flop_budget: float | None = None,
    ):
        """Mini-batch training.

        With (X_val, y_val): early stopping on the validation task loss (`patience`), the best
        weights are restored and the best epoch is stored in `best_epoch`.
        Without validation data: trains exactly `epochs` epochs and keeps the final weights.

        `on_epoch_end(epoch, monitored_loss)` is called after every epoch (may raise, e.g. to
        prune an Optuna trial). With `checkpoint_path`, training state (incl. RNG state) is
        saved every `checkpoint_every` epochs and training resumes from it if the file exists;
        the file is removed once training completes. If `should_stop()` returns True after an
        epoch, a checkpoint is saved and `TrainingInterrupted` is raised. With `flop_budget`,
        no epoch is started that would bring the training FLOPs above the budget.
        """
        ctx = self._make_context(
            checkpoint_path,
            lr=lr,
            wd=wd,
            optimizer=optimizer,
            batch_size=batch_size,
            on_epoch_end=on_epoch_end,
            checkpoint_every=checkpoint_every,
            should_stop=should_stop,
            flop_budget=flop_budget,
        )
        X_t, y_t = self._to_tensors(X_train, y_train, ctx.device)
        val = self._to_tensors(X_val, y_val, ctx.device) if X_val is not None else None

        def val_loss() -> float:
            assert val is not None
            return self.task_loss(self._predict_raw(val[0], batch_size), val[1]).item()

        phase = Phase(
            index=0,
            parameters=self.parameters(),
            train_module=self,
            step_loss=lambda idx: self.training_loss(X_t[idx], y_t[idx]),
            val_loss=val_loss if val is not None else None,
            n=len(X_t),
            epochs=epochs,
            patience=patience,
        )
        state = self._run_phase(phase, ctx)
        self.best_epoch = state.best_epoch
        self.loss_history = state.loss_history
        self._finish_fit(ctx, [state])
        return self

    def _finish_fit(self, ctx: FitContext, states: list[_FitState]) -> None:
        self.flops = ctx.spent
        self.phase_step_flops = [s.step_flops or 0.0 for s in states]
        self.phase_extra_flops = [s.extra_flops for s in states]
        self.flop_budget_exhausted = any(s.budget_stopped for s in states)
        if ctx.checkpoint_path is not None:
            ctx.checkpoint_path.unlink(missing_ok=True)

    def _run_phase(self, phase: Phase, ctx: FitContext) -> _FitState:
        """Runs one phase; restores the best weights if it has validation data.

        Adds the phase's FLOPs to `ctx.spent` and its epochs to `ctx.epoch_offset`.
        """
        opt = ctx.optimizer(phase.parameters, lr=ctx.lr, weight_decay=ctx.wd)
        n, batch_size = phase.n, ctx.batch_size
        # Drop the incomplete last batch: BatchNorm and batch-wise similarity
        # penalties are unstable on tiny batches.
        n_batches = max(n // batch_size, 1)
        state = _FitState(extra_flops=phase.extra_flops)
        ctx.spent += phase.extra_flops

        if ctx.resume is not None and ctx.resume.get("phase", 0) == phase.index:
            saved, ctx.resume = ctx.resume, None
            self.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            state = _FitState(**saved["state"])
            state.extra_flops = phase.extra_flops
            _restore_rng_state(saved["rng"])
            log.log(
                VERBOSE,
                "      resumed from checkpoint %s at phase %d, epoch %d/%d",
                ctx.checkpoint_path,
                phase.index,
                state.epoch,
                phase.epochs,
            )

        def save_checkpoint() -> None:
            if ctx.checkpoint_path is None:
                return
            payload = {
                "model": self.state_dict(),
                "optimizer": opt.state_dict(),
                "state": asdict(state),
                "rng": _capture_rng_state(),
                "phase": phase.index,
                "progress": self._fit_progress(),
            }
            atomic_torch_save(payload, ctx.checkpoint_path)
            log.debug("      checkpoint saved after epoch %d/%d", state.epoch, phase.epochs)

        def train_step(idx: torch.Tensor) -> torch.Tensor:
            loss = phase.step_loss(idx)
            loss.backward()
            return loss

        debug = log.isEnabledFor(logging.DEBUG)
        while state.epoch < phase.epochs:
            if ctx.flop_budget is not None and state.step_flops is not None:
                epoch_cost = n_batches * state.step_flops + (state.eval_flops or 0.0)
                if ctx.spent + state.flops + epoch_cost > ctx.flop_budget:
                    state.budget_stopped = True
                    log.log(VERBOSE, "      FLOP budget reached after epoch %d", state.epoch)
                    break
            epoch = state.epoch
            set_stage(epoch=f"{ctx.epoch_offset + epoch + 1}")
            epoch_start = last_log = time.monotonic()
            phase.train_module.train()
            perm = torch.randperm(n, device=ctx.device)
            train_loss = 0.0
            for i in range(n_batches):
                idx = perm[i * batch_size : (i + 1) * batch_size]
                opt.zero_grad()
                if state.step_flops is None and not self.measure_flops:
                    loss, state.step_flops = train_step(idx), math.nan
                elif state.step_flops is None:
                    loss, state.step_flops = count_flops(lambda idx=idx: train_step(idx))
                else:
                    loss = train_step(idx)
                opt.step()
                train_loss += loss.item()
                if debug and time.monotonic() - last_log > IN_EPOCH_LOG_SECONDS:
                    last_log = time.monotonic()
                    log.debug(
                        "      epoch %d/%d: batch %d/%d, mean train loss %.4g",
                        epoch + 1,
                        phase.epochs,
                        i + 1,
                        n_batches,
                        train_loss / (i + 1),
                    )
            state.flops += n_batches * (state.step_flops or 0.0)

            mean_train_loss = train_loss / n_batches
            state.loss_history["train_loss"].append(mean_train_loss)
            state.epoch = epoch + 1

            if phase.val_loss is not None:
                if state.eval_flops is None:
                    monitored, state.eval_flops = count_flops(phase.val_loss)
                else:
                    monitored = phase.val_loss()
                state.flops += state.eval_flops
                state.loss_history["val_loss"].append(monitored)
                if monitored < state.best_loss:
                    state.best_loss, state.bad_epochs = monitored, 0
                    state.best_epoch = epoch + 1
                    state.best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
                else:
                    state.bad_epochs += 1
            else:
                monitored = mean_train_loss
                state.best_epoch = epoch + 1
            self.flops = ctx.spent + state.flops

            if debug:
                log.debug(
                    "      epoch %d/%d: train %.4g, val %s, best epoch %d, bad epochs %d, %.1f s",
                    epoch + 1,
                    phase.epochs,
                    mean_train_loss,
                    f"{monitored:.4g}" if phase.val_loss is not None else "-",
                    state.best_epoch,
                    state.bad_epochs,
                    time.monotonic() - epoch_start,
                )
            if ctx.on_epoch_end is not None:
                ctx.on_epoch_end(ctx.epoch_offset + epoch, monitored)

            if (
                phase.val_loss is not None
                and phase.patience is not None
                and state.bad_epochs >= phase.patience
            ):
                break
            if ctx.should_stop is not None and ctx.should_stop():
                save_checkpoint()
                raise TrainingInterrupted(f"Stopped after epoch {epoch + 1}")
            if ctx.checkpoint_every and state.epoch % ctx.checkpoint_every == 0:
                save_checkpoint()

        if phase.val_loss is not None and state.best_state is not None:
            self.load_state_dict(state.best_state)
        state.best_state = None
        ctx.spent += state.flops
        ctx.epoch_offset += state.epoch
        self.flops = ctx.spent
        return state

    def predict(self, X, batch_size: int = 1024) -> np.ndarray:
        device = next(self.parameters()).device
        X_t = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device)
        return self._predict_raw(X_t, batch_size).cpu().numpy()
