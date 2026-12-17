import copy
import logging
from typing import Any, cast

import torch
from torch import nn

from src.models.base import FitContext, Phase, TabularModel, _FitState, count_flops
from src.models.ensemble import pairwise_similarity
from src.models.resnet import Resnet
from src.run_tools.logging_setup import VERBOSE, set_stage

log = logging.getLogger(__name__)
MIN_MEMBER_WIDTH = 8


class SequentialEnsemble(TabularModel):
    """Additive ensemble Y = f_1(X) + nu * sum_{m>=2} f_m(X) trained by sequential boosting.

    Members are trained one after another. While member m trains, members 1..m-1 are frozen
    (eval mode), so their summed prediction F_{m-1} on the training and validation data is a
    fixed offset computed once: member m fits the residual of F_{m-1} (loss of
    F_{m-1} + w_m f_m) with its own optimizer and its own early stopping on the validation loss
    of F_m. A member that does not lower the validation loss of the ensemble is discarded and
    training stops, so the ensemble size is selected on validation data (`n_active`).

    With `orthogonality_weight > 0`, member m is also repelled from the (fixed) latents of
    members j < m on the same batch, `lambda * mean_j Phi(center(Z_m), center(Z_j))`: the
    SFOvTSGM penalty with frozen instead of stop-gradient predecessors. The cached Z_j are
    eval-mode representations. Members m >= 2 may be narrower (`member_width` times the
    backbone width); the cosine penalty needs equal widths.

    Refit (no validation data): `configure_refit` supplies the selected `member_epochs`, and
    member m is trained for exactly `member_epochs[m]` epochs.
    """

    member_weights: torch.Tensor
    _n_active: torch.Tensor

    def __init__(
        self,
        backbone: Resnet,
        ensemble_size: int,
        orthogonality_weight: float,
        additive_coef: float,
        similarity_metric: str | None,
        member_width: float = 1.0,
        seed: int | None = None,
    ):
        super().__init__(backbone.is_classification)
        if orthogonality_weight > 0 and similarity_metric not in ("cka", "cosine"):
            raise ValueError(f"Invalid similarity metric: {similarity_metric}")
        if similarity_metric == "cosine" and member_width != 1.0 and orthogonality_weight > 0:
            raise ValueError("the cosine penalty needs member_width = 1")
        self.output_dim = backbone.output_dim
        self.ensemble_size = ensemble_size
        self.orthogonality_weight = orthogonality_weight
        self.additive_coef = additive_coef
        self.similarity_metric = similarity_metric
        self.member_width = member_width

        # As in `Ensemble`: member m is initialized from sub-seed 1000 * seed + m.
        self.members = nn.ModuleList()
        for m in range(ensemble_size):
            if m == 0 and seed is None:
                self.members.append(backbone)
                continue
            with torch.random.fork_rng(devices=[]):
                if seed is not None:
                    torch.manual_seed(1000 * seed + m)
                if m > 0 and member_width != 1.0:
                    width = max(MIN_MEMBER_WIDTH, round(member_width * backbone.hidden_dim))
                    member = Resnet(
                        backbone.is_classification,
                        backbone.input_dim,
                        backbone.output_dim,
                        width,
                        backbone.n_blocks,
                        backbone.dr,
                    )
                else:
                    member = copy.deepcopy(backbone)
                    for module in member.modules():
                        if isinstance(module, nn.Linear | nn.BatchNorm1d):
                            module.reset_parameters()
            self.members.append(member)

        weights = torch.full((ensemble_size,), float(additive_coef))
        weights[0] = 1.0
        self.register_buffer("member_weights", weights)
        self.register_buffer("_n_active", torch.tensor(ensemble_size, dtype=torch.long))
        self.member_epochs: list[int] | None = None
        self._progress: dict[str, Any] = {}

    @property
    def n_active(self) -> int:
        return int(self._n_active.item())

    @n_active.setter
    def n_active(self, value: int) -> None:
        self._n_active.fill_(int(value))

    # ---------- inference ----------
    def _members(self) -> list[Resnet]:
        return cast("list[Resnet]", list(self.members))[: self.n_active]

    @property
    def active_member_weights(self) -> torch.Tensor:
        return self.member_weights[: self.n_active]

    def member_forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        latents = [member.embed(x) for member in self._members()]
        outputs = [member.head(z) for member, z in zip(self._members(), latents, strict=True)]
        return latents, torch.stack(outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # ty: ignore[invalid-mutable-override]
        _, outputs = self.member_forward(x)
        return torch.einsum("m,mbo->bo", self.active_member_weights, outputs)

    # ---------- refit schedule ----------
    def refit_attrs(self) -> dict[str, Any]:
        return {"member_epochs": list(self.member_epochs or []), "n_members": self.n_active}

    def configure_refit(self, attrs: dict[str, Any]) -> None:
        if "member_epochs" in attrs:
            self.member_epochs = [int(e) for e in attrs["member_epochs"]]

    def _fit_progress(self) -> dict[str, Any]:
        return copy.deepcopy(self._progress)

    # ---------- training ----------
    @torch.no_grad()
    def _member_outputs(
        self, member: Resnet, X: torch.Tensor, batch_size: int, with_latents: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        member.eval()
        outs, lats = [], []
        for i in range(0, len(X), batch_size):
            z = member.embed(X[i : i + batch_size])
            outs.append(member.head(z))
            if with_latents:
                lats.append(z)
        return torch.cat(outs), (torch.cat(lats) if with_latents else None)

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
        on_epoch_end=None,
        checkpoint_path=None,
        checkpoint_every: int = 0,
        should_stop=None,
        flop_budget: float | None = None,
    ):
        """Trains the members sequentially (see the class docstring). `epochs` is the
        per-member maximum with validation data, and the per-member epoch count of a refit
        without `configure_refit`."""
        best_reported: float | None = None

        def report_incumbent(step: int, monitored: float) -> None:
            """Reports the incumbent best ensemble loss once member 1 is frozen, so transient
            initialization spikes of newly added members m >= 2 do not trigger false pruning."""
            nonlocal best_reported
            if on_epoch_end is None:
                return
            prefix_val = self._progress["prefix_val"]
            if prefix_val is None:
                on_epoch_end(step, monitored)
                return
            candidates = [float(prefix_val), float(monitored)]
            if best_reported is not None:
                candidates.append(best_reported)
            best_reported = min(candidates)
            on_epoch_end(step, best_reported)

        ctx = self._make_context(
            checkpoint_path,
            lr=lr,
            wd=wd,
            optimizer=optimizer,
            batch_size=batch_size,
            on_epoch_end=report_incumbent if on_epoch_end is not None else None,
            checkpoint_every=checkpoint_every,
            should_stop=should_stop,
            flop_budget=flop_budget,
        )
        X_t, y_t = self._to_tensors(X_train, y_train, ctx.device)
        val = self._to_tensors(X_val, y_val, ctx.device) if X_val is not None else None
        has_val = val is not None
        if has_val:
            n_phases = self.ensemble_size
        elif self.member_epochs is not None:
            n_phases = len(self.member_epochs)
        else:
            n_phases = self.ensemble_size

        self._progress = {
            "completed": 0,
            "member_epochs": [],
            "prefix_val": None,
            "spent": 0.0,
            "epoch_offset": 0,
            "stopped": False,
        }
        if ctx.resume is not None:
            self.load_state_dict(ctx.resume["model"])
            self._progress = copy.deepcopy(ctx.resume["progress"])
            ctx.spent = self._progress["spent"]
            ctx.epoch_offset = self._progress["epoch_offset"]
            log.log(
                VERBOSE,
                "      resuming sequential fit at member %d",
                self._progress["completed"] + 1,
            )

        members = cast("list[Resnet]", list(self.members))
        penalty = self.orthogonality_weight > 0
        out_dim = self.output_dim
        F_train = torch.zeros(len(X_t), out_dim, device=ctx.device)
        F_val = torch.zeros(len(val[0]), out_dim, device=ctx.device) if has_val else None
        Z_cache: list[torch.Tensor] = []

        def add_member_to_offsets(j: int) -> float:
            """Adds frozen member j to the cached offsets (and latents); returns its FLOPs."""
            nonlocal F_train, F_val
            member = members[j]
            for p in member.parameters():
                p.requires_grad_(False)
            w = self.member_weights[j]

            def compute():
                out, z = self._member_outputs(member, X_t, batch_size, penalty)
                val_out = None
                if has_val:
                    assert val is not None
                    val_out, _ = self._member_outputs(member, val[0], batch_size, False)
                return out, z, val_out

            (out, z, val_out), flops = count_flops(compute)
            F_train = F_train + w * out
            if val_out is not None and F_val is not None:
                F_val = F_val + w * val_out
            if z is not None:
                Z_cache.append(z)
            return flops

        # After a resume, the offsets of the completed members are rebuilt. The caching cost of
        # the member preceding the resumed phase is that phase's extra FLOPs (the checkpointed
        # progress counts only fully completed phases).
        completed = self._progress["completed"]
        pending_extra = 0.0
        for j in range(completed):
            flops = add_member_to_offsets(j)
            if j == completed - 1:
                pending_extra = flops

        states: list[_FitState] = []
        budget_exhausted = False
        for m in range(completed, n_phases):
            if self._progress["stopped"]:
                break
            if ctx.flop_budget is not None and m > 0 and ctx.spent >= ctx.flop_budget:
                budget_exhausted = True
                log.log(VERBOSE, "      FLOP budget reached before member %d", m + 1)
                break
            set_stage(epoch=None)
            extra = add_member_to_offsets(m - 1) if m > completed else pending_extra
            member = members[m]
            w = self.member_weights[m]
            for p in member.parameters():
                p.requires_grad_(True)
            phase_epochs = (
                epochs if has_val or self.member_epochs is None else self.member_epochs[m]
            )
            state = self._run_phase(
                Phase(
                    index=m,
                    parameters=member.parameters(),
                    train_module=member,
                    step_loss=self._step_loss(member, w, X_t, y_t, F_train, Z_cache),
                    val_loss=self._val_loss(member, w, val, F_val, batch_size) if has_val else None,
                    n=len(X_t),
                    epochs=max(int(phase_epochs), 1),
                    patience=patience,
                    extra_flops=extra,
                ),
                ctx,
            )
            states.append(state)
            member.eval()
            for p in member.parameters():
                p.requires_grad_(False)

            prefix_val = self._progress["prefix_val"]
            if has_val and m > 0 and prefix_val is not None and state.best_loss >= prefix_val:
                log.log(
                    VERBOSE,
                    "      member %d does not improve the validation loss (%.4g >= %.4g); "
                    "keeping %d members",
                    m + 1,
                    state.best_loss,
                    prefix_val,
                    m,
                )
                self._progress["stopped"] = True
            else:
                self._progress["completed"] = m + 1
                self._progress["member_epochs"].append(state.best_epoch)
                if has_val:
                    self._progress["prefix_val"] = state.best_loss
            if state.budget_stopped:
                self._progress["stopped"] = True
            self._progress["spent"] = ctx.spent
            self._progress["epoch_offset"] = ctx.epoch_offset

        self.n_active = max(self._progress["completed"], 1)
        self.member_epochs = list(self._progress["member_epochs"])
        self.best_epoch = sum(self.member_epochs)
        self.loss_history = {
            "train_loss": [x for s in states for x in s.loss_history["train_loss"]],
            "val_loss": [x for s in states for x in s.loss_history["val_loss"]],
        }
        self._finish_fit(ctx, states)
        if budget_exhausted:
            self.flop_budget_exhausted = True
        return self

    def _step_loss(self, member, w, X_t, y_t, F_train, Z_cache):
        lam, metric = self.orthogonality_weight, self.similarity_metric

        def step_loss(idx: torch.Tensor) -> torch.Tensor:
            z = member.embed(X_t[idx])
            pred = F_train[idx] + w * member.head(z)
            loss = self.task_loss(self._format_output(pred), y_t[idx])
            if lam > 0 and Z_cache:
                assert metric is not None
                zc = z - z.mean(dim=0, keepdim=True)
                sims = []
                for Z in Z_cache:
                    ref = Z[idx]
                    sims.append(
                        pairwise_similarity(zc, ref - ref.mean(dim=0, keepdim=True), metric)
                    )
                loss = loss + lam * torch.stack(sims).mean()
            return loss

        return step_loss

    def _val_loss(self, member, w, val, F_val, batch_size):
        def val_loss() -> float:
            out, _ = self._member_outputs(member, val[0], batch_size, False)
            pred = self._format_output(F_val + w * out)
            with torch.no_grad():
                return self.task_loss(pred, val[1]).item()

        return val_loss


__all__ = ["FitContext", "SequentialEnsemble"]
