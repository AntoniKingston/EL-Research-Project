import copy
from typing import cast

import torch
from torch import nn

from src.models.base import TabularModel
from src.models.resnet import Resnet

EPS = 1e-8


def cosine_similarity_matrix(Z: torch.Tensor, Z_ref: torch.Tensor) -> torch.Tensor:
    """Squared functional cosine similarity between all member pairs.

    Z, Z_ref: batch-centered latents of shape (M, B, d). Returns (M, M) with entry [m, j]
    equal to Phi_Cos(Z[m], Z_ref[j]).
    """
    num = torch.einsum("mbk,jbk->mjk", Z, Z_ref)
    den = Z.norm(dim=1)[:, None] * Z_ref.norm(dim=1)[None] + EPS
    return (num / den).pow(2).mean(dim=-1)


def cka_matrix(Z: torch.Tensor, Z_ref: torch.Tensor) -> torch.Tensor:
    """Linear CKA between all member pairs, computed in feature space. Shapes as above."""
    cross = torch.einsum("mbk,jbl->mjkl", Z, Z_ref).pow(2).sum(dim=(-2, -1))
    self_norm = torch.einsum("mbk,mbl->mkl", Z, Z).flatten(1).norm(dim=-1)
    ref_norm = torch.einsum("mbk,mbl->mkl", Z_ref, Z_ref).flatten(1).norm(dim=-1)
    return cross / (self_norm[:, None] * ref_norm[None] + EPS)


SIMILARITY_METRICS = {"cosine": cosine_similarity_matrix, "cka": cka_matrix}


def pairwise_similarity(Z_a: torch.Tensor, Z_b: torch.Tensor, metric: str) -> torch.Tensor:
    """Phi between two batch-centered latents of shape (B, d_a) and (B, d_b).

    Linear CKA allows d_a != d_b; the squared functional cosine compares the k-th units and
    therefore needs d_a == d_b.
    """
    if metric == "cka":
        cross = (Z_a.T @ Z_b).pow(2).sum()
        return cross / ((Z_a.T @ Z_a).norm() * (Z_b.T @ Z_b).norm() + EPS)
    if metric == "cosine":
        if Z_a.shape[1] != Z_b.shape[1]:
            raise ValueError("cosine similarity needs equally wide latents")
        num = (Z_a * Z_b).sum(dim=0)
        den = Z_a.norm(dim=0) * Z_b.norm(dim=0) + EPS
        return (num / den).pow(2).mean()
    raise ValueError(f"Invalid similarity metric: {metric}")


def similarity_matrix(latents: list[torch.Tensor], metric: str) -> torch.Tensor:
    """(M, M) matrix of `pairwise_similarity` between batch-centered latents of any widths;
    pairs that cannot be compared (cosine, different widths) are NaN."""
    m = len(latents)
    out = torch.full((m, m), float("nan"), dtype=latents[0].dtype)
    for i in range(m):
        for j in range(m):
            if metric == "cosine" and latents[i].shape[1] != latents[j].shape[1]:
                continue
            out[i, j] = pairwise_similarity(latents[i], latents[j], metric).cpu()
    return out


class Ensemble(TabularModel):
    """Additive ensemble Y = f_1(X) + nu * sum_{m>=2} f_m(X) of independent Tabular ResNets.

    Trained by dynamic boosting: all members are trained simultaneously, and stage m is the task
    loss of sg(sum_{j<m} w_j f_j) + w_m f_m (w_1 = 1, w_m = nu), so member 1 predicts Y and each
    later member fits the residual of its detached predecessors. The stage losses are summed.

    mask:
        "none"             - unregularized ensemble (lambda = 0)
        "symmetric"        - pairwise repulsion with gradients flowing to both members
        "lower_triangular" - SFOvTSGM: member m is repelled from sg(Z_j) for j < m
    """

    mask: torch.Tensor
    member_weights: torch.Tensor

    def __init__(
        self,
        backbone: Resnet,
        ensemble_size: int,
        mask: str,
        orthogonality_weight: float,
        additive_coef: float,
        similarity_metric: str,
        seed: int | None = None,
    ):
        super().__init__(backbone.is_classification)
        if mask not in ["none", "symmetric", "lower_triangular"]:
            raise ValueError(f"Invalid mask: {mask}")
        if similarity_metric not in SIMILARITY_METRICS:
            raise ValueError(f"Invalid similarity metric: {similarity_metric}")

        self.output_dim = backbone.output_dim
        self.ensemble_size = ensemble_size
        self.mask_type = mask
        self.orthogonality_weight = orthogonality_weight
        self.additive_coef = additive_coef
        self.similarity_metric = similarity_metric

        # With `seed`, member m is initialized from sub-seed 1000 * seed + m, so starting
        # weights are distinct across members yet reproducible across runs.
        self.members = nn.ModuleList()
        for m in range(ensemble_size):
            if m == 0 and seed is None:
                self.members.append(backbone)
                continue
            member = copy.deepcopy(backbone)
            with torch.random.fork_rng(devices=[]):
                if seed is not None:
                    torch.manual_seed(1000 * seed + m)
                for module in member.modules():
                    if isinstance(module, nn.Linear | nn.BatchNorm1d):
                        module.reset_parameters()
            self.members.append(member)

        # Row m holds the members j < m that member m is compared against; normalizing by the
        # row count gives the 1 / (m - 1) weighting of the plan.
        if mask == "none":
            pair_mask = torch.zeros(ensemble_size, ensemble_size)
        else:
            pair_mask = torch.tril(torch.ones(ensemble_size, ensemble_size), diagonal=-1)
            pair_mask = pair_mask / pair_mask.sum(dim=1, keepdim=True).clamp_min(1)
        self.register_buffer("mask", pair_mask)

        weights = torch.full((ensemble_size,), float(additive_coef))
        weights[0] = 1.0
        self.register_buffer("member_weights", weights)

    def _members_forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        members = cast("list[Resnet]", list(self.members))
        latents = [member.embed(x) for member in members]
        outputs = [member.head(z) for member, z in zip(members, latents, strict=True)]
        return torch.stack(latents), torch.stack(outputs)

    @property
    def active_member_weights(self) -> torch.Tensor:
        return self.member_weights

    def member_forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Penultimate latents (one per member) and member outputs (M, B, out)."""
        latents, outputs = self._members_forward(x)
        return list(latents), outputs

    def _combine(self, outputs: torch.Tensor) -> torch.Tensor:
        return torch.einsum("m,mbo->bo", self.member_weights, outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # ty: ignore[invalid-mutable-override]
        _, outputs = self._members_forward(x)
        return self._combine(outputs)

    def orthogonality_penalty(self, latents: torch.Tensor) -> torch.Tensor:
        Z = latents - latents.mean(dim=1, keepdim=True)
        Z_ref = Z.detach() if self.mask_type == "lower_triangular" else Z
        similarity = SIMILARITY_METRICS[self.similarity_metric](Z, Z_ref)
        return (self.mask * similarity).sum()

    def training_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        latents, outputs = self._members_forward(x)
        weighted = self.member_weights[:, None, None] * outputs
        previous = torch.cumsum(weighted, dim=0) - weighted
        stages = previous.detach() + weighted
        loss = torch.stack([self.task_loss(self._format_output(s), y) for s in stages]).sum()
        if self.mask_type != "none" and self.orthogonality_weight > 0:
            loss = loss + self.orthogonality_weight * self.orthogonality_penalty(latents)
        return loss
