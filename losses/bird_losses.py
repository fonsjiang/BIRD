"""Multi-objective cross-modal losses for BIRD.

Objectives:
  - Identity Classification Loss L_id (lambda_id = 0.4)
  - Cross-Modal Euclidean Triplet Loss L_tri (m = 0.5, epoch-annealed
    lambda_tri(e) = min(0.5, 0.01 * e))
  - Pairwise Margin Contrastive Loss L_con (m = 0.5, lambda_con = 0.1)
  - MINE Regularisation R_MI = -I_hat_phi(z_b; z_v) (lambda_MI = 0.1)

Supports six leave-one-component-out ablation presets:
  full | identity_only | wo_identity | wo_triplet | wo_contrastive | wo_mine
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.mine import MINECritic


class CrossModalTripletLoss(nn.Module):
    """Cross-modal Euclidean triplet loss (margin m = 0.5)."""

    def __init__(self, margin: float = 0.5) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, z_b: torch.Tensor, z_v: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # Pairwise Euclidean distance between EEG anchors z_b and visual embeddings z_v
        dist_mat = torch.cdist(z_b, z_v, p=2.0)  # [B, B]
        pos_dist = torch.diag(dist_mat)          # paired visual positive z_v^{(i)}
        diff_mask = labels.unsqueeze(1) != labels.unsqueeze(0)

        losses = []
        for i in range(z_b.size(0)):
            if not diff_mask[i].any():
                continue
            # Hardest cross-identity visual negative z_v^{(j)} (y_j != y_i)
            hard_neg = dist_mat[i][diff_mask[i]].min()
            losses.append(F.relu(pos_dist[i] - hard_neg + self.margin))
        if not losses:
            return z_b.new_tensor(0.0)
        return torch.stack(losses).mean()


class CrossModalContrastiveLoss(nn.Module):
    """Pairwise margin contrastive loss over mini-batch EEG-image pairs."""

    def __init__(self, margin: float = 0.5) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, z_b: torch.Tensor, z_v: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        dist_mat = torch.cdist(z_b, z_v, p=2.0)  # [B, B]
        y_ij = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
        pos_term = y_ij * dist_mat.pow(2)
        neg_term = (1.0 - y_ij) * F.relu(self.margin - dist_mat).pow(2)
        return (pos_term + neg_term).mean()


class BIRDCompositeLoss(nn.Module):
    """Unified BIRD objective L_BIRD with epoch-annealed triplet weight & ablation presets."""

    def __init__(
        self,
        lambda_id: float = 0.4,
        lambda_tri_init: float = 0.0,
        lambda_tri_step: float = 0.01,
        lambda_tri_max: float = 0.5,
        lambda_con: float = 0.1,
        lambda_mi: float = 0.1,
        margin: float = 0.5,
        ablation: str = "full",
    ) -> None:
        super().__init__()
        self.lambda_id = lambda_id
        self.lambda_tri_init = lambda_tri_init
        self.lambda_tri_step = lambda_tri_step
        self.lambda_tri_max = lambda_tri_max
        self.lambda_con = lambda_con
        self.lambda_mi = lambda_mi
        self.ablation = ablation.lower()

        self.ce = nn.CrossEntropyLoss()
        self.triplet = CrossModalTripletLoss(margin=margin)
        self.contrastive = CrossModalContrastiveLoss(margin=margin)

    def get_triplet_weight(self, epoch: int) -> float:
        """Linear warm-up schedule: lambda_tri(e) = min(0.5, 0.0 + 0.01 * e)."""
        return min(self.lambda_tri_max, self.lambda_tri_init + self.lambda_tri_step * float(epoch))

    def active_weights(self, epoch: int) -> Dict[str, float]:
        w_id = self.lambda_id
        w_tri = self.get_triplet_weight(epoch)
        w_con = self.lambda_con
        w_mi = self.lambda_mi

        if self.ablation == "identity_only":
            w_tri = w_con = w_mi = 0.0
        elif self.ablation == "wo_identity":
            w_id = 0.0
        elif self.ablation == "wo_triplet":
            w_tri = 0.0
        elif self.ablation == "wo_contrastive":
            w_con = 0.0
        elif self.ablation == "wo_mine":
            w_mi = 0.0
        elif self.ablation != "full":
            raise ValueError(
                f"Unknown ablation '{self.ablation}'. "
                "Choose from: full, identity_only, wo_identity, wo_triplet, wo_contrastive, wo_mine."
            )
        return {"id": w_id, "tri": w_tri, "con": w_con, "mi": w_mi}

    def forward(
        self,
        z_b: torch.Tensor,
        z_v: torch.Tensor,
        logits: torch.Tensor,
        labels: torch.Tensor,
        epoch: int,
        mine_critic: Optional[MINECritic] = None,
    ) -> Dict[str, torch.Tensor]:
        w = self.active_weights(epoch)

        l_id = self.ce(logits, labels) if w["id"] > 0.0 else z_b.new_tensor(0.0)
        l_tri = self.triplet(z_b, z_v, labels) if w["tri"] > 0.0 else z_b.new_tensor(0.0)
        l_con = self.contrastive(z_b, z_v, labels) if w["con"] > 0.0 else z_b.new_tensor(0.0)

        if w["mi"] > 0.0 and mine_critic is not None:
            mi_hat = mine_critic.estimate_mi(z_b, z_v)
            r_mi = -mi_hat
        else:
            mi_hat = z_b.new_tensor(0.0)
            r_mi = z_b.new_tensor(0.0)

        total = w["id"] * l_id + w["tri"] * l_tri + w["con"] * l_con + w["mi"] * r_mi
        return {
            "total": total,
            "id": l_id.detach(),
            "tri": l_tri.detach(),
            "con": l_con.detach(),
            "mi_est": mi_hat.detach(),
            "r_mi": r_mi.detach(),
        }
