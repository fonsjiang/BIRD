"""Mutual Information Neural Estimation (MINE) Critic for BIRD.

Implements the Donsker-Varadhan neural lower bound (Belghazi et al., 2018):
    I_hat_phi(z_b; z_v) = E_{joint}[D_phi(z_b, z_v)] - log E_{marginal}[exp(D_phi(z_b, z_v))]

Critic architecture:
  Two-layer MLP with 128 hidden units per layer and ReLU activations:
      Linear(2 * d_z -> 128) -> ReLU -> Linear(128 -> 128) -> ReLU -> Linear(128 -> 1).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class MINECritic(nn.Module):
    """2-layer 128-hidden ReLU neural critic D_phi estimating MI(Z_b; Z_v)."""

    def __init__(self, embed_dim: int = 512, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def score(self, z_b: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_b, z_v], dim=-1)).squeeze(-1)

    def estimate_mi(self, z_b: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        """Compute empirical mini-batch Donsker-Varadhan MI lower bound I_hat_phi(z_b; z_v)."""
        bsz = z_b.size(0)
        if bsz < 2:
            return z_b.new_tensor(0.0)

        # Joint samples drawn from p(z_b, z_v)
        joint_scores = self.score(z_b, z_v)

        # Shuffled marginal samples drawn from p(z_b) p(z_v) (derangement shift avoids accidental matches)
        perm = torch.roll(torch.arange(bsz, device=z_b.device), shifts=1)
        if bsz > 2:
            rand_perm = torch.randperm(bsz, device=z_b.device)
            # Guarantee no fixed points where possible
            if not (rand_perm == torch.arange(bsz, device=z_b.device)).all():
                perm = rand_perm
        marg_scores = self.score(z_b, z_v[perm])

        # Numerically stable log(mean(exp(marg_scores))) = logsumexp(marg_scores) - log(B)
        log_mean_exp = torch.logsumexp(marg_scores, dim=0) - math.log(float(bsz))
        return joint_scores.mean() - log_mean_exp
