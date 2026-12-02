"""Attention-Enhanced Brain Encoder (EEGXFormer) for BIRD.

Maps Stage-1 temporal-Transformer EEG descriptors x_tilde_b in R^{768} to
shared embeddings z_b in R^{512}:
  1. h_1 = Dropout(ReLU(BN_1(W_1 x_tilde_b + b_1)))  in R^{256}
  2. h_2 = ReLU(BN_2(W_2 h_1 + b_2))                 in R^{512}
  3. H_attn = MHA(H_2, H_2, H_2)                     (single-token multi-head subspace projection,
                                                      or sequence-level MHA if [B, L, d_e] supplied)
  4. z_b = W_3 h_attn + b_3                          in R^{512}
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGXFormer(nn.Module):
    """Four-stage stabilised neural encoder with multi-head subspace projection."""

    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = 256,
        attn_dim: int = 512,
        embed_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        # Stage 1: Stabilised input projection (768 -> 256)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(p=dropout)

        # Stage 2: Latent expansion (256 -> 512)
        self.fc2 = nn.Linear(hidden_dim, attn_dim)
        self.bn2 = nn.BatchNorm1d(attn_dim)

        # Stage 3: Multi-Head Subspace Projection Block
        self.mha = nn.MultiheadAttention(embed_dim=attn_dim, num_heads=num_heads, batch_first=True)

        # Stage 4: Final shared-space projection (512 -> d_z)
        self.fc3 = nn.Linear(attn_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass supporting both fixed-length [B, 768] and sequence [B, L, 768] EEG descriptors."""
        if x.ndim == 2:
            # Fixed-length Stage-1 descriptor path
            h1 = self.dropout(F.relu(self.bn1(self.fc1(x))))     # [B, 256]
            h2 = F.relu(self.bn2(self.fc2(h1)))                  # [B, 512]
            h2_seq = h2.unsqueeze(1)                             # [B, 1, 512]
            h_attn, _ = self.mha(h2_seq, h2_seq, h2_seq, need_weights=False)
            h_attn = h_attn.squeeze(1)                           # [B, 512]
            return self.fc3(h_attn)                              # [B, d_z]

        if x.ndim == 3:
            # Structural compatibility with multi-step temporal token sequences [B, L, d_e]
            bsz, seq_len, _ = x.shape
            flat = x.reshape(bsz * seq_len, -1)
            h1 = self.dropout(F.relu(self.bn1(self.fc1(flat))))
            h2 = F.relu(self.bn2(self.fc2(h1))).view(bsz, seq_len, -1)
            h_attn, _ = self.mha(h2, h2, h2, need_weights=False)
            return self.fc3(h_attn.mean(dim=1))

        raise ValueError(f"Expected 2D [B, d_e] or 3D [B, L, d_e] EEG tensor, got {tuple(x.shape)}")
