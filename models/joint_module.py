"""Training-Only Cross-Modal Joint Learning Module for BIRD.

Architecture:
  - Stacks brain & visual embeddings [z_b; z_v] into a 2-token multimodal sequence
  - Applies 2x2 Self-Attention across brain and image tokens
  - Applies bidirectional Cross-Modal Attention (brain->vision and vision->brain)
  - Refines via Feed-Forward Network and concatenates into z_joint in R^{2*d_z} (= 1024)
  - Linear identity classifier W_c predicts over N_id training pedestrian identities.

Removed completely at inference time so retrieval uses standalone L2-normalised z_b and z_v.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class CrossModalJointModule(nn.Module):
    """Bidirectional self- and cross-attention joint training module (512 + 512 -> 1024 -> N_id)."""

    def __init__(
        self,
        embed_dim: int = 512,
        num_classes: int = 210,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm_sa = nn.LayerNorm(embed_dim)

        self.cross_b2v = nn.MultiheadAttention(embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.cross_v2b = nn.MultiheadAttention(embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm_b = nn.LayerNorm(embed_dim)
        self.norm_v = nn.LayerNorm(embed_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim * 2),
        )
        self.norm_joint = nn.LayerNorm(embed_dim * 2)
        self.classifier = nn.Linear(embed_dim * 2, num_classes)

    def forward(self, z_b: torch.Tensor, z_v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. Two-token multimodal self-attention: [B, 2, d_z]
        seq = torch.stack([z_b, z_v], dim=1)
        sa_out, _ = self.self_attn(seq, seq, seq, need_weights=False)
        seq = self.norm_sa(seq + sa_out)
        b_tok = seq[:, 0:1, :]
        v_tok = seq[:, 1:2, :]

        # 2. Bidirectional cross-modal attention
        b_cond, _ = self.cross_b2v(query=b_tok, key=v_tok, value=v_tok, need_weights=False)
        v_cond, _ = self.cross_v2b(query=v_tok, key=b_tok, value=b_tok, need_weights=False)
        b_out = self.norm_b(b_tok + b_cond).squeeze(1)
        v_out = self.norm_v(v_tok + v_cond).squeeze(1)

        # 3. FFN refinement into z_joint in R^{2*d_z} (= 1024) + identity logits
        z_cat = torch.cat([b_out, v_out], dim=-1)
        z_joint = self.norm_joint(z_cat + self.ffn(z_cat))
        logits = self.classifier(z_joint)
        return z_joint, logits
