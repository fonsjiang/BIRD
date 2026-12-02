"""Full dual-stream BIRD model wrapper.

At training time:
  - Encodes Stage-1 EEG vectors via EEGXFormer -> z_b in R^{512}
  - Encodes pedestrian RGB images via HybridViT (or any registered vision backbone) -> z_v in R^{512}
  - Passes (z_b, z_v) into CrossModalJointModule -> z_joint in R^{1024} & identity logits

At test time:
  - CrossModalJointModule, identity classifier, and MINE critic are discarded;
  - Only encode_eeg() and encode_image() produce L2-normalised 512-d vectors for cosine ranking.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .eeg_xformer import EEGXFormer
from .joint_module import CrossModalJointModule
from .vision_registry import build_vision_backbone


class BIRDModel(nn.Module):
    """Dual-stream Brain-Initiated Person Re-identification (BIRD) model."""

    def __init__(
        self,
        num_classes: int,
        eeg_feat_dim: int = 768,
        embed_dim: int = 512,
        eeg_hidden_dim: int = 256,
        eeg_dropout: float = 0.3,
        eeg_mha_heads: int = 8,
        joint_num_heads: int = 8,
        vision_backbone: str = "hybrid_vit",
        use_timm_maxvit: bool = False,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim

        self.eeg_encoder = EEGXFormer(
            in_dim=eeg_feat_dim,
            hidden_dim=eeg_hidden_dim,
            attn_dim=embed_dim,
            embed_dim=embed_dim,
            num_heads=eeg_mha_heads,
            dropout=eeg_dropout,
        )
        self.vision_encoder = build_vision_backbone(
            name=vision_backbone,
            embed_dim=embed_dim,
            pretrained=pretrained,
            use_timm_maxvit=use_timm_maxvit,
        )
        # Training-only bidirectional joint module + identity classifier
        self.joint_module = CrossModalJointModule(
            embed_dim=embed_dim,
            num_classes=num_classes,
            num_heads=joint_num_heads,
        )

    @torch.no_grad()
    def encode_eeg(self, eeg: torch.Tensor) -> torch.Tensor:
        """Test-time L2-normalised 512-d neural query embedding."""
        return F.normalize(self.eeg_encoder(eeg), p=2, dim=-1)

    @torch.no_grad()
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Test-time L2-normalised 512-d pedestrian gallery embedding."""
        return F.normalize(self.vision_encoder(images), p=2, dim=-1)

    def forward(self, eeg: torch.Tensor, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_b_raw = self.eeg_encoder(eeg)
        z_v_raw = self.vision_encoder(images)
        z_b = F.normalize(z_b_raw, p=2, dim=-1)
        z_v = F.normalize(z_v_raw, p=2, dim=-1)
        z_joint, logits = self.joint_module(z_b, z_v)
        return {
            "z_b": z_b,
            "z_v": z_v,
            "z_joint": z_joint,
            "logits": logits,
        }
