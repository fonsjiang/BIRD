"""Registry of 24 Vision Backbones supported in BIRD.

Supports:
- Pure ViTs (4): vit_b_16, vit_b_32, vit_l_16, vit_l_32
- CNNs (15): resnet18, resnet50, resnet101, resnet152, shufflenet_v2_x0_5,
  shufflenet_v2_x1_5, efficientnet_b0, efficientnet_b7, efficientnet_v2_s,
  efficientnet_v2_l, densenet121, densenet201, mobilenet_v2, mobilenet_v3_small,
  mobilenet_v3_large
- Modern ConvNets & Hybrid (5): convnext_tiny, convnext_small, convnext_base,
  convnext_large, hybrid_vit (BIRD primary 30M visual stream).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models

from .hybrid_vit import HybridViT


SUPPORTED_VISION_BACKBONES: Tuple[str, ...] = (
    # Pure ViTs
    "vit_b_16", "vit_b_32", "vit_l_16", "vit_l_32",
    # Convolutional Backbones
    "resnet18", "resnet50", "resnet101", "resnet152",
    "shufflenet_v2_x0_5", "shufflenet_v2_x1_5",
    "efficientnet_b0", "efficientnet_b7",
    "efficientnet_v2_s", "efficientnet_v2_l",
    "densenet121", "densenet201",
    "mobilenet_v2", "mobilenet_v3_small", "mobilenet_v3_large",
    # Modern ConvNets & Hybrid Architecture
    "convnext_tiny", "convnext_small", "convnext_base", "convnext_large",
    "hybrid_vit",
)


class _TorchvisionEmbeddingWrapper(nn.Module):
    """Wraps a torchvision classification backbone to output a d_z-dimensional embedding."""

    def __init__(self, backbone: nn.Module, in_dim: int, embed_dim: int = 512) -> None:
        super().__init__()
        self.backbone = backbone
        self.proj = nn.Linear(in_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone(x))


def build_vision_backbone(
    name: str = "hybrid_vit",
    embed_dim: int = 512,
    pretrained: bool = True,
    use_timm_maxvit: bool = False,
) -> nn.Module:
    """Instantiate any of the 24 supported vision encoders."""
    key = name.lower()
    if key == "hybrid_vit":
        return HybridViT(embed_dim=embed_dim, use_timm_maxvit=use_timm_maxvit, pretrained=pretrained)

    if key not in SUPPORTED_VISION_BACKBONES:
        raise ValueError(f"Unknown vision backbone '{name}'. Choose from: {SUPPORTED_VISION_BACKBONES}")

    weights = "DEFAULT" if pretrained else None
    ctor = getattr(models, key)
    net = ctor(weights=weights)

    if key.startswith("vit_"):
        in_dim = net.heads.head.in_features
        net.heads = nn.Identity()
    elif key.startswith("resnet") or key.startswith("shufflenet"):
        in_dim = net.fc.in_features
        net.fc = nn.Identity()
    elif key.startswith("densenet"):
        in_dim = net.classifier.in_features
        net.classifier = nn.Identity()
    elif key.startswith("efficientnet") or key == "mobilenet_v2":
        in_dim = net.classifier[-1].in_features
        net.classifier = nn.Identity()
    elif key.startswith("mobilenet_v3"):
        in_dim = net.classifier[0].in_features
        net.classifier = nn.Identity()
    elif key.startswith("convnext"):
        in_dim = net.classifier[2].in_features
        net.classifier[2] = nn.Identity()
    else:
        raise ValueError(f"Unhandled classifier replacement for '{key}'")

    return _TorchvisionEmbeddingWrapper(net, in_dim=in_dim, embed_dim=embed_dim)
