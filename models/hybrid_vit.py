"""Hierarchical 11-Layer MaxViT-Inspired HybridViT Vision Encoder for BIRD.

Pipeline:
  z_v = FC(GAP(HybridViT(Conv(x_v)))) in R^{512}

Each hybrid stage interleaves:
  1. MBConv with Squeeze-and-Excitation (SE) local filtering
  2. Block-Self Attention (BSA): non-overlapping local spatial windows with Pre-LN MHSA + GELU FFN
  3. Grid-Self Attention (GSA): coarse G_h x G_w pooled grid tokens with Pre-LN MHSA + FFN.

Configured with 11 hybrid layers across 4 stages (depths = 2, 2, 5, 2; ~30M params),
and supports optional ImageNet-pretrained `timm` MaxViT-Tiny weight loading.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeExcitation2d(nn.Module):
    """Channel-wise Squeeze-and-Excitation recalibration block."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w))))
        return x * w


class MBConvSE(nn.Module):
    """Mobile Inverted Bottleneck Convolution with Squeeze-and-Excitation."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        expand_ratio: int = 4,
    ) -> None:
        super().__init__()
        mid_ch = in_ch * expand_ratio
        self.use_res = (stride == 1 and in_ch == out_ch)
        self.downsample = (
            nn.Sequential(
                nn.AvgPool2d(kernel_size=2, stride=2) if stride == 2 else nn.Identity(),
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if not self.use_res
            else nn.Identity()
        )
        self.block = nn.Sequential(
            nn.BatchNorm2d(in_ch),
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.GELU(),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.GELU(),
            SqueezeExcitation2d(mid_ch, reduction=4),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(x) + self.block(x)


class BlockSelfAttention(nn.Module):
    """Block-Self Attention (BSA): Pre-LN MHSA + GELU FFN in non-overlapping spatial windows."""

    def __init__(self, dim: int, num_heads: int = 4, block_size: int = 7, dropout: float = 0.0) -> None:
        super().__init__()
        self.block_size = block_size
        self.norm1 = nn.LayerNorm(dim)
        self.mhsa = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        bsz, ch, h, w = x.shape
        bh = min(self.block_size, h)
        bw = min(self.block_size, w)
        pad_h = (bh - h % bh) % bh
        pad_w = (bw - w % bw) % bw
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        hp, wp = x.shape[2], x.shape[3]
        nh, nw = hp // bh, wp // bw

        # Partition into non-overlapping windows: [B * nh * nw, bh * bw, C]
        tokens = (
            x.view(bsz, ch, nh, bh, nw, bw)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(bsz * nh * nw, bh * bw, ch)
        )
        normed = self.norm1(tokens)
        attn_out, _ = self.mhsa(normed, normed, normed, need_weights=False)
        x_mid = tokens + attn_out
        x_out = x_mid + self.ffn(self.norm2(x_mid))

        out = (
            x_out.view(bsz, nh, nw, bh, bw, ch)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(bsz, ch, hp, wp)
        )
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h, :w]
        return out


class GridSelfAttention(nn.Module):
    """Grid-Self Attention (GSA): coarse G_h x G_w pooled grid tokens + Pre-LN MHSA + FFN."""

    def __init__(self, dim: int, num_heads: int = 4, grid_size: int = 7, dropout: float = 0.0) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.norm1 = nn.LayerNorm(dim)
        self.mhsa = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        bsz, ch, h, w = x.shape
        gh = min(self.grid_size, h)
        gw = min(self.grid_size, w)

        # Average-pool each grid cell W_{p,q} into token T_{p,q}
        grid = F.adaptive_avg_pool2d(x, output_size=(gh, gw))             # [B, C, gh, gw]
        tokens = grid.flatten(2).transpose(1, 2)                          # [B, gh * gw, C]

        normed = self.norm1(tokens)
        attn_out, _ = self.mhsa(normed, normed, normed, need_weights=False)
        x_mid = tokens + attn_out
        x_out = x_mid + self.ffn(self.norm2(x_mid))

        # Propagate global grid context back to the spatial feature map
        delta = (x_out - tokens).transpose(1, 2).reshape(bsz, ch, gh, gw)
        delta_up = F.interpolate(delta, size=(h, w), mode="bilinear", align_corners=False)
        return x + delta_up


class HybridViTBlock(nn.Module):
    """Single interleaved hybrid layer: MBConv-SE -> BSA -> GSA."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        num_heads: int = 4,
        window_size: int = 7,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.mbconv = MBConvSE(in_ch, out_ch, stride=stride)
        self.bsa = BlockSelfAttention(out_ch, num_heads=num_heads, block_size=window_size, dropout=dropout)
        self.gsa = GridSelfAttention(out_ch, num_heads=num_heads, grid_size=window_size, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mbconv(x)
        x = self.bsa(x)
        x = self.gsa(x)
        return x


class HybridViT(nn.Module):
    """11-layer MaxViT-inspired HybridViT vision encoder for BIRD (~30M params).

    Args:
        embed_dim: Shared projection dimension d_z = 512.
        depths: Number of hybrid blocks per stage; default (2, 2, 5, 2) = 11 layers.
        dims: Channel widths per stage; default (64, 128, 256, 512).
        use_timm_maxvit: If True and `timm` is installed, loads ImageNet-pretrained
            `maxvit_tiny_tf_224` (30.9M params) as the underlying hierarchical backbone.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        depths: Tuple[int, int, int, int] = (2, 2, 5, 2),
        dims: Tuple[int, int, int, int] = (64, 128, 256, 512),
        heads: Tuple[int, int, int, int] = (2, 4, 8, 16),
        window_size: int = 7,
        dropout: float = 0.0,
        use_timm_maxvit: bool = False,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.use_timm = False
        self.timm_backbone = None

        if use_timm_maxvit:
            try:
                import timm  # type: ignore

                self.timm_backbone = timm.create_model(
                    "maxvit_tiny_tf_224",
                    pretrained=pretrained,
                    num_classes=0,
                )
                in_feat = self.timm_backbone.num_features
                self.head = nn.Linear(in_feat, embed_dim)
                self.use_timm = True
                return
            except Exception:
                self.use_timm = False

        # Two-layer convolutional stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.GELU(),
            nn.Conv2d(dims[0], dims[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.GELU(),
        )

        stages = []
        in_ch = dims[0]
        for stage_idx, (depth, out_ch, n_heads) in enumerate(zip(depths, dims, heads)):
            blocks = []
            for block_idx in range(depth):
                stride = 2 if block_idx == 0 else 1
                blocks.append(
                    HybridViTBlock(
                        in_ch=in_ch if block_idx == 0 else out_ch,
                        out_ch=out_ch,
                        stride=stride,
                        num_heads=n_heads,
                        window_size=window_size,
                        dropout=dropout,
                    )
                )
            stages.append(nn.Sequential(*blocks))
            in_ch = out_ch

        self.stages = nn.Sequential(*stages)
        self.norm = nn.LayerNorm(dims[-1])
        self.head = nn.Linear(dims[-1], embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_timm and self.timm_backbone is not None:
            feat = self.timm_backbone(x)
            return self.head(feat)

        h = self.stem(x)
        h = self.stages(h)
        gap = h.mean(dim=(2, 3))                  # Global Average Pooling
        return self.head(self.norm(gap))          # [B, 512]
