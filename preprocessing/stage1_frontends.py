"""Stage-1 Decoupled EEG Feature Extraction Front-Ends for BIRD.

Implements four Stage-1 extractors mapping conditioned multichannel EEG epochs
E_i'' in R^{C' x L} to fixed-length d_e = 768 trial descriptors saved to memory-mapped
`.dat` and `.npy` files prior to Stage-2 BIRD alignment:
  1. XformerFrontend (default): 4-layer, 8-head temporal Transformer
  2. STFTFrontend: Short-Time Fourier Transform spectral descriptor
  3. CWTFrontend:  Continuous Wavelet Transform multi-scale scalogram descriptor
  4. DWTFrontend:  Discrete Wavelet Transform sub-band energy/statistics descriptor
"""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import signal

from .eeg_pipeline import Tier1SignalConditioner, Tier2SensorConditioner


class XformerFrontend(nn.Module):
    """4-layer, 8-head temporal Transformer front-end -> fixed d_e = 768 descriptor."""

    def __init__(
        self,
        in_channels: int,
        d_model: int = 128,
        num_layers: int = 4,
        num_heads: int = 8,
        out_dim: int = 768,
        downsample_stride: int = 10,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.downsample_stride = downsample_stride
        self.linear_in = nn.Linear(in_channels, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        # Compress temporal token sequence into F channels and fixed temporal bins so vec() = out_dim
        self.f_channels = 24
        self.t_bins = out_dim // self.f_channels  # 24 * 32 = 768
        self.linear_out = nn.Linear(d_model, self.f_channels)
        self.pool = nn.AdaptiveAvgPool1d(self.t_bins)

    def forward(self, epochs: torch.Tensor) -> torch.Tensor:
        """Map [B, C', L] -> [B, 768] temporal Transformer descriptors."""
        x = epochs
        if self.downsample_stride > 1 and x.size(-1) > self.downsample_stride * self.t_bins:
            x = nn.functional.avg_pool1d(x, kernel_size=self.downsample_stride, stride=self.downsample_stride)
        x = x.transpose(1, 2)                    # [B, L', C']
        h = self.linear_in(x)                    # [B, L', d_model]
        h = self.transformer(h)                  # [B, L', d_model]
        h = self.linear_out(h).transpose(1, 2)   # [B, F, L']
        h = self.pool(h)                         # [B, F, t_bins]
        return h.reshape(epochs.size(0), -1)     # [B, 768]


class STFTFrontend:
    """Fixed-window Short-Time Fourier Transform Stage-1 baseline extractor -> [N, 768]."""

    def __init__(self, sfreq: float = 500.0, out_dim: int = 768, nperseg: int = 256, noverlap: int = 128) -> None:
        self.sfreq = sfreq
        self.out_dim = out_dim
        self.nperseg = nperseg
        self.noverlap = noverlap

    def extract(self, epochs: np.ndarray) -> np.ndarray:
        feats = []
        for ep in epochs:
            _, _, zxx = signal.stft(ep, fs=self.sfreq, nperseg=min(self.nperseg, ep.shape[-1]), noverlap=min(self.noverlap, ep.shape[-1] // 2))
            mag = np.log1p(np.abs(zxx)).mean(axis=0).reshape(-1)  # average over PCA comps -> flatten TF
            feats.append(_resize_vector(mag, self.out_dim))
        return np.stack(feats, axis=0).astype(np.float32)


class CWTFrontend:
    """Continuous Wavelet Transform (Morlet) Stage-1 baseline extractor -> [N, 768]."""

    def __init__(self, out_dim: int = 768, num_scales: int = 24) -> None:
        self.out_dim = out_dim
        self.scales = np.arange(1, num_scales + 1, dtype=np.float32)

    def extract(self, epochs: np.ndarray) -> np.ndarray:
        import pywt  # type: ignore

        feats = []
        t_bins = max(1, self.out_dim // len(self.scales))
        for ep in epochs:
            # Mean amplitude scalogram across components
            comp_maps = []
            for ch_sig in ep:
                coeffs, _ = pywt.cwt(ch_sig, self.scales, "morl")
                comp_maps.append(np.abs(coeffs))
            mean_map = np.log1p(np.mean(comp_maps, axis=0))  # [S, L]
            pooled = _pool_time_axis(mean_map, t_bins).reshape(-1)
            feats.append(_resize_vector(pooled, self.out_dim))
        return np.stack(feats, axis=0).astype(np.float32)


class DWTFrontend:
    """Discrete Wavelet Transform (db4 multi-level) Stage-1 baseline extractor -> [N, 768]."""

    def __init__(self, out_dim: int = 768, wavelet: str = "db4", level: int = 5) -> None:
        self.out_dim = out_dim
        self.wavelet = wavelet
        self.level = level

    def extract(self, epochs: np.ndarray) -> np.ndarray:
        import pywt  # type: ignore

        feats = []
        for ep in epochs:
            stats = []
            for ch_sig in ep:
                coeffs = pywt.wavedec(ch_sig, self.wavelet, level=self.level)
                for c in coeffs:
                    stats.extend([float(np.mean(c)), float(np.std(c)), float(np.mean(c ** 2))])
            feats.append(_resize_vector(np.asarray(stats, dtype=np.float32), self.out_dim))
        return np.stack(feats, axis=0).astype(np.float32)


def _pool_time_axis(mat: np.ndarray, t_bins: int) -> np.ndarray:
    splits = np.array_split(mat, t_bins, axis=-1)
    return np.stack([s.mean(axis=-1) for s in splits], axis=-1)


def _resize_vector(vec: np.ndarray, target_dim: int) -> np.ndarray:
    if len(vec) == target_dim:
        return vec.astype(np.float32)
    x_old = np.linspace(0.0, 1.0, num=len(vec))
    x_new = np.linspace(0.0, 1.0, num=target_dim)
    return np.interp(x_new, x_old, vec).astype(np.float32)


def build_stage1_frontend(name: str, in_channels: int = 64, out_dim: int = 768, **kwargs):
    key = name.lower()
    if key == "xformer":
        return XformerFrontend(
            in_channels=in_channels,
            d_model=kwargs.get("d_model", 128),
            num_layers=kwargs.get("num_layers", 4),
            num_heads=kwargs.get("num_heads", 8),
            out_dim=out_dim,
        )
    if key == "stft":
        return STFTFrontend(sfreq=kwargs.get("sfreq", 500.0), out_dim=out_dim)
    if key == "cwt":
        return CWTFrontend(out_dim=out_dim)
    if key == "dwt":
        return DWTFrontend(out_dim=out_dim)
    raise ValueError(f"Unknown Stage-1 frontend '{name}'. Choose from: xformer, stft, cwt, dwt.")


def save_memmap_and_npy(features: np.ndarray, output_stem: str) -> Tuple[str, str]:
    """Persist Stage-1 features to memory-mapped `.dat` and standard `.npy` files."""
    os.makedirs(os.path.dirname(output_stem) or ".", exist_ok=True)
    dat_path = output_stem + ".dat"
    npy_path = output_stem + ".npy"
    mm = np.memmap(dat_path, dtype=np.float32, mode="w+", shape=features.shape)
    mm[:] = features.astype(np.float32)
    mm.flush()
    np.save(npy_path, np.asarray(mm))
    return dat_path, npy_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1 EEG Conditioning & Feature Extraction for BIRD")
    parser.add_argument("--data_root", type=str, default=None, help="Brain-CMPR subset directory containing metadata.json")
    parser.add_argument("--input_npy", type=str, default=None, help="Raw epoched EEG [N, 64, 5000] .npy file")
    parser.add_argument("--vhdr_path", type=str, default=None, help="Raw BrainVision .vhdr file")
    parser.add_argument("--subject", type=str, default="S1")
    parser.add_argument("--frontend", type=str, default="xformer", choices=["xformer", "stft", "cwt", "dwt"])
    parser.add_argument("--band", type=str, default="full")
    parser.add_argument("--region", type=str, default="all")
    parser.add_argument("--output_dir", type=str, default="outputs/stage1_features")
    parser.add_argument("--dummy", action="store_true", help="Run on synthetic [32, 64, 5000] epochs")
    args = parser.parse_args()

    tier1 = Tier1SignalConditioner(band=args.band, region=args.region)
    if args.dummy:
        raw_epochs = np.random.randn(32, 64, 5000).astype(np.float32) * 10.0
        ch_names = tier1.channel_names
    elif args.vhdr_path:
        raw_epochs, ch_names = tier1.load_brainvision_epochs(args.vhdr_path)
    elif args.input_npy:
        raw_epochs = np.load(args.input_npy).astype(np.float32)
        ch_names = tier1.channel_names
    elif args.data_root:
        from data.brain_cmpr import load_brain_cmpr_metadata

        trials = [t for t in load_brain_cmpr_metadata(args.data_root) if t.subject == args.subject]
        if not trials:
            raise ValueError(f"No trials found for subject '{args.subject}' under '{args.data_root}'.")
        epoch_list = []
        for t in trials:
            if not t.raw_eeg_path or not os.path.isfile(t.raw_eeg_path):
                raise FileNotFoundError(f"Missing raw_eeg_path '{t.raw_eeg_path}' for trial '{t.trial_id}'.")
            epoch_list.append(np.load(t.raw_eeg_path).astype(np.float32))
        raw_epochs = np.stack(epoch_list, axis=0)
        ch_names = tier1.channel_names
    else:
        raise ValueError("Provide --data_root, --input_npy, --vhdr_path, or --dummy.")

    filtered = tier1.filter_epochs(raw_epochs)
    reg_epochs, reg_names = tier1.select_region(filtered, ch_names)

    tier2 = Tier2SensorConditioner(channel_names=reg_names)
    conditioned = tier2.fit_transform(reg_epochs)  # [N, C', L]

    frontend = build_stage1_frontend(args.frontend, in_channels=conditioned.shape[1], out_dim=768)
    if isinstance(frontend, nn.Module):
        frontend.eval()
        with torch.no_grad():
            feats = frontend(torch.from_numpy(conditioned)).cpu().numpy()
    else:
        feats = frontend.extract(conditioned)

    stem = os.path.join(args.output_dir, f"{args.subject}_{args.frontend}_{args.band}_{args.region}")
    dat_path, npy_path = save_memmap_and_npy(feats, stem)
    print(f"Extracted Stage-1 features {feats.shape} -> {dat_path} & {npy_path}")


if __name__ == "__main__":
    main()
