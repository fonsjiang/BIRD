"""Neurophysiological Analysis Utilities for BIRD.

Provides quantitative brain-representation analysis routines:
  1. Voxel-wise cortical stability rho_v on dSPM source estimates
     (display threshold theta = 0.5 * max_v |rho_v|)
  2. Eight-band Phase Lag Index (PLI) cortical functional connectivity across
     68 Desikan-Killiany ROIs
  3. Band-resolved spatiotemporal scalp potential averages across 1.0-10.0 s.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import signal


EIGHT_CONNECTIVITY_BANDS: Dict[str, Tuple[float, float]] = {
    "all_rhythms": (1.0, 100.0),
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (12.0, 30.0),
    "gamma_low": (30.0, 50.0),
    "gamma_high": (50.0, 100.0),
    "gamma": (30.0, 100.0),
}

TOPOMAP_FIVE_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma_low": (30.0, 40.0),
}


def compute_cortical_voxel_stability(source_epochs: np.ndarray) -> Tuple[np.ndarray, float]:
    """Compute exact voxel-wise inter-trial stability rho_v across training source epochs.

    Args:
        source_epochs: [N_tr, N_voxels, T] ICA-cleaned, 1-40 Hz, 250 Hz dSPM source estimates.
    Returns:
        rho_v: [N_voxels] mean pairwise Pearson correlation across all training trial pairs.
        display_threshold: theta = 0.5 * max_v |rho_v|.
    """
    n_tr, n_vox, _ = source_epochs.shape
    if n_tr < 2:
        rho = np.zeros(n_vox, dtype=np.float32)
        return rho, 0.0

    rho = np.zeros(n_vox, dtype=np.float64)
    denom = float(n_tr * (n_tr - 1))
    for v in range(n_vox):
        x = source_epochs[:, v, :].astype(np.float64)
        x = x - x.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x = x / np.maximum(norms, 1e-12)
        s = x.sum(axis=0)
        rho[v] = (float(np.dot(s, s)) - n_tr) / denom

    rho_f32 = rho.astype(np.float32)
    threshold = 0.5 * float(np.max(np.abs(rho_f32)))
    return rho_f32, threshold


def _bandpass_filter(data: np.ndarray, low_hz: float, high_hz: float, sfreq: float) -> np.ndarray:
    nyq = 0.5 * sfreq
    low = max(low_hz / nyq, 1e-4)
    high = min(high_hz / nyq, 0.995)
    b, a = signal.butter(4, [low, high], btype="bandpass")
    return signal.filtfilt(b, a, data, axis=-1)


def compute_pli_matrix(roi_signals: np.ndarray, low_hz: float, high_hz: float, sfreq: float = 500.0) -> np.ndarray:
    """Compute Phase Lag Index (Stam et al., 2007) across 68 Desikan-Killiany ROIs.

    Args:
        roi_signals: [N_trials, N_roi, T] or [N_roi, T] source-space ROI waveforms.
    Returns:
        pli: [N_roi, N_roi] symmetric PLI matrix in [0, 1] with zero diagonal.
    """
    if roi_signals.ndim == 2:
        roi_signals = roi_signals[None, :, :]
    n_trials, n_roi, _ = roi_signals.shape
    pli_accum = np.zeros((n_roi, n_roi), dtype=np.float64)

    for trial in roi_signals:
        filt = _bandpass_filter(trial, low_hz, high_hz, sfreq)
        analytic = signal.hilbert(filt, axis=-1)
        phases = np.angle(analytic)  # [N_roi, T]
        for i in range(n_roi):
            diff = phases[i : i + 1, :] - phases[i + 1 :, :]
            vals = np.abs(np.mean(np.sign(np.sin(diff)), axis=-1))
            pli_accum[i, i + 1 :] += vals
            pli_accum[i + 1 :, i] += vals

    return (pli_accum / max(n_trials, 1)).astype(np.float32)


def compute_eight_band_connectome(roi_signals: np.ndarray, sfreq: float = 500.0) -> Dict[str, np.ndarray]:
    """Compute the 8-band cortical PLI connectome across Desikan-Killiany ROIs."""
    return {
        band: compute_pli_matrix(roi_signals, lo, hi, sfreq=sfreq)
        for band, (lo, hi) in EIGHT_CONNECTIVITY_BANDS.items()
    }


def compute_band_resolved_topomaps(
    scalp_epochs: np.ndarray,
    sfreq: float = 500.0,
    window_sec: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Compute 1 s time-binned grand-average scalp topographies across 5 frequency bands.

    Args:
        scalp_epochs: [N_trials, 64, 5000] filtered scalp epochs across 0-10 s.
    Returns:
        Dict mapping band name -> [10, 64] per-second scalp potential averages.
    """
    win_samples = int(round(window_sec * sfreq))
    n_bins = scalp_epochs.shape[-1] // win_samples
    grand_avg = scalp_epochs.mean(axis=0)  # [C, L]

    out: Dict[str, np.ndarray] = {}
    for band, (lo, hi) in TOPOMAP_FIVE_BANDS.items():
        filt = _bandpass_filter(grand_avg, lo, hi, sfreq)
        bins = [
            filt[:, idx * win_samples : (idx + 1) * win_samples].mean(axis=-1)
            for idx in range(n_bins)
        ]
        out[band] = np.stack(bins, axis=0).astype(np.float32)  # [n_bins, C]
    return out
