"""Two-Tier Leakage-Free EEG Signal Conditioning for BIRD.

Tier 1 (Core Signal Conditioning):
  - BrainVision (.vhdr/.eeg/.vmrk) loading and full 10-second epoching (L = 5000 @ 500 Hz)
  - Linear-phase FIR band-pass filtering (1-100 Hz full band or 7 canonical sub-bands)
    and 50 Hz mains notch filtering
  - Amplitude, high-frequency energy, and RMS artefact rejection
  - Optional scalp lobe restriction (Frontal, Central, Parietal, Occipital, Temporal)

Tier 2 (Leakage-Free Sensor-Space Conditioning, fitted strictly on train fold):
  - Lobe-stratified stability-based channel selection via exact pairwise Pearson correlation rho_c
  - Training-fold Z-score standardisation (mu_c, sigma_c)
  - Training-fold 99%-cumulative-variance PCA compression E_i'' in R^{C' x L}.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal


# Standard 64-channel ANTNeuro waveguard International 10-20 montage
ANTNEURO_64_CHANNELS: List[str] = [
    "Fp1", "Fpz", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "FC5", "FC1", "FC2", "FC6", "M1", "T7", "C3", "Cz",
    "C4", "T8", "M2", "CP5", "CP1", "CP2", "CP6", "P7",
    "P3", "Pz", "P4", "P8", "POz", "O1", "Oz", "O2",
    "AF7", "AF3", "AF4", "AF8", "F5", "F1", "F2", "F6",
    "FC3", "FCz", "FC4", "C5", "C1", "C2", "C6", "CP3",
    "CPz", "CP4", "P5", "P1", "P2", "P6", "PO5", "PO3",
    "PO4", "PO6", "FT7", "FT8", "TP7", "TP8", "PO7", "PO8",
]

LOBE_CHANNELS: Dict[str, List[str]] = {
    "frontal": [
        "Fp1", "Fpz", "Fp2", "AF7", "AF3", "AF4", "AF8",
        "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    ],
    "central": [
        "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
        "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    ],
    "parietal": [
        "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    ],
    "occipital": [
        "PO7", "PO5", "PO3", "POz", "PO4", "PO6", "PO8", "O1", "Oz", "O2",
    ],
    "temporal": [
        "FT7", "FT8", "T7", "T8", "TP7", "TP8", "M1", "M2",
    ],
}

# Seven canonical EEG spectral passbands + full 1-100 Hz window
FREQUENCY_BANDS: Dict[str, Tuple[float, float]] = {
    "full": (1.0, 100.0),
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (12.0, 30.0),
    "gamma_low": (30.0, 50.0),
    "gamma_high": (50.0, 100.0),
    "gamma_all": (30.0, 100.0),
}


class Tier1SignalConditioner:
    """Tier-1 core EEG conditioning (filtering, notch, artefact rejection, lobe subsetting)."""

    def __init__(
        self,
        sfreq: float = 500.0,
        band: str = "full",
        notch_freq: float = 50.0,
        region: str = "all",
        channel_names: Optional[Sequence[str]] = None,
        amp_threshold_uv: float = 150.0,
        rms_z_threshold: float = 4.0,
        hf_energy_ratio_threshold: float = 0.65,
    ) -> None:
        if band not in FREQUENCY_BANDS:
            raise ValueError(f"Unknown band '{band}'. Expected one of {list(FREQUENCY_BANDS.keys())}.")
        self.sfreq = sfreq
        self.band = band
        self.low_hz, self.high_hz = FREQUENCY_BANDS[band]
        self.notch_freq = notch_freq
        self.region = region.lower()
        self.channel_names = list(channel_names) if channel_names is not None else list(ANTNEURO_64_CHANNELS)
        self.amp_threshold_uv = amp_threshold_uv
        self.rms_z_threshold = rms_z_threshold
        self.hf_energy_ratio_threshold = hf_energy_ratio_threshold

    def load_brainvision_epochs(
        self,
        vhdr_path: str,
        event_id: Optional[Dict[str, int]] = None,
        tmin: float = 0.0,
        tmax: float = 10.0,
    ) -> Tuple[np.ndarray, List[str]]:
        """Load BrainVision trio (.vhdr/.eeg/.vmrk) via MNE and extract 10 s epochs [N, C, L]."""
        import mne  # type: ignore

        raw = mne.io.read_raw_brainvision(vhdr_path, preload=True, verbose=False)
        if abs(raw.info["sfreq"] - self.sfreq) > 1e-3:
            raw.resample(self.sfreq, verbose=False)
        raw.filter(l_freq=self.low_hz, h_freq=self.high_hz, method="fir", fir_design="firwin", verbose=False)
        if self.low_hz < self.notch_freq < self.high_hz:
            raw.notch_filter(freqs=[self.notch_freq], verbose=False)

        events, found_event_id = mne.events_from_annotations(raw, event_id=event_id, verbose=False)
        epochs = mne.Epochs(
            raw,
            events,
            event_id=found_event_id,
            tmin=tmin,
            tmax=tmax,
            baseline=None,
            preload=True,
            verbose=False,
        )
        data = epochs.get_data()[:, :, : int(round((tmax - tmin) * self.sfreq))]
        return data.astype(np.float32), list(epochs.ch_names)

    def filter_epochs(self, epochs: np.ndarray) -> np.ndarray:
        """Apply zero-phase linear-phase FIR band-pass and 50 Hz notch filtering to [N, C, L]."""
        nyq = 0.5 * self.sfreq
        low = max(self.low_hz / nyq, 1e-4)
        high = min(self.high_hz / nyq, 0.995)
        numtaps = min(401, (epochs.shape[-1] // 3) | 1)
        fir_coeff = signal.firwin(numtaps, [low, high], pass_zero=False)
        filtered = signal.filtfilt(fir_coeff, [1.0], epochs, axis=-1)

        if self.low_hz < self.notch_freq < self.high_hz:
            b_notch, a_notch = signal.iirnotch(self.notch_freq / nyq, Q=30.0)
            filtered = signal.filtfilt(b_notch, a_notch, filtered, axis=-1)
        return filtered.astype(np.float32)

    def reject_artefact_mask(self, epochs: np.ndarray) -> np.ndarray:
        """Return boolean mask of clean epochs passing amplitude, RMS, and HF-energy checks."""
        peak_amp = np.max(np.abs(epochs), axis=(1, 2))
        rms = np.sqrt(np.mean(epochs ** 2, axis=(1, 2)))
        rms_z = (rms - rms.mean()) / max(float(rms.std()), 1e-6)

        # High-frequency (>40 Hz) energy ratio to screen overt EMG bursts
        freqs = np.fft.rfftfreq(epochs.shape[-1], d=1.0 / self.sfreq)
        psd = np.abs(np.fft.rfft(epochs, axis=-1)) ** 2
        total_e = psd.sum(axis=(1, 2)) + 1e-12
        hf_e = psd[:, :, freqs >= 40.0].sum(axis=(1, 2))
        hf_ratio = hf_e / total_e

        valid = (
            (peak_amp <= self.amp_threshold_uv)
            & (rms_z <= self.rms_z_threshold)
            & (hf_ratio <= self.hf_energy_ratio_threshold)
        )
        return valid

    def select_region(self, epochs: np.ndarray, channel_names: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, List[str]]:
        """Restrict 64-channel epochs to a specific scalp lobe."""
        names = list(channel_names) if channel_names is not None else list(self.channel_names)
        if self.region == "all":
            return epochs, names[: epochs.shape[1]]
        if self.region not in LOBE_CHANNELS:
            raise ValueError(f"Unknown region '{self.region}'. Expected one of ['all'] + {list(LOBE_CHANNELS.keys())}.")
        target = set(LOBE_CHANNELS[self.region])
        indices = [i for i, ch in enumerate(names[: epochs.shape[1]]) if ch in target]
        if not indices:
            raise ValueError(f"No matching electrodes for region '{self.region}' in provided channel names.")
        return epochs[:, indices, :], [names[i] for i in indices]


class Tier2SensorConditioner:
    """Leakage-free Tier-2 sensor-space conditioning fitted strictly on training epochs.

    Steps fitted on training epochs only:
      1. Stratified stability-based channel selection via exact pairwise Pearson correlation rho_c
      2. Channel-wise Z-score standardisation (mu_c, sigma_c)
      3. 99%-cumulative-variance PCA compression along channel axis -> E_i'' in R^{C' x L}.
    """

    def __init__(
        self,
        stability_top_ratio: float = 0.8,
        pca_variance: float = 0.99,
        channel_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.stability_top_ratio = stability_top_ratio
        self.pca_variance = pca_variance
        self.channel_names = list(channel_names) if channel_names is not None else list(ANTNEURO_64_CHANNELS)

        self.stability_scores_: Optional[np.ndarray] = None
        self.selected_indices_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.pca_components_: Optional[np.ndarray] = None  # [C', C_sel]
        self.pca_mean_: Optional[np.ndarray] = None        # [C_sel]

    @staticmethod
    def compute_channel_stability(train_epochs: np.ndarray) -> np.ndarray:
        """Exact O(N*L) mean pairwise Pearson correlation rho_c across training epochs [N, C, L]."""
        n_trials, n_ch, _ = train_epochs.shape
        if n_trials < 2:
            return np.ones(n_ch, dtype=np.float32)

        scores = np.zeros(n_ch, dtype=np.float64)
        denom = float(n_trials * (n_trials - 1))
        for c in range(n_ch):
            x = train_epochs[:, c, :].astype(np.float64)
            x = x - x.mean(axis=1, keepdims=True)
            norms = np.linalg.norm(x, axis=1, keepdims=True)
            x = x / np.maximum(norms, 1e-12)
            # Exact algebraic identity: 2 * sum_{i<j} <u_i, u_j> = ||sum_i u_i||^2 - N
            sum_vec = x.sum(axis=0)
            scores[c] = (float(np.dot(sum_vec, sum_vec)) - n_trials) / denom
        return scores.astype(np.float32)

    def _select_channels_stratified(self, scores: np.ndarray, n_ch: int) -> np.ndarray:
        """Select top stability channels stratified across cortical lobes to avoid spatial bias."""
        names = self.channel_names[:n_ch]
        ch_to_idx = {name: i for i, name in enumerate(names)}
        selected: List[int] = []
        used = set()

        for lobe_chs in LOBE_CHANNELS.values():
            lobe_indices = [ch_to_idx[c] for c in lobe_chs if c in ch_to_idx]
            if not lobe_indices:
                continue
            k_keep = max(1, int(round(len(lobe_indices) * self.stability_top_ratio)))
            lobe_sorted = sorted(lobe_indices, key=lambda idx: float(scores[idx]), reverse=True)
            selected.extend(lobe_sorted[:k_keep])
            used.update(lobe_indices)

        # Handle any extra channels outside standard lobe table
        leftover = [i for i in range(n_ch) if i not in used]
        if leftover:
            k_keep = max(1, int(round(len(leftover) * self.stability_top_ratio)))
            leftover_sorted = sorted(leftover, key=lambda idx: float(scores[idx]), reverse=True)
            selected.extend(leftover_sorted[:k_keep])

        if not selected:
            k_keep = max(1, int(round(n_ch * self.stability_top_ratio)))
            selected = list(np.argsort(-scores)[:k_keep])
        return np.array(sorted(set(selected)), dtype=np.int64)

    def fit(self, train_epochs: np.ndarray) -> "Tier2SensorConditioner":
        """Fit stability selection, Z-score stats, and 99%-variance PCA strictly on train split."""
        if train_epochs.ndim != 3:
            raise ValueError(f"Expected [N, C, L] epochs, got {train_epochs.shape}")
        n_trials, n_ch, n_time = train_epochs.shape

        # 1. Stratified stability-based channel selection
        self.stability_scores_ = self.compute_channel_stability(train_epochs)
        self.selected_indices_ = self._select_channels_stratified(self.stability_scores_, n_ch)
        sel = train_epochs[:, self.selected_indices_, :]  # [N, C_sel, L]

        # 2. Training-fold channel-wise Z-score standardisation
        self.mean_ = sel.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        self.std_ = np.maximum(sel.std(axis=(0, 2), keepdims=True), 1e-6).astype(np.float32)
        normed = (sel - self.mean_) / self.std_

        # 3. Channel-axis PCA retaining 99% cumulative variance (via fast covariance eigendecomp)
        c_sel = normed.shape[1]
        flat = normed.transpose(0, 2, 1).reshape(-1, c_sel).astype(np.float64)  # [N*L, C_sel]
        self.pca_mean_ = flat.mean(axis=0).astype(np.float32)
        centered = flat - self.pca_mean_
        cov = (centered.T @ centered) / max(len(centered) - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        cumvar = np.cumsum(eigvals) / max(float(eigvals.sum()), 1e-12)
        n_comp = int(np.searchsorted(cumvar, self.pca_variance) + 1)
        n_comp = min(max(n_comp, 1), c_sel)
        self.pca_components_ = eigvecs[:, :n_comp].T.astype(np.float32)  # [C', C_sel]
        return self

    def transform(self, epochs: np.ndarray) -> np.ndarray:
        """Transform [N, C, L] epochs into leakage-free compressed [N, C', L] trajectories."""
        if self.selected_indices_ is None or self.mean_ is None or self.std_ is None or self.pca_components_ is None:
            raise RuntimeError("Tier2SensorConditioner must be fitted on training epochs before transform().")
        sel = epochs[:, self.selected_indices_, :]
        normed = (sel - self.mean_) / self.std_  # [N, C_sel, L]
        centered = normed - self.pca_mean_[None, :, None]
        # Project channels: [C', C_sel] x [N, C_sel, L] -> [N, C', L]
        reduced = np.einsum("kc,ncl->nkl", self.pca_components_, centered)
        return reduced.astype(np.float32)

    def fit_transform(self, train_epochs: np.ndarray) -> np.ndarray:
        return self.fit(train_epochs).transform(train_epochs)
