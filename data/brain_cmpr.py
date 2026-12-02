"""Brain-CMPR dataset interface, leakage-free splits, and dual-modality augmentations.

Data protocols:
- Strict 7:2:1 identity-disjoint intra-subject splits (S1, S2, S3 independently)
- Strict Leave-One-Subject-Out (LOSO) cross-subject splits (2 train subjects -> 1 held-out)
- Training-fold-only EEG feature Z-score standardisation
- Stochastic EEG augmentation A_b: Gaussian noise N(0, 0.01^2), scaling [0.9, 1.1],
  temporal shift <= 5 samples (disabled during validation/test)
- ImageNet-normalised 224x224 pedestrian image augmentation A_v: 50% horizontal flip,
  colour jitter, mild affine transforms (disabled during validation/test).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


@dataclass
class BrainCMPRTrial:
    """Single paired visually evoked EEG trial and pedestrian stimulus image."""

    trial_id: str
    subject: str
    person_id: int
    image_path: str
    eeg_feature_path: Optional[str] = None
    eeg_index: Optional[int] = None
    raw_eeg_path: Optional[str] = None


def load_brain_cmpr_metadata(data_root: str, metadata_file: str = "metadata.json") -> List[BrainCMPRTrial]:
    """Load Brain-CMPR trial metadata manifest from disk."""
    meta_path = os.path.join(data_root, metadata_file)
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(
            f"Brain-CMPR metadata not found at '{meta_path}'. See data/README.md for expected JSON schema."
        )
    with open(meta_path, "r", encoding="utf-8") as f:
        items = json.load(f)

    trials: List[BrainCMPRTrial] = []
    for idx, item in enumerate(items):
        img_rel = str(item["image_path"])
        img_path = img_rel if os.path.isabs(img_rel) else os.path.join(data_root, img_rel)

        feat_rel = item.get("eeg_feature_path")
        feat_path = None
        if feat_rel:
            feat_path = str(feat_rel) if os.path.isabs(str(feat_rel)) else os.path.join(data_root, str(feat_rel))

        raw_rel = item.get("raw_eeg_path")
        raw_path = None
        if raw_rel:
            raw_path = str(raw_rel) if os.path.isabs(str(raw_rel)) else os.path.join(data_root, str(raw_rel))

        trials.append(
            BrainCMPRTrial(
                trial_id=str(item.get("trial_id", f"trial_{idx:05d}")),
                subject=str(item["subject"]),
                person_id=int(item["person_id"]),
                image_path=img_path,
                eeg_feature_path=feat_path,
                eeg_index=item.get("eeg_index"),
                raw_eeg_path=raw_path,
            )
        )
    return trials


def create_intra_subject_splits(
    trials: Sequence[BrainCMPRTrial],
    subject: str,
    ratios: Tuple[float, float, float] = (0.7, 0.2, 0.1),
    seed: int = 42,
) -> Tuple[List[BrainCMPRTrial], List[BrainCMPRTrial], List[BrainCMPRTrial]]:
    """Create strict identity-disjoint 7:2:1 train/val/test partitions for one participant."""
    subj_trials = [t for t in trials if t.subject == subject]
    unique_ids = sorted({t.person_id for t in subj_trials})
    rng = np.random.default_rng(seed)
    perm_ids = list(rng.permutation(unique_ids))

    n_ids = len(perm_ids)
    n_train = max(1, int(round(n_ids * ratios[0])))
    n_val = max(1, int(round(n_ids * ratios[1])))
    if n_train + n_val >= n_ids:
        n_val = max(1, (n_ids - n_train) // 2)

    train_ids = set(perm_ids[:n_train])
    val_ids = set(perm_ids[n_train : n_train + n_val])
    test_ids = set(perm_ids[n_train + n_val :])

    train_split = [t for t in subj_trials if t.person_id in train_ids]
    val_split = [t for t in subj_trials if t.person_id in val_ids]
    test_split = [t for t in subj_trials if t.person_id in test_ids]
    return train_split, val_split, test_split


def create_loso_splits(
    trials: Sequence[BrainCMPRTrial],
    held_out_subject: str,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[BrainCMPRTrial], List[BrainCMPRTrial], List[BrainCMPRTrial]]:
    """Create Leave-One-Subject-Out (LOSO) splits with zero held-out subject leakage.

    Training + validation partitions use strictly S \\ {held_out_subject}, while
    testing evaluates zero-shot on the entire held-out participant over the shared
    five-image-per-identity gallery.
    """
    train_pool = [t for t in trials if t.subject != held_out_subject]
    test_split = [t for t in trials if t.subject == held_out_subject]

    unique_ids = sorted({t.person_id for t in train_pool})
    rng = np.random.default_rng(seed)
    perm_ids = list(rng.permutation(unique_ids))
    n_val = max(1, int(round(len(perm_ids) * val_ratio)))
    val_ids = set(perm_ids[:n_val])

    train_split = [t for t in train_pool if t.person_id not in val_ids]
    val_split = [t for t in train_pool if t.person_id in val_ids]
    return train_split, val_split, test_split


class EEGFeatureStandardizer:
    """Training-only per-dimension Z-score standardiser: x_std = (x - mu) / sigma."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(self, features: np.ndarray) -> "EEGFeatureStandardizer":
        arr = np.asarray(features, dtype=np.float32)
        self.mean = arr.mean(axis=0)
        self.std = np.maximum(arr.std(axis=0), self.eps)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            return x.astype(np.float32)
        return ((x - self.mean) / self.std).astype(np.float32)

    def state_dict(self) -> Dict[str, Optional[np.ndarray]]:
        return {"mean": self.mean, "std": self.std}

    def load_state_dict(self, state: Dict[str, Optional[np.ndarray]]) -> None:
        self.mean = state.get("mean")
        self.std = state.get("std")


class EEGAugmentor:
    """Stochastic EEG augmentation A_b (Gaussian noise, random scaling, temporal shift)."""

    def __init__(
        self,
        noise_std: float = 0.01,
        scale_range: Tuple[float, float] = (0.9, 1.1),
        max_shift: int = 5,
    ) -> None:
        self.noise_std = noise_std
        self.scale_range = scale_range
        self.max_shift = max_shift

    def __call__(self, x: np.ndarray) -> np.ndarray:
        out = x.astype(np.float32).copy()
        # 1. Additive Gaussian noise N(0, 0.01^2)
        if self.noise_std > 0:
            out = out + np.random.normal(0.0, self.noise_std, size=out.shape).astype(np.float32)
        # 2. Random amplitude scaling in [0.9, 1.1]
        scale = np.random.uniform(self.scale_range[0], self.scale_range[1])
        out = out * np.float32(scale)
        # 3. Mild temporal/feature shift <= 5 samples
        if self.max_shift > 0:
            shift = int(np.random.randint(-self.max_shift, self.max_shift + 1))
            if shift != 0:
                out = np.roll(out, shift=shift, axis=-1)
        return out


def build_bird_image_transforms(
    image_size: int = 224,
    is_train: bool = True,
    flip_prob: float = 0.5,
) -> transforms.Compose:
    """ImageNet-normalised 224x224 pedestrian image augmentation pipeline A_v."""
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip(p=flip_prob),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05), shear=5),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class BrainCMPRDataset(Dataset):
    """Paired (Stage-1 EEG descriptor, pedestrian RGB image, identity label) dataset."""

    def __init__(
        self,
        trials: Sequence[BrainCMPRTrial],
        standardizer: Optional[EEGFeatureStandardizer] = None,
        eeg_augmentor: Optional[EEGAugmentor] = None,
        image_transform: Optional[transforms.Compose] = None,
        id_to_label: Optional[Dict[int, int]] = None,
        is_train: bool = True,
    ) -> None:
        self.trials = list(trials)
        self.standardizer = standardizer
        self.eeg_augmentor = eeg_augmentor if is_train else None
        self.image_transform = image_transform or build_bird_image_transforms(is_train=is_train)

        if id_to_label is None:
            unique_ids = sorted({t.person_id for t in self.trials})
            self.id_to_label = {pid: idx for idx, pid in enumerate(unique_ids)}
        else:
            self.id_to_label = dict(id_to_label)
        self.num_classes = len(self.id_to_label)

        # Cache memory-mapped feature arrays by path so repeated reads incur zero I/O overhead
        self._memmap_cache: Dict[str, np.ndarray] = {}

    def _load_eeg_vector(self, trial: BrainCMPRTrial) -> np.ndarray:
        if not trial.eeg_feature_path:
            raise ValueError(f"Trial '{trial.trial_id}' is missing `eeg_feature_path`. Run Stage-1 extraction first.")
        path = trial.eeg_feature_path
        if trial.eeg_index is not None:
            if path not in self._memmap_cache:
                self._memmap_cache[path] = np.load(path, mmap_mode="r")
            vec = np.array(self._memmap_cache[path][int(trial.eeg_index)], dtype=np.float32)
        else:
            vec = np.load(path).astype(np.float32)
        return vec.reshape(-1)

    def collect_all_eeg_features(self) -> np.ndarray:
        """Load all EEG descriptors in this split (used to fit training-only standardizer)."""
        return np.stack([self._load_eeg_vector(t) for t in self.trials], axis=0)

    def __len__(self) -> int:
        return len(self.trials)

    def __getitem__(self, index: int) -> Dict[str, object]:
        trial = self.trials[index]
        eeg = self._load_eeg_vector(trial)
        if self.standardizer is not None:
            eeg = self.standardizer.transform(eeg)
        if self.eeg_augmentor is not None:
            eeg = self.eeg_augmentor(eeg)

        img = Image.open(trial.image_path).convert("RGB")
        img_tensor = self.image_transform(img)

        return {
            "eeg": torch.from_numpy(eeg).float(),
            "image": img_tensor,
            "label": self.id_to_label.get(trial.person_id, -1),
            "person_id": trial.person_id,
            "subject": trial.subject,
            "trial_id": trial.trial_id,
        }


class DummyBrainCMPRDataset(Dataset):
    """Zero-data synthetic Brain-CMPR dataset (5 views per pedestrian identity)."""

    def __init__(
        self,
        num_identities: int = 16,
        views_per_id: int = 5,
        eeg_dim: int = 768,
        image_size: int = 224,
        subject: str = "S1",
        seed: int = 42,
    ) -> None:
        self.num_classes = num_identities
        self.views_per_id = views_per_id
        self.eeg_dim = eeg_dim
        self.image_size = image_size
        self.subject = subject
        self.num_samples = num_identities * views_per_id

        rng = np.random.default_rng(seed)
        # Identity prototypes so synthetic EEG and image modalities share learnable structure
        self.id_prototypes = rng.normal(0.0, 1.0, size=(num_identities, eeg_dim)).astype(np.float32)
        self.rng_seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> Dict[str, object]:
        pid = index // self.views_per_id
        gen = torch.Generator().manual_seed(self.rng_seed * 100 + index)
        eeg = torch.from_numpy(self.id_prototypes[pid]) + 0.25 * torch.randn(self.eeg_dim, generator=gen)
        img = torch.randn(3, self.image_size, self.image_size, generator=gen)
        return {
            "eeg": eeg.float(),
            "image": img,
            "label": pid,
            "person_id": pid,
            "subject": self.subject,
            "trial_id": f"{self.subject}_{index:05d}",
        }
