# BIRD / Brain-CMPR Data Interface Specification

No real EEG recordings or pedestrian images are included in this repository (Brain-CMPR is governed by Swansea University Research Ethics Approval ID `3 2026 15592 15844` and UK GDPR).

## Benchmark Summary

| Subset | Viewing Mode | Pedestrian IDs | Pairs / Subject | Total Trials (S1–S3) | 7:2:1 Test IDs |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `cuhk_pedes_eeg` | Inner Speech (IS) | 210 | 1,050 | 3,150 | 21 (~105 imgs) |
| `rstpreid_eeg` | Passive Viewing (PV) | 201 | 1,005 | 3,015 | ~20 (~100 imgs) |
| `icfg_pedes_eeg` | Inner Speech (IS) | 201 | 1,005 | 3,015 | ~20 (~100 imgs) |

## Expected Directory Layout

```text
<data_root>/                      # e.g., Brain-CMPR/CUHK-PEDES-EEG/
├── metadata.json                 # Trial manifest linking subject, person_id, image, and EEG
├── images/                       # Pedestrian stimulus photographs (min >= 128x128 RGB)
│   └── <person_id>/<img_name>.jpg
├── raw_eeg/                      # Optional: raw BrainVision (.vhdr, .eeg, .vmrk) or epoched .npy
│   ├── S1/
│   ├── S2/
│   └── S3/
└── stage1_features/              # Pre-extracted Stage-1 Xformer/STFT/CWT/DWT vectors (.npy/.dat)
    ├── S1_xformer.npy            # Shape [N_trials, 768] float32 (or per-trial .npy files)
    ├── S2_xformer.npy
    └── S3_xformer.npy
```

## Metadata JSON Schema (`metadata.json`)

```json
[
  {
    "trial_id": "S1_00001",
    "subject": "S1",
    "person_id": 12,
    "image_path": "images/0012/0012_01.jpg",
    "eeg_feature_path": "stage1_features/S1_xformer.npy",
    "eeg_index": 0,
    "raw_eeg_path": "raw_eeg/S1/trial_00001.npy"
  }
]
```
Notes:
- Either `eeg_feature_path` + `eeg_index` (indexed row inside a subject `.npy` / memory-mapped `.dat` matrix) **or** a per-trial `.npy` path (`eeg_index: null`) is supported seamlessly.
- All normalisation parameters (Tier-2 stability channel selection, Z-score $\mu_c, \sigma_c$, 99% PCA, and Stage-2 feature standardisation $\mu, \sigma$) are fitted **strictly on the training partition** of every Intra-subject or LOSO fold to eliminate data leakage.

## Zero-Data Dry Run

Pass `--dummy` to `train.py` or `eval.py` to test the full BIRD alternating training loop (including `HybridViT`, `EEGXFormer`, Joint Attention, and MINE critic) with synthetic in-memory EEG–image pairs.
