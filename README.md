# 🧠 BIRD: Brain-Initiated Person Re-identification

<p align="center">
  <a href="https://arxiv.org/abs/2418.00096"> <img alt="arXiv" src="https://img.shields.io/badge/arXiv-2408.00096-b31b1b"> </a>
  <a href="https://www.apache.org/licenses/LICENSE-2.0"> <img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-blue.svg"> </a>
  <a href="https://github.com/EEG-FGBIO/BIRD/issues"> <img alt="Issues" src="https://img.shields.io/github/issues/EEG-FGBIO/BIRD"> </a>
  <a href="https://github.com/EEG-FGBIO/BIRD/stargazers"> <img alt="Stars" src="https://img.shields.io/github/stars/EEG-FGBIO/BIRD?style=social"> </a>
</p>

<p align="center">
  <img src="EEG_person_ReID.png" width="90%">
</p>

---

## 📃 Overview

**BIRD** (Brain-Initiated Person Re-ID) is an open-source PyTorch framework and benchmark interface for EEG-based fine-grained cross-modal person re-identification. Unlike traditional visual or text-based Re-ID methods, BIRD enables **privacy-preserving** retrieval using non-invasive brain signals (EEG), aligning them with pedestrian images through dual-stream contrastive learning, epoch-annealed triplet ranking, bidirectional cross-modal joint learning, and **Mutual Information Neural Estimation (MINE)** regularisation.

<p align="center">
  <img src="BIRD.png" width="90%">
</p>

> ✨ Our [preprint paper](https://arxiv.org/abs/2408.00196) demonstrates that visually evoked brain signals preserve fine-grained identity-relevant structure, opening a novel direction for **neural decoding and person Re-ID**.

---

## 🌟 Release Status

* [x] 📊 **Three benchmark interfaces**: CUHK-PEDES-EEG, RSTPReid-EEG, ICFG-PEDES-EEG (Brain-CMPR: 64-ch ANTNeuro 10–20 @ 500 Hz, 10 s epochs)
* [x] 🧐 **BIRD Codebase**: Two-tier leakage-free EEG conditioning, Stage-1 `Xformer`/`STFT`/`CWT`/`DWT` front-ends, `EEGXFormer`, 11-layer `HybridViT` (+ 24-backbone vision registry), Joint Attention, and alternating MINE optimisation
* [x] 📊 **Neurophysiological Analysis Tools**: Voxel-wise cortical stability ($\rho_v$), 8-band 68-ROI Desikan–Killiany PLI connectome, and band-resolved scalp topographies
* [x] ⚖️ **Evaluation Metrics**: Multi-positive Rank@1/5/10, mAP, 5-seed Macro-Avg (`mean +/- std`), paired $t$-tests, Intra-subject (7:2:1) & LOSO protocols
* [x] 🌎 Full documentation and reproducible training/evaluation scripts

---

## 📈 Key Features

* 🎧 Leakage-free two-tier EEG conditioning (1–100 Hz / 7 sub-bands FIR, 50 Hz notch, training-fold stability selection $\rho_c$, Z-score, 99% PCA) + 4-layer / 8-head Stage-1 `Xformer`
* 🪤 Attention-enhanced brain encoder (`EEGXFormer`: `768 -> 256 -> 512 -> MHA -> 512`)
* 📊 11-layer MaxViT-inspired `HybridViT` visual encoder (`MBConv-SE + BSA + GSA`) and full 24-backbone vision registry
* 🧰 Alternating **MINE** mutual information regularisation ($\mathcal{L}_{\mathrm{BIRD}} = 0.4\mathcal{L}_{\mathrm{id}} + \lambda_{\mathrm{tri}}(e)\mathcal{L}_{\mathrm{tri}} + 0.1\mathcal{L}_{\mathrm{con}} + 0.1\mathcal{R}_{\mathrm{MI}}$)
* 🧠 Fine-grained intra-subject and zero-shot leave-one-subject-out (LOSO) EEG-to-image person retrieval

---

## 📁 Project Structure

```text
BIRD/
├── analysis/
│   ├── __init__.py
│   └── neural_analysis.py        # Cortical stability rho_v, 68-ROI Desikan-Killiany PLI, topomaps
├── configs/
│   └── default.yaml              # Complete preprocessing, model, MINE, and split settings
├── data/
│   ├── README.md                 # Brain-CMPR folder layout, BrainVision & Stage-1 .npy schemas
│   ├── __init__.py
│   └── brain_cmpr.py             # Intra-subject (7:2:1 ID-disjoint), LOSO, augmentations & Dummy
├── losses/
│   ├── __init__.py
│   └── bird_losses.py            # Identity CE, Triplet (m=0.5, annealed), Contrastive, MINE loss
├── models/
│   ├── __init__.py
│   ├── bird.py                   # Full dual-stream BIRD model with test-time inference API
│   ├── eeg_xformer.py            # 4-stage EEGXFormer brain encoder (768 -> 512)
│   ├── hybrid_vit.py             # Standalone MaxViT-inspired HybridViT (MBConv-SE + BSA + GSA)
│   ├── joint_module.py           # Training-only 2-token self + bidirectional cross-attention
│   ├── mine.py                   # 2-layer 128-h ReLU Donsker-Varadhan MINE critic D_phi
│   └── vision_registry.py        # Registry of 24 vision encoders (ViTs, CNNs, ConvNeXt, HybridViT)
├── preprocessing/
│   ├── __init__.py
│   ├── eeg_pipeline.py           # Tier-1 (FIR/notch/artefact/lobe/band) & Tier-2 (stability/PCA)
│   └── stage1_frontends.py       # Xformer (4L/8H), STFT, CWT, DWT Stage-1 extractors
├── utils/
│   ├── __init__.py
│   └── metrics.py                # Multi-positive Rank@1/5/10, mAP, 5-seed Macro-Avg & t-test
├── train.py                      # Alternating encoder/MINE training (Intra-subject & LOSO)
├── eval.py                       # Multi-seed intra-subject / LOSO evaluation
└── requirements.txt
```

---

## 🛠️ Installation

```bash
git clone https://github.com/fonsjiang/BIRD.git
cd BIRD
pip install -r requirements.txt
```

---

## 📂 Data Interface

No raw EEG recordings or pedestrian photographs are bundled. See [`data/README.md`](data/README.md) for the expected Brain-CMPR directory layout, `metadata.json` schema, and BrainVision / `.npy` formats. Pass `--dummy` to `train.py` or `eval.py` for zero-data synthetic testing.

---

## 🚀 Quick Start

### 1. Stage-1 Offline EEG Conditioning & `Xformer` Feature Extraction
```bash
python -m preprocessing.stage1_frontends \
  --data_root /path/to/Brain-CMPR/CUHK-PEDES-EEG \
  --subject S1 \
  --frontend xformer \
  --band full \
  --region all \
  --output_dir outputs/stage1_features
```

### 2. Train BIRD (Intra-Subject 7:2:1 ID-Disjoint or LOSO, 5 Seeds)
```bash
# Intra-subject across 5 seeds
python train.py \
  --config configs/default.yaml \
  --dataset cuhk_pedes_eeg \
  --data_root /path/to/Brain-CMPR/CUHK-PEDES-EEG \
  --protocol intra \
  --subject S1 \
  --seeds 42 43 44 45 46 \
  --output_dir outputs/bird_cuhk_s1

# Cross-subject Leave-One-Subject-Out (held-out S1)
python train.py \
  --config configs/default.yaml \
  --dataset cuhk_pedes_eeg \
  --data_root /path/to/Brain-CMPR/CUHK-PEDES-EEG \
  --protocol loso \
  --subject S1 \
  --seeds 42 43 44 45 46 \
  --output_dir outputs/bird_cuhk_loso_s1
```

### 3. Loss Ablations & Vision Backbone Screening
```bash
# Ablations: full | identity_only | wo_identity | wo_triplet | wo_contrastive | wo_mine
python train.py --ablation wo_mine --dummy --epochs 2

# Any of the 24 vision backbones (e.g., hybrid_vit, resnet18, convnext_base, vit_b_16)
python train.py --vision_backbone convnext_base --dummy --epochs 2
```

---

## ⚙️ Default Hyperparameters

| Parameter | Value |
| :--- | :--- |
| Stage-1 EEG Front-End | 4-layer, 8-head `Xformer` ($d_e = 768$) |
| Brain / Visual Encoders | `EEGXFormer` ($768 \to 512$) / 11-layer `HybridViT` (30M, BSA+GSA) |
| Shared Embedding / Joint Dim | `512` ($\ell_2$-normalised) / `1024` (training-only classifier) |
| Loss Weights | $\lambda_{\mathrm{id}}=0.4$, $\lambda_{\mathrm{tri}}(e)=\min(0.5, 0.01e)$, $\lambda_{\mathrm{con}}=0.1$, $\lambda_{\mathrm{MI}}=0.1$ |
| Triplet & Contrastive Margin | `m = 0.5` |
| MINE Critic ($D_\phi$) | 2-layer MLP (`128` hidden units, ReLU) |
| Optimiser & Scheduler | Adam (`lr = 1e-4` enc. & MINE), `ReduceLROnPlateau` (`factor=0.5, patience=5`) |
| Batch Size / Epochs / Seeds | `32` / `50` / `5` seeds |
| Split Protocols | 7:2:1 ID-disjoint Intra-subject & Leave-One-Subject-Out (LOSO) |

---

## 📹 Quantitative analysis of different brain regions

<p align="center">
  <img src="Results.png" width="90%">
</p>

---

## 📹 Qualitative results on the Brain-CMPR benchmark

<p align="center">
  <img src="Retrieval.png" width="90%">
</p>

---

## 🧳 Topographical maps of EEG voltage

<p align="center">
  <img src="Regions.png" width="90%">
</p>

---

## 🚀 Highlights from Our Paper

* 🔎 **First EEG-based fine-grained Re-ID system**
* 🔄 **Contrastive cross-modal training** for EEG-visual alignment
* 📊 Comprehensive **neuroscience analysis**: connectivity, rhythm decoding, linguistic activation
* 🧰 Benchmark: 3 EEG datasets, 1000+ samples each, 64-channel EEG
* 🤝 Cross-modal person retrieval via brain signals, including zero-shot LOSO evaluation

---

## 📖 Paper

If you use this repository or datasets, please cite:

```bibtex
@unpublished{jiang2026bird,
  title={{BIRD}: Brain-Initiated Person Re-identification},
  author={Jiang, Fanzhi and Yang, Su and Zhang, Jiaxiang and Jones, Mark W. and Xie, Xianghua and Niu, Xuan},
  note={Manuscript under review},
  year={2026}
}
```

---

## 📢 Stay Updated

* ✨ [Project Page](https://github.com/fonsjiang/BIRD/)
* 📲 [Twitter Updates](https://twitter.com/BIRD/)
* 🌐 [Lab Website](http://xxxxx.ac.uk)

Feel free to open an issue or discussion if you have questions.

---

## 🌟 Acknowledgments

Thanks to all collaborators and participants who contributed to EEG data collection and system development. This work was supported by the Engineering and Physical Sciences Research Council (EPSRC) of UK Research and Innovation (UKRI) through the Doctoral Training Partnerships (DTP).
