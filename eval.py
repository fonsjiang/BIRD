"""Standalone test-time evaluation script for BIRD (inference-only dual encoders)."""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data.brain_cmpr import (
    BrainCMPRDataset,
    DummyBrainCMPRDataset,
    EEGFeatureStandardizer,
    build_bird_image_transforms,
    create_intra_subject_splits,
    create_loso_splits,
    load_brain_cmpr_metadata,
)
from models.bird import BIRDModel
from utils.metrics import compute_eeg_retrieval_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained BIRD checkpoint (inference-only dual encoders)")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--protocol", type=str, default=None, choices=["intra", "loso"])
    parser.add_argument("--subject", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_results", type=str, default=None)
    parser.add_argument("--dummy", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device", "cuda") != "cpu" else "cpu")

    ckpt = torch.load(args.checkpoint, map_location="cpu") if args.checkpoint and os.path.isfile(args.checkpoint) else None
    num_classes = int(ckpt.get("num_classes", 16)) if ckpt else 16
    vision_backbone = ckpt.get("vision_backbone", cfg["model"]["vision_backbone"]) if ckpt else cfg["model"]["vision_backbone"]

    model = BIRDModel(
        num_classes=num_classes,
        eeg_feat_dim=int(cfg["data"]["eeg_feat_dim"]),
        embed_dim=int(cfg["model"]["embed_dim"]),
        eeg_hidden_dim=int(cfg["model"].get("eeg_hidden_dim", 256)),
        eeg_dropout=float(cfg["model"].get("eeg_dropout", 0.3)),
        eeg_mha_heads=int(cfg["model"].get("eeg_mha_heads", 8)),
        joint_num_heads=int(cfg["model"].get("joint_num_heads", 8)),
        vision_backbone=vision_backbone,
        use_timm_maxvit=bool(cfg["model"].get("use_timm_maxvit", False)),
        pretrained=False,
    ).to(device)
    if ckpt is not None:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    if args.dummy:
        test_ds = DummyBrainCMPRDataset(
            num_identities=8,
            views_per_id=5,
            eeg_dim=int(cfg["data"]["eeg_feat_dim"]),
            image_size=int(cfg["data"]["image_size"]),
            seed=args.seed,
        )
    else:
        data_root = args.data_root or cfg["data"]["data_root"]
        protocol = (args.protocol or cfg["data"]["protocol"]).lower()
        subject = args.subject or cfg["data"]["subject"]
        trials = load_brain_cmpr_metadata(data_root)
        if protocol == "intra":
            ratios = tuple(cfg["data"].get("split_ratios", [0.7, 0.2, 0.1]))
            _, _, test_trials = create_intra_subject_splits(trials, subject=subject, ratios=ratios, seed=args.seed)
        else:
            _, _, test_trials = create_loso_splits(trials, held_out_subject=subject, seed=args.seed)

        std = EEGFeatureStandardizer()
        if ckpt is not None and ckpt.get("standardizer") is not None:
            std.load_state_dict(ckpt["standardizer"])
        eval_tf = build_bird_image_transforms(image_size=int(cfg["data"]["image_size"]), is_train=False)
        test_ds = BrainCMPRDataset(test_trials, standardizer=std, image_transform=eval_tf, is_train=False)

    loader = DataLoader(test_ds, batch_size=int(cfg["eval"].get("batch_size", 64)), shuffle=False)
    eeg_feats, img_feats, pids = [], [], []
    with torch.no_grad():
        for batch in loader:
            eeg_feats.append(model.encode_eeg(batch["eeg"].to(device)).cpu())
            img_feats.append(model.encode_image(batch["image"].to(device)).cpu())
            pids.append(batch["person_id"].numpy())

    ranks = tuple(cfg["eval"].get("ranks", [1, 5, 10]))
    metrics = compute_eeg_retrieval_metrics(
        torch.cat(eeg_feats, dim=0),
        np.concatenate(pids, axis=0),
        torch.cat(img_feats, dim=0),
        np.concatenate(pids, axis=0),
        ranks=ranks,
    )
    print("BIRD Evaluation Results:")
    for k in ranks:
        print(f"  Rank@{k:<2d}: {metrics[f'R@{k}']:.2f}%")
    print(f"  mAP    : {metrics['mAP']:.2f}%")

    if args.save_results:
        os.makedirs(os.path.dirname(args.save_results) or ".", exist_ok=True)
        with open(args.save_results, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
