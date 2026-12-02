"""Alternating Training Procedure for BIRD.

Supports:
- Intra-subject 7:2:1 identity-disjoint training & evaluation (S1, S2, S3)
- Cross-subject Leave-One-Subject-Out (LOSO) training & evaluation
- Multi-seed replication (n = 5 seeds, reporting mean +/- std)
- Alternating Adam updates between (EEGXFormer, HybridViT, JointModule) and MINE critic D_phi
- ReduceLROnPlateau scheduler (patience 5, factor 0.5) + best val R@1 checkpointing
- All 24 vision backbones and all 6 loss ablation modes.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.brain_cmpr import (
    BrainCMPRDataset,
    DummyBrainCMPRDataset,
    EEGAugmentor,
    EEGFeatureStandardizer,
    build_bird_image_transforms,
    create_intra_subject_splits,
    create_loso_splits,
    load_brain_cmpr_metadata,
)
from losses.bird_losses import BIRDCompositeLoss
from models.bird import BIRDModel
from models.mine import MINECritic
from utils.metrics import aggregate_multi_seed_metrics, compute_eeg_retrieval_metrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def evaluate_loader(
    model: BIRDModel,
    loader: DataLoader,
    device: torch.device,
    ranks: Tuple[int, ...] = (1, 5, 10),
) -> Tuple[Dict[str, float], float]:
    model.eval()
    eeg_feats, img_feats, pids = [], [], []
    val_tri_loss = 0.0
    steps = 0

    for batch in loader:
        eeg = batch["eeg"].to(device, non_blocking=True)
        img = batch["image"].to(device, non_blocking=True)
        z_b = model.encode_eeg(eeg)
        z_v = model.encode_image(img)
        # Proxy alignment validation loss for ReduceLROnPlateau (identity-disjoint safe)
        val_tri_loss += float(torch.nn.functional.mse_loss(z_b, z_v).item())
        steps += 1
        eeg_feats.append(z_b.cpu())
        img_feats.append(z_v.cpu())
        pids.append(batch["person_id"].numpy())

    all_eeg = torch.cat(eeg_feats, dim=0)
    all_img = torch.cat(img_feats, dim=0)
    all_pids = np.concatenate(pids, axis=0)
    metrics = compute_eeg_retrieval_metrics(all_eeg, all_pids, all_img, all_pids, ranks=ranks)
    return metrics, val_tri_loss / max(steps, 1)


def run_single_seed(args: argparse.Namespace, cfg: Dict, seed: int) -> Dict[str, float]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device", "cuda") != "cpu" else "cpu")

    protocol = (args.protocol or cfg["data"]["protocol"]).lower()
    subject = args.subject or cfg["data"]["subject"]
    vision_backbone = args.vision_backbone or cfg["model"]["vision_backbone"]
    ablation = args.ablation or cfg["loss"]["ablation"]
    epochs = args.epochs or int(cfg["train"]["epochs"])
    batch_size = args.batch_size or (8 if args.dummy else int(cfg["train"]["batch_size"]))
    eeg_dim = int(cfg["data"]["eeg_feat_dim"])
    img_size = int(cfg["data"]["image_size"])
    pretrained = (not args.no_pretrained) and (not args.dummy) and bool(cfg["model"].get("pretrained", True))

    standardizer: EEGFeatureStandardizer | None = None
    if args.dummy:
        train_ds = DummyBrainCMPRDataset(num_identities=16, views_per_id=4, eeg_dim=eeg_dim, image_size=img_size, subject=subject, seed=seed)
        val_ds = DummyBrainCMPRDataset(num_identities=8, views_per_id=4, eeg_dim=eeg_dim, image_size=img_size, subject=subject, seed=seed + 100)
        test_ds = DummyBrainCMPRDataset(num_identities=8, views_per_id=5, eeg_dim=eeg_dim, image_size=img_size, subject=subject, seed=seed + 200)
        num_classes = train_ds.num_classes
    else:
        data_root = args.data_root or cfg["data"]["data_root"]
        trials = load_brain_cmpr_metadata(data_root)
        if protocol == "intra":
            ratios = tuple(cfg["data"].get("split_ratios", [0.7, 0.2, 0.1]))
            tr_trials, va_trials, te_trials = create_intra_subject_splits(trials, subject=subject, ratios=ratios, seed=seed)
        elif protocol == "loso":
            tr_trials, va_trials, te_trials = create_loso_splits(trials, held_out_subject=subject, seed=seed)
        else:
            raise ValueError(f"Unknown protocol '{protocol}'. Expected 'intra' or 'loso'.")

        # Fit EEG feature Z-score standardiser strictly on training partition (zero leakage)
        raw_train_ds = BrainCMPRDataset(tr_trials, is_train=False)
        standardizer = EEGFeatureStandardizer().fit(raw_train_ds.collect_all_eeg_features())

        eeg_aug = EEGAugmentor(
            noise_std=float(cfg["data"].get("eeg_noise_std", 0.01)),
            scale_range=tuple(cfg["data"].get("eeg_scale_range", [0.9, 1.1])),
            max_shift=int(cfg["data"].get("eeg_max_shift", 5)),
        )
        train_tf = build_bird_image_transforms(image_size=img_size, is_train=True, flip_prob=float(cfg["data"].get("img_flip_prob", 0.5)))
        eval_tf = build_bird_image_transforms(image_size=img_size, is_train=False)

        train_ds = BrainCMPRDataset(tr_trials, standardizer=standardizer, eeg_augmentor=eeg_aug, image_transform=train_tf, is_train=True)
        val_ds = BrainCMPRDataset(va_trials, standardizer=standardizer, image_transform=eval_tf, is_train=False)
        test_ds = BrainCMPRDataset(te_trials, standardizer=standardizer, image_transform=eval_tf, is_train=False)
        num_classes = train_ds.num_classes

    num_workers = 0 if args.dummy else int(cfg["data"].get("num_workers", 4))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=len(train_ds) >= batch_size)
    val_loader = DataLoader(val_ds, batch_size=int(cfg["eval"].get("batch_size", 64)), shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=int(cfg["eval"].get("batch_size", 64)), shuffle=False, num_workers=num_workers)

    embed_dim = int(cfg["model"]["embed_dim"])
    model = BIRDModel(
        num_classes=num_classes,
        eeg_feat_dim=eeg_dim,
        embed_dim=embed_dim,
        eeg_hidden_dim=int(cfg["model"].get("eeg_hidden_dim", 256)),
        eeg_dropout=float(cfg["model"].get("eeg_dropout", 0.3)),
        eeg_mha_heads=int(cfg["model"].get("eeg_mha_heads", 8)),
        joint_num_heads=int(cfg["model"].get("joint_num_heads", 8)),
        vision_backbone=vision_backbone,
        use_timm_maxvit=bool(cfg["model"].get("use_timm_maxvit", False)),
        pretrained=pretrained,
    ).to(device)

    mine_critic = MINECritic(
        embed_dim=embed_dim,
        hidden_dim=int(cfg["model"].get("mine_hidden_dim", 128)),
    ).to(device)

    criterion = BIRDCompositeLoss(
        lambda_id=float(cfg["loss"]["lambda_id"]),
        lambda_tri_init=float(cfg["loss"]["lambda_tri_init"]),
        lambda_tri_step=float(cfg["loss"]["lambda_tri_step"]),
        lambda_tri_max=float(cfg["loss"]["lambda_tri_max"]),
        lambda_con=float(cfg["loss"]["lambda_con"]),
        lambda_mi=float(cfg["loss"]["lambda_mi"]),
        margin=float(cfg["loss"]["margin"]),
        ablation=ablation,
    )

    lr = args.lr or float(cfg["train"]["lr"])
    mine_lr = float(cfg["train"].get("mine_lr", lr))
    wd = float(cfg["train"].get("weight_decay", 1e-5))

    enc_optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    mine_optimizer = torch.optim.Adam(mine_critic.parameters(), lr=mine_lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        enc_optimizer,
        mode="min",
        factor=float(cfg["train"].get("scheduler_factor", 0.5)),
        patience=int(cfg["train"].get("scheduler_patience", 5)),
    )

    seed_dir = os.path.join(args.output_dir, f"seed_{seed}")
    os.makedirs(seed_dir, exist_ok=True)
    best_val_r1 = -1.0
    no_improve = 0
    early_stop_patience = int(cfg["train"].get("early_stop_patience", 12))
    ranks = tuple(cfg["eval"].get("ranks", [1, 5, 10]))

    for epoch in range(1, epochs + 1):
        model.train()
        mine_critic.train()
        use_mine = criterion.active_weights(epoch)["mi"] > 0.0

        for batch in tqdm(train_loader, desc=f"[Seed {seed}] Epoch {epoch}/{epochs}", leave=False):
            eeg = batch["eeg"].to(device, non_blocking=True)
            img = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            # Step 1: Update encoders + joint module + classifier with MINE critic phi fixed
            mine_critic.requires_grad_(False)
            enc_optimizer.zero_grad()
            out = model(eeg, img)
            losses = criterion(
                z_b=out["z_b"],
                z_v=out["z_v"],
                logits=out["logits"],
                labels=labels,
                epoch=epoch,
                mine_critic=mine_critic if use_mine else None,
            )
            losses["total"].backward()
            enc_optimizer.step()

            # Step 2: Detach embeddings and update MINE critic phi to maximise I_hat_phi
            if use_mine:
                mine_critic.requires_grad_(True)
                mine_optimizer.zero_grad()
                mi_loss = -mine_critic.estimate_mi(out["z_b"].detach(), out["z_v"].detach())
                mi_loss.backward()
                mine_optimizer.step()

        val_metrics, val_loss = evaluate_loader(model, val_loader, device, ranks=ranks)
        scheduler.step(val_loss)
        print(
            f"[Seed {seed} | Ep {epoch:02d}/{epochs:02d}] val_loss={val_loss:.4f} "
            f"val_R@1={val_metrics['R@1']:.2f}% val_R@10={val_metrics['R@10']:.2f}% val_mAP={val_metrics['mAP']:.2f}%"
        )

        if val_metrics["R@1"] > best_val_r1:
            best_val_r1 = val_metrics["R@1"]
            no_improve = 0
            torch.save(
                {
                    "seed": seed,
                    "epoch": epoch,
                    "num_classes": num_classes,
                    "vision_backbone": vision_backbone,
                    "model_state_dict": model.state_dict(),
                    "standardizer": standardizer.state_dict() if standardizer is not None else None,
                    "config": cfg,
                },
                os.path.join(seed_dir, "best.pt"),
            )
        else:
            no_improve += 1
            if no_improve >= early_stop_patience:
                print(f"[Seed {seed}] Early stopping at epoch {epoch}.")
                break

    best_ckpt = torch.load(os.path.join(seed_dir, "best.pt"), map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_metrics, _ = evaluate_loader(model, test_loader, device, ranks=ranks)
    print(
        f"[Seed {seed} TEST] R@1={test_metrics['R@1']:.2f}% "
        f"R@5={test_metrics['R@5']:.2f}% R@10={test_metrics['R@10']:.2f}% mAP={test_metrics['mAP']:.2f}%"
    )
    return test_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BIRD Brain-Initiated Person Re-Identification")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--protocol", type=str, default=None, choices=["intra", "loso"])
    parser.add_argument("--subject", type=str, default=None, help="S1 | S2 | S3")
    parser.add_argument("--vision_backbone", type=str, default=None)
    parser.add_argument("--ablation", type=str, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--output_dir", type=str, default="outputs/bird")
    parser.add_argument("--dummy", action="store_true", help="Zero-data synthetic smoke training")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seeds = args.seeds or ([42] if args.dummy else list(cfg.get("seeds", [42, 43, 44, 45, 46])))

    all_results: List[Dict[str, float]] = []
    for seed in seeds:
        all_results.append(run_single_seed(args, cfg, seed))

    summary = aggregate_multi_seed_metrics(all_results)
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "summary_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"per_seed": all_results, "summary": summary}, f, indent=2)

    print("\n=== BIRD Multi-Seed Summary ===")
    for k, v in summary.items():
        print(f"  {k:<5s}: {v['mean']:.2f} +/- {v['std']:.2f}%")


if __name__ == "__main__":
    main()
