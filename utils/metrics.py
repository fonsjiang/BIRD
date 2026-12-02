"""Multi-positive EEG-to-image retrieval metrics and 5-seed statistical reporting.

Provides:
- Identity-disjoint multi-positive Rank@1, Rank@5, Rank@10, and mAP (%)
- Multi-seed mean +/- std aggregation across n = 5 independent seeds
- Paired two-sided t-test helper (p < 0.05 verification).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats


def compute_eeg_retrieval_metrics(
    eeg_feats: torch.Tensor,
    eeg_pids: Sequence[int] | np.ndarray,
    img_feats: torch.Tensor,
    img_pids: Sequence[int] | np.ndarray,
    ranks: Iterable[int] = (1, 5, 10),
) -> Dict[str, float]:
    """Compute multi-positive identity-level EEG->Image retrieval metrics (%)."""
    q = F.normalize(eeg_feats.float(), p=2, dim=-1)
    g = F.normalize(img_feats.float(), p=2, dim=-1)
    sim = (q @ g.t()).cpu().numpy()

    q_ids = np.asarray(eeg_pids, dtype=np.int64)
    g_ids = np.asarray(img_pids, dtype=np.int64)

    order = np.argsort(-sim, axis=1)
    matches = (g_ids[order] == q_ids[:, None]).astype(np.int32)
    valid = matches.sum(axis=1) > 0
    if not np.any(valid):
        out = {f"R@{k}": 0.0 for k in ranks}
        out["mAP"] = 0.0
        return out

    matches = matches[valid]
    num_gallery = matches.shape[1]

    metrics: Dict[str, float] = {}
    for k in ranks:
        k_eff = min(int(k), num_gallery)
        metrics[f"R@{k}"] = float((matches[:, :k_eff].sum(axis=1) > 0).mean() * 100.0)

    rank_pos = np.arange(1, num_gallery + 1, dtype=np.float64)
    aps = []
    for row in matches:
        cum = np.cumsum(row)
        prec = cum / rank_pos
        aps.append(float((prec * row).sum() / max(int(row.sum()), 1)))
    metrics["mAP"] = float(np.mean(aps) * 100.0)
    return metrics


def aggregate_multi_seed_metrics(seed_results: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Aggregate n = 5 seed metrics into mean and sample std."""
    if not seed_results:
        return {}
    keys = list(seed_results[0].keys())
    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = np.array([r[k] for r in seed_results], dtype=np.float64)
        summary[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1 if len(vals) > 1 else 0)),
        }
    return summary


def paired_significance_test(scores_a: Sequence[float], scores_b: Sequence[float]) -> Tuple[float, float]:
    """Paired two-sided t-test across repeated random seeds (returns t_stat, p_value)."""
    t_stat, p_val = stats.ttest_rel(np.asarray(scores_a, dtype=np.float64), np.asarray(scores_b, dtype=np.float64))
    return float(t_stat), float(p_val)
