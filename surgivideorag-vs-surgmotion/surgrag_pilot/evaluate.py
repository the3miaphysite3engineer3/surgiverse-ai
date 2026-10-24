"""Retrieval metrics: Recall@K, MRR, median rank, temporal IoU, bootstrap CIs."""
from __future__ import annotations
import numpy as np


def ranks_of_gold(pred_idx: np.ndarray, gold_pos: np.ndarray) -> np.ndarray:
    ranks = np.zeros(len(gold_pos), dtype=int)
    for i, g in enumerate(gold_pos):
        hit = np.where(pred_idx[i] == g)[0]
        ranks[i] = int(hit[0]) + 1 if len(hit) else -1
    return ranks


def recall_at_k(pred_idx, gold_pos, k) -> float:
    return float(np.mean([g in pred_idx[i, :k] for i, g in enumerate(gold_pos)]))


def mrr(pred_idx, gold_pos) -> float:
    rr = []
    for i, g in enumerate(gold_pos):
        hit = np.where(pred_idx[i] == g)[0]
        rr.append(1.0 / (int(hit[0]) + 1) if len(hit) else 0.0)
    return float(np.mean(rr))


def median_rank(pred_idx, gold_pos, penalty=None) -> float:
    r = ranks_of_gold(pred_idx, gold_pos).astype(float)
    miss = r == -1
    if np.any(miss):
        r[miss] = penalty if penalty else pred_idx.shape[1] + 1
    return float(np.median(r))


def temporal_iou_top1(pred_idx, clips_df, queries_df) -> float:
    """Single-frame clips: IoU of [t,t+1) spans; 1.0 iff exact clip."""
    clip_row = {c: i for i, c in enumerate(clips_df["clip_id"])}
    ious = []
    for qi, row in queries_df.reset_index(drop=True).iterrows():
        p = clips_df.iloc[pred_idx[qi, 0]]
        g = clips_df.iloc[clip_row[row["gold_clip_id"]]]
        inter = max(0.0, min(p["t_end"], g["t_end"]) - max(p["t_start"], g["t_start"]))
        union = max(p["t_end"], g["t_end"]) - min(p["t_start"], g["t_start"])
        ious.append(inter / union if union > 0 else 0.0)
    return float(np.mean(ious))


def summarize(pred_idx, gold_pos, name="") -> dict:
    return {
        "system": name,
        "n": len(gold_pos),
        "R@1": recall_at_k(pred_idx, gold_pos, 1),
        "R@5": recall_at_k(pred_idx, gold_pos, 5),
        "R@10": recall_at_k(pred_idx, gold_pos, 10),
        "MRR": mrr(pred_idx, gold_pos),
        "med_rank": median_rank(pred_idx, gold_pos),
    }


def bootstrap_recall_diff(pred_a, pred_b, gold_pos, k=5, iters=1000, seed=0):
    """95% CI for (R@K_b - R@K_a) via paired bootstrap. Returns (diff, lo, hi)."""
    rng = np.random.default_rng(seed)
    n = len(gold_pos)
    ha = np.array([gold_pos[i] in pred_a[i, :k] for i in range(n)], dtype=float)
    hb = np.array([gold_pos[i] in pred_b[i, :k] for i in range(n)], dtype=float)
    diffs = []
    for _ in range(iters):
        idx = rng.integers(0, n, n)
        diffs.append(hb[idx].mean() - ha[idx].mean())
    diffs = np.array(diffs)
    return float(hb.mean() - ha.mean()), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))
