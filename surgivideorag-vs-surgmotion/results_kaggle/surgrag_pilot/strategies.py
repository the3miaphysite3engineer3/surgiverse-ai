"""Strategy 1 / 3 / baselines: pure-numpy cosine retrieval over precomputed matrices."""
from __future__ import annotations
import numpy as np


def cosine_topk(Q: np.ndarray, C: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    sims = Q @ C.T
    idx = np.argsort(-sims, axis=1)[:, :k]
    rows = np.arange(Q.shape[0])[:, None]
    return idx, sims[rows, idx]


def strategy1_caption(query_embs: np.ndarray, caption_embs: np.ndarray, k=10):
    """Question TF-IDF vs caption TF-IDF. No training."""
    return cosine_topk(query_embs, caption_embs, k)


def zero_shot_bridge_rerank(query_embs, caption_embs, query_in_video: np.ndarray,
                            video_embs: np.ndarray, k=10, shortlist=20, alpha: float = 0.5):
    """Strategy 3: caption shortlist (top-`shortlist`) then SurgMotion rerank.

    rerank_score = alpha * caption_score + (1-alpha) * visual_score
    visual_score = cosine(query_in_video_space, frozen video_emb) — no training.
    """
    sims_cap = query_embs @ caption_embs.T
    sims_vis = query_in_video @ video_embs.T
    N = caption_embs.shape[0]
    shortlist = min(shortlist, N)
    k = min(k, N)
    cand = np.argsort(-sims_cap, axis=1)[:, :shortlist]
    out_idx = np.zeros((query_embs.shape[0], k), dtype=int)
    out_sco = np.zeros((query_embs.shape[0], k), dtype=np.float32)
    for i in range(query_embs.shape[0]):
        c = cand[i]
        fused = alpha * sims_cap[i, c] + (1 - alpha) * sims_vis[i, c]
        order = np.argsort(-fused)[:k]
        out_idx[i] = c[order]
        out_sco[i] = fused[order]
    return out_idx, out_sco


def random_retrieval(n_queries: int, n_clips: int, k=10, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.choice(n_clips, size=min(k, n_clips), replace=False)
                    for _ in range(n_queries)])
    return idx, np.zeros_like(idx, dtype=np.float32)


def uniform_temporal(n_queries: int, n_clips: int, k=10):
    """Uniform temporal sampling baseline: same fixed spread for every query."""
    k = min(k, n_clips)
    base = np.linspace(0, n_clips - 1, num=k).astype(int)
    return np.tile(base, (n_queries, 1)), np.zeros((n_queries, k), dtype=np.float32)
