"""Encoders: TF-IDF text + synthetic SurgMotion-like frozen video encoder.

Real-checkpoint swap-in:
    video_embs = load_real_embeddings("path/to/surgmotion_embs.npz", clip_ids)
which must contain arrays `ids` (clip_id strings) and `embs` (L2-normalized,
shape [N, D]). Everything downstream consumes raw numpy matrices, so a real
SurgMotion checkpoint can replace `SurgMotionSurrogate` without other changes.
"""
from __future__ import annotations
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

_TOKEN = re.compile(r"[a-z0-9_]+")


def keywords(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class TextEncoder:
    """TF-IDF stand-in for Contriever/text encoder. CPU, offline, reproducible."""

    def __init__(self, max_features: int = 8000):
        self.vec = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2),
                                   sublinear_tf=True)

    def fit(self, texts: list[str]):
        self.vec.fit(texts)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        X = self.vec.transform(texts)
        return normalize(X.tocsr(), norm="l2").toarray().astype(np.float32)


class SurgMotionSurrogate:
    """Frozen surgical video encoder surrogate.

    Builds a multi-hot over tag keywords per clip, then applies a FIXED random
    projection (seeded) to `dim`. Because it is fit on video_tags_text (ALL QAs
    of the frame) while Strategy-1 captions only see perception QAs, the video
    vector contains subtle detail (colors/counts/spatial) that captions miss —
    the exact mechanism the paper attributes to SurgMotion's raw features.
    """

    def __init__(self, dim: int = 128, seed: int = 7, max_vocab: int = 4000):
        self.dim = dim
        self.seed = seed
        self.max_vocab = max_vocab
        self.vocab: dict[str, int] = {}
        self.proj: np.ndarray | None = None

    def fit(self, tags_texts: list[str]):
        from collections import Counter
        cnt = Counter()
        for t in tags_texts:
            cnt.update(set(keywords(t)))
        most = [w for w, _ in cnt.most_common(self.max_vocab)]
        self.vocab = {w: i for i, w in enumerate(most)}
        rng = np.random.default_rng(self.seed)
        self.proj = rng.normal(0, 1, size=(len(self.vocab), self.dim)).astype(np.float32)
        return self

    def _multihot(self, text: str) -> np.ndarray:
        v = np.zeros(len(self.vocab), dtype=np.float32)
        for w in set(keywords(text)):
            j = self.vocab.get(w)
            if j is not None:
                v[j] = 1.0
        return v

    def encode(self, tags_texts: list[str]) -> np.ndarray:
        assert self.proj is not None, "call fit() first"
        M = np.stack([self._multihot(t) for t in tags_texts]).astype(np.float32)
        E = M @ self.proj
        n = np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        return (E / n).astype(np.float32)

    def encode_text_as_video(self, query_texts: list[str]) -> np.ndarray:
        """Zero-shot text->video bridge (Strategy 3): shared keyword space + same
        frozen projection. Simulates a general video-text model without training."""
        return self.encode(query_texts)


def load_real_embeddings(path: str, clip_ids: list[str]) -> np.ndarray:
    """Load real SurgMotion embeddings aligned to `clip_ids` order."""
    d = np.load(path, allow_pickle=True)
    table = {str(i): e for i, e in zip(d["ids"], d["embs"])}
    E = np.stack([table[c] for c in clip_ids]).astype(np.float32)
    n = np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    return E / n
