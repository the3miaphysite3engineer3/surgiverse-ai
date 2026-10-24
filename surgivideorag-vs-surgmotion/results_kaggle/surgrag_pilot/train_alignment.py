"""Strategy 2: learned shared text<->SurgMotion space (InfoNCE projections).

Freeze both encoders; train small projections only:
    z_v = P_v(E_surgmotion(v)),  z_q = P_q(E_text(q))
    L = 0.5 * (L_q->v + L_v->q), symmetric cross-entropy over in-batch negatives.
Embeddings are precomputed+cached once (cheap on CPU / 2xT4 per the plan).
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn


class AlignNet(nn.Module):
    def __init__(self, d_text: int, d_vid: int, d: int = 128):
        super().__init__()
        self.Pq = nn.Linear(d_text, d, bias=False)
        self.Pv = nn.Linear(d_vid, d, bias=False)
        nn.init.xavier_uniform_(self.Pq.weight)
        nn.init.xavier_uniform_(self.Pv.weight)

    def forward(self, Qt, Vv):
        zq = nn.functional.normalize(self.Pq(Qt), dim=1)
        zv = nn.functional.normalize(self.Pv(Vv), dim=1)
        return zq, zv


def train_alignment(Q_text: np.ndarray, V_clip_of_pair: np.ndarray,
                    d: int = 128, epochs: int = 40, batch: int = 256,
                    lr: float = 3e-3, temp: float = 0.07, seed: int = 0,
                    device: str = "cpu") -> AlignNet:
    torch.manual_seed(seed)
    net = AlignNet(Q_text.shape[1], V_clip_of_pair.shape[1], d).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Qt = torch.from_numpy(Q_text).to(device)
    Vv = torch.from_numpy(V_clip_of_pair).to(device)
    n = Qt.shape[0]
    net.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        nb = 0
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            zq, zv = net(Qt[idx], Vv[idx])
            logits = (zq @ zv.T) / temp
            tgt = torch.arange(len(idx), device=device)
            loss = 0.5 * (nn.functional.cross_entropy(logits, tgt)
                          + nn.functional.cross_entropy(logits.T, tgt))
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"  [align] epoch {ep+1}/{epochs} loss={tot/max(nb,1):.4f}", flush=True)
    return net


@torch.no_grad()
def project_all(net: AlignNet, Q_text: np.ndarray, V_all: np.ndarray,
                device: str = "cpu"):
    net.eval()
    zq, zv = net(torch.from_numpy(Q_text).to(device),
                 torch.from_numpy(V_all[:len(Q_text)] if len(V_all) == len(Q_text) else V_all).to(device)) \
        if False else (None, None)
    # project queries and clips separately (different cardinalities)
    zq = nn.functional.normalize(net.Pq(torch.from_numpy(Q_text).to(device)), dim=1).cpu().numpy()
    zv = nn.functional.normalize(net.Pv(torch.from_numpy(V_all).to(device)), dim=1).cpu().numpy()
    return zq.astype(np.float32), zv.astype(np.float32)
