"""Askoura validation kernel: RAG-with-SurgMotion confirmation pack.

Metrics: Recall@1/5/10, MRR, nDCG@k, Precision@k (same-video relevance),
silhouette + UMAP separability across videos/procedures. Plus a clinician
review CSV (40 sampled queries x top-5 chunks) with a scorer for the filled sheet.
Self-contained: embedded payloads (mount-proof), ssg-qa attached for gold pairs.
Push: kaggle kernels push -p kaggle_push/validation_kernel
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
KDIR = os.path.join(HERE, "validation_kernel")

cells = []

def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})

def code(text):
    cells.append({"cell_type": "code", "metadata": {},
                  "execution_count": None, "outputs": [], "source": text})

md("""# RAG validation: SurgMotion as embedding model (clinician-reviewable)

For Dr. Askoura's validation. **Metrics:** Recall@1/5/10 (gold chunk present?),
MRR + nDCG@10 (ranked near top?), Precision@k with same-video relevance (context
noise), silhouette + UMAP (do motion features separate clinical states?).
**Output:** `askoura_review.csv` — 40 queries × top-5 chunks with timestamps,
captions, similarities, gold ranks, and empty clinician columns. Fill it, re-upload,
and the scorer cell computes agreement. Open design: bank = 22 chole + 74 ENT clips.
""")

code("""!pip install -q sentence-transformers umap-learn scikit-learn matplotlib
print("deps ok")
""")

code("""import os, glob
W = "/kaggle/working/valid"
os.makedirs(W, exist_ok=True)
os.makedirs("/kaggle/working/surgrag_pilot", exist_ok=True)
S = "/kaggle/input/ssg-qa/ssg-qa"
assert os.path.isdir(S), "Attach the ssg-qa dataset."
print("ssg-qa VIDs:", len(glob.glob(S + "/VID*")))
""")

with open(os.path.join(SRC, "surgrag_pilot", "data_loader.py"), encoding="utf-8") as f:
    dl_src = f.read()
code("%%writefile /kaggle/working/surgrag_pilot/__init__.py\n" + '"""pkg"""\n')
code("%%writefile /kaggle/working/surgrag_pilot/data_loader.py\n" + dl_src)

# embedded payloads: chole full + ENT 2/video subset (mount-proof, ~550KB)
import base64 as _b64
import numpy as _np
from collections import defaultdict as _dd
_ed = _np.load(os.path.join(SRC, "results_ent", "surgmotion_ent_embs.npz"), allow_pickle=True)
_byv = _dd(list)
for _i, _e in zip([str(i) for i in _ed["ids"]], _ed["embs"]):
    _byv[_i.split(":")[0]].append((_i, _e))
_sub_ids, _sub_embs = [], []
for _v in sorted(_byv):
    for _i, _e in _byv[_v][:2]:
        _sub_ids.append(_i)
        _sub_embs.append(_e)
import io as _io
_buf = _io.BytesIO()
_np.savez(_buf, ids=_np.array(_sub_ids), embs=_np.stack(_sub_embs).astype(_np.float32))
_sub_raw = _buf.getvalue()
_chole_raw = open(os.path.join(SRC, "results_real", "surgmotion_embs.npz"), "rb").read()
for _name, _raw, _dst in [
        ("chole", _chole_raw, "/kaggle/working/valid/surgmotion_embs.npz"),
        ("ent-sub", _sub_raw, "/kaggle/working/valid/surgmotion_ent_embs.npz")]:
    _b64s = _b64.b64encode(_raw).decode()
    _chunks = [_b64s[_i:_i + 8000] for _i in range(0, len(_b64s), 8000)]
    _src_lines = "".join(f'    "{c}"\n' for c in _chunks)
    code(f"import os, base64\n_DST = \"{_dst}\"\n"
         f"if not os.path.isfile(_DST):\n"
         f"    _B = [\n{_src_lines}    ]\n"
         f"    open(_DST, 'wb').write(base64.b64decode(''.join(_B)))\n"
         f"print('payload {_name}:', os.path.getsize(_DST))")

code('''"""Bank + gold pairs (SSG-QA windows for chole; ENT subset: video-level relevance)."""
import sys
sys.path.insert(0, "/kaggle/working")
import numpy as np, re, glob, json
from surgrag_pilot.data_loader import load_ssgqa
dc = np.load("/kaggle/working/valid/surgmotion_embs.npz", allow_pickle=True)
de = np.load("/kaggle/working/valid/surgmotion_ent_embs.npz", allow_pickle=True)
IDS = [str(i) for i in dc["ids"]] + [str(i) for i in de["ids"]]
E = np.vstack([dc["embs"], de["embs"]]).astype(np.float32)
print("bank:", len(IDS))
S = "/kaggle/input/ssg-qa/ssg-qa"
need = set(c.split(":")[0] for c in IDS if c.startswith("VID"))
_, queries = load_ssgqa(S, vids=sorted(need))
frame_q = {}
for _, r in queries.iterrows():
    frame_q.setdefault((r["vid"], int(r["frame"])), []).append(r["text"].strip())
pos = {c: i for i, c in enumerate(IDS)}
QA = []  # (text, gold_idx, video)
for cid in IDS:
    m = re.match(r"(VID\\d+)[^\\[]*\\[(\\d+)-(\\d+)\\)", cid)
    if not m:
        continue
    vid, s, e = m.group(1), int(m.group(2)), int(m.group(3))
    for fr in range(s, e):
        for t in frame_q.get((vid, fr), [])[:2]:
            QA.append((t, pos[cid], vid))
print("gold QA pairs:", len(QA))
vid_of = [c.split(":")[0] for c in IDS]
json.dump({"n_bank": len(IDS), "n_qa": len(QA)}, open("/kaggle/working/valid/stats.json", "w"))
''')

code('''"""METRICS: Recall@k, MRR, nDCG@k, Precision@k (S1 MiniLM query vs caption index)."""
import numpy as np, json
from sentence_transformers import SentenceTransformer
st = SentenceTransformer("all-MiniLM-L6-v2")
import sys
sys.path.insert(0, "/kaggle/working")
from surgrag_pilot.data_loader import load_ssgqa
import re
dc = np.load("/kaggle/working/valid/surgmotion_embs.npz", allow_pickle=True)
de = np.load("/kaggle/working/valid/surgmotion_ent_embs.npz", allow_pickle=True)
IDS = [str(i) for i in dc["ids"]] + [str(i) for i in de["ids"]]
E = np.vstack([dc["embs"], de["embs"]]).astype(np.float32)
pos = {c: i for i, c in enumerate(IDS)}
S = "/kaggle/input/ssg-qa/ssg-qa"
need = sorted(set(c.split(":")[0] for c in IDS if c.startswith("VID")))
_, queries = load_ssgqa(S, vids=need)
frame_q = {}
for _, r in queries.iterrows():
    frame_q.setdefault((r["vid"], int(r["frame"])), []).append(r["text"].strip())
QA = []
for cid in IDS:
    m = re.match(r"(VID\\d+)[^\\[]*\\[(\\d+)-(\\d+)\\)", cid)
    if not m:
        continue
    vid, s, e = m.group(1), int(m.group(2)), int(m.group(3))
    for fr in range(s, e):
        for t in frame_q.get((vid, fr), [])[:2]:
            QA.append((t, pos[cid], vid))
# caption index = per-clip best question text (S1 protocol)
cap_of = {}
for t, g, v in QA:
    cap_of.setdefault(IDS[g], []).append(t)
caps = [("; ".join(cap_of.get(c, [c]))[:400]) for c in IDS]
Qe = st.encode([t for t, _, _ in QA], normalize_embeddings=True, batch_size=256,
               show_progress_bar=True).astype(np.float32)
Ce = st.encode(caps, normalize_embeddings=True, batch_size=256).astype(np.float32)
Smat = Qe @ Ce.T
K = 10
order = np.argsort(-Smat, axis=1)[:, :K]
gold = np.array([g for _, g, _ in QA])
vids = np.array([v for _, _, v in QA])
vid_clip = np.array([c.split(":")[0] for c in IDS])
R = {k: float(np.mean([gold[i] in order[i, :k] for i in range(len(QA))])) for k in (1, 5, 10)}
rr = []
for i, g in enumerate(gold):
    h = np.where(order[i] == g)[0]
    rr.append(1.0 / (int(h[0]) + 1) if len(h) else 0.0)
mrr = float(np.mean(rr))
# nDCG@10, binary relevance
ndcg = []
for i, g in enumerate(gold):
    rel = np.array([1.0 if c == g else 0.0 for c in order[i]])
    dcg = float((rel / np.log2(np.arange(2, K + 2))).sum())
    ndcg.append(dcg)  # IDCG=1 for single gold
ndcg = float(np.mean(ndcg))
# Precision@k, same-video relevance (context noise for phase/instrument grounding)
P = {}
for k in (1, 5, 10):
    ps = []
    for i in range(len(QA)):
        rel = sum(1 for c in order[i, :k] if vid_clip[c] == vids[i])
        ps.append(rel / k)
    P[k] = float(np.mean(ps))
print(f"n={len(QA)} | R@1={R[1]:.3f} R@5={R[5]:.3f} R@10={R[10]:.3f} | "
      f"MRR={mrr:.3f} nDCG@10={ndcg:.3f} | P@1={P[1]:.3f} P@5={P[5]:.3f} P@10={P[10]:.3f}")
json.dump({"n": len(QA), "R": R, "MRR": mrr, "nDCG10": ndcg, "P": P},
          open("/kaggle/working/valid/auto_metrics.json", "w"))
''')

code('''"""Separability: silhouette + UMAP over bank (video labels)."""
import numpy as np, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
dc = np.load("/kaggle/working/valid/surgmotion_embs.npz", allow_pickle=True)
de = np.load("/kaggle/working/valid/surgmotion_ent_embs.npz", allow_pickle=True)
IDS = [str(i) for i in dc["ids"]] + [str(i) for i in de["ids"]]
E = np.vstack([dc["embs"], de["embs"]]).astype(np.float32)
labs, labset = [], {}
for c in IDS:
    v = c.split(":")[0]
    labs.append(labset.setdefault(v, len(labset)))
labs = np.array(labs)
sil = float(silhouette_score(E, labs, metric="cosine"))
print(f"silhouette (cosine, {len(labset)} videos): {sil:.3f}")
try:
    import umap
    Z = umap.UMAP(n_neighbors=5, min_dist=0.3, metric="cosine",
                  random_state=0).fit_transform(E)
    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=labs, cmap="tab20", s=18)
    ax.set_title(f"SurgMotion bank UMAP (sil={sil:.2f})")
    fig.colorbar(sc, ax=ax, label="video")
    fig.tight_layout()
    fig.savefig("/kaggle/working/valid/umap_bank.png", dpi=120)
    print("saved umap_bank.png")
except Exception as e:
    print("UMAP skipped:", type(e).__name__, str(e)[:150])
json.dump({"silhouette": sil, "n_videos": len(labset), "n_clips": len(IDS)},
          open("/kaggle/working/valid/separability.json", "w"))
''')

code('''"""Clinician pack: 40 sampled queries x top-5 chunks for Dr. Askoura."""
import numpy as np, json, csv
import pandas as pd
from sentence_transformers import SentenceTransformer
st = SentenceTransformer("all-MiniLM-L6-v2")
dc = np.load("/kaggle/working/valid/surgmotion_embs.npz", allow_pickle=True)
de = np.load("/kaggle/working/valid/surgmotion_ent_embs.npz", allow_pickle=True)
IDS = [str(i) for i in dc["ids"]] + [str(i) for i in de["ids"]]
E = np.vstack([dc["embs"], de["embs"]]).astype(np.float32)
import sys
sys.path.insert(0, "/kaggle/working")
from surgrag_pilot.data_loader import load_ssgqa
import re
S = "/kaggle/input/ssg-qa/ssg-qa"
need = sorted(set(c.split(":")[0] for c in IDS if c.startswith("VID")))
_, queries = load_ssgqa(S, vids=need)
frame_q = {}
for _, r in queries.iterrows():
    frame_q.setdefault((r["vid"], int(r["frame"])), []).append(r["text"].strip())
cap_of = {}
QA = []
pos = {c: i for i, c in enumerate(IDS)}
for cid in IDS:
    m = re.match(r"(VID\\d+)[^\\[]*\\[(\\d+)-(\\d+)\\)", cid)
    if not m:
        continue
    vid, s, e = m.group(1), int(m.group(2)), int(m.group(3))
    for fr in range(s, e):
        for t in frame_q.get((vid, fr), [])[:2]:
            QA.append((t, pos[cid], vid))
            cap_of.setdefault(cid, []).append(t)
caps = [("; ".join(cap_of.get(c, [c]))[:400]) for c in IDS]
rng = np.random.default_rng(7)
sel = sorted(rng.choice(len(QA), size=min(40, len(QA)), replace=False))
Qe = st.encode([QA[i][0] for i in sel], normalize_embeddings=True).astype(np.float32)
Ce = st.encode(caps, normalize_embeddings=True).astype(np.float32)
Smat = Qe @ Ce.T
order = np.argsort(-Smat, axis=1)[:, :5]
rows = []
for r, i in enumerate(sel):
    q, g, v = QA[i]
    for rank in range(5):
        c = int(order[r, rank])
        rows.append({"qid": r, "question": q, "gold_clip": IDS[g],
                     "rank": rank + 1, "ret_clip": IDS[c],
                     "ret_video": IDS[c].split(":")[0],
                     "caption": caps[c][:300], "sim": round(float(Smat[r, c]), 4),
                     "is_gold": int(IDS[c] == IDS[g]),
                     "clinician_relevant": "", "notes": ""})
pd.DataFrame(rows).to_csv("/kaggle/working/valid/askoura_review.csv", index=False)
print(f"review pack: {len(sel)} queries x 5 chunks -> askoura_review.csv")
print("INSTRUCTIONS: for each row set clinician_relevant=1/0 (does this chunk answer the",
      "question?), add notes; re-upload as askoura-review dataset for scoring.")
''')

code('''"""Scorer: run after the filled sheet is attached as input (askoura-review)."""
import glob, os
import pandas as pd
hits = glob.glob("/kaggle/input/**/askoura_review*.csv", recursive=True)
if not hits:
    print("AWAITING REVIEW: attach the filled sheet (dataset 'askoura-review') to score.")
else:
    df = pd.read_csv(hits[0])
    df["clinician_relevant"] = pd.to_numeric(df["clinician_relevant"], errors="coerce")
    scored = df.dropna(subset=["clinician_relevant"])
    print(f"rows scored: {len(scored)}/{len(df)}")
    # clinician-judged Precision@k
    for k in (1, 5):
        sub = scored[scored["rank"] <= k]
        print(f"clinician P@{k}: {sub['clinician_relevant'].mean():.3f}")
    # agreement with automatic gold
    agree = (scored["clinician_relevant"] == scored["is_gold"]).mean()
    print(f"clinician-vs-gold agreement: {agree:.3f}")
    # gold recall inside clinician-relevant set
    print("gold rank distribution in clinician-relevant rows:")
    print(scored[scored["clinician_relevant"] == 1]["rank"].value_counts().sort_index().to_string())
''')

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}},
      "nbformat": 4, "nbformat_minor": 5}

os.makedirs(KDIR, exist_ok=True)
with open(os.path.join(KDIR, "askoura_validation.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
with open(os.path.join(KDIR, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump({"id": "georgtawadrous/askoura-validation",
               "title": "Askoura validation",
               "code_file": "askoura_validation.ipynb",
               "language": "python", "kernel_type": "notebook",
               "is_private": "true", "enable_gpu": "false",
               "enable_internet": "true",
               "dataset_sources": ["georgtawadrous/ssg-qa"],
               "competition_sources": [], "kernel_sources": []}, f, indent=1)
print("Wrote", len(cells), "cells to", KDIR)
