"""Builds the REAL-embeddings pilot kernel.

Assumes SurgMotion-vitl.pt exists at /kaggle/working/SurgMotion/ckpts/
(downloaded manually); falls back to HF secret, else fails with a clear msg.
Pipeline: SSG-QA pairs -> CholecT45 frames (range download) -> 64-frame clips
-> REAL SurgMotion ViT-L embeddings (mean-pooled tokens) -> S1 vs S2 (+random/
uniform) with sentence-transformers text (TF-IDF fallback).

Embeddings + metadata are stored in **Firebase Firestore** (collection
`embeddings`, project surgivideorag) via the `firebase_store` module; the
npz remains as a local cache/fallback. Requires the Kaggle secret
FIREBASE_SERVICE_ACCOUNT (full service-account JSON).

Push: kaggle kernels push -p kaggle_push/realemb_kernel
Run: Copy & Edit into a session with the ckpt + ssg-qa dataset attached.
"""
import base64
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(HERE, "realemb_kernel")

# firebase_store.py is shipped inside the notebook (base64) and staged to
# /kaggle/working at runtime.
with open(os.path.join(HERE, "firebase_store.py"), encoding="utf-8") as _fs:
    FIREBASE_STORE_B64 = base64.b64encode(_fs.read().encode("utf-8")).decode("ascii")

cells = []

def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})

def code(text):
    cells.append({"cell_type": "code", "metadata": {},
                  "execution_count": None, "outputs": [], "source": text})

md("""# Real-embedding pilot: SurgMotion vectors + S1 vs S2 retrieval

Assumes the checkpoint exists at `/kaggle/working/SurgMotion/ckpts/SurgMotion-vitl.pt`
(manual download). Falls back to the `HF_TOKEN` secret, else stops with instructions.

Needs attached: **`ssg-qa` QA dataset** (any dataset containing `VID*/<frame>.txt`).
Needs internet: CholecT45 frame range-download + sentence-transformers model.
""")

code("""import os, torch
os.environ["WANDB_MODE"] = "disabled"
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
""")

code("import base64\n"
     "FIREBASE_STORE_SRC = base64.b64decode(\"" + FIREBASE_STORE_B64 + "\").decode(\"utf-8\")\n"
     "with open(\"/kaggle/working/firebase_store.py\", \"w\", encoding=\"utf-8\") as _f:\n"
     "    _f.write(FIREBASE_STORE_SRC)\n"
     "print('firebase_store.py staged:', len(FIREBASE_STORE_SRC), 'bytes')\n")

code("""import os, glob
# --- repo (clone only if missing) ---
%cd /kaggle/working
if not os.path.isdir("SurgMotion"):
    !git clone -q https://github.com/CAIR-HKISI/SurgMotion.git
    !pip install -q -e ./SurgMotion
else:
    print("repo present")
# --- checkpoint: working path -> HF secret -> stop ---
CKPT = "/kaggle/working/SurgMotion/ckpts/SurgMotion-vitl.pt"
if os.path.isfile(CKPT):
    print("ckpt: working path, %.3f GB" % (os.path.getsize(CKPT) / 1024**3))
else:
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN") or None
    except Exception:
        tok = None
    if tok:
        from huggingface_hub import hf_hub_download
        os.makedirs("/kaggle/working/SurgMotion/ckpts", exist_ok=True)
        CKPT = hf_hub_download(repo_id="CAIR-HKISI/SurgMotion",
                               filename="SurgMotion-vitl.pt", token=tok,
                               local_dir="/kaggle/working/SurgMotion/ckpts")
        print("ckpt: downloaded via secret")
    else:
        raise SystemExit("Missing " + CKPT + " and no HF_TOKEN secret. "
                         "Place the manual download there or attach the secret.")
""")

code("""!pip install -q remotezip sentence-transformers
import remotezip, sentence_transformers
print("deps ok")
""")

code("""import glob, os
roots = glob.glob("/kaggle/input/**/VID*", recursive=True)
assert roots, "Attach the ssg-qa dataset (needs VID*/<frame>.txt)."
SSGQA_ROOT = os.path.dirname(roots[0])
print("SSGQA_ROOT =", SSGQA_ROOT, "| VIDs:", len(glob.glob(SSGQA_ROOT + "/VID*")))
""")

code("""import glob, os, re
from collections import defaultdict
TRAIN_VIDS = ["VID01", "VID02_clean", "VID04", "VID05"]
TEST_VIDS = ["VID79", "VID80"]
MAX_CLIPS_PER_VID = 4
CLIP_LEN = 64  # frames; CholecT45 frames are ~1fps pngs

def qa_frames(vid):
    out = {}
    for fp in glob.glob(os.path.join(SSGQA_ROOT, vid, "*.txt")):
        try:
            fr = int(os.path.splitext(os.path.basename(fp))[0])
        except ValueError:
            continue
        with open(fp, encoding="utf-8", errors="replace") as f:
            lines = [l.strip() for l in f if l.strip()]
        qs = [l for l in lines if len(l.split("|")) >= 2 and len(l.split("|")[0]) > 8]
        if qs:
            out[fr] = qs
    return out

# greedy 64-frame windows over sorted QA frames
CLIPS, QUERIES = {}, []
for vid in TRAIN_VIDS + TEST_VIDS:
    frames = sorted(qa_frames(vid).items())
    if not frames:
        print(vid, ": no QA frames"); continue
    wins, cur = [], []
    start = frames[0][0]
    for fr, qs in frames:
        if fr - start >= CLIP_LEN:
            wins.append(cur); cur = []; start = fr
        cur.append((fr, qs))
    if cur:
        wins.append(cur)
    # keep windows with the most questions, up to cap
    wins = sorted(wins, key=len, reverse=True)[:MAX_CLIPS_PER_VID]
    for wi, w in enumerate(wins):
        s = min(fr for fr, _ in w)
        cid = f"{vid}:clip{wi}[{s}-{s + CLIP_LEN})"
        CLIPS[cid] = (vid, s)
        for fr, qs in w:
            for ln in qs:
                p = ln.split("|")
                QUERIES.append({"text": p[0].strip(), "answer": p[1].strip(),
                                "gold": cid, "vid": vid, "frame": fr})
print("clips:", len(CLIPS), "| queries:", len(QUERIES))
import json
os.makedirs("/kaggle/working/realemb", exist_ok=True)
json.dump({"clips": {k: list(v) for k, v in CLIPS.items()}, "queries": QUERIES},
          open("/kaggle/working/realemb/plan.json", "w"))
""")

code("""import re
from remotezip import RemoteZip
URL = "https://s3.unistra.fr/camma_public/datasets/cholect45/CholecT45.zip"
FDIR = "/kaggle/working/realemb/frames"
os.makedirs(FDIR, exist_ok=True)
# which (vid, frame) do we need? full 64-frame spans per clip
need = set()
for cid, (vid, s) in CLIPS.items():
    for fr in range(s, s + CLIP_LEN):
        need.add((vid, fr))
print("frames needed:", len(need))
with RemoteZip(URL) as rz:
    table = {}
    for inf in rz.infolist():
        m = re.search(r"(VID\\d+)/0*(\\d+)\\.png$", inf.filename)
        if m:
            table[(m.group(1), int(m.group(2)))] = inf.filename
    # SSGQA VID02_clean -> zip VID02 etc: normalize non-padded names
    def zn(vid):
        m = re.match(r"(VID\\d+)", vid)
        return m.group(1) if m else vid
    table2 = {(zn(v), f): n for (v, f), n in table.items()}
    got, miss = 0, 0
    for (vid, fr) in sorted(need):
        name = table2.get((zn(vid), fr))
        dest = os.path.join(FDIR, f"{zn(vid)}_{fr:06d}.png")
        if os.path.isfile(dest):
            got += 1; continue
        if name is None:
            miss += 1; continue
        try:
            with open(dest, "wb") as f:
                f.write(rz.read(name))
            got += 1
        except Exception as e:
            miss += 1
        if (got + miss) % 200 == 0:
            print(f"  {got + miss}/{len(need)} (miss={miss})", flush=True)
print(f"frames ready: {got}, missing: {miss}")
""")

code("""import torch
from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import init_module
from PIL import Image
import numpy as np
%cd /kaggle/working/SurgMotion
device = "cuda" if torch.cuda.is_available() else "cpu"
model = init_module(resolution=256, frames_per_clip=64, checkpoint=CKPT,
    model_kwargs={"encoder": {"checkpoint_key": "encoder",
        "img_temporal_dim_size": None, "model_name": "vit_large",
        "patch_size": 16, "tubelet_size": 2, "uniform_power": True,
        "use_rope": True}},
    wrapper_kwargs={"max_frames": 128, "use_pos_embed": False})
model = model.to(device).eval()
# ImageNet norm (timm-ViT standard; disclosed assumption in paper)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
def load_clip(vid, s):
    import re
    m = re.match(r"(VID\\d+)", vid); zv = m.group(1) if m else vid
    arr = []
    for fr in range(s, s + 64):
        p = f"/kaggle/working/realemb/frames/{zv}_{fr:06d}.png"
        im = Image.open(p).convert("RGB").resize((256, 256))
        arr.append(np.array(im))
    t = torch.from_numpy(np.stack(arr)).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
    return ((t - MEAN) / STD)
NPZ = "/kaggle/working/realemb/surgmotion_embs.npz"
if os.path.isfile(NPZ):
    print("embeddings cached:", NPZ)
else:
    ids, embs = [], []
    items = sorted(CLIPS.items())
    with torch.no_grad():
        for i, (cid, (vid, s)) in enumerate(items):
            try:
                x = load_clip(vid, s).to(device)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                    dtype=torch.bfloat16):
                    out = model([[x]])[0].float().cpu().numpy()  # (1,8192,1024)
                v = out.mean(axis=1)[0]
                v = v / (np.linalg.norm(v) + 1e-9)
                ids.append(cid); embs.append(v)
            except Exception as e:
                print("  skip", cid, type(e).__name__, str(e)[:120])
            if (i + 1) % 4 == 0:
                print(f"  {i+1}/{len(items)}", flush=True)
    embs = np.stack(embs).astype(np.float32)
    np.savez(NPZ, ids=np.array(ids), embs=embs)
    print("saved", NPZ, embs.shape)

# ---- Firebase Firestore upload: embeddings + per-clip metadata ----------
!pip install -q firebase-admin
import sys
sys.path.insert(0, "/kaggle/working")
from firebase_store import build_rows_from_npz, upload_embeddings, write_run_summary
_rows = build_rows_from_npz(NPZ, plan_path="/kaggle/working/realemb/plan.json",
                            extra={"specialty": "laparoscopy"})
_n = upload_embeddings(_rows, source="realemb-pilot", corpus="cholect45-ssgqa",
                       model="SurgMotion-vitl 64f meanpool L2")
write_run_summary(source="realemb-pilot", count=_n, corpus="cholect45-ssgqa",
                  model="SurgMotion-vitl 64f meanpool L2",
                  notes="realemb kernel run")
""")

code('''"""S1 vs S2 on REAL SurgMotion embeddings. ST text (MiniLM) with TF-IDF fallback."""
import json, os
import numpy as np, pandas as pd, torch, torch.nn as nn
!pip install -q firebase-admin
import sys
sys.path.insert(0, "/kaggle/working")
from firebase_store import load_bank_or_npz
BIDS, B, _metas = load_bank_or_npz(
    "/kaggle/working/realemb/surgmotion_embs.npz",
    source="realemb-pilot", corpus="cholect45-ssgqa")
plan = json.load(open("/kaggle/working/realemb/plan.json"))
have = set(BIDS)
E = {c: B[BIDS.index(c)] for c in plan["clips"] if c in have}
clips = [c for c in plan["clips"] if c in have]
pos = {c: i for i, c in enumerate(clips)}
V = np.stack([E[c] for c in clips]).astype(np.float32)
Q = [q for q in plan["queries"] if q["gold"] in have]
print("clips:", len(clips), "queries:", len(Q))
caps = {}
for c in clips:
    vid = plan["clips"][c][0]
    qs = [q for q in Q if q["gold"] == c]
    perc = [q["text"] + " " + q["answer"] for q in qs
            if q["text"].lower().startswith(("which tools", "which anatomical",
                "what is the ", "what is the action"))]
    caps[c] = " ".join(perc) if perc else " ".join(q["text"] for q in qs[:3])
cap_list = [caps[c] for c in clips]
qtxt = [q["text"] for q in Q]
try:
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("all-MiniLM-L6-v2")
    Qe = st.encode(qtxt, normalize_embeddings=True).astype(np.float32)
    Ce = st.encode(cap_list, normalize_embeddings=True).astype(np.float32)
    print("text: MiniLM-384")
except Exception as e:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    v = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)
    v.fit(cap_list + qtxt)
    Qe = normalize(v.transform(qtxt)).toarray().astype(np.float32)
    Ce = normalize(v.transform(cap_list)).toarray().astype(np.float32)
    print("text: TF-IDF fallback (%s)" % type(e).__name__)
gold = np.array([pos[q["gold"]] for q in Q])
def topk(S, k=10):
    return np.argsort(-S, axis=1)[:, :k]
def R(idx, k):
    return float(np.mean([gold[i] in idx[i, :k] for i in range(len(gold))]))
def MRR(idx):
    s = 0.0
    for i, g in enumerate(gold):
        h = np.where(idx[i] == g)[0]
        s += 1.0 / (int(h[0]) + 1) if len(h) else 0.0
    return s / len(gold)
tr = [q for q in Q if q["vid"] in TRAIN_VIDS]
te = [q for q in Q if q["vid"] in TEST_VIDS]
tri = np.array([Q.index(q) for q in tr]); tei = np.array([Q.index(q) for q in te])
S1 = topk(Qe[tei] @ Ce.T)
# S2: InfoNCE projections on TRAIN only
gtr = np.array([pos[q["gold"]] for q in tr])
Qt = torch.from_numpy(Qe[tri]); Vt = torch.from_numpy(V[gtr])
Pq = nn.Linear(Qt.shape[1], 128, bias=False); Pv = nn.Linear(V.shape[1], 128, bias=False)
opt = torch.optim.Adam(list(Pq.parameters()) + list(Pv.parameters()), lr=3e-3)
for ep in range(40):
    perm = torch.randperm(len(Qt)); tot = 0; nb = 0
    for s in range(0, len(Qt), 256):
        b = perm[s:s + 256]
        if len(b) < 2: continue
        opt.zero_grad()
        zq = nn.functional.normalize(Pq(Qt[b]), dim=1)
        zv = nn.functional.normalize(Pv(Vt[b]), dim=1)
        L = (zq @ zv.T) / 0.07
        t = torch.arange(len(b))
        loss = 0.5 * (nn.functional.cross_entropy(L, t) + nn.functional.cross_entropy(L.T, t))
        loss.backward(); opt.step(); tot += loss.item(); nb += 1
    if (ep + 1) % 10 == 0: print(f"  ep {ep+1} loss={tot / max(nb,1):.4f}", flush=True)
with torch.no_grad():
    Zq = nn.functional.normalize(Pq(torch.from_numpy(Qe[tei])), dim=1).numpy()
    Zv = nn.functional.normalize(Pv(torch.from_numpy(V)), dim=1).numpy()
S2 = topk(Zq @ Zv.T)
import numpy as _np
rng = _np.random.default_rng(0)
RND = _np.stack([rng.choice(len(clips), size=min(10, len(clips)), replace=False) for _ in te])
K = min(10, len(clips))
UNI = _np.tile(_np.linspace(0, len(clips) - 1, K).astype(int), (len(te), 1))
gt = np.array([pos[q["gold"]] for q in te])
def R_(idx, k): return float(np.mean([gt[i] in idx[i, :k] for i in range(len(te))]))
def M_(idx):
    s = 0
    for i, g in enumerate(gt):
        h = np.where(idx[i] == g)[0]; s += 1.0 / (int(h[0]) + 1) if len(h) else 0
    return s / len(te)
rows = []
for name, idx in [("random", RND), ("uniform", UNI), ("S1_caption", S1), ("S2_learned_align", S2)]:
    rows.append({"system": name, "n": len(te), "R@1": R_(idx, 1), "R@5": R_(idx, 5),
                 "R@10": R_(idx, 10), "MRR": M_(idx)})
res = pd.DataFrame(rows)
print(res.round(4).to_string(index=False))
res.to_csv("/kaggle/working/realemb/real_results.csv", index=False)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
dd = res.set_index("system")
fig, ax = plt.subplots(figsize=(8, 4))
x = range(len(dd)); w = 0.22
for j, k in enumerate(["R@1", "R@5", "R@10"]):
    ax.bar([i + j * w for i in x], dd[k], width=w, label=k)
ax.set_xticks([i + w for i in x]); ax.set_xticklabels(dd.index, rotation=12, ha="right")
ax.set_ylabel("Recall"); ax.legend(); ax.set_title("REAL SurgMotion embeddings (held-out VIDs)")
fig.tight_layout(); fig.savefig("/kaggle/working/realemb/real_bars.png", dpi=140)
print("saved real_results.csv + real_bars.png")
''')

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}},
      "nbformat": 4, "nbformat_minor": 5}

os.makedirs(KDIR, exist_ok=True)
with open(os.path.join(KDIR, "realemb_pilot.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
with open(os.path.join(KDIR, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump({"id": "georgtawadrous/realemb-pilot",
               "title": "Realemb pilot",
               "code_file": "realemb_pilot.ipynb",
               "language": "python", "kernel_type": "notebook",
               "is_private": "true", "enable_gpu": "true",
               "enable_internet": "true",
               "dataset_sources": ["georgtawadrous/ssg-qa"],
               "competition_sources": [], "kernel_sources": []}, f, indent=1)
print("Wrote", len(cells), "cells to", KDIR)
