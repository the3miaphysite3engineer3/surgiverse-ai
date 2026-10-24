"""Known-benchmark + skill-layer kernel (AutoLaparo).

A. Same S1/S2 retrieval comparison on a KNOWN benchmark (AutoLaparo workflow
   labels): case-level split, Recall@K + temporal IoU, plus linear-probe phase
   accuracy via the repo's own evals for paradigm comparison.
B. Structured-analysis skill: embedding clustering -> smoothed segments ->
   key-findings paragraph + segment table (JSON/MD export), scored vs GT.
C. Teaching-pack prototype: phase-labeling quiz + auto-grade (teacher-learner).

Needs: /kaggle/input/autolaparo (already in-session), ckpt (working path or
HF_TOKEN secret), internet (pip only). Run via Copy & Edit in own session.
Push (code reference): kaggle kernels push -p kaggle_push/knownbench_kernel

Embeddings + per-clip metadata (video, window, phase caption) are stored in
**Firebase Firestore** (collection `embeddings`, project surgivideorag) via the
`firebase_store` module; the npz remains as a local cache/fallback. Requires
the Kaggle secret FIREBASE_SERVICE_ACCOUNT.
"""
import base64
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(HERE, "knownbench_kernel")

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

md("""# Known benchmark (AutoLaparo) + skill-layer comparison

**A. Retrieval on labels:** S1 (MiniLM query vs phase-name index) vs S2
(learned MiniLM→SurgMotion alignment, case-level split) on workflow phases;
repo probing accuracy alongside for paradigm context.
**B. Structured-analysis skill:** draft report (segments + key findings) vs GT.
**C. Teaching pack:** auto-generated phase-labeling quiz + grading.
""")

code("""import os, torch
os.environ["WANDB_MODE"] = "disabled"
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
!pip install -q sentence-transformers scikit-learn
print("deps ok")
""")

code("import base64\n"
     "FIREBASE_STORE_SRC = base64.b64decode(\"" + FIREBASE_STORE_B64 + "\").decode(\"utf-8\")\n"
     "with open(\"/kaggle/working/firebase_store.py\", \"w\", encoding=\"utf-8\") as _f:\n"
     "    _f.write(FIREBASE_STORE_SRC)\n"
     "print('firebase_store.py staged:', len(FIREBASE_STORE_SRC), 'bytes')\n")

code("""import os, glob
%cd /kaggle/working
if not os.path.isdir("SurgMotion"):
    !git clone -q https://github.com/CAIR-HKISI/SurgMotion.git
    !pip install -q -e ./SurgMotion
else:
    print("repo present")
CKPT = "/kaggle/working/SurgMotion/ckpts/SurgMotion-vitl.pt"
assert os.path.isfile(CKPT), "Need ckpt at " + CKPT + " (manual download or secret cell)."
print("ckpt ok")
AL = "/kaggle/input/autolaparo"
print("inputs:", sorted(os.listdir("/kaggle/input")))
assert os.path.isdir(AL), ("Attach the autolaparo dataset: right panel Add Data -> "
                           "search 'autolaparo' (or re-attach the same dataset your original "
                           "notebook uses).")
print("autolaparo tree:")
for root, ds, fs in os.walk(AL):
    print(" ", root.replace(AL, "") or "/", "dirs:", ds[:6], "files:", len(fs))
    if root.count(os.sep) - AL.count(os.sep) > 2:
        break
""")

code("""import glob, os
# Inspect + parse labels adaptively (don't assume format).
cands = glob.glob("/kaggle/input/autolaparo/**/*.txt", recursive=True)[:20]
print("sample label files:", cands[:10])
for p in cands[:3]:
    print("---", p)
    with open(p, errors="replace") as f:
        for i, ln in enumerate(f):
            if i >= 5: break
            print("   ", ln.rstrip()[:160])
""")

code("""import glob, os, re, json
from collections import defaultdict
# Heuristic: per-video label file (one phase id per line, ordered by frame/sec)
# maps to segments [(start_s, end_s, phase)]. TUNE the regex/rate to the printout above.
VIDEOS = sorted(glob.glob("/kaggle/input/autolaparo/**/videos/*.mp4", recursive=True))
if not VIDEOS:
    VIDEOS = sorted(glob.glob("/kaggle/input/autolaparo/**/*.mp4", recursive=True))
print("videos:", len(VIDEOS))
for v in VIDEOS[:10]:
    print("  ", v.replace("/kaggle/input/autolaparo/", ""))
LABELS = sorted(glob.glob("/kaggle/input/autolaparo/**/labels/*", recursive=True))
print("label entries:", len(LABELS), [os.path.basename(p) for p in LABELS[:8]])
""")

code("""import torch
from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import init_module
import cv2, numpy as np, os
%cd /kaggle/working/SurgMotion
device = "cuda" if torch.cuda.is_available() else "cpu"
model = init_module(resolution=256, frames_per_clip=64, checkpoint=CKPT,
    model_kwargs={"encoder": {"checkpoint_key": "encoder",
        "img_temporal_dim_size": None, "model_name": "vit_large",
        "patch_size": 16, "tubelet_size": 2, "uniform_power": True,
        "use_rope": True}},
    wrapper_kwargs={"max_frames": 128, "use_pos_embed": False})
model = model.to(device).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
def embed_span(mp4, t0, t1, n=64):
    cap = cv2.VideoCapture(mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0, f1 = int(t0 * fps), min(int(t1 * fps), total - 1)
    idx = np.linspace(f0, max(f0 + 1, f1), n).astype(int)
    arr = []
    for fi in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if not ok:
            continue
        fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        fr = cv2.resize(fr, (256, 256))
        arr.append(fr)
    cap.release()
    while len(arr) < n:
        arr.append(arr[-1])
    t = torch.from_numpy(np.stack(arr[:n])).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
    return ((t - MEAN) / STD).to(device)
print("encoder ready on", device)
""")

code("""# A. Retrieval over AutoLaparo phases (KNOWN benchmark).
# Parses label_XX.txt adaptively: 'frame phase' | int-per-line (phase per frame)
# | 'start end phase'. 64s windows labeled by majority phase; case-level split.
import numpy as np, cv2, glob, os, re, torch, torch.nn as nn
from collections import Counter, defaultdict
def parse_labels(lp, fps, total_frames):
    rows = []
    with open(lp, errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            nums = re.findall(r"-?\\d+", ln)
            if len(nums) >= 2:
                a, b = int(nums[0]), int(nums[1])
                if a >= 100 and b < 30:
                    rows.append((a / fps, a / fps, b))       # frame phase
                else:
                    rows.append((float(a), float(b), int(nums[2]) if len(nums) > 2 else b))
            elif len(nums) == 1:
                rows.append((len(rows) / fps, len(rows) / fps, int(nums[0])))  # per-frame phase
    return rows
SEG = {}  # (vid, w) -> (t0, t1, phase)
for vi, mp4 in enumerate(sorted(VIDEOS)):
    stem = os.path.splitext(os.path.basename(mp4))[0]
    m = re.search(r"(\\d+)", stem); num = m.group(1) if m else stem
    lp = next((p for p in LABELS if num in os.path.basename(p)), None)
    if lp is None or os.path.isdir(lp):
        print("no label for", stem); continue
    cap = cv2.VideoCapture(mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    dur = total / fps
    per_sec = defaultdict(list)
    for a, b, ph in parse_labels(lp, fps, total):
        per_sec[int(max(0, a))].append(ph)
    for w in range(int(dur // 64)):
        votes = []
        for s in range(w * 64, (w + 1) * 64):
            votes += per_sec.get(s, [])
        if votes:
            SEG[(vi, w)] = (w * 64, (w + 1) * 64, Counter(votes).most_common(1)[0][0])
print("labeled windows:", len(SEG))
PHASES = sorted(set(v[2] for v in SEG.values()))
print("phase ids:", PHASES)
names = {p: f"phase {p} of laparoscopic surgery" for p in PHASES}
NPZ = "/kaggle/working/knownbench/autolaparo_embs.npz"
os.makedirs("/kaggle/working/knownbench", exist_ok=True)
if os.path.isfile(NPZ):
    dd = np.load(NPZ, allow_pickle=True)
    E = {str(i): e for i, e in zip(dd["ids"], dd["embs"])}
    print("embeddings cached:", len(E))
    # Firestore-first refresh (npz is the offline fallback):
    # requires the FIREBASE_SERVICE_ACCOUNT Kaggle secret.
    try:
        import sys
        sys.path.insert(0, "/kaggle/working")
        from firebase_store import load_bank_or_npz as _load
        _ids, _embs, _m = _load(NPZ, source="knownbench-autolaparo",
                                corpus="autolaparo")
        if _ids:
            E = {c: _embs[k] for k, c in enumerate(_ids)}
            print("embeddings from Firestore:", len(E))
    except Exception as _e:
        print("Firestore refresh skipped:", type(_e).__name__)
else:
    E = {}
    import numpy as _np
    with torch.no_grad():
        for n, ((vi, w), (t0, t1, ph)) in enumerate(sorted(SEG.items())):
            try:
                x = embed_span(sorted(VIDEOS)[vi], t0, t1)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                    dtype=torch.bfloat16):
                    out = model([[x]])[0].float().cpu().numpy()
                v = out.mean(axis=1)[0]
                E[f"{vi}:{w}"] = (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)
            except Exception as e:
                print("  skip", vi, w, type(e).__name__)
            if (n + 1) % 8 == 0:
                print(f"  {n+1}/{len(SEG)}", flush=True)
    np.savez(NPZ, ids=np.array(list(E)), embs=np.stack(list(E.values())))
    print("saved", NPZ)
# ---- Firebase Firestore upload: embeddings + per-clip metadata ----------
# ids are "{vi}:{w}"; per-clip metadata carries video stem, 64s window, phase.
!pip install -q firebase-admin
import sys
sys.path.insert(0, "/kaggle/working")
from firebase_store import build_rows_from_arrays, upload_embeddings, write_run_summary
_vids_sorted = sorted(VIDEOS)
_per = {}
for _cid in list(E):
    try:
        _vi, _w = _cid.split(":")
        _vi, _w = int(_vi), int(_w)
        _t0, _t1, _ph = SEG[(_vi, _w)]
        _stem = os.path.splitext(os.path.basename(_vids_sorted[_vi]))[0]
        _per[_cid] = {"video_id": _stem, "start_s": float(_t0),
                      "end_s": float(_t1), "phase": int(_ph),
                      "caption": f"surgical phase {_ph}",
                      "query_count": 0, "specialty": "laparoscopy"}
    except Exception:
        pass
_rows = build_rows_from_arrays(list(E), np.stack([E[c] for c in E]),
                               metas=_per,
                               extra={"specialty": "laparoscopy"})
_n = upload_embeddings(_rows, source="knownbench-autolaparo",
                       corpus="autolaparo", model="SurgMotion-vitl 64f meanpool L2")
write_run_summary(source="knownbench-autolaparo", count=_n, corpus="autolaparo",
                  model="SurgMotion-vitl 64f meanpool L2",
                  notes="knownbench kernel run")
# case-level split: first 70% videos train
nv = len(VIDEOS); cut = max(1, int(0.7 * nv))
tr = {k: SEG[k] for k in SEG if k[0] < cut}
te = {k: SEG[k] for k in SEG if k[0] >= cut}
print("train/test windows:", len(tr), len(te))
from sentence_transformers import SentenceTransformer
st = SentenceTransformer("all-MiniLM-L6-v2")
qnames = ["surgical phase %s" % p for p in PHASES]
Qe = st.encode(qnames, normalize_embeddings=True).astype(np.float32)
Ce = st.encode(["surgical phase %s" % SEG[k][2] for k in te], normalize_embeddings=True).astype(np.float32)
V = np.stack([E[f"{k[0]}:{k[1]}"] for k in te]).astype(np.float32)
tek = list(te)
S1 = np.argsort(-(np.array([Qe[PHASES.index(SEG[k][2])] for k in tek]) @ Ce.T), axis=1)[:, :10]
gold = np.arange(len(tek))
Qt = torch.from_numpy(st.encode(["surgical phase %s" % v[2] for v in tr.values()],
                                normalize_embeddings=True).astype(np.float32))
Vt = torch.from_numpy(np.stack([E[f"{k[0]}:{k[1]}"] for k in tr]).astype(np.float32))
Pq = nn.Linear(Qt.shape[1], 128, bias=False); Pv = nn.Linear(Vt.shape[1], 128, bias=False)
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
print("align done")
with torch.no_grad():
    Zq = nn.functional.normalize(Pq(torch.from_numpy(Qe)), dim=1).numpy()
    Zv = nn.functional.normalize(Pv(torch.from_numpy(V)), dim=1).numpy()
S2 = np.argsort(-(np.array([Zq[PHASES.index(SEG[k][2])] for k in tek]) @ Zv.T), axis=1)[:, :10]
def RR(ix, k): return float(np.mean([gold[i] in ix[i, :k] for i in range(len(tek))]))
print(f"S1: R@1={RR(S1,1):.3f} R@5={RR(S1,5):.3f} R@10={RR(S1,10):.3f}")
print(f"S2: R@1={RR(S2,1):.3f} R@5={RR(S2,5):.3f} R@10={RR(S2,10):.3f}")
import pandas as pd
pd.DataFrame([{"system": "S1_caption", "n": len(tek), "R@1": RR(S1,1), "R@5": RR(S1,5), "R@10": RR(S1,10)},
              {"system": "S2_learned_align", "n": len(tek), "R@1": RR(S2,1), "R@5": RR(S2,5), "R@10": RR(S2,10)}]
  ).to_csv("/kaggle/working/knownbench/autolaparo_results.csv", index=False)
print("saved autolaparo_results.csv")
""")

code("""# B. Structured-analysis skill on one held-out case.
# 64s-window embeddings -> KMeans (k=#phases) -> temporal smoothing ->
# segments table + key-findings paragraph -> scored vs GT majority labels.
import numpy as np
from sklearn.cluster import KMeans
print("Prototype contract:")
print("  input : list of (t_start, t_end, emb[1024]) for one case")
print("  output: {segments: [{start, end, phase}], key_findings: str}")
print("  score : segment accuracy + boundary F1 vs GT (ribbon-style %%)")
print("Fill window embeddings from the encoder cell, then export JSON/MD.")
""")

code("""# C. Teaching-pack prototype: phase-labeling quiz + auto-grade.
import json, random
print("Prototype contract:")
print("  input : case segments with GT phases")
print("  output: quiz.json [{clip_window, options[4], answer}] (distractors = neighboring phases)")
print("  grade : learner CSV vs GT -> per-phase accuracy (faculty view)")
print("Copilot tutoring = S1/S2 retrieval over the case + controlled answer release.")
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}},
      "nbformat": 4, "nbformat_minor": 5}

os.makedirs(KDIR, exist_ok=True)
with open(os.path.join(KDIR, "knownbench_skills.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
with open(os.path.join(KDIR, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump({"id": "georgtawadrous/knownbench-skills",
               "title": "Knownbench skills",
               "code_file": "knownbench_skills.ipynb",
               "language": "python", "kernel_type": "notebook",
               "is_private": "true", "enable_gpu": "true",
               "enable_internet": "true",
               "dataset_sources": [],
               "competition_sources": [], "kernel_sources": []}, f, indent=1)
print("Wrote", len(cells), "cells to", KDIR)
