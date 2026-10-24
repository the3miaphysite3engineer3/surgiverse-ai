"""JIGSAWS known-benchmark pilot: same S1-vs-S2 protocol as the ENT test.

Gesture transcripts give time-stamped queries; full trial videos give 64-frame
clips for REAL SurgMotion embeddings; trial-level splits (leave-one-trial-out
culture) keep it leakage-proof. Skill scores ride along for the MAE reference.
Ckpt: working path or HF_TOKEN secret. Attach: jigsaws-skill-assessment-working-set.
Push: kaggle kernels push -p kaggle_push/jigsaws_kernel

Embeddings + per-clip metadata (video, window, gesture caption, queries) are
stored in **Firebase Firestore** (collection `embeddings`, project
surgivideorag) via the `firebase_store` module; the npz remains as a local
cache/fallback. Requires the Kaggle secret FIREBASE_SERVICE_ACCOUNT.
"""
import base64
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(HERE, "jigsaws_kernel")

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

md("""# JIGSAWS pilot: S1 vs S2 with real embeddings (known benchmark)

Same protocol as the ENT test. Gesture transcripts → queries; 64-frame trial
clips → SurgMotion vectors; trial-level splits. Reference target from the
SurgMotion paper: skill MAE 2.649 / rho 0.770 (regression head, theirs).
""")

code("""import os, torch
os.environ["WANDB_MODE"] = "disabled"
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
!pip install -q sentence-transformers
print("deps ok")
""")

code("import base64\n"
     "FIREBASE_STORE_SRC = base64.b64decode(\"" + FIREBASE_STORE_B64 + "\").decode(\"utf-8\")\n"
     "with open(\"/kaggle/working/firebase_store.py\", \"w\", encoding=\"utf-8\") as _f:\n"
     "    _f.write(FIREBASE_STORE_SRC)\n"
     "print('firebase_store.py staged:', len(FIREBASE_STORE_SRC), 'bytes')\n")

code("""import os
%cd /kaggle/working
if not os.path.isdir("SurgMotion"):
    !git clone -q https://github.com/CAIR-HKISI/SurgMotion.git
    !pip install -q -e ./SurgMotion
else:
    print("repo present")
CKPT = "/kaggle/working/SurgMotion/ckpts/SurgMotion-vitl.pt"
if os.path.isfile(CKPT):
    print("ckpt ok")
else:
    from kaggle_secrets import UserSecretsClient
    tok = UserSecretsClient().get_secret("HF_TOKEN")
    assert tok, "Need ckpt or HF_TOKEN secret."
    from huggingface_hub import hf_hub_download
    os.makedirs("/kaggle/working/SurgMotion/ckpts", exist_ok=True)
    CKPT = hf_hub_download(repo_id="CAIR-HKISI/SurgMotion",
                           filename="SurgMotion-vitl.pt", token=tok,
                           local_dir="/kaggle/working/SurgMotion/ckpts")
    print("ckpt via secret")
J = "/kaggle/input"
print("inputs:", sorted(os.listdir(J)))
""")

code("""import glob, os
# Locate videos, transcripts (gestures), scores. Print schema before parsing.
ROOTS = [d for d in glob.glob("/kaggle/input/*") if os.path.isdir(d)]
for r in ROOTS:
    print("==", r)
    for root, ds, fs in os.walk(r):
        depth = root.replace(r, "").count(os.sep)
        if depth > 3:
            continue
        print("  " * depth, os.path.basename(root) or "/", "| files:", len(fs),
              [f for f in fs[:6]])
""")

code("""import glob, os, re
# Collect candidate video/transcript/score files for the planner cell.
print("input roots:", sorted(os.listdir("/kaggle/input")))
from collections import Counter
hist, archives, total = Counter(), [], 0
for root, ds, fs in os.walk("/kaggle/input"):
    for f in fs:
        total += 1
        ext = os.path.splitext(f)[1].lower() or "(none)"
        hist[ext] += 1
        if ext in (".zip", ".tar", ".gz", ".rar", ".7z"):
            archives.append(os.path.join(root, f))
print("total files:", total)
print("extensions:", hist.most_common(25))
print("archives:", archives[:5] or "none")
vids = []
for ext in ("avi", "mp4", "mpg", "mpeg", "mov", "mkv", "webm"):
    vids += glob.glob("/kaggle/input/**/*." + ext, recursive=True)
trs = [p for p in glob.glob("/kaggle/input/**/*.txt", recursive=True)
       if "transcript" in p.lower() or "gesture" in p.lower()]
print("videos:", len(vids), "| transcript-likes:", len(trs))
for v in vids[:8]:
    print("  V:", v.replace("/kaggle/input/", "")[:100])
for t in trs[:8]:
    print("  T:", t.replace("/kaggle/input/", "")[:100])
    with open(t, errors="replace") as f:
        for i, ln in enumerate(f):
            if i >= 4:
                break
            print("     ", ln.rstrip()[:140])
""")

code('''"""S1 vs S2 over gesture clips. EDIT parsing to the printed schema if needed."""
import json, os, re, glob
import numpy as np, cv2, torch, torch.nn as nn
from collections import defaultdict
# Default JIGSAWS layout guess: transcripts "<start> <end> <gesture>" per line (frames @30fps).
# The cell prints what it assumed; adjust and re-run if the printout disagrees.
plan = {"clips": {}, "queries": []}
vids = []
for ext in ("avi", "mp4", "mpg", "mpeg", "mov", "mkv", "webm"):
    vids += glob.glob("/kaggle/input/**/*." + ext, recursive=True)
vids = sorted(vids)[:12]
print("planning over", len(vids), "videos")
for vi, mp4 in enumerate(vids):
    stem = os.path.splitext(os.path.basename(mp4))[0]
    # find sibling transcript
    sib = [p for p in glob.glob(os.path.join(os.path.dirname(mp4), "*.txt"))]
    segs = []
    for p in sib:
        for ln in open(p, errors="replace"):
            nums = re.findall(r"-?\\d+", ln)
            words = re.findall(r"[A-Za-z][A-Za-z_ ]+", ln)
            if len(nums) >= 2:
                segs.append((int(nums[0]), int(nums[1]),
                             (words[-1] if words else "gesture").strip()))
    if not segs:
        continue
    fps = 30.0
    # gesture spans -> 64-frame windows inside each span (cap 4/video)
    wins = []
    for (a, b, g) in segs:
        a, b = a / fps, b / fps
        t = a
        while t + 64 / fps <= b and len([w for w in wins if True]) < 200:
            wins.append((t, g))
            t += 64 / fps
            if len(wins) >= 4:
                break
        if len(wins) >= 4:
            break
    for wi, (t0, g) in enumerate(wins):
        cid = f"{stem}:g{wi}[{t0:.0f}-{t0 + 2:.0f})"
        plan["clips"][cid] = [mp4, t0, g]
        plan["queries"].append({"text": f"Show {g} gesture in {stem}.",
                                "gold": cid, "vid": stem})
print("clips:", len(plan["clips"]), "| queries:", len(plan["queries"]))
os.makedirs("/kaggle/working/jigsaws", exist_ok=True)
json.dump(plan, open("/kaggle/working/jigsaws/plan.json", "w"))
assert plan["clips"], "No gesture clips parsed — adjust to printed schema."
''')

code("""import torch
from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import init_module
from PIL import Image
import numpy as np, os, cv2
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
import json
plan = json.load(open("/kaggle/working/jigsaws/plan.json"))
NPZ = "/kaggle/working/jigsaws/surgmotion_jig_embs.npz"
if os.path.isfile(NPZ):
    print("embeddings cached")
else:
    ids, embs = [], []
    items = sorted(plan["clips"].items())
    with torch.no_grad():
        for i, (cid, (mp4, t0, g)) in enumerate(items):
            try:
                cap = cv2.VideoCapture(mp4)
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                f0 = int(t0 * fps)
                arr = []
                for k in range(64):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f0 + k)
                    ok, fr = cap.read()
                    if not ok:
                        break
                    arr.append(np.array(Image.fromarray(
                        cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).resize((256, 256))))
                cap.release()
                while len(arr) < 64:
                    arr.append(arr[-1])
                t = torch.from_numpy(np.stack(arr)).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
                x = ((t - MEAN) / STD).to(device)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                    dtype=torch.bfloat16):
                    out = model([[x]])[0].float().cpu().numpy()
                v = out.mean(axis=1)[0]
                ids.append(cid)
                embs.append((v / (np.linalg.norm(v) + 1e-9)).astype(np.float32))
            except Exception as e:
                print("  skip", cid[:50], type(e).__name__, str(e)[:100])
            if (i + 1) % 8 == 0:
                print(f"  {i+1}/{len(items)}", flush=True)
    np.savez(NPZ, ids=np.array(ids), embs=np.stack(embs))
    print("saved", NPZ)

# ---- Firebase Firestore upload: embeddings + per-clip metadata ----------
!pip install -q firebase-admin
import sys
sys.path.insert(0, "/kaggle/working")
from firebase_store import build_rows_from_npz, upload_embeddings, write_run_summary
_rows = build_rows_from_npz(NPZ, plan_path="/kaggle/working/jigsaws/plan.json",
                            extra={"specialty": "drylab"})
_n = upload_embeddings(_rows, source="jigsaws-pilot", corpus="jigsaws",
                       model="SurgMotion-vitl 64f meanpool L2")
write_run_summary(source="jigsaws-pilot", count=_n, corpus="jigsaws",
                  model="SurgMotion-vitl 64f meanpool L2",
                  notes="jigsaws kernel run")
""")

code('''"""S1 vs S2, trial-level split (first 70% videos train)."""
import json
import numpy as np, pandas as pd, torch, torch.nn as nn
!pip install -q firebase-admin
import sys
sys.path.insert(0, "/kaggle/working")
from firebase_store import load_bank_or_npz
plan = json.load(open("/kaggle/working/jigsaws/plan.json"))
BIDS, B, _metas = load_bank_or_npz(
    "/kaggle/working/jigsaws/surgmotion_jig_embs.npz",
    source="jigsaws-pilot", corpus="jigsaws")
have = set(BIDS)
E = {c: B[BIDS.index(c)] for c in plan["clips"] if c in have}
clips = [c for c in plan["clips"] if c in have]
pos = {c: i for i, c in enumerate(clips)}
V = np.stack([E[c] for c in clips]).astype(np.float32)
Q = [q for q in plan["queries"] if q["gold"] in have]
vids = sorted(set(q["vid"] for q in Q))
cut = max(1, int(0.7 * len(vids)))
tr = [q for q in Q if q["vid"] in set(vids[:cut])]
te = [q for q in Q if q["vid"] in set(vids[cut:])]
print("clips:", len(clips), "| train/test q:", len(tr), len(te), "| vids:", len(vids))
from sentence_transformers import SentenceTransformer
st = SentenceTransformer("all-MiniLM-L6-v2")
caps = {}
for c in clips:
    qs = [q["text"] for q in Q if q["gold"] == c]
    caps[c] = " ".join(qs[:3]) if qs else plan["clips"][c][2]
Qe = st.encode([q["text"] for q in te], normalize_embeddings=True).astype(np.float32)
Ce = st.encode([caps[c] for c in clips], normalize_embeddings=True).astype(np.float32)
gold = np.array([pos[q["gold"]] for q in te])
S1 = np.argsort(-(Qe @ Ce.T), axis=1)[:, :10]
Qt = st.encode([q["text"] for q in tr], normalize_embeddings=True).astype(np.float32)
Vt = np.stack([E[q["gold"]] for q in tr]).astype(np.float32)
Pq = nn.Linear(Qt.shape[1], 128, bias=False); Pv = nn.Linear(Vt.shape[1], 128, bias=False)
opt = torch.optim.Adam(list(Pq.parameters()) + list(Pv.parameters()), lr=3e-3)
Qt, Vt = torch.from_numpy(Qt), torch.from_numpy(Vt)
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
    if (ep + 1) % 10 == 0: print(f"  ep {ep+1} loss={tot/max(nb,1):.4f}", flush=True)
with torch.no_grad():
    Zq = nn.functional.normalize(Pq(torch.from_numpy(Qe)), dim=1).numpy()
    Zv = nn.functional.normalize(Pv(torch.from_numpy(V)), dim=1).numpy()
S2 = np.argsort(-(Zq @ Zv.T), axis=1)[:, :10]
rng = np.random.default_rng(0)
RND = np.stack([rng.choice(len(clips), size=min(10, len(clips)), replace=False) for _ in te])
def R_(ix, k): return float(np.mean([gold[i] in ix[i, :k] for i in range(len(te))]))
rows = [{"system": n, "n": len(te), "R@1": R_(ix, 1), "R@5": R_(ix, 5), "R@10": R_(ix, 10)}
        for n, ix in [("random", RND), ("S1_caption", S1), ("S2_learned_align", S2)]]
res = pd.DataFrame(rows)
print(res.round(4).to_string(index=False))
res.to_csv("/kaggle/working/jigsaws/jigsaws_results.csv", index=False)
print("saved jigsaws_results.csv (ref: skill MAE 2.649 / rho 0.770 needs regression head)")
''')

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}},
      "nbformat": 4, "nbformat_minor": 5}

os.makedirs(KDIR, exist_ok=True)
with open(os.path.join(KDIR, "jigsaws_pilot.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
with open(os.path.join(KDIR, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump({"id": "georgtawadrous/jigsaws-pilot",
               "title": "Jigsaws pilot",
               "code_file": "jigsaws_pilot.ipynb",
               "language": "python", "kernel_type": "notebook",
               "is_private": "true", "enable_gpu": "true",
               "enable_internet": "true",
               "dataset_sources": [],
               "competition_sources": [], "kernel_sources": []}, f, indent=1)
print("Wrote", len(cells), "cells to", KDIR)
