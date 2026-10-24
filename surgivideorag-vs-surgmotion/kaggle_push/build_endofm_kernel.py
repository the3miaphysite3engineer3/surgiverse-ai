"""Endo-FM-dataset pilot: 580 CholecT45 mp4s + colonoscopy videos.

Inspect (the 1 txt = possible VID mapping), embed chole mp4s with REAL SurgMotion
(64 frames sampled per short clip), attempt SSG-QA join for S1-vs-S2; fallback:
scale/coherence report + embeddings for index-size ablation.
Ckpt: working path or HF_TOKEN secret. Attach: nekocat123/endo-fm (+ ssg-qa for join).
Push: kaggle kernels push -p kaggle_push/endofm_kernel

Embeddings + per-clip metadata (video, gesture/caption) are stored in
**Firebase Firestore** (collection `embeddings`, project surgivideorag) via the
`firebase_store` module; the npz remains as a local cache/fallback. Requires
the Kaggle secret FIREBASE_SERVICE_ACCOUNT.
"""
import base64
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(HERE, "endofm_kernel")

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

md("""# Endo-FM mix pilot: CholecT45 mp4s at scale

580 short chole mp4s + colonoscopy videos + 1 txt (mapping?). Goals: (1) find
the mapping to SSG-QA VIDs, (2) embed everything with real SurgMotion ViT-L,
(3) S1-vs-S2 if the join works, else scale/coherence + saved embeddings.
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
import glob
E = "/kaggle/input/nekocat123" if os.path.isdir("/kaggle/input/nekocat123") else "/kaggle/input"
print("inputs:", sorted(os.listdir("/kaggle/input")))
""")

code("""import glob, os
# the 1 txt + mp4 inventory + duration sample
txts = glob.glob("/kaggle/input/**/*.txt", recursive=True)
print("txt files:", txts)
for t in txts[:3]:
    print("---", t)
    with open(t, errors="replace") as f:
        for i, ln in enumerate(f):
            if i >= 8:
                break
            print("   ", ln.rstrip()[:160])
mp4s = sorted(glob.glob("/kaggle/input/**/CholecT45/*.mp4", recursive=True))
print("chole mp4s:", len(mp4s))
import cv2
for m in mp4s[:5] + mp4s[-2:]:
    c = cv2.VideoCapture(m)
    fps = c.get(cv2.CAP_PROP_FPS) or 0
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(c.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  {os.path.basename(m)} {n}fr@{fps:.0f}fps {w}x{h} {os.path.getsize(m)//1024}KB")
    c.release()
""")

code("""import torch
from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import init_module
from PIL import Image
import numpy as np, os, glob, cv2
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
os.makedirs("/kaggle/working/endofm", exist_ok=True)
NPZ = "/kaggle/working/endofm/surgmotion_endofm_embs.npz"
if os.path.isfile(NPZ):
    print("embeddings cached")
else:
    mp4s = sorted(glob.glob("/kaggle/input/**/CholecT45/*.mp4", recursive=True))
    ids, embs = [], []
    with torch.no_grad():
        for i, m in enumerate(mp4s):
            try:
                cap = cv2.VideoCapture(m)
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                idx = np.linspace(0, max(n - 1, 0), 64).astype(int)
                arr = []
                for fi in idx:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                    ok, fr = cap.read()
                    if ok:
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
                ids.append(os.path.basename(m))
                embs.append((v / (np.linalg.norm(v) + 1e-9)).astype(np.float32))
            except Exception as e:
                print("  skip", os.path.basename(m), type(e).__name__, str(e)[:100])
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(mp4s)}", flush=True)
    np.savez(NPZ, ids=np.array(ids), embs=np.stack(embs))
    print("saved", NPZ, np.stack(embs).shape)

# ---- Firebase Firestore upload: embeddings + per-clip metadata ----------
# No plan.json here (bare mp4 basenames); video_id is parsed from the filename.
!pip install -q firebase-admin
import sys
sys.path.insert(0, "/kaggle/working")
from firebase_store import build_rows_from_npz, upload_embeddings, write_run_summary
_rows = build_rows_from_npz(NPZ, plan_path=None,
                            extra={"specialty": "laparoscopy"})
_n = upload_embeddings(_rows, source="endofm-pilot", corpus="endofm-cholecT45",
                       model="SurgMotion-vitl 64f meanpool L2")
write_run_summary(source="endofm-pilot", count=_n, corpus="endofm-cholecT45",
                  model="SurgMotion-vitl 64f meanpool L2",
                  notes="endofm kernel run")
""")

code('''"""SSG-QA join attempt + S1-vs-S2 if mapping found; else coherence report."""
import json, os, re, glob
import numpy as np, pandas as pd, torch, torch.nn as nn
!pip install -q firebase-admin
import sys
sys.path.insert(0, "/kaggle/working")
from firebase_store import load_bank_or_npz
BIDS, E_mat, _metas = load_bank_or_npz(
    "/kaggle/working/endofm/surgmotion_endofm_embs.npz",
    source="endofm-pilot", corpus="endofm-cholecT45")
d = {"ids": np.array(BIDS), "embs": E_mat}
print("embeddings:", d["embs"].shape)
# mapping hunt: txt content / filename order vs VID frames (report, don't force)
print("TODO-verify: map 00001.mp4-style names to SSG-QA VIDs using the txt + durations above.")
print("If joinable: rerun the S1/S2 cell from realemb-pilot on this 580-clip index")
print("(= the index-size ablation: 22 -> 580 clips).")
# coherence sanity regardless of join
E = d["embs"].astype(np.float32)
S = E @ E.T
np.fill_diagonal(S, -1e9)
nn = S.argmax(axis=1)
print(f"mean top-1 (excl self) sim: {S[np.arange(len(E)), nn].mean():.3f}")
json.dump({"n": int(len(E)), "dim": int(E.shape[1])},
          open("/kaggle/working/endofm/endofm_summary.json", "w"))
print("saved endofm_summary.json")
''')

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}},
      "nbformat": 4, "nbformat_minor": 5}

os.makedirs(KDIR, exist_ok=True)
with open(os.path.join(KDIR, "endofm_pilot.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
with open(os.path.join(KDIR, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump({"id": "georgtawadrous/endofm-pilot",
               "title": "Endofm pilot",
               "code_file": "endofm_pilot.ipynb",
               "language": "python", "kernel_type": "notebook",
               "is_private": "true", "enable_gpu": "true",
               "enable_internet": "true",
               "dataset_sources": ["nekocat123/endo-fm", "georgtawadrous/ssg-qa"],
               "competition_sources": [], "kernel_sources": []}, f, indent=1)
print("Wrote", len(cells), "cells to", KDIR)
