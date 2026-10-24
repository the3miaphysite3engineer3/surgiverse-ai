"""Builds the Kaggle push bundle for the SurgVideoRAG-vs-SurgMotion pilot.

Emits (no auth needed to build):
  kaggle_push/ssgqa_dataset/dataset-metadata.json  (+ ssg-qa.zip copied in)
  kaggle_push/pilot_kernel/surgrag_kaggle_pilot.ipynb
  kaggle_push/pilot_kernel/kernel-metadata.json    (username placeholder)

After `kaggle.json` login, run:
  kaggle datasets create -p kaggle_push/ssgqa_dataset
  # patch <USER> in kernel-metadata.json dataset_sources, then:
  kaggle kernels push -p kaggle_push/pilot_kernel
  kaggle kernels status <USER>/surgrag-pilot
"""
import json, os, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)  # surgivideorag-vs-surgmotion/
PUSH = os.path.join(SRC, "kaggle_push")
KDIR = os.path.join(PUSH, "pilot_kernel")
DDIR = os.path.join(PUSH, "ssgqa_dataset")
USER = "georgtawadrous"  # Kaggle owner; dataset reuses existing georgtawadrous/ssg-qa
DATASET_SLUG = "georgtawadrous/ssg-qa"

MODULES = ["__init__.py", "data_loader.py", "encoders.py",
           "strategies.py", "train_alignment.py", "evaluate.py"]

cells = []

def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})

def code(text):
    cells.append({"cell_type": "code", "metadata": {},
                  "execution_count": None, "outputs": [], "source": text})

md("""# SurgVideoRAG vs SurgMotion — pilot on Kaggle (GPU optional)

Runs the Strategy 1 / 2 / 3 text→clip retrieval ablation on **SSG-QA**
(the full 50-VID set, not the 2-VID local subset).

Inputs (attached dataset): `georgtawadrous/ssg-qa` (extracted VID folders).
Outputs: `retrieval_results.csv/.json` + `recall_bars.png` in `/kaggle/working`.
""")

code("""import torch, sklearn, pandas, numpy
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
""")

code("""import glob as g, os, zipfile
zips = g.glob("/kaggle/input/**/ssg-qa.zip", recursive=True)
if zips:
    print("dataset zip:", zips[0])
    out = "/kaggle/working/ssg-qa"
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(zips[0]) as z:
        print(f"{len(z.namelist())} members; extracting…")
        z.extractall(out)
    base = out
else:
    # pre-extracted dataset (e.g. georgtawadrous/ssg-qa): find VID* dirs directly
    base = "/kaggle/input"
vid_dirs = g.glob(base + "/**/VID*", recursive=True)
assert vid_dirs, "No VID* dirs found under Kaggle inputs."
ROOT = os.path.dirname(vid_dirs[0])
print("SSGQA_ROOT =", ROOT, "| VID dirs:", len(g.glob(ROOT + "/VID*")))
""")

md("""## Pilot package sources (written to `/kaggle/working`, same code as the local repo)""")
code("""import os
os.makedirs("/kaggle/working/surgrag_pilot", exist_ok=True)
print("package dir ready")""")
for mod in MODULES:
    with open(os.path.join(SRC, "surgrag_pilot", mod), encoding="utf-8") as f:
        src = f.read()
    code(f"%%writefile /kaggle/working/surgrag_pilot/{mod}\n" + src)

with open(os.path.join(SRC, "run_pilot.py"), encoding="utf-8") as f:
    run_src = f.read()
# Kaggle port: discover SSGQA_ROOT automatically, default outdir /kaggle/working/results_kaggle
run_src = run_src.replace(
    'DEFAULT_SSGQA = r"C:\\Users\\HP DRAGONFLY\\Downloads\\SurgiVerse\\ai\\surgiVideoRAG\\ssg-qa\\ssg-qa"',
    'DEFAULT_SSGQA = os.environ.get("SSGQA_ROOT", "/kaggle/working/ssg-qa")')
# NOTE: do NOT prepend imports — run_pilot.py already imports os, and any line
# before `from __future__ import annotations` is a SyntaxError.
code("%%writefile /kaggle/working/run_pilot.py\n" + run_src)

md("""## Run: 8 train VIDs → 2 held-out test VIDs (leakage-proof, case-level split)""")
code("""import os
os.environ["SSGQA_ROOT"] = ROOT  # discovered above
%cd /kaggle/working
!python run_pilot.py --train_vids VID01 VID02_clean VID04 VID05 VID06 VID08 VID10 VID12 --test_vids VID79 VID80 --max_frames 60 --epochs 60 --proj_dim 64 --outdir /kaggle/working/results_kaggle
""")

md("""## Results""")
code("""import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display
df = pd.read_csv("/kaggle/working/results_kaggle/retrieval_results.csv")
display(df.round(4))
order = ["random", "uniform", "S1_caption", "S3_bridge_rerank", "S2_learned_align"]
d = df.set_index("system").loc[[s for s in order if s in set(df["system"])]]
fig, ax = plt.subplots(figsize=(9, 4.5))
x = range(len(d)); w = 0.22
for j, k in enumerate(["R@1", "R@5", "R@10"]):
    ax.bar([i + j * w for i in x], d[k], width=w, label=k)
ax.set_xticks([i + w for i in x]); ax.set_xticklabels(d.index, rotation=15, ha="right")
ax.set_ylabel("Recall"); ax.legend(); ax.set_title("Text-to-clip retrieval (Kaggle, held-out VIDs)")
fig.tight_layout(); fig.savefig("/kaggle/working/results_kaggle/recall_bars.png", dpi=140)
print("wrote results_kaggle/recall_bars.png")
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}},
      "nbformat": 4, "nbformat_minor": 5}

os.makedirs(KDIR, exist_ok=True)
os.makedirs(DDIR, exist_ok=True)
with open(os.path.join(KDIR, "surgrag_kaggle_pilot.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

with open(os.path.join(KDIR, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump({"id": f"{USER}/surgvideorag-vs-surgmotion-pilot",
               "title": "SurgVideoRAG vs SurgMotion pilot",
               "code_file": "surgrag_kaggle_pilot.ipynb",
               "language": "python", "kernel_type": "notebook",
               "is_private": "true", "enable_gpu": "true",
               "enable_internet": "false",
               "dataset_sources": [DATASET_SLUG],
               "competition_sources": [], "kernel_sources": []}, f, indent=1)

with open(os.path.join(DDIR, "dataset-metadata.json"), "w", encoding="utf-8") as f:
    json.dump({"title": "SSG-QA surgical VQA annotations",
               "id": f"{USER}/ssg-qa-surgical-vqa",
               "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}, f, indent=1)

print("Dataset: reusing existing", DATASET_SLUG, "(no upload needed).")
print("Wrote", len(cells), "cells to", KDIR)
