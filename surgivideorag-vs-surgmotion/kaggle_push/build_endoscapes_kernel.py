"""Endoscapes CVS-QA + grounding benchmark kernel.

Downloads the public Endoscapes2023 zip (S3, CC BY-NC-SA 4.0), parses COCO bbox
+ CVS annotations with official video splits, builds a safety-oriented QA
benchmark (CVS criteria evidence retrieval + anatomy grounding), evaluates S1
MiniLM retrieval. NOTE: ships annotated stills, not contiguous video, so this
is the text-side QA benchmark; the SurgMotion-embedding temporal extension
needs full videos (same anatomy as Cholec80/CholecT50).
Push: kaggle kernels push -p kaggle_push/endoscapes_kernel
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(HERE, "endoscapes_kernel")

cells = []

def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})

def code(text):
    cells.append({"cell_type": "code", "metadata": {},
                  "execution_count": None, "outputs": [], "source": text})

md("""# Endoscapes: CVS safety QA + anatomy grounding (known benchmark)

Public S3 zip, CC BY-NC-SA 4.0. 201 cholecystectomy videos; CVS201 (11,090
frames, 3-expert tags), BBox201 (1,933 frames, 6 classes), Seg50 (493 + masks).
Official train/val/test video splits. Stills only — no contiguous video, so
SurgMotion-64f embeddings do not apply; this kernel is the QA/grounding
benchmark + S1 baseline the temporal extension will build on.
""")

code("""!pip install -q sentence-transformers
import os
print("internet + deps ok")
""")

code("""import subprocess, os
URL = "https://s3.unistra.fr/camma_public/datasets/endoscapes/endoscapes.zip"
DST = "/kaggle/working/endoscapes.zip"
OUT = "/kaggle/working/endoscapes"
if not os.path.isdir(OUT) or not os.listdir(OUT):
    print("downloading (several GB)…", flush=True)
    subprocess.run(["wget", "-q", "-c", "-O", DST, URL], check=True)
    print("downloaded %.2f GB" % (os.path.getsize(DST) / 1e9))
    import zipfile
    print("unzipping…", flush=True)
    with zipfile.ZipFile(DST) as z:
        z.extractall(OUT)
    os.remove(DST)
import glob
# resolve root (zip may nest everything one folder down)
cands = glob.glob(OUT + "/**/train_vids.txt", recursive=True)
ROOT = os.path.dirname(cands[0]) if cands else OUT
open(os.path.join(OUT, "ROOT.txt"), "w").write(ROOT)
print("top-level:", sorted(os.listdir(OUT))[:20])
print("ROOT:", ROOT)
print("splits:", [f for f in ["train_vids.txt", "val_vids.txt", "test_vids.txt"]
                  if os.path.isfile(os.path.join(ROOT, f))])
""")

code("""import json, glob, os
from collections import Counter, defaultdict
_R = "/kaggle/working/endoscapes"
import os as _os
E = open(_R + "/ROOT.txt").read().strip() if _os.path.isfile(_R + "/ROOT.txt") else _R
# official splits
splits = {}
for s in ["train", "val", "test"]:
    p = os.path.join(E, f"{s}_vids.txt")
    if os.path.isfile(p):
        # robust: keep every non-empty token (ids may be non-numeric)
        splits[s] = set(x.strip() for x in open(p).read().split() if x.strip())
print("split sizes:", {k: len(v) for k, v in splits.items()})
print("split sample:", {k: sorted(v)[:5] for k, v in splits.items()})
# BBox COCO (train split sample): class names + annotation density
coco = json.load(open(os.path.join(E, "train", "annotation_coco.json")))
cats = {c["id"]: c["name"] for c in coco["categories"]}
print("classes:", cats)
img2ann = defaultdict(list)
for a in coco["annotations"]:
    img2ann[a["image_id"]].append(a["category_id"])
print("train images:", len(coco["images"]), "| annotated:", len(img2ann))
print("objects/image hist:", Counter(len(v) for v in img2ann.values()))
# CVS metadata
import csv
meta = os.path.join(E, "all_metadata.csv")
with open(meta, newline="") as f:
    r = csv.DictReader(f)
    cols = r.fieldnames
    rows = list(r)
print("metadata cols:", cols)
print("metadata rows:", len(rows))
json.dump({"classes": cats, "n_train_imgs": len(coco["images"])},
          open("/kaggle/working/endoscapes/schema.json", "w"))
""")

code('''"""CVS-QA + grounding benchmark from BBox201 + CVS tags (train split demo)."""
import json, os, glob
from collections import defaultdict
_R = "/kaggle/working/endoscapes"
import os as _os
E = open(_R + "/ROOT.txt").read().strip() if _os.path.isfile(_R + "/ROOT.txt") else _R
coco = json.load(open(os.path.join(E, "train", "annotation_coco.json")))
cats = {str(c["id"]): c["name"] for c in coco["categories"]}
img_name = {i["id"]: i["file_name"] for i in coco["images"]}
img2cls = defaultdict(set)
for a in coco["annotations"]:
    img2cls[a["image_id"]].add(str(a["category_id"]))
# caption per frame = visible anatomies/tools (evidence text)
caps, ids = [], []
for iid, clss in img2cls.items():
    caps.append("Visible: " + ", ".join(cats[c].replace("_", " ") for c in sorted(clss)) + ".")
    ids.append(img_name.get(iid, str(iid)))
print("captioned frames:", len(caps))
# QA pairs: anatomy-grounding (template) — CVS-criteria QA joins metadata next cell
Q = []
for c in cats.values():
    q = f"Show frames where {c.replace('_', ' ')} is visible."
    gold = [i for i, cl in enumerate(img2cls.values()) if c in [cats[x] for x in cl]]
    if gold:
        Q.append({"text": q, "gold": gold, "type": "grounding", "target": c})
print("grounding queries:", len(Q))
json.dump({"captions": caps, "ids": ids,
           "queries": [{"text": q["text"], "gold": q["gold"], "type": q["type"]} for q in Q]},
          open("/kaggle/working/endoscapes/qa_bench.json", "w"))
''')

code("""import json
import numpy as np
from sentence_transformers import SentenceTransformer
b = json.load(open("/kaggle/working/endoscapes/qa_bench.json"))
st = SentenceTransformer("all-MiniLM-L6-v2")
Ce = st.encode(b["captions"], normalize_embeddings=True).astype(np.float32)
Qe = st.encode([q["text"] for q in b["queries"]], normalize_embeddings=True).astype(np.float32)
S = Qe @ Ce.T
for k in [1, 5, 10]:
    hits = []
    for i, q in enumerate(b["queries"]):
        top = set(np.argsort(-S[i])[:k].tolist())
        hits.append(len(top & set(q["gold"])) / min(k, len(q["gold"])))
    print(f"S1 grounding Recall@{k}: {np.mean(hits):.3f} (n={len(b['queries'])})")
import pandas as pd
pd.DataFrame([{"system": "S1_caption", "n": len(b["queries"])}]).to_csv(
    "/kaggle/working/endoscapes/endoscapes_results.csv", index=False)
print("saved qa_bench.json + endoscapes_results.csv")
print("NEXT: CVS-criteria QA (join all_metadata.csv tags), S2 on Cholec80-video embeddings (same anatomy).")
""")

code('''"""CVS-criteria evidence retrieval from all_metadata.csv (58k ROI frames)."""
import csv
import numpy as np
from sentence_transformers import SentenceTransformer
_R = "/kaggle/working/endoscapes"
E = open(_R + "/ROOT.txt").read().strip()
with open(os.path.join(E, "all_metadata.csv"), newline="") as f:
    rows = list(csv.DictReader(f))
def val(r, c):
    try:
        return float(r[c])
    except Exception:
        return 0.0
# frame caption: CVS state + criteria (evidence text a reviewer would write)
caps, meta = [], []
for r in rows:
    c1, c2, c3 = val(r, "C1"), val(r, "C2"), val(r, "C3")
    s = f"Frame {r['vid']}_{r['frame']}: CVS criteria C1={c1:g} C2={c2:g} C3={c3:g}."
    s += " CVS achieved." if (c1 >= 1 and c2 >= 1 and c3 >= 1) else " CVS not achieved."
    caps.append(s)
    meta.append((r["vid"], r["frame"], c1, c2, c3))
print("cvs frames:", len(caps))
st = SentenceTransformer("all-MiniLM-L6-v2")
Ce = st.encode(caps, normalize_embeddings=True, batch_size=256, show_progress_bar=True).astype(np.float32)
QDEF = [("frames where CVS criterion 1 is satisfied", lambda m: m[2] >= 1),
        ("frames where CVS criterion 2 is satisfied", lambda m: m[2 + 1] >= 1),
        ("frames where CVS criterion 3 is satisfied", lambda m: m[4] >= 1),
        ("frames where the critical view of safety is achieved", lambda m: m[2] >= 1 and m[3] >= 1 and m[4] >= 1)]
Qe = st.encode([q for q, _ in QDEF], normalize_embeddings=True).astype(np.float32)
S = Qe @ Ce.T
import pandas as pd
out = []
for (q, fn), s in zip(QDEF, S):
    gold = np.array([i for i, m in enumerate(meta) if fn(m)])
    print(f"{q}: positives={len(gold)}", flush=True)
    for k in [1, 5, 10, 50]:
        top = set(np.argsort(-s)[:k].tolist())
        rec = len(top & set(gold.tolist())) / min(k, len(gold)) if len(gold) else 0.0
        out.append({"system": "S1_caption", "query": q, "k": k, "recall": rec,
                    "n_pos": len(gold), "n": len(caps)})
        if k in (5, 50):
            print(f"  Recall@{k}: {rec:.3f}")
pd.DataFrame(out).to_csv("/kaggle/working/endoscapes/cvs_results.csv", index=False)
print("saved cvs_results.csv")
''')

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}},
      "nbformat": 4, "nbformat_minor": 5}

os.makedirs(KDIR, exist_ok=True)
with open(os.path.join(KDIR, "endoscapes_qa.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
with open(os.path.join(KDIR, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump({"id": "georgtawadrous/endoscapes-qa",
               "title": "Endoscapes qa",
               "code_file": "endoscapes_qa.ipynb",
               "language": "python", "kernel_type": "notebook",
               "is_private": "true", "enable_gpu": "false",
               "enable_internet": "true",
               "dataset_sources": [],
               "competition_sources": [], "kernel_sources": []}, f, indent=1)
print("Wrote", len(cells), "cells to", KDIR)
