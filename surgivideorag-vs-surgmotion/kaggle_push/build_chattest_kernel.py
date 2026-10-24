"""Chat-logic test kernel (headless): bank assembly + leave-one-out coherence +
sample chat() answers. No ckpt needed (encoder already proven); uses the
surgrag-embeddings + ssg-qa datasets.
Push: kaggle kernels push -p kaggle_push/chattest_kernel
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
KDIR = os.path.join(HERE, "chattest_kernel")

cells = []

def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})

def code(text):
    cells.append({"cell_type": "code", "metadata": {},
                  "execution_count": None, "outputs": [], "source": text})

md("""# Chat-logic test (headless)

Tests `demo/chat_app.py` pipeline without a webcam/Gradio: bank assembly,
leave-one-clip-out same-video coherence, and sample `chat()` answers.
Datasets: `ssg-qa` + `surgrag-embeddings`.
""")

code("""!pip install -q sentence-transformers scikit-learn
import torch, sklearn
print("deps ok")
""")

code("""import os, glob, shutil, base64
W = "/kaggle/working"
os.makedirs(f"{W}/results_real", exist_ok=True)
os.makedirs(f"{W}/results_ent", exist_ok=True)
os.makedirs(f"{W}/surgrag_pilot", exist_ok=True)
os.makedirs(f"{W}/demo", exist_ok=True)
# Prefer attached dataset; fall back to embedded payload (cells below).
E = "/kaggle/input/surgrag-embeddings"
if os.path.isdir(E):
    print("embeddings input:", sorted(os.listdir(E)))
    shutil.copy(f"{E}/surgmotion_embs.npz", f"{W}/results_real/surgmotion_embs.npz")
    shutil.copy(f"{E}/surgmotion_ent_embs.npz", f"{W}/results_ent/surgmotion_ent_embs.npz")
else:
    print("no embeddings dataset; using embedded payload")
print("ssg-qa:", len(glob.glob("/kaggle/input/ssg-qa/**/VID*", recursive=True)), "VID dirs")
""")

import base64 as _b64
import numpy as _np
from collections import defaultdict as _dd
# Full chole bank (22, needed for caption test) + 2 clips/video ENT subset
# (keeps the pushed notebook small; coherence/chat logic identical).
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
print("ent subset:", len(_sub_ids), "clips")
_EXPECT = 22 + len(_sub_ids)
for _name, _raw, _dst in [
        ("chole npz", open(os.path.join(SRC, "results_real", "surgmotion_embs.npz"), "rb").read(),
         "/kaggle/working/results_real/surgmotion_embs.npz"),
        ("ent-subset npz", _sub_raw,
         "/kaggle/working/results_ent/surgmotion_ent_embs.npz")]:
    _b64s = _b64.b64encode(_raw).decode()
    # chunk to keep JSON lines manageable
    _chunks = [_b64s[_i:_i + 8000] for _i in range(0, len(_b64s), 8000)]
    _src_lines = "".join(f'    "{c}"\n' for c in _chunks)
    code(f"import os, base64\n_DST = \"{_dst}\"\n"
         f"if not os.path.isfile(_DST):\n"
         f"    _B = [\n{_src_lines}    ]\n"
         f"    open(_DST, 'wb').write(base64.b64decode(''.join(_B)))\n"
         f"print('payload {_name}:', os.path.getsize(_DST))")

with open(os.path.join(SRC, "surgrag_pilot", "data_loader.py"), encoding="utf-8") as f:
    dl_src = f.read()
code("%%writefile /kaggle/working/surgrag_pilot/__init__.py\n" + '"""pilot pkg."""\n')
code("%%writefile /kaggle/working/surgrag_pilot/data_loader.py\n" + dl_src)

with open(os.path.join(SRC, "demo", "chat_app.py"), encoding="utf-8") as f:
    chat_src = f.read()
# point SSG-QA at the attached Kaggle dataset instead of the local relative path
chat_src = chat_src.replace(
    'ssg = os.path.join(ROOT, "..", "surgiVideoRAG", "ssg-qa", "ssg-qa")',
    'ssg = "/kaggle/input/ssg-qa/ssg-qa"')
code("%%writefile /kaggle/working/demo/chat_app.py\n" + chat_src)

code("""import sys
sys.path.insert(0, "/kaggle/working")
import demo.chat_app as A
A.load_reference_banks()
""" + f"""print("TEST 1 bank size:", len(A.VID_BANK), "(expect {_EXPECT})")
assert len(A.VID_BANK) == {_EXPECT}, "bank incomplete"
""" + """import numpy as np
V = np.stack(A.VID_BANK)
# TEST 2: leave-one-clip-out — nearest neighbor excluding self should often be same video
tags = [c[1] for c in A.CAP_BANK]
S = V @ V.T
np.fill_diagonal(S, -1e9)
nn = S.argmax(axis=1)
hit = np.mean([tags[i].split(":")[0] == tags[j].split(":")[0] for i, j in enumerate(nn)])
print(f"TEST 2 same-video NN rate: {hit:.3f} (temporal coherence signal)")
# TEST 3: caption coverage
nocap = sum(1 for c in A.CAP_BANK if not c[2] or len(c[2]) < 10)
print(f"TEST 3 clips with thin captions: {nocap}/{len(A.CAP_BANK)}")
# TEST 4: chat() answers (MiniLM or keyword fallback).
# Simulate an analyzed video: chat() guards on STATE["embs"], so inject one clip.
A.STATE["embs"] = [A.VID_BANK[0]]
A.STATE["spans"] = [(0, 64)]
for q in ["Where is the grasper retracting tissue?",
          "Show me myringotomy tube insertion moments",
          "What happens during debris clearance?"]:
    print("Q:", q)
    print("A:", A.chat(q, [])[:400])
    print("---")
print("ALL CHAT-LOGIC TESTS DONE")
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}},
      "nbformat": 4, "nbformat_minor": 5}

os.makedirs(KDIR, exist_ok=True)
with open(os.path.join(KDIR, "chattest.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
with open(os.path.join(KDIR, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump({"id": "georgtawadrous/chat-logic-test",
               "title": "Chat logic test",
               "code_file": "chattest.ipynb",
               "language": "python", "kernel_type": "notebook",
               "is_private": "true", "enable_gpu": "false",
               "enable_internet": "true",
               "dataset_sources": ["georgtawadrous/ssg-qa"],
               "competition_sources": [], "kernel_sources": []}, f, indent=1)
print("Wrote", len(cells), "cells to", KDIR)
