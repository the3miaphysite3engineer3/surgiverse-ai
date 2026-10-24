"""ClipCap-style video describer: frozen GPT-2 + trained mapper from SurgMotion.

SurgMotion can never 'speak' on its own (no text space). The standard fix:
freeze a small LLM, train ONLY a lightweight mapper that converts one 1024-dim
clip vector into 10 prefix embeddings the LLM continues as English.
Training pairs = chole clip embeddings (surgrag-embeddings dataset) x SSG-QA
Q+A captions (ssg-qa dataset), split by VID. No ckpt, no secret needed.
Push: kaggle kernels push -p kaggle_push/cap_kernel
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
KDIR = os.path.join(HERE, "cap_kernel")

cells = []

def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})

def code(text):
    cells.append({"cell_type": "code", "metadata": {},
                  "execution_count": None, "outputs": [], "source": text})

md("""# Making SurgMotion describe video (ClipCap bridge)

Frozen GPT-2 (124M) + a trained MLP mapper: `1024-dim clip -> 10 prefix
embeddings -> English`. Only the mapper trains (~5M params). Pairs: chole
clip vectors x SSG-QA captions, held-out VIDs for testing. Datasets attached:
`surgrag-embeddings` + `ssg-qa`. No checkpoint or secret needed.
""")

code("""!pip install -q transformers
import torch
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
""")

code("""import os, shutil, glob
W = "/kaggle/working/cap"
os.makedirs(W, exist_ok=True)
E = None
for cand in ("/kaggle/input/surgmotion-embeddings", "/kaggle/input/surgrag-embeddings"):
    if os.path.isdir(cand):
        E = cand
        break
if E is None:  # dataset won't mount (known issue) -> embedded payload cell below fills it in
    E = "/kaggle/working/_embedded"
print("emb source:", E)
os.makedirs("/kaggle/working/cap", exist_ok=True)
NPZ = "/kaggle/working/cap/surgmotion_embs.npz"
if E != "/kaggle/working/_embedded":
    print("emb input:", sorted(os.listdir(E)))
    shutil.copy(os.path.join(E, "surgmotion_embs.npz"), NPZ)
else:
    print("waiting for embedded payload cell")
S = "/kaggle/input/ssg-qa/ssg-qa"
assert os.path.isdir(S), "Attach the ssg-qa dataset."
print("ssg-qa VIDs:", len(glob.glob(S + "/VID*")))
""")

with open(os.path.join(SRC, "surgrag_pilot", "data_loader.py"), encoding="utf-8") as f:
    dl_src = f.read()
code("%%writefile /kaggle/working/surgrag_pilot/__init__.py\n" + '"""pkg"""\n')
code("%%writefile /kaggle/working/surgrag_pilot/data_loader.py\n" + dl_src)

import base64 as _b64
with open(os.path.join(SRC, "results_real", "surgmotion_embs.npz"), "rb") as _f:
    _b64s = _b64.b64encode(_f.read()).decode()
_chunks = [_b64s[_i:_i + 8000] for _i in range(0, len(_b64s), 8000)]
_src_lines = "".join(f'    "{c}"\n' for c in _chunks)
code("import os, base64\n_NPZ = \"/kaggle/working/cap/surgmotion_embs.npz\"\n"
     "if not os.path.isfile(_NPZ):\n"
     f"    _B = [\n{_src_lines}    ]\n"
     "    open(_NPZ, 'wb').write(base64.b64decode(''.join(_B)))\n"
     "print('payload chole npz:', os.path.getsize(_NPZ))")

code('''"""Pairs: (clip vector, caption) from SSG-QA windows; VID-level split."""
import sys
sys.path.insert(0, "/kaggle/working")
import numpy as np, re, glob
from surgrag_pilot.data_loader import load_ssgqa
d = np.load("/kaggle/working/cap/surgmotion_embs.npz", allow_pickle=True)
E = {str(i): e for i, e in zip(d["ids"], d["embs"])}
S = "/kaggle/input/ssg-qa/ssg-qa"
need = set(c.split(":")[0] for c in E)
_, queries = load_ssgqa(S, vids=sorted(need))
frame_q = {}
for _, r in queries.iterrows():
    frame_q.setdefault((r["vid"], int(r["frame"])), []).append(
        r["text"].strip() + " " + r["answer"].strip())
pairs = []
for cid in E:
    m = re.match(r"(VID\\d+)[^\\[]*\\[(\\d+)-(\\d+)\\)", cid)
    if not m:
        continue
    vid, s, e = m.group(1), int(m.group(2)), int(m.group(3))
    caps = []
    for fr in range(s, e):
        caps += frame_q.get((vid, fr), [])
    for c in caps[:12]:
        pairs.append((cid, c[:220]))
print("pairs:", len(pairs))
# VID-level split: VID79/VID80 held out
te = [p for p in pairs if p[0].startswith(("VID79:", "VID80:"))]
tr = [p for p in pairs if not p[0].startswith(("VID79:", "VID80:"))]
print("train/test pairs:", len(tr), len(te))
json.dump({"train": tr, "test": te}, open("/kaggle/working/cap/pairs.json", "w"))
''')

code('''"""ClipCap: MLP mapper 1024 -> 10 x GPT-2-768 prefix. GPT-2 frozen."""
import json, torch, torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Tokenizer
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = GPT2Tokenizer.from_pretrained("gpt2")
tok.pad_token = tok.eos_token
gpt = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
gpt.eval()
for p in gpt.parameters():
    p.requires_grad = False
D = gpt.config.n_embd
class Mapper(nn.Module):
    def __init__(self, d_in=1024, d_out=768, prefix=10):
        super().__init__()
        self.prefix = prefix
        self.net = nn.Sequential(nn.Linear(d_in, 512), nn.Tanh(),
                                 nn.Linear(512, 1024), nn.Tanh(),
                                 nn.Linear(1024, d_out * prefix))
        self.d_out = d_out
    def forward(self, x):
        return self.net(x).view(-1, self.prefix, self.d_out)
import numpy as np
d = np.load("/kaggle/working/cap/surgmotion_embs.npz", allow_pickle=True)
E = {str(i): e for i, e in zip(d["ids"], d["embs"])}
pairs = json.load(open("/kaggle/working/cap/pairs.json"))
mp = Mapper().to(device)
opt = torch.optim.AdamW(mp.parameters(), lr=2e-4, weight_decay=0.01)
def batch_of(rows):
    import random
    b = random.sample(rows, min(32, len(rows)))
    V = torch.from_numpy(np.stack([E[c] for c, _ in b])).to(device)
    T = tok([t for _, t in b], padding=True, truncation=True,
            max_length=60, return_tensors="pt")
    return V, T.input_ids.to(device), T.attention_mask.to(device)
mp.train()
for ep in range(25):
    tot = 0
    for _ in range(60):
        V, ids, mask = batch_of(pairs["train"])
        pre = mp(V)
        emb = gpt.transformer.wte(ids)
        inputs = torch.cat([pre, emb], dim=1)
        amask = torch.cat([torch.ones(pre.shape[:2], device=device), mask], dim=1)
        labels = torch.cat([torch.full((len(V), pre.shape[1]), -100, device=device,
                                       dtype=torch.long), ids], dim=1)
        loss = gpt(inputs_embeds=inputs, attention_mask=amask, labels=labels).loss
        opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item()
    print(f"ep {ep+1}/25 loss={tot/60:.4f}", flush=True)
torch.save(mp.state_dict(), "/kaggle/working/cap/mapper.pt")
print("saved mapper.pt")
''')

code('''"""Generate descriptions for held-out clips (greedy)."""
import json, torch
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer
device = "cuda" if torch.cuda.is_available() else "cpu"
exec(open("/kaggle/working/cap/mapper_def.py").read()) if False else None
# rebuild mapper (same arch as training cell)
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Tokenizer
tok = GPT2Tokenizer.from_pretrained("gpt2"); tok.pad_token = tok.eos_token
gpt = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
class Mapper(nn.Module):
    def __init__(self, d_in=1024, d_out=768, prefix=10):
        super().__init__()
        self.prefix = prefix
        self.net = nn.Sequential(nn.Linear(d_in, 512), nn.Tanh(),
                                 nn.Linear(512, 1024), nn.Tanh(),
                                 nn.Linear(1024, d_out * prefix))
        self.d_out = d_out
    def forward(self, x):
        return self.net(x).view(-1, self.prefix, self.d_out)
mp = Mapper().to(device)
mp.load_state_dict(torch.load("/kaggle/working/cap/mapper.pt", map_location=device))
mp.eval()
d = np.load("/kaggle/working/cap/surgmotion_embs.npz", allow_pickle=True)
E = {str(i): e for i, e in zip(d["ids"], d["embs"])}
pairs = json.load(open("/kaggle/working/cap/pairs.json"))
import random
random.seed(0)
shown = random.sample(pairs["test"], min(8, len(pairs["test"])))
out = []
with torch.no_grad():
    for cid, ref in shown:
        V = torch.from_numpy(E[cid][None]).to(device)
        pre = mp(V)
        gen = [tok.bos_token_id] if tok.bos_token_id is not None else [tok.eos_token_id]
        cur = torch.tensor([gen], device=device)
        for _ in range(40):
            emb = torch.cat([pre, gpt.transformer.wte(cur)], dim=1)
            am = torch.ones(1, emb.shape[1], device=device)
            nxt = gpt(inputs_embeds=emb, attention_mask=am).logits[0, -1].argmax()
            cur = torch.cat([cur, nxt[None, None]], dim=1)
            if int(nxt) == tok.eos_token_id:
                break
        txt = tok.decode(cur[0].tolist(), skip_special_tokens=True)
        out.append({"clip": cid, "reference": ref, "generated": txt})
        print("CLIP:", cid, "\\n  REF:", ref[:160], "\\n  GEN:", txt[:300], "\\n")
json.dump(out, open("/kaggle/working/cap/samples.json", "w"))
print("saved samples.json + mapper.pt (kernel outputs)")
''')

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}},
      "nbformat": 4, "nbformat_minor": 5}

os.makedirs(KDIR, exist_ok=True)
with open(os.path.join(KDIR, "cap_bridge.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
with open(os.path.join(KDIR, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump({"id": "georgtawadrous/cap-bridge",
               "title": "Cap bridge",
               "code_file": "cap_bridge.ipynb",
               "language": "python", "kernel_type": "notebook",
               "is_private": "true", "enable_gpu": "true",
               "enable_internet": "true",
               "dataset_sources": ["georgtawadrous/surgrag-embeddings",
                                   "georgtawadrous/ssg-qa"],
               "competition_sources": [], "kernel_sources": []}, f, indent=1)
print("Wrote", len(cells), "cells to", KDIR)
