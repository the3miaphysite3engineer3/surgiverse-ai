# -*- coding: utf-8 -*-
"""Sanity: embed Icahn windows with the local encoder; expect self-retrieval
rank 1 vs the Supabase bank if the query path is correct."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage_ent_pilot import load_model, BANK_NPZ

import cv2, torch
from PIL import Image

ICAHN = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "ent_frames", "icahn1")
d = np.load(BANK_NPZ, allow_pickle=True)
ids = [str(i) for i in d["ids"]]
B = d["embs"]; B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)

model, device = load_model()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1,1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1,1)

def embed_files(paths):
    imgs = [np.array(Image.open(p).convert("RGB").resize((256,256))) for p in paths]
    x = torch.from_numpy(np.stack(imgs)).permute(3,0,1,2).unsqueeze(0).float()/255.0
    x = ((x-MEAN)/STD).to(device)
    with torch.no_grad():
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            o = model([[x]])[0].float().cpu().numpy()
    v = o.mean(axis=1)[0]
    return v/(np.linalg.norm(v)+1e-9)

files = sorted(os.listdir(ICAHN))
# clip0 = frames 0..63 (1fps), clip2 = frames 128..175
for name, lo in (("icahn clip0-self", 0), ("icahn clip2-self", 128)):
    ps = [os.path.join(ICAHN, f) for f in files[lo:lo+64]]
    v = embed_files(ps)
    sc = B @ v
    order = np.argsort(-sc)[:5]
    print(name)
    for i in order:
        print(f"   {ids[i][:60]:60s} cos={float(sc[i]):.4f}")
