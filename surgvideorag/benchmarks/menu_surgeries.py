# -*- coding: utf-8 -*-
"""Per-surgery benchmark menu: one row per source operation (VIDxx, _clean merged).

Columns: surgery id, surgery name (from the Supabase bank), labeled frames,
distinct states, frames whose exact state also exists in ANOTHER operation
(cross-operator twins = benchmarkable variations), sampled queries (cap 6/video).
"""
import json
import os
import sys
import urllib.request
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_retrieval import load_triplets  # noqa

SUPA = "https://aqjwzhvguijyhjvkagzw.supabase.co"
KEY = "sb_secret_gRddpYSdRsB3vUoAwpk1Rw_yHnFghGk"

meta = {}
try:
    req = urllib.request.Request(
        f"{SUPA}/rest/v1/embedding_videos?select=*&source=eq.firestore-full-v1&limit=500",
        headers={"apikey": KEY, "Authorization": "Bearer " + KEY,
                 "Accept": "application/json"},
    )
    for o in json.loads(urllib.request.urlopen(req, timeout=60).read().decode()):
        v = o.get("video_id") or o.get("vid") or o.get("id")
        if v:
            meta[v] = {k: o.get(k) for k in ("surgery_name", "video_title", "corpus", "clip_count")}
except Exception as e:
    print("metadata fetch failed:", e)

triplets = load_triplets()


def base(v):
    return v.replace("_clean", "")


by_state = defaultdict(list)  # exact (I,G,V) -> list of source videos
for zv, d in triplets.items():
    for f, t in d.get("frames", {}).items():
        by_state[(frozenset(t[0]), frozenset(t[1]), frozenset(t[2]))].append(base(zv))

n_frames = defaultdict(int)
n_states = defaultdict(set)
n_xop = defaultdict(int)
for key, srcs in by_state.items():
    for s in srcs:
        n_frames[s] += 1
        n_states[s].add(key)
        if len(srcs) > 1:
            n_xop[s] += 1

pool_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "retrieval_cache", "cross_operator_queries.json")
pool_per = defaultdict(int)
for q in json.load(open(pool_path, encoding="utf-8")):
    pool_per[base(q["key"].split(":")[0])] += 1

hdr = (f"{'surgery':10s} {'surgery name (bank)':30s} {'frames':>7s} {'states':>7s} "
       f"{'xop-frames':>10s} {'queries':>8s}")
print(hdr)
print("-" * len(hdr))
tot_f = tot_x = tot_q = 0
for b in sorted(n_frames):
    m = meta.get(b) or meta.get(b + "_clean") or {}
    name = (m.get("surgery_name") or "cholecystectomy")[:30]
    fr = n_frames[b]
    x = n_xop[b]
    q = pool_per.get(b, 0)
    tot_f += fr
    tot_x += x
    tot_q += q
    print(f"{b:10s} {name:30s} {fr:7d} {len(n_states[b]):7d} {x:10d} {q:8d}")
print("-" * len(hdr))
print(f"{'TOTAL':10s} {str(len(n_frames)) + ' source surgeries':30s} {tot_f:7d} "
      f"{'':7s} {tot_x:10d} {tot_q:8d}")
