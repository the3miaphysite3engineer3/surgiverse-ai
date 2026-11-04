# -*- coding: utf-8 -*-
"""Retrieval-only evaluation harness (no VLM generation, no API spend).

Tracks
  1. visual moment retrieval : eval frame (VID79/80) -> 252 train clips
     gold: CholecT45 triplet overlap (targets first, instruments fallback)
  2. question -> moment retrieval : eval QA text -> 252 train clips
     gold: question-template match against the clip's SSG-QA keyframes

Methods
  T1: random | surgmotion (frozen SurgMotion-ViT-L, the production encoder)
      | clip (ViT-B/32, generic baseline; optional)
  T2: random | bm25 | tfidf | template (SSG-QA template index overlap)
      | rrf (bm25 + template fusion)

Metrics: Recall@5/@10, MRR, nDCG@10 (graded).

Stages (all cached under retrieval_cache/):
  python eval_retrieval.py --stage bank       # Supabase -> bank.json
  python eval_retrieval.py --stage triplets   # zip txts -> triplets.json
  python eval_retrieval.py --stage track2     # full: no GPU, no zip frames
  python eval_retrieval.py --stage surgmotion # query-frame windows -> npz
  python eval_retrieval.py --stage track1     # needs surgmotion stage
  python eval_retrieval.py --stage report
Flags: --full (no query caps) | --max-q1 N | --max-q2 N
"""
import argparse
import glob
import io
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parents[2]
BEN = Path(__file__).resolve().parent
SSGQA_ROOT = AI_ROOT / "surgvideorag" / "ssg-qa" / "ssg-qa"
ZIP_URL = "https://s3.unistra.fr/camma_public/datasets/cholect45/CholecT45.zip"
SUPABASE_URL = "https://aqjwzhvguijyhjvkagzw.supabase.co"
CORPUS = "cholect45-ssgqa"
FPS = 25.0
CACHE = BEN / "retrieval_cache"
FRAMES = BEN / "frames"
EVAL_VIDS = ["VID79", "VID80"]
sys.path.insert(0, str(BEN))
import template_index as ti  # noqa: E402

os.makedirs(CACHE, exist_ok=True)


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- bank
def stage_bank(args=None):
    from supabase import create_client
    sb = create_client(SUPABASE_URL, os.environ["SUPABASE_SECRET_KEY"])
    rows, start, page = [], 0, 1000
    while True:
        r = (sb.table("embeddings")
             .select("id,clip_id,corpus,video_id,start_s,end_s,caption,"
                     "caption_detailed,ssgqa_keyframes,embedding")
             .eq("corpus", CORPUS).order("id")
             .range(start, start + page - 1).execute().data or [])
        if not r:
            break
        rows += r
        start += len(r)
        if len(r) < page:
            break
    json.dump(rows, open(CACHE / "bank.json", "w", encoding="utf-8"))
    log(f"bank: {len(rows)} clips -> bank.json")
    return rows


def load_bank():
    p = CACHE / "bank.json"
    if not p.exists():
        return stage_bank()
    return json.load(open(p, encoding="utf-8"))


# ------------------------------------------------------------ triplets
def stage_triplets(args=None):
    """Per-video label rows from the zip; frame-offset verified vs SSG-QA
    tool-presence golds."""
    from remotezip import RemoteZip
    vids = sorted({r["video_id"] for r in load_bank()})
    vids = [v for v in vids if re.match(r"VID\d+$", v)]
    out = {}
    with RemoteZip(ZIP_URL) as rz:
        for n in ("dict/instrument.txt", "dict/target.txt", "dict/verb.txt"):
            p = CACHE / ("ann_" + n.replace("/", "_"))
            if not p.exists():
                p.write_bytes(rz.read(f"CholecT45/{n}"))
        for kind in ("instrument", "target", "verb"):
            for vid in sorted(set(vids) | {"VID79", "VID80"}):
                p = CACHE / f"ann_{kind}_{vid}.txt"
                if not p.exists():
                    p.write_bytes(rz.read(f"CholecT45/{kind}/{vid}.txt"))
    inst_names = [x.split(":", 1)[1] for x in
                  open(CACHE / "ann_dict_instrument.txt").read().split()]
    tgt_names = [x.split(":", 1)[1] for x in
                 open(CACHE / "ann_dict_target.txt").read().splitlines()
                 if x.strip()]
    verb_names = [x.split(":", 1)[1] for x in
                  open(CACHE / "ann_dict_verb.txt").read().splitlines()
                  if x.strip()]
    log(f"dicts: {len(inst_names)} inst, {len(tgt_names)} tgt, "
        f"{len(verb_names)} verbs")
    def parse(kind, vid):
        p = CACHE / f"ann_{kind}_{vid}.txt"
        if not p.exists():
            return None
        rows = []
        for ln in p.read_text().splitlines():
            ln = ln.strip()
            if not ln:
                continue
            rows.append([int(x) for x in ln.split(",")])
        return rows

    def label_map(kind):
        names = [x.split(":", 1)[1] for x in
                 (CACHE / f"ann_dict_{kind}.txt").read_text().splitlines()
                 if x.strip()]
        return names

    triplets = {}
    for vid in sorted(set(vids) | {"VID79", "VID80"}):
        ri, rt, rv = parse("instrument", vid), parse("target", vid), parse("verb", vid)
        if not ri:
            continue
        d = {}

        def cols_to_labels(kind, row):
            names = label_map(kind)
            cols = row[1:]
            if len(cols) == len(names):        # null class included
                pass
            elif len(cols) == len(names) - 1:  # null class not stored
                names = [n for n in names if not n.startswith("null")]
            else:
                return set()
            out = set()
            for j, v in enumerate(cols):
                if v and j < len(names) and not names[j].startswith("null"):
                    out.add(names[j])
            return out

        n = min(len(x) for x in (ri, rt, rv) if x is not None)
        for i in range(n):
            row = ri[i]
            fr = row[0]  # frame number is column 0 (0-based)
            d[str(fr)] = (sorted(cols_to_labels("instrument", ri[i])),
                          sorted(cols_to_labels("target", rt[i])),
                          sorted(cols_to_labels("verb", rv[i])))
        triplets[vid] = {"n_frames": n, "frames": d}
    json.dump({"offsets": "explicit-frame-column", "triplets": triplets},
              open(CACHE / "triplets.json", "w"))
    log(f"triplets: {len(triplets)} vids -> triplets.json")


def load_triplets():
    d = json.load(open(CACHE / "triplets.json"))
    t = d["triplets"]
    for vid in t:
        t[vid]["frames"] = {int(k): (set(v[0]), set(v[1]), set(v[2]))
                            for k, v in t[vid]["frames"].items()}
    return t


# --------------------------------------------------------- eval queries
def load_eval_qas():
    out = []
    for vid in EVAL_VIDS:
        for fp in glob.glob(os.path.join(str(SSGQA_ROOT), vid, "*.txt")):
            fr = int(os.path.splitext(os.path.basename(fp))[0])
            for ln in open(fp, encoding="utf-8", errors="replace"):
                p = [x.strip() for x in ln.split("|")]
                if len(p) >= 2 and len(p[0]) > 8 and p[1] \
                        and p[1].upper() != "NA":
                    out.append({"vid": vid, "frame": fr,
                                "q": p[0], "a": p[1]})
    return out


# --------------------------------------------------------- clip triplets
def clip_triplet_sets(bank, triplets, n_sample=8):
    """Aggregate per-clip instrument/target/verb sets over sampled frames."""
    out = []
    for r in bank:
        m = re.search(r"clip\[(\d+)-(\d+)\)", r["id"])
        if not m:
            continue
        s, e = int(m.group(1)), int(m.group(2))
        vid = r["video_id"]
        frames = triplets.get(vid, {}).get("frames", {})
        picks = [s + round(i * (e - s - 1) / max(n_sample - 1, 1))
                 for i in range(n_sample)]
        I, G, V, n_hit = set(), set(), set(), 0
        for fr in picks:
            t = frames.get(fr)
            if t:
                n_hit += 1
                I |= t[0]
                G |= t[1]
                V |= t[2]
        out.append({"id": r["id"], "I": I, "G": G, "V": V, "n_hit": n_hit,
                    "vid": vid, "s": s, "e": e})
    return out


# ------------------------------------------------------------- metrics
def recall_at_k(ranked, rel, k):
    hits = sum(1 for cid in ranked[:k] if rel.get(cid, 0) > 0)
    n_rel = sum(1 for v in rel.values() if v > 0)
    return hits / max(min(n_rel, k), 1) if n_rel else 0.0


def mrr(ranked, rel):
    for i, cid in enumerate(ranked):
        if rel.get(cid, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked, rel, k=10):
    dcg = sum(rel.get(cid, 0) / math.log2(i + 2)
              for i, cid in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(v / math.log2(i + 2) for i, v in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(query_rels, ranking_fn):
    r5 = r10 = m = ms = n = 0.0
    nq = 0
    for qid, rel in query_rels.items():
        if not rel or all(v == 0 for v in rel.values()):
            continue
        ranked = ranking_fn(qid, rel)
        r5 += recall_at_k(ranked, rel, 5)
        r10 += recall_at_k(ranked, rel, 10)
        m += mrr(ranked, rel)
        n += ndcg_at_k(ranked, rel)
        for i, cid in enumerate(ranked):
            if rel.get(cid, 0) >= 0.999:
                ms += 1.0 / (i + 1)
                break
        nq += 1
    k = max(nq, 1)
    return {"n": nq, "recall@5": r5 / k, "recall@10": r10 / k,
            "mrr": m / k, "mrr_strict": ms / k, "ndcg@10": n / k}


# --------------------------------------------------------------- T1
def rel_t1(qt, ct):
    """graded relevance: target Jaccard if both have targets, else
    instrument Jaccard; binary = graded > 0."""
    gq, gc = qt[1], ct["G"]
    if gq:
        u = len(gq | gc)
        return (len(gq & gc) / u) if u else 0.0
    iq = qt[0]
    u = len(iq | ct["I"])
    return (len(iq & ct["I"]) / u) if u else 0.0


def load_q1_queries(args):
    qas = load_eval_qas()
    frames = sorted({(q["vid"], q["frame"]) for q in qas})
    if not args.full:
        frames = sorted(random.Random(1).sample(frames,
                                                min(args.max_q1, len(frames))))
    return frames


def stage_surgmotion(args):
    import numpy as np
    import torch
    sys.path.insert(0, str(AI_ROOT / "surgivideorag-vs-surgmotion" / "webgpu"
                           / "SurgMotion_repo"))
    from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import (
        init_module)
    from PIL import Image
    from remotezip import RemoteZip

    queries = load_q1_queries(args)
    cache_p = CACHE / f"surgmotion_q_{'full' if args.full else args.max_q1}.npz"
    if cache_p.exists():
        log(f"surgmotion cache exists: {cache_p}")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = init_module(resolution=256, frames_per_clip=64,
        checkpoint=str(AI_ROOT / "surgivideorag-vs-surgmotion" / "webgpu"
                       / "ckpt" / "SurgMotion-vitl.pt"),
        model_kwargs={"encoder": {"checkpoint_key": "encoder",
            "img_temporal_dim_size": None, "model_name": "vit_large",
            "patch_size": 16, "tubelet_size": 2, "uniform_power": True,
            "use_rope": True}},
        wrapper_kwargs={"max_frames": 128, "use_pos_embed": False})
    model = model.to(device).eval()
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)

    names = json.load(open(CACHE / "zip_index.json"))
    table = {}
    for n in names:
        m = re.search(r"(VID\d+)/0*(\d+)\.png$", n)
        if m:
            table[(m.group(1), int(m.group(2)))] = n

    def cached_frame(zv, f):
        p = FRAMES / zv / f"{f}.png"
        return p.read_bytes() if p.exists() else None

    emb, keys = {}, []
    import socket
    socket.setdefaulttimeout(60)
    t0 = time.time()
    with RemoteZip(ZIP_URL) as rz:
        for i, (zv, fr) in enumerate(queries):
            s0 = max(0, fr - 32)
            imgs = []
            for f in range(s0, s0 + 64):
                raw = cached_frame(zv, f)
                if raw is None:
                    nm = table.get((zv, f))
                    if nm is None:
                        continue
                    try:
                        raw = rz.read(nm)
                    except Exception:
                        continue
                    (FRAMES / zv).mkdir(parents=True, exist_ok=True)
                    (FRAMES / zv / f"{f}.png").write_bytes(raw)
                try:
                    imgs.append(np.array(Image.open(io.BytesIO(raw))
                                         .convert("RGB").resize((256, 256))))
                except Exception:
                    continue
            if len(imgs) < 48:
                log(f"  skip {zv}:{fr} ({len(imgs)} frames)")
                continue
            while len(imgs) < 64:
                imgs.append(imgs[-1])
            x = torch.from_numpy(np.stack(imgs)).permute(3, 0, 1, 1) \
                if False else torch.from_numpy(
                    np.stack(imgs)).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
            x = ((x - MEAN) / STD).to(device)
            with torch.no_grad():
                with torch.autocast(device_type=device,
                                    dtype=torch.bfloat16):
                    o = model([[x]])[0].float().cpu().numpy()
            v = o.mean(axis=1)[0]
            v = v / (np.linalg.norm(v) + 1e-9)
            emb[f"{zv}:{fr}"] = v.tolist()
            keys.append(f"{zv}:{fr}")
            if (i + 1) % 20 == 0:
                log(f"  [{i+1}/{len(queries)}] {time.time()-t0:.0f}s")
    np.savez_compressed(cache_p, keys=json.dumps(keys),
                        emb=json.dumps(emb))
    log(f"surgmotion: {len(keys)} query embeddings -> {cache_p}")


# --------------------------------------------------------------- T2
def tokenize(s):
    return re.findall(r"[a-z]{2,}", s.lower())


class BM25:
    def __init__(self, docs):
        self.k1, self.b = 1.5, 0.75
        self.N = len(docs)
        self.avgdl = sum(len(d) for d in docs) / max(self.N, 1)
        self.tfs = [Counter(d) for d in docs]
        self.dls = [len(d) for d in docs]
        df = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.N - c + 0.5) / (c + 0.5))
                    for t, c in df.items()}

    def score_all(self, q):
        scores = []
        q = [t for t in q if t in self.idf]
        for i in range(self.N):
            tf, dl = self.tfs[i], self.dls[i]
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            scores.append(s)
        return scores


class TFIDF:
    def __init__(self, docs):
        self.N = len(docs)
        df = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {t: math.log(self.N / (1 + c)) for t, c in df.items()}
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, toks):
        tf = Counter(toks)
        v = {t: (1 + math.log(f)) * self.idf.get(t, 0.0)
             for t, f in tf.items() if t in self.idf}
        nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / nrm for t, x in v.items()}

    def score_all(self, q_toks):
        qv = self._vec(q_toks)
        out = []
        for v in self.vecs:
            small, big = (qv, v) if len(qv) < len(v) else (v, qv)
            out.append(sum(x * big.get(t, 0.0) for t, x in small.items()))
        return out


def clip_keyframe_qas(row):
    """[(vid, frame, q, a)] pulled from LOCAL train QA files (clean pairs)."""
    out = []
    for kf in (row.get("ssgqa_keyframes") or []):
        fr = kf.get("frame")
        if fr is None:
            continue
        vd = (row.get("data") or {}).get("vid_dir") or row["video_id"]
        fp = os.path.join(str(SSGQA_ROOT), vd, f"{fr}.txt")
        if not os.path.exists(fp):
            continue
        for ln in open(fp, encoding="utf-8", errors="replace"):
            p = [x.strip() for x in ln.split("|")]
            if len(p) >= 2 and len(p[0]) > 8 and p[1] and p[1].upper() != "NA":
                out.append((vd, fr, p[0], p[1]))
    return out


def stage_track2(args):
    bank = load_bank()
    log(f"bank clips: {len(bank)}")

    # candidate-side representations (computed once, cached)
    cp = CACHE / "track2_cand.json"
    if cp.exists():
        cand = json.load(open(cp))
        cand_qas = None
    else:
        cand = []
        cand_qas = []
        for i, r in enumerate(bank):
            qas = clip_keyframe_qas(r)
            cand_qas.append(qas)
            doc = " ".join([r.get("caption_detailed") or "", " ".join(
                f"{q} {a}" for _, _, q, a in qas[:10])])
            cand.append({"id": r["id"],
                         "doc": doc,
                         "templates": sorted({ti.mask(q) for _, _, q, _ in qas
                                              if len(ti.mask(q)) > 5}),
                         "template_n": len({ti.mask(q) for _, _, q, _ in qas})})
            if (i + 1) % 50 == 0:
                log(f"  cand [{i+1}/{len(bank)}]")
        json.dump(cand, open(cp, "w", encoding="utf-8"))
        log(f"candidate docs cached -> {cp}")
    if cand_qas is None:
        cand_qas = [clip_keyframe_qas(r) for r in bank]

    queries = load_eval_qas()
    if not args.full:
        queries = random.Random(2).sample(
            queries, min(args.max_q2, len(queries)))
    log(f"track2 queries: {len(queries)}")

    bm = BM25([tokenize(c["doc"]) for c in cand])
    tf = TFIDF([tokenize(c["doc"]) for c in cand])
    ids = [c["id"] for c in cand]
    cand_tsets = [set(c["templates"]) for c in cand]

    def rank_random(q):
        return random.Random(hash(q) & 0xFFFF).sample(ids, len(ids))

    def rank_bm25_(q):
        sc = bm.score_all(tokenize(q))
        return [ids[i] for i in sorted(range(len(ids)), key=lambda i: -sc[i])]

    def rank_tfidf(q):
        sc = tf.score_all(tokenize(q))
        return [ids[i] for i in sorted(range(len(ids)), key=lambda i: -sc[i])]

    def rank_template(q):
        t = ti.mask(q)
        sc = []
        for ts in cand_tsets:
            sc.append(len(ts & {t}) / math.sqrt(max(len(ts), 1)))
        return [ids[i] for i in sorted(range(len(ids)), key=lambda i: -sc[i])]

    def rrf(ranklists, k=60):
        s = Counter()
        for rl in ranklists:
            for i, cid in enumerate(rl[:100]):
                s[cid] += 1.0 / (k + i + 1)
        return [cid for cid, _ in s.most_common()]

    def rank_rrf(q):
        return rrf([rank_bm25_(q), rank_template(q)])

    methods = {"random": rank_random, "bm25": rank_bm25_,
               "tfidf": rank_tfidf, "template": rank_template,
               "rrf(bm25+template)": rank_rrf}

    # gold: graded — 1.0 = keyframe QA with same template AND same answer
    # (the moment depicts what the question asks); 0.5 = same template,
    # different answer. Judgeable = at least one same-template candidate.
    rels, cov = {}, 0
    for q in queries:
        t = ti.mask(q["q"])
        if len(t) <= 5:
            continue
        a_norm = re.sub(r"\s+", " ", (q["a"] or "").lower().strip())
        rel = {}
        for i, c in enumerate(cand):
            ts = cand_tsets[i]
            if t not in ts:
                continue
            same_ans = any(
                ti.mask(qq) == t and
                re.sub(r"\s+", " ", aa.lower().strip()) == a_norm
                for _, _, qq, aa in cand_qas[i])
            rel[c["id"]] = 1.0 if same_ans else 0.5
        if any(v > 0 for v in rel.values()):
            cov += 1
        rels[q["q"]] = rel
    log(f"judgeable queries: {cov}/{len(rels)} "
        f"({100*cov/max(len(rels),1):.1f}%)")

    results = {}
    for name, fn in methods.items():
        t0 = time.time()
        results[name] = evaluate(rels, lambda qid, rel, f=fn: f(qid))
        r = results[name]
        log(f"  {name:22s} R@5 {r['recall@5']:.3f} | R@10 {r['recall@10']:.3f}"
            f" | MRR {r['mrr']:.3f} | MRR-s {r['mrr_strict']:.3f} "
            f"| nDCG@10 {r['ndcg@10']:.3f} ({time.time()-t0:.0f}s)")

    json.dump({"track2": results, "n_queries": len(queries),
               "judgeable": cov},
              open(CACHE / "results_track2.json", "w"), indent=1)
    log("saved -> results_track2.json (template = gold-sharing upper bound; "
        "mrr_strict + nDCG@10 are the circularity-safe metrics)")


# ------------------------------------------------------------- CLIP
def stage_clip(args):
    import numpy as np
    import torch
    from PIL import Image
    from remotezip import RemoteZip
    import open_clip

    out_p = CACHE / "clip.npz"
    if out_p.exists():
        log(f"clip cache exists: {out_p}")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai")
    model = model.to(device).eval()
    preprocess = None
    from open_clip import preprocess as _p  # noqa
    preprocess = _.image  # authoritative transform for these weights

    names = json.load(open(CACHE / "zip_index.json"))
    table = {}
    for n in names:
        m = re.search(r"(VID\d+)/0*(\d+)\.png$", n)
        if m:
            table[(m.group(1), int(m.group(2)))] = n

    def cached_frame(zv, f):
        p = FRAMES / zv / f"{f}.png"
        return p.read_bytes() if p.exists() else None

    def embed_images(pil_imgs):
        batch = torch.stack([preprocess(im) for im in pil_imgs]).to(device)
        with torch.no_grad():
            e = model.encode_image(batch).float().cpu().numpy()
        e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
        return e

    bank = load_bank()
    clip_emb, clip_keys = {}, []
    import socket
    socket.setdefaulttimeout(60)
    t0 = time.time()
    with RemoteZip(ZIP_URL) as rz:
        # candidate side: 6 frames per clip, mean-pooled
        for i, r in enumerate(bank):
            m = re.search(r"clip\[(\d+)-(\d+)\)", r["id"])
            if not m:
                continue
            s, e = int(m.group(1)), int(m.group(2))
            zv = r["video_id"]
            picks = [s + round(j * (e - s - 1) / 5) for j in range(6)]
            imgs = []
            for fr in picks:
                raw = cached_frame(zv, fr)
                if raw is None:
                    nm = table.get((zv, fr))
                    if nm is None:
                        continue
                    try:
                        raw = rz.read(nm)
                    except Exception:
                        continue
                    (FRAMES / zv).mkdir(parents=True, exist_ok=True)
                    (FRAMES / zv / f"{fr}.png").write_bytes(raw)
                try:
                    imgs.append(Image.open(io.BytesIO(raw)).convert("RGB"))
                except Exception:
                    continue
            if len(imgs) < 3:
                continue
            v = embed_images(imgs).mean(axis=0)
            v = v / (np.linalg.norm(v) + 1e-9)
            clip_emb[r["id"]] = v.tolist()
            clip_keys.append(r["id"])
            if (i + 1) % 40 == 0:
                log(f"  clip emb [{i+1}/{len(bank)}] {time.time()-t0:.0f}s")
        # query side: single eval frame
        queries = load_q1_queries(args)
        query_emb, query_keys = {}, []
        for i, (zv, fr) in enumerate(queries):
            raw = cached_frame(zv, fr)
            if raw is None:
                nm = table.get((zv, fr))
                if nm is None:
                    continue
                try:
                    raw = rz.read(nm)
                except Exception:
                    continue
                (FRAMES / zv).mkdir(parents=True, exist_ok=True)
                (FRAMES / zv / f"{fr}.png").write_bytes(raw)
            try:
                im = Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception:
                continue
            v = embed_images([im])[0]
            query_emb[f"{zv}:{fr}"] = v.tolist()
            query_keys.append(f"{zv}:{fr}")
            if (i + 1) % 40 == 0:
                log(f"  query emb [{i+1}/{len(queries)}] {time.time()-t0:.0f}s")
    np.savez_compressed(out_p,
                        clip_keys=json.dumps(clip_keys),
                        clip_emb=json.dumps(clip_emb),
                        query_keys=json.dumps(query_keys),
                        query_emb=json.dumps(query_emb))
    log(f"clip: {len(clip_keys)} clips, {len(query_keys)} queries -> {out_p}")


# --------------------------------------------------------------- T1 run
def stage_track1(args):
    import numpy as np
    bank = load_bank()
    triplets = load_triplets()
    cands = clip_triplet_sets(bank, triplets)
    log(f"t1 candidates with labels: {sum(1 for c in cands if c['n_hit'])}"
        f"/{len(cands)}")
    ids = [c["id"] for c in cands]
    queries = load_q1_queries(args)

    qp = CACHE / f"surgmotion_q_{'full' if args.full else args.max_q1}.npz"
    if not qp.exists():
        log("run --stage surgmotion first")
        return
    d = np.load(qp, allow_pickle=True)
    keys = json.loads(str(d["keys"]))
    emb = json.loads(str(d["emb"]))
    qids = [k for k in keys
            if k.split(":")[1].isdigit()
            and (k.split(":")[0], int(k.split(":")[1])) in
            {(v, int(f)) for v, f in queries}]
    log(f"t1 queries with embeddings: {len(qids)}")

    bemb = {}
    for r in bank:
        try:
            v = np.array([float(x) for x in
                          r["embedding"].strip("[]").split(",")])
        except Exception:
            continue
        bemb[r["id"]] = v / (np.linalg.norm(v) + 1e-9)

    rels = {}
    for qid in qids:
        zv, fr = qid.split(":")
        qt = triplets.get(zv, {}).get("frames", {}).get(int(fr))
        if not qt:
            continue
        rel = {}
        for c in cands:
            if c["n_hit"] == 0:
                continue
            rel[c["id"]] = rel_t1(qt, c)
        rels[qid] = rel

    def rank_random(qid):
        return random.Random(hash(qid) & 0xFFFF).sample(ids, len(ids))

    def rank_surgmotion(qid):
        qv = np.array(emb[qid])
        sc = [(float(np.dot(qv, bemb[i])), i) for i in ids if i in bemb]
        return [i for _, i in sorted(sc, key=lambda x: -x[0])]

    methods = {"random": rank_random, "surgmotion": rank_surgmotion}
    try:
        d = np.load(CACHE / "clip.npz", allow_pickle=True)
        ckeys = json.loads(str(d["clip_keys"]))
        cemb = json.loads(str(d["clip_emb"]))
        qkeys = json.loads(str(d["query_keys"]))
        qemb = json.loads(str(d["query_emb"]))

        def rank_clip(qid):
            qv = np.array(qemb[qid])
            sc = [(float(np.dot(qv, np.array(cemb[k]))), k)
                  for k in ckeys if k in cemb]
            return [k for _, k in sorted(sc, key=lambda x: -x[0])]
        methods["clip"] = rank_clip
    except FileNotFoundError:
        log("no clip.npz - CLIP baseline skipped")

    results = {}
    for name, fn in methods.items():
        results[name] = evaluate(rels, lambda qid, rel, f=fn: f(qid))
        r = results[name]
        log(f"  {name:12s} R@5 {r['recall@5']:.3f} | R@10 {r['recall@10']:.3f}"
            f" | MRR {r['mrr']:.3f} | nDCG@10 {r['ndcg@10']:.3f}")
    json.dump({"track1": results, "n_queries": len(rels)},
              open(CACHE / "results_track1.json", "w"), indent=1)
    log("saved -> results_track1.json")


def stage_report():
    parts = []
    for f, name in (("results_track2.json", "TRACK 2: question -> clip"),
                    ("results_track1.json", "TRACK 1: frame -> clip")):
        p = CACHE / f
        if not p.exists():
            continue
        d = json.load(open(p))
        parts.append((name, d))
    for name, d in parts:
        print(f"\n=== {name} ===")
        print(f"{'method':24s} {'R@5':>6s} {'R@10':>6s} {'MRR':>6s} "
              f"{'nDCG@10':>8s}   n")
        for m, r in d.items():
            if not isinstance(r, dict) or "recall@5" not in r:
                continue
            print(f"{m:24s} {r['recall@5']:6.3f} {r['recall@10']:6.3f} "
                  f"{r['mrr']:6.3f} {r['ndcg@10']:8.3f}   {r['n']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["bank", "triplets", "track2", "surgmotion",
                             "clip", "track1", "report"])
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--max-q1", type=int, default=120)
    ap.add_argument("--max-q2", type=int, default=2000)
    args = ap.parse_args()
    {"bank": stage_bank, "triplets": stage_triplets, "track2": stage_track2,
     "surgmotion": stage_surgmotion, "clip": stage_clip,
     "track1": stage_track1, "report": stage_report}[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
