# -*- coding: utf-8 -*-
"""BANK-SIDE sub-window re-embed + regrade (the 64s-meanpool fix attempt).

Hypothesis under test: the visual arm's phase-retrieval ceiling (R@5 0.41 vs
text 0.64) comes from the bank side - each Supabase bank vector meanpools a
whole ~64 s clip, so phase-local evidence is diluted ~8-40x. Fix: re-embed
every bank clip as SW-second sub-windows (64 dense frames each, exactly the
query construction), score per sub-window, MAX-POOL the cosines per clip,
then re-rank the same 225 clips. Gold/ranking/pool unchanged: apples-to-apples
vs the baseline rows recomputed live from the Supabase vectors.

Stages (py3.12 CUDA):
  python stage_bank_subwin.py --stage embed [--sw 8]
  python stage_bank_subwin.py --stage grade            # compares vs baseline
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np

BEN = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BEN, "retrieval_cache")
WINROWS = os.path.join(CACHE, "ent_bank_windows.json")
VIDMAP = os.path.join(BEN, "ent_bankvideomap.json")
BANK_DIR = os.path.join(BEN, "ent_bankvideos")
NPZ_TPL = os.path.join(CACHE, "surgmotion_ent_bank_subwin_")
N_FRAMES = 64
SEED = 17


def npz_path(sw):
    tag = int(sw) if sw == int(sw) else sw
    return f"{NPZ_TPL}{tag}.npz"


def log(m):
    print(m, flush=True)


def atomic_savez(path, **kw):
    import io
    import time
    import zipfile
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, val in kw.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asanyarray(val),
                                      allow_pickle=True)
            z.writestr(name + ".npy", buf.getvalue())
    for attempt in range(6):  # readers (np.load) can hold the target open
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(2 + attempt)
    raise PermissionError(f"could not replace {path} after retries")


def sw_of(clip_id, a):
    return f"{clip_id}|{a:.2f}"


def subwindows(start_s, end_s, sw):
    a = float(start_s)
    e = float(end_s)
    out = []
    while a < e - 0.5:
        b = e if (e - a) < sw * 1.5 else a + sw  # no tiny tail windows
        out.append((a, b))
        a = b
    return out


# ------------------------------------------------------------------ embed
def stage_embed(sw=8.0):
    import cv2
    import torch

    rows = json.load(open(WINROWS, encoding="utf-8"))
    d = json.load(open(VIDMAP, encoding="utf-8"))
    slug2yt = {slug: ytid for ytid, slug in d.items()}
    byslug = {}
    for r in rows:
        byslug.setdefault(r["video_id"], []).append(r)

    out_npz = npz_path(sw)
    emb = {}
    keys = []
    if os.path.exists(out_npz):
        with np.load(out_npz, allow_pickle=True) as d:
            keys = json.loads(str(d["keys"]))
            emb = {k: np.array(v, dtype=np.float32)
                   for k, v in zip(keys, d["embs"])}
        log(f"resume: {len(emb)} sub-windows already embedded")

    sys.path.insert(0, os.path.join(str(os.path.abspath(
        os.path.join(BEN, "..", ".."))), "surgivideorag-vs-surgmotion",
        "webgpu", "SurgMotion_repo"))
    from stage_ent_holdout import load_model
    model, device = load_model()
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)

    def local_path(slug):
        ytid = slug2yt.get(slug)
        if not ytid:
            return None
        for ext in (".mp4", ".webm", ".mkv"):
            p = os.path.join(BANK_DIR, ytid + ext)
            if os.path.exists(p):
                return p
        return None

    local = {s: rs for s, rs in byslug.items() if local_path(s)}
    missing = [s for s in byslug if s not in local]
    if missing:
        log(f"NO LOCAL VIDEO for {len(missing)} slugs: {missing[:4]}...")
    log(f"todo: {sum(len(subwindows(r['start_s'], r['end_s'], sw)) for rs in local.values() for r in rs)} windows, {len(emb)} already done")
    ndone_base = len(emb)
    t0 = time.time()
    for slug in sorted(local):
        rs = local[slug]
        path = local_path(slug)
        want = {}
        for r in rs:
            for (a, b) in subwindows(r["start_s"], r["end_s"], sw):
                if sw_of(r["clip_id"], a) not in emb:
                    want[(r["clip_id"], a, b)] = None
        if not want:
            continue
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS).real
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if nfr <= 0:
            cap.release()
            log(f"  BAD VIDEO {path}")
            continue
        all_idx = sorted({min(nfr - 1, int((a0 + (b0 - a0) * (i + 0.5)
                                            / N_FRAMES) * fps))
                          for (cid, a0, b0) in want
                          for i in range(N_FRAMES)})
        got = {}
        i_all = 0
        for fi in range(nfr):
            ok = cap.grab()
            if not ok:
                break
            if i_all < len(all_idx) and fi == all_idx[i_all]:
                ok2, fr = cap.retrieve()
                if ok2:
                    got[fi] = cv2.resize(
                        cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (256, 256))
                i_all += 1
                if i_all >= len(all_idx):
                    break
        log(f"  decoded {slug[:40]}: {len(got)}/{len(all_idx)} frames "
            f"(video {nfr / fps:.0f}s)")
        for (cid, a, b) in want:
            k = sw_of(cid, a)
            if k in emb:
                continue
            ts = [a + (b - a) * (i + 0.5) / N_FRAMES for i in range(N_FRAMES)]
            idxs = [min(nfr - 1, int(t * fps)) for t in ts]
            imgs = [got[i] for i in idxs if i in got]
            if not imgs:
                log(f"    skip {k}: no frames")
                continue
            while len(imgs) < N_FRAMES:
                imgs.append(imgs[-1])
            x = torch.from_numpy(np.stack(imgs)).permute(3, 0, 1, 2) \
                .unsqueeze(0).float() / 255.0
            x = ((x - MEAN) / STD).to(device)
            with torch.no_grad():
                with torch.autocast(device_type=device, dtype=torch.bfloat16):
                    o = model([[x]])[0].float().cpu().numpy()
            v = o.mean(axis=1)[0]
            emb[k] = (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)
            keys.append(k)
            if len(emb) % 40 == 0:
                el = time.time() - t0
                log(f"  [{len(emb)}/{ndone_base + len(emb)}+more] {el:.0f}s")
                flush_npz(out_npz, keys, emb)
        cap.release()
        got.clear()
        flush_npz(out_npz, keys, emb)
    flush_final(out_npz, keys, emb)
    log(f"bank sub-windows embedded: {len(emb)} -> {out_npz}")


def flush_npz(out_npz, keys, emb):
    if not keys:
        return
    try:
        atomic_savez(out_npz, keys=json.dumps(keys),
                     embs=np.stack([emb[k] for k in keys])
                     .astype(np.float32))
    except PermissionError as ex:
        # an external scanner holding the file; data stays in memory,
        # the next checkpoint (40 windows later) retries
        log(f"  [flush blocked: {ex}]")


def flush_final(out_npz, keys, emb, hard=10):
    import time as _t
    for i in range(hard):
        try:
            atomic_savez(out_npz, keys=json.dumps(keys),
                         embs=np.stack([emb[k] for k in keys])
                         .astype(np.float32))
            return
        except PermissionError:
            log(f"  final flush blocked, attempt {i + 1}/{hard}, waiting...")
            _t.sleep(10)
    raise PermissionError(f"final flush of {out_npz} failed")


# ------------------------------------------------------------------ grade
def phase_qs():
    """Same queries + LLM gold as stage_ent_phase (frozen LLM label file)."""
    sys.path.insert(0, BEN)
    from stage_ent_phase import (llm_label_map, load_segments)
    segs = load_segments(keep_all=True)
    qmap, _ = llm_label_map()
    for s in segs:
        s["phases"] = qmap.get((s["qid"], f"{s['t0']:.0f}"), [])
    segs = [s for s in segs if s["phases"]]
    qvis = np.load(os.path.join(CACHE,
                   "surgmotion_ent_phase_qvis_dense.npz"), allow_pickle=True)
    qemb = {k: np.array(v, dtype=np.float32) for k, v in
            json.loads(str(qvis["emb"])).items()}
    return segs, qemb


def ndcg_at_k(ranked, rel, k=10):
    dcg = sum(rel.get(c, 0.0) / math.log2(r + 2)
              for r, c in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(r + 2) for r, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def rand_metrics(rng, all_clips, rel, n=200):
    rr5 = rr10 = rnd = 0.0
    for _ in range(n):
        rm = rng.sample(list(all_clips), len(list(all_clips)))
        f = next((r + 1 for r, c in enumerate(rm) if c in rel), None)
        rr5 += 1.0 if f and f <= 5 else 0.0
        rr10 += 1.0 if f and f <= 10 else 0.0
        rnd += ndcg_at_k(rm[:10], rel)
    return rr5 / n, rr10 / n, rnd / n


def q_rows(segs, qemb, score_fn, labels):
    """score_fn(qv) -> {clip_id: float}.
    Gold = same procedure family AND shared phase (LLM labels, frozen)."""
    rng = random.Random(SEED)
    rows = []
    for s in segs:
        qk = f"{s['qid']}:{s['t0']:.0f}"
        if qk not in qemb:
            continue
        qv = qemb[qk]
        qv = qv / (np.linalg.norm(qv) + 1e-9)
        sc = score_fn(qv)
        clips = sorted(sc)
        qs = set(s["phases"])
        rel = {c: 1.0 for c in clips
               if c.split(":")[0] in s["families"] and
               (set(labels.get(c, [])) & qs)}
        if not rel:
            continue
        order = sorted(clips, key=lambda c: -sc[c])
        first = next((r + 1 for r, c in enumerate(order) if c in rel), None)
        rr5, rr10, rndm = rand_metrics(rng, clips, rel)
        rows.append({
            "q": qk, "label": s["label"], "phases": s["phases"],
            "n_gold": len(rel),
            "r5": 1.0 if first and first <= 5 else 0.0,
            "r10": 1.0 if first and first <= 10 else 0.0,
            "mrr": 1.0 / first if first else 0.0,
            "ndcg": ndcg_at_k(order, rel),
            "rand_r5": rr5, "rand_r10": rr10, "rand_ndcg": rndm})
    return rows


def grade_subwin(sw):
    tag = int(sw) if sw == int(sw) else sw
    p = npz_path(sw)
    if not os.path.exists(p):
        log(f"no subwin npz for sw={sw}: {p}")
        return None
    d = np.load(p, allow_pickle=True)
    skeys = json.loads(str(d["keys"]))
    comb = {}
    for k in skeys:
        cid = k.rsplit("|", 1)[0]
        comb.setdefault(cid, []).append(k)
    kpos = {k: i for i, k in enumerate(skeys)}
    E = d["embs"]
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

    def score_fn(qv):
        cs = E @ qv
        best = {}
        for cid, ks in comb.items():
            best[cid] = float(max(cs[kpos[k]] for k in ks))
        return best

    segs, qemb = phase_qs()
    rows = q_rows(segs, qemb, score_fn, labels())
    log(f"subwin sw={sw}: {len(skeys)} windows over {len(comb)} clips, "
        f"{len(rows)} scored queries")
    return rows


def grade_baseline():
    """Supabase bank vectors (the published 64s-meanpool baseline)."""
    bk = np.load(os.path.join(CACHE, "surgmotion_ent_bank225.npz"),
                 allow_pickle=True)
    ids = [str(i) for i in bk["ids"]]
    B = bk["embs"]
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)

    def score_fn(qv):
        sc = B @ qv
        return {ids[i]: float(sc[i]) for i in range(len(ids))}

    segs, qemb = phase_qs()
    return q_rows(segs, qemb, score_fn)


def summarize(rows):
    n = len(rows)
    r5 = sum(r["r5"] for r in rows) / n
    r10 = sum(r["r10"] for r in rows) / n
    mrr = sum(r["mrr"] for r in rows) / n
    nd = sum(r["ndcg"] for r in rows) / n
    rr5 = sum(r["rand_r5"] for r in rows) / n
    rr10 = sum(r["rand_r10"] for r in rows) / n
    rndm = sum(r["rand_ndcg"] for r in rows) / n
    return {"n": n, "r5": r5, "r10": r10, "mrr": mrr, "ndcg": nd,
            "rand_r5": rr5, "rand_r10": rr10, "rand_ndcg": rndm,
            "chance_ndcg": (nd - rndm) / (1 - rndm) if rndm < 1 else 0.0}


def report(tag, sm):
    print(f"\n{tag} (n={sm['n']} queries)")
    print(f"R@5={sm['r5']:.3f} (rand {sm['rand_r5']:.3f}, "
          f"{sm['r5'] / max(sm['rand_r5'], 1e-9):.1f}x) | "
          f"R@10={sm['r10']:.3f} (rand {sm['rand_r10']:.3f}, "
          f"{sm['r10'] / max(sm['rand_r10'], 1e-9):.1f}x) | "
          f"MRR={sm['mrr']:.3f} | chance-nDCG {sm['chance_ndcg']:+.3f}")


def run_grade(sws):
    base_rows = grade_baseline()
    sb = summarize(base_rows)
    report("BASELINE Supabase 64s-meanpool bank", sb)
    out = {"baseline": {"sw": "64s", "summary": sb, "rows": base_rows}}
    for sw in sws:
        rows = grade_subwin(sw)
        if rows is None:
            continue
        sm = summarize(rows)
        tag = f"SUB-WINDOW sw={sw:g}s max-pool/clip"
        report(tag, sm)
        print(f"delta vs baseline: R@5 {sm['r5'] - sb['r5']:+.3f}, "
              f"R@10 {sm['r10'] - sb['r10']:+.3f}, "
              f"MRR {sm['mrr'] - sb['mrr']:+.3f}, "
              f"chance-nDCG {sm['chance_ndcg'] - sb['chance_ndcg']:+.3f}")
        t = int(sw) if sw == int(sw) else sw
        out[f"subwin{t}s"] = {"sw": sw, "summary": sm, "rows": rows}
    p = os.path.join(CACHE, "results_ent_phase_subwin.json")
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1)
    log(f"saved -> {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["embed", "grade"])
    ap.add_argument("--sw", type=float, default=8.0)
    a = ap.parse_args()
    if a.stage == "embed":
        stage_embed(a.sw)
    else:
        cand = []
        for sw in (a.sw, 4.0, 16.0):
            if os.path.exists(npz_path(sw)) and sw not in cand:
                cand.append(sw)
        if not cand:
            cand = [a.sw]
        run_grade(cand)
