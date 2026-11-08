# -*- coding: utf-8 -*-
"""ENT phase-level retrieval testbench (user request: captions from BOTH
sides define the phase).

Phase taxonomy (6 generic phases, same regex rules applied symmetrically to
query-video caption lines and to bank-clip caption_detailed; multi-label):

  incision        cutting/opening with an instrument
  dissection      removing/resecting/harvesting tissue
  suction         suction/irrigation/clearing fluid
  insertion       placing a device/graft/tube into the field
  hemostasis      bleeding control
  closure         closing/packing/dressing

Gold  = bank clips of the SAME procedure family AND whose caption labels
        contain the query's phase. Query videos are never in the bank.
Arms  = text  (MiniLM: query caption line vs bank clip caption_detailed)
        visual (SurgMotion: frames of the query moment vs bank clip vectors)

Queries come from ent_subs/*.en.json3 (YouTube captions). Nagpur myringotomy
(5ZK-TubbmYo) has no captions -> excluded.

Stages (py3.12 CUDA env):
  python stage_ent_phase.py --stage labels   # inspect labeling, no GPU
  python stage_ent_phase.py --stage embed    # text + visual query vectors
  python stage_ent_phase.py --stage grade
"""
import argparse
import json
import math
import os
import random
import re
import sys

import numpy as np

BEN = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BEN, "retrieval_cache")
BANK_CAP = os.path.join(CACHE, "ent_bank_captions.json")
BANK_NPZ = os.path.join(CACHE, "surgmotion_ent_bank225.npz")
QTEXT_NPZ = os.path.join(CACHE, "minilm_ent_phase_qtext.npz")
QVIS_NPZ = os.path.join(CACHE, "surgmotion_ent_phase_qvis.npz")
SUBS = os.path.join(BEN, "ent_subs")
N_FRAMES = 64
N_RAND = 2000
SEED = 17

# query id -> (label, [gold bank video_ids])  — a query may match 2 bank vids
FAMILY = {
    "nLpb2TJWP6Y": ("vik-grommet", ["Ear_tube_placement_myringotomy"]),
    "gGWCVLrIZBI": ("care-tympanoplasty",
                    ["Tympanoplasty_-_Ear_drum_hole_repair",
                     "Ear_drum_repair_tympanoplasty_with_lateral_graft"]),
    "idNu5ATeP6g": ("fauquier-stapedotomy",
                    ["Stapedectomy_for_otosclerosis",
                     "Revision_Stapedectomy_for_otosclerosis"]),
    "tR8_p4GKX3o": ("fauquier-tonsillectomy", ["Tonsillectomy"]),
    "o0ERxv068-M": ("vik-tonsillectomy", ["Tonsillectomy"]),
    "2NLTARNN9e8": ("vik-septoplasty", ["Septoplasty_turbinate_reduction_surgery"]),
    "luDl5dLz1No": ("mayo-parotidectomy", ["Parotidectomy"]),
    "PFYvKY8xgUQ": ("mayo-cochlear", ["Cochlear_implant_surgery"]),
    "D_UQS345C8w": ("ucla-pituitary",
                    ["Endoscopic_pituitary_surgery_-_transsphenoidal_approach"]),
    "Rab4PQueSqg": ("mayo-fess",
                    ["Functional_Endoscopic_Sinus_Surgery_FESS_for_Sinusitis",
                     "Full_Functional_Endoscopic_Sinus_Surgery_FESS_for_sinusitis"]),
    "Cw9MihcgjOE": ("mayo-eustachian",
                    ["Eustachian_tube_balloon_dilation_for_eustachian_tube_dysfunction"]),
    "77Wi5Z3FOGk": ("mayo-tracheostomy", ["Tracheostomy"]),
    "7HJtR9KXLy0": ("mayo-zenkers", ["Zenker_s_diverticulum_minimally_invasive_repair"]),
}

PHASES = {
    "incision": r"incis\w*|making (a|\w+ )*hole|cut(ting)?\b|knife|scalpel|drill(ing)?\b|bor(e|ing)\b",
    "dissection": r"dissect\w*|remov\w*|resect\w*|excis\w*|extract\w*|elevat\w*|harvest\w*|take(n|ing)? (out|off)|pull(ing)? (out|back)|grasp\w*|detach\w*|shell(ing)? out",
    "suction": r"suct(ion|ing)|aspirat\w*|irrigat\w*|lavage|wash(ing)? out|clear(ing)? (the )?(fluid|effusion|blood|mucus)|suck(ing)? (out|up)",
    "insertion": r"insert\w*|plac(e|ing|ed)\b|implant\w*|graft\w*|seat(ed|ing)?\b|position(ed|ing)?\b|introduc\w*|advanc\w*|feed(ing)?\b|put(ting)? (in|into|through)|pass(ed|ing)? (into|through)|dunk\w*|snap\w* into",
    "hemostasis": r"bleed\w*|hemost\w*|cauter\w*|coagul\w*|bipolar|suction.*cauter|control.*bleeding",
    "closure": r"clos(u|ing)|sutur\w*|pack(ing|ed)?\b|dressing|ointment|stitch\w*|ligat\w*",
}
PHASE_RE = {p: re.compile(rx, re.I) for p, rx in PHASES.items()}


def label_text(text):
    return [p for p, rx in PHASE_RE.items() if rx.search(text or "")]


def log(m):
    print(m, flush=True)


# ------------------------------------------------------------- LLM labels
def _key():
    p = os.path.join(str(os.path.abspath(os.path.join(BEN, "..", ".."))),
                     "config", "secrets", "sovereigneg_key.txt")
    return open(p, encoding="utf-8").read().strip()


LLM_MODEL = "deepseek-v4-flash-0731"  # same model that wrote bank captions
LLM_OUT = os.path.join(CACHE, "ent_phase_labels_llm.json")


def _llm_call(items):
    """items: list of (key, text). Returns {key: [phases]} via batched calls."""
    import time
    import urllib.request
    KEY = _key()
    URL = "https://backend.sovereigneg.com/v1/chat/completions"
    SYS = ("You label surgical narration with operation phases. Choose from "
           "EXACTLY these labels: incision, dissection, suction, insertion, "
           "hemostasis, closure. Rules: incision=cutting/opening with an "
           "instrument; dissection=removing/resecting/harvesting/mobilising "
           "tissue; suction=suction/irrigation/clearing fluid or debris; "
           "insertion=placing a device/graft/tube/prosthesis into the field; "
           "hemostasis=bleeding control; closure=closing/packing/dressing. "
           "Intro/outro talk with no surgical action = none. Return ONLY JSON: "
           '{"labels": {"<id>": ["phase", ...]}} with every id present; '
           "use [] when none apply. Multi-label freely when several phases "
           "appear in one text.")
    out = {}
    B = 10
    for i in range(0, len(items), B):
        chunk = items[i:i + B]
        payload = {"model": LLM_MODEL, "temperature": 0,
                   "messages": [
                       {"role": "system", "content": SYS},
                       {"role": "user", "content": "\n".join(
                           f"{k}: {t[:600]}" for k, t in chunk)}]}
        req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {KEY}",
                     "Content-Type": "application/json"})
        for attempt in range(3):
            try:
                r = json.loads(urllib.request.urlopen(req, timeout=120).read()
                               .decode())
                txt = r["choices"][0]["message"]["content"]
                txt = txt[txt.find("{"):txt.rfind("}") + 1]
                out.update(json.loads(txt)["labels"])
                break
            except Exception as e:
                if attempt == 2:
                    log(f"  LLM batch {i} FAILED: {str(e)[:120]}")
                else:
                    time.sleep(3)
        print(f"  llm labels {min(i + B, len(items))}/{len(items)}", flush=True)
    return out


def stage_llm_labels():
    segs = load_segments()
    bank = json.load(open(BANK_CAP, encoding="utf-8"))
    qitems = [(f"q|{s['qid']}|{s['t0']:.0f}", s["text"]) for s in segs]
    bitems = [(r["clip_id"], r.get("caption_detailed") or "") for r in bank]
    res = _llm_call(qitems + bitems)
    valid = set(PHASES)
    clean = {k: sorted(set(p for p in v if p in valid))
             for k, v in res.items()}
    json.dump(clean, open(LLM_OUT, "w", encoding="utf-8"), indent=1)
    from collections import Counter
    qc = Counter(p for k, v in clean.items() if k.startswith("q|") for p in v)
    bc = Counter(p for k, v in clean.items() if not k.startswith("q|") for p in v)
    nq = sum(1 for k, v in clean.items() if k.startswith("q|") and v)
    nb = sum(1 for k, v in clean.items() if not k.startswith("q|") and v)
    print(f"labeled {nq} query segments (of {len(qitems)}) and "
          f"{nb} bank clips (of {len(bitems)})")
    print("query phase counts:", dict(qc))
    print("bank phase counts:", dict(bc))
    log(f"saved -> {LLM_OUT}")


def llm_label_map():
    d = json.load(open(LLM_OUT, encoding="utf-8"))
    qmap = {tuple(k.split("|")[1:]): v for k, v in d.items()
            if k.startswith("q|")}
    bmap = {k: v for k, v in d.items() if not k.startswith("q|")}
    return qmap, bmap


# ------------------------------------------------------------- query lines
def load_segments(keep_all=False):
    """Merge caption events into >=6s sentence-ish segments per video.
    keep_all=True returns every non-intro segment (phases may be [])."""
    segs = []
    for qid, (label, fam) in FAMILY.items():
        p = os.path.join(SUBS, f"{qid}.en.json3")
        if not os.path.exists(p):
            log(f"  no captions for {qid} ({label}) -> excluded")
            continue
        d = json.load(open(p, encoding="utf-8"))
        evs = []
        for ev in d.get("events", []):
            if "segs" not in ev:
                continue
            t = ev.get("tStartMs", 0) / 1000.0
            txt = "".join(s.get("utf8", "") for s in ev["segs"]).replace("\n", " ").strip()
            if txt:
                evs.append((t, txt))
        cur_t, cur, cur_dur = None, [], 0.0
        for t, txt in evs:
            if cur_t is None:
                cur_t = t
            cur.append(txt)
            dur = t - cur_t + 2.0
            done = dur >= 6.0 and re.search(r"[.?!]", " ".join(cur))
            if dur >= 12.0 or done:
                segs.append({"qid": qid, "label": label, "families": fam,
                             "t0": cur_t, "t1": t + 2.0,
                             "text": " ".join(cur)})
                cur_t, cur, cur_dur = None, [], 0.0
        if cur:
            segs.append({"qid": qid, "label": label, "families": fam,
                         "t0": cur_t, "t1": evs[-1][0] + 2.0 if evs else cur_t,
                         "text": " ".join(cur)})
    INTRO = re.compile(r"my name is|hi there|welcome|subscribe|channel|"
                       r"video (is|will)|today.*(talk|explain)", re.I)
    for s in segs:
        s["phases"] = [] if INTRO.search(s["text"][:120]) else label_text(s["text"])
    if keep_all:
        return segs
    return [s for s in segs if s["phases"]]


# ------------------------------------------------------------------ stages
def stage_labels():
    segs = load_segments()
    bank = json.load(open(BANK_CAP, encoding="utf-8"))
    print(f"query segments with >=1 phase: {len(segs)}")
    from collections import Counter
    c = Counter(p for s in segs for p in s["phases"])
    print("query phase counts:", dict(c))
    fam_c = Counter(tuple(s["families"]) for s in segs)
    print("per family:", dict(fam_c))
    bl = Counter()
    for r in bank:
        for p in label_text(r.get("caption_detailed")):
            bl[p] += 1
    print("\nbank clip phase counts (of 225):", dict(bl))
    print("\nsample query segments:")
    for s in segs[:10]:
        print(f"  [{s['t0']:6.1f}-{s['t1']:6.1f}] {s['phases']} "
              f"{s['text'][:90]!r}")


def stage_embed(sampling="dense"):
    import torch
    segs = load_segments(keep_all=True)
    log(f"phase query segments (non-intro): {len(segs)}")

    # --- text arm (MiniLM, CPU fine) ---
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("all-MiniLM-L6-v2")
    tv = st.encode([s["text"] for s in segs], normalize_embeddings=True,
                   show_progress_bar=False)
    np.savez_compressed(QTEXT_NPZ, keys=json.dumps(
        [f"{s['qid']}:{s['t0']:.0f}" for s in segs]),
        emb=tv.astype(np.float32),
        phases=json.dumps([s["phases"] for s in segs]))
    log(f"text query vectors: {tv.shape} -> {QTEXT_NPZ}")

    # --- visual arm (SurgMotion windows over each segment) ---
    sys.path.insert(0, os.path.join(str(os.path.abspath(os.path.join(
        BEN, "..", ".."))), "surgivideorag-vs-surgmotion", "webgpu",
        "SurgMotion_repo"))
    from stage_ent_holdout import load_model
    import cv2
    from PIL import Image
    model, device = load_model()
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)

    def _vid_path(qid):
        hd = os.path.join(BEN, "ent_qvideos_hd", f"{qid}.mp4")
        if os.path.exists(hd):
            return hd
        return (os.path.join(BEN, "ent_videos", "nLpb2TJWP6Y.mp4")
                if qid == "nLpb2TJWP6Y"
                else os.path.join(BEN, "ent_qvideos", f"{qid}.mp4"))
    hd_only = bool(os.environ.get("SURG_HD_ONLY"))
    paths = {}
    for qid in {s["qid"] for s in segs}:
        hd = os.path.join(BEN, "ent_qvideos_hd", f"{qid}.mp4")
        if hd_only:
            if os.path.exists(hd):
                paths[qid] = hd
        else:
            paths[qid] = _vid_path(qid)
    segs = [s for s in segs if s["qid"] in paths]
    QVIS = QVIS_NPZ.replace(".npz", f"_{sampling}.npz")
    log(f"sampling mode: {sampling} | hd_only={hd_only} | "
        f"{len(paths)} videos, {len(segs)} segments")
    caps = {qid: cv2.VideoCapture(p) for qid, p in paths.items()}
    emb, keys = {}, []
    if os.path.exists(QVIS):
        d = np.load(QVIS, allow_pickle=True)
        keys = json.loads(str(d["keys"]))
        emb = json.loads(str(d["emb"]))
    # sequential decode per video (seek-per-frame was the bottleneck),
    # then embed that video's segments and FREE its frames before the next
    todo = [s for s in segs if f"{s['qid']}:{s['t0']:.0f}" not in emb]
    for qid, cap in caps.items():
        vtodo = [s for s in todo if s["qid"] == qid]
        if not vtodo:
            continue
        fps = cap.get(cv2.CAP_PROP_FPS)
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        want = {}
        for s in vtodo:
            dur = nfr / fps
            a, b = s["t0"], max(s["t1"], s["t0"] + 5.0)
            if b > dur:
                b = dur
                a = max(0.0, b - (b - s["t0"]))
            if sampling == "fps1":
                # 1 fps like the bank clips; repeat-pad to 64
                ts = [a + i + 0.5 for i in range(min(N_FRAMES,
                                                    max(1, int(b - a))))]
            else:
                ts = [min(dur - 0.01, a + (b - a) * (i + 0.5) / N_FRAMES)
                      for i in range(N_FRAMES)]
            want[s["t0"]] = sorted({min(nfr - 1, int(t * fps)) for t in ts})
        all_idx = sorted({i for v in want.values() for i in v})
        got = {}
        i_all = 0
        for fi in range(nfr):
            ok = cap.grab()
            if not ok:
                break
            if i_all < len(all_idx) and fi == all_idx[i_all]:
                ok2, fr = cap.retrieve()
                if ok2:
                    got[fi] = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB),
                                         (256, 256))
                i_all += 1
                if i_all >= len(all_idx):
                    break
        print(f"  decoded {qid}: {len(got)}/{len(all_idx)} target frames",
              flush=True)
        for s in vtodo:
            qk = f"{s['qid']}:{s['t0']:.0f}"
            if qk in emb:
                continue
            idxs = want[s["t0"]]
            imgs = [got[i] for i in idxs if i in got]
            if not imgs:
                log(f"  skip {qk}: no frames decoded")
                continue
            if sampling == "fps1":
                while len(imgs) < N_FRAMES:  # repeat-pad like crossop
                    imgs.append(imgs[-1])
            x = torch.from_numpy(np.stack([
                np.asarray(im) for im in imgs
                ])).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
            x = ((x - MEAN) / STD).to(device)
            with torch.no_grad():
                with torch.autocast(device_type=device, dtype=torch.bfloat16):
                    o = model([[x]])[0].float().cpu().numpy()
            v = o.mean(axis=1)[0]
            emb[qk] = (v / (np.linalg.norm(v) + 1e-9)).tolist()
            keys.append(qk)
            if len(emb) % 40 == 0:  # checkpoint: JSON re-serialize is expensive
                atomic_savez(QVIS, keys=json.dumps(sorted(emb)),
                             emb=json.dumps(emb))
                print(f"  [checkpoint {len(emb)}]", flush=True)
        got.clear()  # free this video's frames before decoding the next
    for cap in caps.values():
        cap.release()
    atomic_savez(QVIS, keys=json.dumps(sorted(emb)),
                 emb=json.dumps(emb))
    log(f"visual query vectors: {len(emb)} -> {QVIS}")


def atomic_savez(path, **kw):
    import zipfile, os
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, val in kw.items():
            import io
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asanyarray(val),
                                      allow_pickle=True)
            z.writestr(name + ".npy", buf.getvalue())
    os.replace(tmp, path)


def ndcg_at_k(ranked, rel, k=10):
    dcg = sum(rel.get(d, 0.0) / math.log2(r + 2) for r, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(r + 2) for r, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def stage_grade(label_mode="regex", sampling="dense"):
    segs = load_segments(keep_all=True)
    bank = json.load(open(BANK_CAP, encoding="utf-8"))
    ids = [r["clip_id"] for r in bank]
    fam_of = {r["clip_id"]: r["clip_id"].split(":")[0] for r in bank}
    if label_mode == "llm":
        qmap, bmap = llm_label_map()
        for s in segs:
            s["phases"] = qmap.get((s["qid"], f"{s['t0']:.0f}"), [])
        segs = [s for s in segs if s["phases"]]
        labels = {r["clip_id"]: set(bmap.get(r["clip_id"], []))
                  for r in bank}
        log(f"label mode: LLM | {len(segs)} phase queries")
    else:
        labels = {r["clip_id"]: set(label_text(r.get("caption_detailed")))
                  for r in bank}
        segs = [s for s in segs if s["phases"]]
        log(f"label mode: regex | {len(segs)} phase queries")
    d = np.load(BANK_NPZ, allow_pickle=True)
    B = d["embs"]
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    Bidx = {c: i for i, c in enumerate(ids)}

    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("all-MiniLM-L6-v2")
    bvec = st.encode([r.get("caption_detailed") or r.get("caption") or ""
                      for r in bank], normalize_embeddings=True,
                     show_progress_bar=False)
    qt = np.load(QTEXT_NPZ, allow_pickle=True)
    tkeys = json.loads(str(qt["keys"]))

    rng = random.Random(SEED)
    arms = {"text": {}, "visual": {}}
    # text arm matrix
    qtv = {k: v for k, v in zip(tkeys, qt["emb"])}
    QVIS = QVIS_NPZ.replace(".npz", f"_{sampling}.npz")
    if not os.path.exists(QVIS):
        QVIS = QVIS_NPZ  # legacy dense file
    qv = np.load(QVIS, allow_pickle=True)
    qvv = {k: np.array(v, dtype=np.float32)
           for k, v in json.loads(str(qv["emb"])).items()}

    rows = []
    for arm, qmat in (("text", qtv), ("visual", qvv)):
        for s in segs:
            qk = f"{s['qid']}:{s['t0']:.0f}"
            if qk not in qmat:
                continue
            golds = [c for c in ids
                     if fam_of[c] in s["families"] and s["phases"] and
                     (labels[c] & set(s["phases"]))]
            row = {"q": qk, "arm": arm, "label": s["label"],
                   "phases": s["phases"], "text": s["text"][:70],
                   "n_gold": len(golds)}
            if golds and golds[0] in Bidx:
                v = np.asarray(qmat[qk], dtype=np.float32)
                v = v / (np.linalg.norm(v) + 1e-9)
                if arm == "text":
                    sc = bvec @ v
                else:
                    sc = B @ v
                order = np.argsort(-sc)
                ranked = [ids[i] for i in order]
                rel = {g: 1.0 for g in golds}
                first = next((r + 1 for r, c in enumerate(ranked) if c in rel),
                             None)
                row["r5"] = 1.0 if first and first <= 5 else 0.0
                row["r10"] = 1.0 if first and first <= 10 else 0.0
                row["mrr"] = 1.0 / first if first else 0.0
                row["ndcg"] = ndcg_at_k(ranked, rel)
                rr5 = rr10 = rnd = 0.0
                for _ in range(200):
                    rm = rng.sample(range(len(ids)), len(ids))
                    f2 = next((r + 1 for r, i in enumerate(rm)
                               if ids[i] in rel), None)
                    rr5 += 1.0 if f2 and f2 <= 5 else 0.0
                    rr10 += 1.0 if f2 and f2 <= 10 else 0.0
                    rnd += ndcg_at_k([ids[i] for i in rm[:10]], rel)
                row["rand_r5"] = rr5 / 200
                row["rand_r10"] = rr10 / 200
                row["rand_ndcg"] = rnd / 200
                row["top3"] = [(c[:52], round(float(sc[order[i]]), 3))
                               for i, c in enumerate(ranked[:3])]
            else:
                row["n_gold"] = 0
            rows.append(row)

    print("\nENT PHASE-LEVEL TESTBENCH (captions both sides; gold = same "
          "family AND same phase)")
    print(f"{'query':26s} {'phases':28s} {'#g':>3s} {'tR@5':>5s} {'tR@10':>5s} "
          f"{'vR@5':>5s} {'vR@10':>5s} {'tTop1':>50s}")
    byq = {}
    for r in rows:
        byq.setdefault(r["q"], {})[r["arm"]] = r
    for s in segs:
        qk = f"{s['qid']}:{s['t0']:.0f}"
        pair = byq.get(qk, {})
        t = pair.get("text")
        v = pair.get("visual")
        if not t or t["n_gold"] == 0:
            continue
        print(f"{qk:26s} {','.join(s['phases'])[:28]:28s} {t['n_gold']:>3d} "
              f"{t.get('r5', float('nan')):>5.1f} {t.get('r10', float('nan')):>5.1f} "
              f"{(v.get('r5') if v else float('nan')):>5.1f} "
              f"{(v.get('r10') if v else float('nan')):>5.1f} "
              f"{(t['top3'][0][0][:50] if t.get('top3') else ''):50s}")

    for arm in ("text", "visual"):
        ar = [r for r in rows if r["arm"] == arm and "r5" in r]
        if not ar:
            print(f"\n--- {arm} arm: no gold-bearing queries ---")
            continue
        n = len(ar)
        r5 = sum(r["r5"] for r in ar) / n
        r10 = sum(r["r10"] for r in ar) / n
        mrr = sum(r["mrr"] for r in ar) / n
        nd = sum(r["ndcg"] for r in ar) / n
        rr5 = sum(r["rand_r5"] for r in ar) / n
        rr10 = sum(r["rand_r10"] for r in ar) / n
        rnd = sum(r["rand_ndcg"] for r in ar) / n
        chance = (nd - rnd) / (1 - rnd) if rnd < 1 else 0.0
        print(f"\n--- {arm} arm (n={n} phase queries with gold) ---")
        print(f"R@5={r5:.3f} (rand {rr5:.3f}, {r5 / max(rr5, 1e-9):.1f}x) | "
              f"R@10={r10:.3f} (rand {rr10:.3f}, {r10 / max(rr10, 1e-9):.1f}x) | "
              f"MRR={mrr:.3f} | nDCG@10={nd:.3f} (rand {rnd:.3f}, "
              f"chance-nDCG {chance:+.3f})")

    json.dump(rows, open(os.path.join(CACHE, "results_ent_phase.json"),
                         "w", encoding="utf-8"), indent=1)
    log("saved -> retrieval_cache/results_ent_phase.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["labels", "llm_labels", "embed", "grade"])
    ap.add_argument("--labels", default="regex", choices=["regex", "llm"])
    ap.add_argument("--sampling", default="dense", choices=["dense", "fps1"])
    a = ap.parse_args()
    if a.stage == "labels":
        stage_labels()
    elif a.stage == "llm_labels":
        stage_llm_labels()
    elif a.stage == "embed":
        stage_embed(a.sampling)
    else:
        stage_grade(a.labels, a.sampling)
