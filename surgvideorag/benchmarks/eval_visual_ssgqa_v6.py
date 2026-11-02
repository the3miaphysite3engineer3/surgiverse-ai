"""SSG-QA visual eval v6 - non-fine-tuning levers stacked on v5.

v5 kept: SoM masks, detector list + votes, spatial graph + directed crops,
6-vote ensemble, temporal t-8/t+8, 1536px main, CLAHE (raw pixels for colour),
template exemplars, verify pass, reasoning boost, bool presence vote.
v6 levers (all toggleable, all ON by default):
  1. multi-scale temporal - t-4/t+4 AND t-16/t+16 frames + motion-map overlay
  2. 1280px native crops  - directed crops no longer downscaled to 1024
  3. precision-first list - drop list tokens backed by <=1 vote (strict
                            scoring is token-subset: extra tokens fail a row)
  4. 9-voter ensemble     - + glm-5.3-flash, + qwen3-vl-235b-a22b-instruct
                            (4th 235b vote - 3 are in the base ensemble),
                            + minimax-m3. Live vision probe: all three accept
                            images; qwen3.8-flash is text-only here,
                            glm-5.1/5.2/5.3 route 400, minimax-m3.1-flash
                            returns empty; claude + gemini excluded per user
  5. self-consistency     - 5 x 235b @ T=0.7 majority on count/color rows
                            (luna cannot sample: endpoint rejects temperature)
  6. two-pass perception  - when votes disagree (<4) or anatomy/other: luna
                            re-reads a tight zoom of the detected objects
  7. paraphrase voting    - deepseek-v4-flash rewrites the question 2 ways,
                            luna answers each, votes at low priority
  8. colour core crops    - eroded-bbox core of the referenced object, raw +
                            grey-world white-balanced, as extra images
  9. geometric referent   - region-token questions ("bottom-right thing")
                            resolve to a head when the cell leaves 1 survivor

  set SOVEREIGNEG_API_KEY=... SUPABASE_SECRET_KEY=...
  python eval_visual_ssgqa_v6.py --n 50 --seed 7
"""
import argparse
import base64
import glob
import io
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spatial_graph as sg  # noqa: E402
import template_index as ti  # noqa: E402

AI_ROOT = Path(__file__).resolve().parents[2]
SSGQA_ROOT = AI_ROOT / "surgvideorag" / "ssg-qa" / "ssg-qa"
ZIP_URL = "https://s3.unistra.fr/camma_public/datasets/cholect45/CholecT45.zip"
SUPABASE_URL = "https://aqjwzhvguijyhjvkagzw.supabase.co"
CORPUS = "cholect45-ssgqa"
FPS = 25.0
IMAGE_MAIN_DIM = 1536
TEMPORAL_OFFSETS = (4, 16)      # v5 used a single t+/-8
DIFF_OVERLAY_ON = True
CROP_MAX_DIM = 1280             # v5 directed crops capped at 1024
PRECISION_FIRST = True
EXTRA_VOTERS = ["glm-5.3-flash", "qwen3-vl-235b-a22b-instruct", "minimax-m3"]
TWOPASS_ON = True
PARAPHRASE_ON = True
COLOR_CORE_ON = True
GEO_REFERENT_ON = True
SELFCONS_ON = True
SELFCONS_N = 5                  # 235b samples @ T=0.7, count/color rows only
CLAHE_ON = True
EXEMPLARS_ON = True
VERIFY_ON = True
REASON_BOOST = True
SOM_DIR = Path(__file__).resolve().parent / "som"

EVAL_VIDS = ["VID79", "VID80"]
VOTE_MODELS = ["gpt-6-luna"] * 3 + ["qwen3-vl-235b-a22b-instruct"] * 3

TOOL_VOCAB = ["grasper", "hook", "clipper", "irrigator", "specimenbag",
              "scissors", "bipolar"]
ANATOMY_VOCAB = ["liver", "gallbladder", "cystic_plate", "cystic_duct",
                 "abdominal_wall_cavity", "omentum", "gut", "pancreas"]
COLOR_VOCAB = ["white", "dark red", "black", "red", "silver", "green",
               "brown", "purple", "yellow"]
CLASS_VOCAB = ["anatomy", "instrument", "object"]
SPATIAL_VOCAB = ["front", "back", "left", "right", "top", "bottom"]
VERB_VOCAB = ["grasp", "retract", "clip", "cut", "dissect", "coagulate",
              "irrigate", "aspirate", "manipulate", "pull", "burn", "sample",
              "pack", "hook", "clear", "suck", "dry"]

_STOP = set("the and for with from that this are was were has have had will "
            "would can could what which when where does number".split())


def _toks(s):
    return set(re.findall(r"[a-z]{3,}", (s or "").lower())) - _STOP


def rerank(question, cands):
    qt = _toks(question)
    out = []
    for h in cands:
        txt = (h.get("caption_detailed") or h.get("caption") or "") + " " + " ".join(
            (k.get("qa") or "") for k in (h.get("ssgqa_keyframes") or [])[:5])
        out.append((len(qt & _toks(txt)), h.get("score", 0), h))
    out.sort(key=lambda x: (-x[0], -x[1]))
    return [h for _, _, h in out]


def qtype(q):
    ql = q.lower()
    if re.search(r"\bhow many\b|\bwhat number of\b|\bnumber of\b", ql):
        return "count"
    if re.search(r"colou?r", ql):
        return "color"
    if re.match(r"^(is|are|was|were|does|do|can|could|has|have)\b", ql) or "is there" in ql:
        return "bool"
    if re.match(r"^where\b", ql) or "which side" in ql or "what position" in ql:
        return "spatial"
    if re.search(r"what type|what kind|which category", ql):
        return "class"
    if re.search(r"what is the \w+ doing|what action|being performed|"
                 r"what is being done|doing\?\s*$", ql):
        return "action"
    if re.search(r"anatom|which target|which structure|what organ|retracted|"
                 r"being dissected|being grasped|operating on", ql):
        return "anatomy"
    if re.search(r"tool|instrument|grasper|hook|clipper|scissors", ql):
        return "tool"
    return "other"


TOOL_CANON = {"clip applier": "clipper", "clip": "clipper",
              "specimen bag": "specimenbag", "bags": "specimenbag",
              "bipolar dissector": "bipolar", "bipolar forceps": "bipolar"}
ANAT_CANON = {"abdominal wall cavity": "abdominal_wall_cavity",
              "cystic plate": "cystic_plate", "cystic duct": "cystic_duct"}


def canon_list(s, table, vocab):
    out = set()
    t = (s or "").lower()
    for k, v in table.items():
        t = t.replace(k, v)
    for tok in re.split(r"[,;/]\s*", t):
        tok = tok.strip()
        if tok in vocab:
            out.add(tok)
    return out


def bank_votes(neigh):
    tools, anatomy, grasped, verbs = Counter(), Counter(), Counter(), Counter()
    n_kf = 0
    for h in neigh:
        for kf in (h.get("ssgqa_keyframes") or [])[:6]:
            qa = kf.get("qa") or ""
            n_kf += 1
            m = re.search(r"Which tools are present\?\s*([^;]+)", qa)
            if m:
                for t in canon_list(m.group(1), TOOL_CANON, TOOL_VOCAB):
                    tools[t] += 1
            m = re.search(r"Which anatomical structures are present\?\s*([^;]+)", qa)
            if m:
                for a in canon_list(m.group(1), ANAT_CANON, ANATOMY_VOCAB):
                    anatomy[a] += 1
            m = re.search(r"Which target is being grasped in the scene\?\s*([^;]+)", qa)
            if m:
                for a in canon_list(m.group(1), ANAT_CANON, ANATOMY_VOCAB):
                    grasped[a] += 1
            for m in re.finditer(r"(?:What is the \w+ doing\?|What is the action "
                                 r"being performed on [^?]+\?)\s*([a-zA-Z]+)", qa):
                vb = m.group(1).lower()
                vb = {"clipping": "clip", "grasping": "grasp", "cutting": "cut",
                      "retracting": "retract", "dissecting": "dissect",
                      "coagulating": "coagulate", "irrigating": "irrigate"}.get(vb, vb)
                if vb in VERB_VOCAB:
                    verbs[vb] += 1
    return {"tools": tools, "anatomy": anatomy, "grasped": grasped,
            "verbs": verbs, "n_kf": n_kf}


def majority_set(cnt, frac=0.5):
    if not cnt or not cnt.total():
        return []
    lim = max(1, int(round(cnt.total() * frac)))
    return sorted([t for t, c in cnt.items() if c >= lim])


def cell_of(cx, cy):
    col = "left" if cx < 1 / 3 else ("mid" if cx < 2 / 3 else "right")
    row = "top" if cy < 0.5 else "bottom"
    return f"{row}-{col}"


def load_som(vid, fr):
    jp = SOM_DIR / vid / f"{fr}.jpg"
    jn = SOM_DIR / vid / f"{fr}.json"
    if not jp.exists() or not jn.exists():
        return None, []
    url = "data:image/jpeg;base64," + base64.b64encode(jp.read_bytes()).decode()
    meta = json.load(open(jn))
    for m in meta:
        m["cell"] = cell_of(*m["centroid"])
    return url, meta


def _clahe(im):
    """Local contrast normalisation (LAB L-channel) - helps dark frames."""
    if not CLAHE_ON:
        return im
    try:
        import cv2
        arr = np.array(im)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l2 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        return Image.fromarray(cv2.cvtColor(cv2.merge([l2, a, b]),
                                             cv2.COLOR_LAB2RGB))
    except Exception:
        return im


def center_zoom(raw, clahe=False):
    from PIL import Image
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = im.size
    im = im.crop((w // 4, h // 4, 3 * w // 4, 3 * h // 4)).resize((768, 768), Image.LANCZOS)
    if clahe:
        im = _clahe(im)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def encode_frame(raw, max_dim=768, clahe=False):
    from PIL import Image
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    im.thumbnail((max_dim, max_dim), Image.LANCZOS)
    if clahe:
        im = _clahe(im)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85 if max_dim > 800 else 80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def diff_overlay(raw_a, raw_b, gain=4.0):
    """Motion map: amplified per-pixel difference between two frames."""
    import numpy as np
    from PIL import Image
    a = Image.open(io.BytesIO(raw_a)).convert("RGB").resize((640, 480))
    b = Image.open(io.BytesIO(raw_b)).convert("RGB").resize((640, 480))
    d = np.abs(np.array(a, dtype=np.int16) - np.array(b, dtype=np.int16)) * gain
    im = Image.fromarray(np.clip(d, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def core_crop(raw, objs, erode=0.25, wb=False, max_dim=768):
    """Mask-core colour crop: union bbox eroded inward, raw or grey-world
    white-balanced. avg_rgb over the FULL bbox fails to separate white /
    silver / red / brown (measured) - the core is the usable statistic."""
    import numpy as np
    from PIL import Image
    xs1 = [m["bbox"][0] for m in objs]
    ys1 = [m["bbox"][1] for m in objs]
    xs2 = [m["bbox"][2] for m in objs]
    ys2 = [m["bbox"][3] for m in objs]
    x1, y1, x2, y2 = min(xs1), min(ys1), max(xs2), max(ys2)
    w, h = x2 - x1, y2 - y1
    x1, y1, x2, y2 = (x1 + w * erode, y1 + h * erode,
                      x2 - w * erode, y2 - h * erode)
    if x2 - x1 < 24 or y2 - y1 < 24:
        return ""
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    im = im.crop((int(x1), int(y1), int(x2), int(y2)))
    if wb:
        a = np.array(im, dtype=np.float32)
        means = a.reshape(-1, 3).mean(axis=0)
        gm = means.mean()
        a = np.clip(a * (gm / (means + 1e-6)), 0, 255).astype(np.uint8)
        im = Image.fromarray(a)
    if im.width > max_dim or im.height > max_dim:
        im.thumbnail((max_dim, max_dim), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def directed_crop(raw, objs, pad_frac=0.45, min_px=420, max_dim=CROP_MAX_DIM,
                  clahe=False):
    """Native-resolution crop around the union bbox of objs (SoM meta dicts)."""
    from PIL import Image
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    W, H = im.size
    xs1 = [o["bbox"][0] for o in objs]
    ys1 = [o["bbox"][1] for o in objs]
    xs2 = [o["bbox"][2] for o in objs]
    ys2 = [o["bbox"][3] for o in objs]
    x1, y1 = min(xs1), min(ys1)
    x2, y2 = max(xs2), max(ys2)
    pw, ph = (x2 - x1) * pad_frac, (y2 - y1) * pad_frac
    x1, y1 = max(0, x1 - pw), max(0, y1 - ph)
    x2, y2 = min(W, x2 + pw), min(H, y2 + ph)
    if x2 - x1 < min_px:
        c = (x1 + x2) / 2
        x1, x2 = max(0, c - min_px / 2), min(W, c + min_px / 2)
    if y2 - y1 < min_px:
        c = (y1 + y2) / 2
        y1, y2 = max(0, c - min_px / 2), min(H, c + min_px / 2)
    im = im.crop((int(x1), int(y1), int(x2), int(y2)))
    if im.width > max_dim or im.height > max_dim:
        im.thumbnail((max_dim, max_dim), Image.LANCZOS)
    if clahe:
        im = _clahe(im)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def grid_overlay(raw):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    im.thumbnail((IMAGE_MAIN_DIM, IMAGE_MAIN_DIM), Image.LANCZOS)
    w, h = im.size
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arial.ttf", max(22, h // 18))
    except Exception:
        font = ImageFont.load_default()
    for ix in (1, 2):
        d.line([(w * ix // 3, 0), (w * ix // 3, h)], fill=(255, 255, 0), width=3)
    d.line([(0, h // 2), (w, h // 2)], fill=(255, 255, 0), width=3)
    for r in range(2):
        for c in range(3):
            x, y = c * w // 3 + 8, r * h // 2 + 6
            d.text((x + 2, y + 2), "ABCDEF"[r * 3 + c], fill=(0, 0, 0), font=font)
            d.text((x, y), "ABCDEF"[r * 3 + c], fill=(255, 255, 0), font=font)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).split()


BOOL = {"yes": "true", "y": "true", "true": "true", "no": "false", "n": "false",
        "false": "false", "none": "false", "0": "false"}
NUM = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
       "five": "5", "six": "6", "0": "0", "1": "1", "2": "2", "3": "3",
       "4": "4", "5": "5", "6": "6"}


def canon_toks(toks):
    return [BOOL.get(t, NUM.get(t, t)) for t in toks]


def exact_ok(reference, answer):
    rt, at = canon_toks(norm(reference)), canon_toks(norm(answer))
    if not rt or not at:
        return False
    if len(rt) == 1 and rt[0] in ("true", "false", "0", "1", "2", "3", "4", "5", "6"):
        return rt[0] in at
    joined = " ".join(at)
    return all(t in joined for t in rt)


def load_qas(vid):
    out = []
    for fp in glob.glob(os.path.join(str(SSGQA_ROOT), vid, "*.txt")):
        try:
            fr = int(os.path.splitext(os.path.basename(fp))[0])
        except ValueError:
            continue
        try:
            lines = open(fp, encoding="utf-8", errors="replace").read().splitlines()
        except OSError:
            continue
        for ln in lines:
            p = [x.strip() for x in ln.split("|")]
            if len(p) >= 2 and len(p[0]) > 8 and p[1] and p[1].upper() != "NA" and len(p[1]) <= 120:
                out.append({"vid": vid, "frame": fr, "q": p[0], "a": p[1]})
    return out


def allowed_final(qt):
    return {
        "bool": "exactly one of: True | False",
        "count": "a single integer digit, e.g. 2",
        "color": f"exactly one color phrase from: {', '.join(COLOR_VOCAB)}",
        "tool": "comma-separated list using ONLY these tool names: "
                f"{', '.join(TOOL_VOCAB)}",
        "anatomy": "comma-separated list using ONLY these anatomy names: "
                   f"{', '.join(ANATOMY_VOCAB)}",
        "class": f"exactly one of: {', '.join(CLASS_VOCAB)}",
        "action": f"a single verb from: {', '.join(VERB_VOCAB)}",
        "spatial": f"exactly one of: {', '.join(SPATIAL_VOCAB)}",
    }.get(qt, "a short factual phrase (2-5 words)")


def norm_vote(v, qt):
    v = (v or "").lower().strip().rstrip(".")
    if qt == "bool":
        if re.search(r"\bno\b|\bnot\b|false", v):
            return "false"
        if "true" in v or "yes" in v or "there are" in v:
            return "true"
        return "?"
    if qt == "count":
        m = re.search(r"\d+", v)
        if m:
            return m.group(0)
        for w, d in NUM.items():
            if re.search(rf"\b{w}\b", v):
                return d
        return "?"
    if qt == "color":
        if "dark red" in v:
            return "dark red"
        for c in COLOR_VOCAB:
            if c in v:
                return c
        if "reddish" in v or "pink" in v:
            return "red"
        if "gray" in v or "grey" in v or "metallic" in v:
            return "silver"
        return "?"
    if qt == "tool":
        return ",".join(sorted(canon_list(v, TOOL_CANON, TOOL_VOCAB))) or "?"
    if qt == "anatomy":
        return ",".join(sorted(canon_list(v, ANAT_CANON, ANATOMY_VOCAB))) or "?"
    if qt == "class":
        for c in CLASS_VOCAB:
            if c in v:
                return c
        return "?"
    if qt == "action":
        for vb in VERB_VOCAB:
            if re.search(rf"\b{vb}", v):
                return vb
        if "clipping" in v or "apply" in v:
            return "clip"
        if "grasping" in v:
            return "grasp"
        return "?"
    if qt == "spatial":
        for c in SPATIAL_VOCAB:
            if c in v:
                return c
        return "?"
    return v[:60]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--k-rerank", type=int, default=20)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "visual_ssgqa_v6.jsonl"))
    ap.add_argument("--frame-dir", default=str(Path(__file__).resolve().parent / "frames"))
    ap.add_argument("--voter-url", default=os.environ.get("VOTER_URL", ""),
                    help="OpenAI-compatible local surgical voter, e.g. "
                         "http://127.0.0.1:8089/v1 (llama-server with "
                         "Qwen2.5-VL-7B-Surg-CholecT50 GGUF); empty = off")
    ap.add_argument("--voter-model", default="surg-cholect50")
    args = ap.parse_args()

    import numpy as np
    from PIL import Image
    import torch
    sys.path.insert(0, str(AI_ROOT / "surgivideorag-vs-surgmotion" / "webgpu" / "SurgMotion_repo"))
    from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import init_module
    from openai import OpenAI
    from supabase import create_client

    pool = []
    for vid in EVAL_VIDS:
        pool += load_qas(vid)
    import random
    sample = random.Random(args.seed).sample(pool, min(args.n, len(pool)))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = init_module(resolution=256, frames_per_clip=64,
        checkpoint=str(AI_ROOT / "surgivideorag-vs-surgmotion" / "webgpu" / "ckpt" / "SurgMotion-vitl.pt"),
        model_kwargs={"encoder": {"checkpoint_key": "encoder", "img_temporal_dim_size": None,
            "model_name": "vit_large", "patch_size": 16, "tubelet_size": 2,
            "uniform_power": True, "use_rope": True}},
        wrapper_kwargs={"max_frames": 128, "use_pos_embed": False})
    model = model.to(device).eval()
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)

    sb = create_client(SUPABASE_URL, os.environ["SUPABASE_SECRET_KEY"])
    client = OpenAI(api_key=os.environ["SOVEREIGNEG_API_KEY"],
                    base_url="https://backend.sovereigneg.com/v1")
    voter = (OpenAI(base_url=args.voter_url, api_key="local")
             if args.voter_url else None)
    if voter is not None:
        print(f"surgical voter: {args.voter_url} ({args.voter_model})")

    def llm_voter(messages, max_tokens=180):
        last = ""
        for attempt in range(3):
            try:
                r = voter.chat.completions.create(
                    model=args.voter_model, messages=messages,
                    max_tokens=max_tokens, temperature=0.5)
                last = (r.choices[0].message.content or "").strip()
                if last:
                    return last
            except Exception:
                if attempt == 2:
                    return ""
                time.sleep(3)
        return last

    bank_vecs = []
    start, page = 0, 1000
    while True:
        rows = (sb.table("embeddings")
                .select("id,clip_id,corpus,video_id,start_s,end_s,caption,caption_detailed,"
                        "ssgqa_keyframes,embedding")
                .eq("corpus", CORPUS).order("id")
                .range(start, start + page - 1).execute().data or [])
        if not rows:
            break
        for r in rows:
            try:
                v = np.array([float(x) for x in r["embedding"].strip("[]").split(",")],
                             dtype=np.float64)
                v = v / (np.linalg.norm(v) + 1e-9)
            except Exception:
                continue
            bank_vecs.append((r, v))
        start += len(rows)
        if len(rows) < page:
            break

    def local_neighbors(qv, k=5):
        qv = qv / (np.linalg.norm(qv) + 1e-9)
        scored = [(float(np.dot(qv, v)), r) for r, v in bank_vecs]
        scored.sort(key=lambda x: -x[0])
        return [{"score": s, **r} for s, r in scored[:k]]

    def llm(messages, max_tokens=200, temperature=0.2, model="gpt-6-luna"):
        last, thinking = "", ""
        for attempt in range(4):
            try:
                if model.startswith("gpt-6"):
                    floor = 6000 if REASON_BOOST else 2000
                    kw = {"max_completion_tokens": max(floor, max_tokens * 6)}
                elif model.startswith("claude-"):
                    kw = {"max_tokens": max_tokens if attempt == 0 else 300}
                else:
                    kw = {"temperature": temperature if attempt == 0 else 0.4,
                          "max_tokens": max_tokens if attempt == 0 else 300}
                r = client.chat.completions.create(model=model, messages=messages, **kw)
                msg = r.choices[0].message
                last = (msg.content or "").strip()
                thinking = (getattr(msg, "reasoning_content", None)
                            or getattr(msg, "reasoning", None)
                            or (getattr(msg, "model_extra", None) or {}).get("reasoning")
                            or (getattr(msg, "model_extra", None) or {}).get("thinking")
                            or "")
                if isinstance(thinking, (dict, list)):
                    thinking = json.dumps(thinking, ensure_ascii=False)
                thinking = str(thinking).strip()
                if last:
                    return last, thinking
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        return last, thinking

    out = open(args.out, "a", encoding="utf-8")
    done_ids = set()
    try:
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                try:
                    o = json.loads(line)
                    done_ids.add((o.get("vid"), o.get("frame"), o.get("q")))
                except ValueError:
                    pass
    except FileNotFoundError:
        pass
    sample = [r for r in sample if (r["vid"], r["frame"], r["q"]) not in done_ids]
    print(f"resuming: {len(done_ids)} done, {len(sample)} left")
    frame_dir = Path(args.frame_dir)
    TPL = ti.load_or_build() if EXEMPLARS_ON else {}
    if EXEMPLARS_ON:
        print(f"template exemplars: {len(TPL)} templates available")

    def cached_frame(zv, f):
        p = frame_dir / zv / f"{f}.png"
        return p.read_bytes() if p.exists() else None

    stat = [0, 0]
    from remotezip import RemoteZip
    with RemoteZip(ZIP_URL) as rz:
        table = {}
        for inf in rz.infolist():
            m = re.search(r"(VID\d+)/0*(\d+)\.png$", inf.filename)
            if m:
                table[(m.group(1), int(m.group(2)))] = inf.filename
        for i, item in enumerate(sample):
            try:
                zv = re.match(r"(VID\d+)", item["vid"]).group(1)
                fr = item["frame"]
                s0 = max(0, fr - 32)
                imgs, q_png = [], cached_frame(zv, fr)
                near_raw = {}
                for f in range(s0, s0 + 64):
                    if f == fr and q_png is not None:
                        c_raw = q_png
                    else:
                        c_raw = cached_frame(zv, f)
                        if c_raw is None:
                            name = table.get((zv, f))
                            if name is None:
                                continue
                            try:
                                c_raw = rz.read(name)
                            except Exception:
                                continue
                            (frame_dir / zv).mkdir(parents=True, exist_ok=True)
                            (frame_dir / zv / f"{f}.png").write_bytes(c_raw)
                    if abs(f - fr) in TEMPORAL_OFFSETS:
                        near_raw[f] = c_raw
                    try:
                        im = Image.open(io.BytesIO(c_raw)).convert("RGB").resize((256, 256))
                    except Exception:
                        continue
                    imgs.append(np.array(im))
                    if f == fr:
                        q_png = c_raw
                if q_png is not None and cached_frame(zv, fr) is None:
                    (frame_dir / zv).mkdir(parents=True, exist_ok=True)
                    (frame_dir / zv / f"{f}.png").write_bytes(q_png)
                if len(imgs) < 48 or q_png is None:
                    print(f"[{i+1}/{len(sample)}] SKIP {item['vid']}:{fr}")
                    continue
                while len(imgs) < 64:
                    imgs.append(imgs[-1])
                x = torch.from_numpy(np.stack(imgs)).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
                x = ((x - MEAN) / STD).to(device)
                with torch.no_grad():
                    with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                        dtype=torch.bfloat16):
                        o = model([[x]])[0].float().cpu().numpy()
                v = o.mean(axis=1)[0]
                v = v / (np.linalg.norm(v) + 1e-9)
                neigh = local_neighbors(v, args.k_rerank)
                neigh = rerank(item["q"], neigh)[:args.k]

                bv = bank_votes(neigh)
                qt = qtype(item["q"])
                som_url, som_meta = load_som(zv, fr)
                if som_url is None:
                    som_url = grid_overlay(q_png)
                zoom_url = center_zoom(q_png, clahe=CLAHE_ON)
                graph_line, g = ("", None)
                try:
                    graph_line, g = sg.graph_summary(item["q"], som_meta)
                except Exception:
                    g = {"head": [], "rels": [], "survivors": [], "deriv": ""}
                if g["head"]:
                    # IMAGE 2 = native-res crop of the referenced object(s)
                    zoom_url = directed_crop(q_png, g["head"], clahe=CLAHE_ON)
                elif g["rels"]:
                    region = [ref for _, ref in g["rels"][:1]] + g["survivors"][:3]
                    zoom_url = directed_crop(q_png, region, clahe=CLAHE_ON)
                elif GEO_REFERENT_ON and som_meta:
                    # region-token questions ("bottom-right thing"): if a single
                    # object sits in that grid cell, resolve it as the referent
                    mcell = re.search(r"\b(top|bottom)-(left|mid|right)\b",
                                      item["q"].lower())
                    if mcell:
                        hits = [m for m in som_meta
                                if m["cell"] == f"{mcell.group(1)}-{mcell.group(2)}"]
                        if len(hits) == 1:
                            g["head"] = [hits[0]]
                            graph_line += (f"Geometric resolution: the "
                                           f"'{hits[0]['cell']}' object is "
                                           f"#{hits[0]['id']} "
                                           f"{hits[0]['canon']}.\n")
                            zoom_url = directed_crop(q_png, g["head"],
                                                     clahe=CLAHE_ON)
                # IMAGE 3+: multi-scale temporal neighbours + motion map
                temp_urls = []
                for off in TEMPORAL_OFFSETS:
                    for sgn in (-1, 1):
                        rw = near_raw.get(fr + sgn * off)
                        if rw:
                            temp_urls.append(encode_frame(rw, 640, clahe=CLAHE_ON))
                diff_url = ""
                if DIFF_OVERLAY_ON:
                    rbase = near_raw.get(fr + TEMPORAL_OFFSETS[0]) or \
                        near_raw.get(fr - TEMPORAL_OFFSETS[0])
                    if rbase:
                        diff_url = diff_overlay(q_png, rbase)
                # colour core crops (referent raw + illumination-corrected)
                color_core_urls = []
                if qt == "color" and COLOR_CORE_ON and som_meta:
                    refs = list(g["head"]) if g and g["head"] else []
                    if not refs and g and g["rels"]:
                        refs = ([r for _, r in g["rels"][:1]]
                                + g["survivors"][:2])
                    if refs:
                        c_raw_core = core_crop(q_png, refs, wb=False)
                        c_wb_core = core_crop(q_png, refs, wb=True)
                        if c_raw_core:
                            color_core_urls.append(c_raw_core)
                        if c_wb_core:
                            color_core_urls.append(c_wb_core)
                tpl_line = (ti.exemplar_text(TPL, item["q"])
                            if EXEMPLARS_ON else "")
                det_line = ("DETECTED OBJECTS (surgical detector masks, numbered on "
                            "IMAGE 1 - verify visually, detector can miss/mislabel):\n"
                            + "\n".join(f"  #{m['id']} {m['canon']} "
                                        f"({m['cell']}, conf {m['score']})"
                                        for m in som_meta) + "\n") if som_meta else ""
                cite = "citing object numbers (#1, #2)"
                if qt == "color":
                    # colored mask fills distort perceived colors: clean frame.
                    # NO CLAHE here: silver/white/gray are L-channel (lightness)
                    # distinctions and local-contrast equalisation shifts them.
                    som_url = encode_frame(q_png, IMAGE_MAIN_DIM, clahe=False)
                    if g and g["head"]:
                        zoom_url = directed_crop(q_png, g["head"], clahe=False)
                    elif g and g["rels"]:
                        region = ([r for _, r in g["rels"][:1]]
                                  + g["survivors"][:3])
                        zoom_url = directed_crop(q_png, region, clahe=False)
                    else:
                        zoom_url = center_zoom(q_png, clahe=False)
                    det_line = ("DETECTED OBJECTS (text list, not drawn on the image):\n"
                                + "\n".join(f"  {m['canon']} ({m['cell']}, "
                                            f"conf {m['score']})"
                                            for m in som_meta) + "\n") if som_meta else ""
                    cite = "citing object names and positions"

                bank_pred = ""
                if qt == "tool":
                    bank_pred = ",".join(majority_set(bv["tools"]))
                elif qt == "action":
                    bank_pred = ",".join(majority_set(bv["verbs"]))
                elif qt == "anatomy":
                    key = "grasped" if "grasped" in item["q"].lower() else "anatomy"
                    bank_pred = ",".join(majority_set(bv[key]))

                vis, _ = llm([{"role": "user", "content": [
                    {"type": "text", "text": (
                        "Look at this laparoscopic frame with NUMBERED detection masks "
                        "from a surgical detector. " + graph_line + det_line +
                        "Verify each detection and report ONLY what is actually visible "
                        "as compact JSON on one line:\n"
                        '{"tools": [...], "anatomy": [...], "objects": '
                        '[{"id": 1, "type": "...", "color": "...", "cell": "top-mid"}]}\n'
                        "Use the object numbers from the image. Do NOT infer procedure, "
                        "diagnosis, or hidden anatomy. No prose. JSON only.")},
                    {"type": "image_url", "image_url": {"url": som_url}},
                    {"type": "image_url", "image_url": {"url": zoom_url}}]}],
                    max_tokens=300, model="gpt-6-luna")
                perception = vis.strip().splitlines()[0][:600] if vis.strip() else ""

                caps = "\n".join(
                    f"- {(h.get('caption_detailed') or h.get('caption') or '')[:200]}"
                    for h in neigh[:3])
                bank_line = ""
                if qt == "tool" and bank_pred:
                    bank_line = f"Nearest train frames contain tools: {bank_pred}.\n"
                elif qt == "anatomy" and bank_pred:
                    bank_line = f"Nearest train frames show anatomy/targets: {bank_pred}.\n"
                elif qt == "action" and bank_pred:
                    bank_line = f"Nearest train frames show actions: {bank_pred}.\n"

                votes_raw, votes_norm = [], []
                img2_note = ("IMAGE 2 = zoom on the object/region the question "
                             "references." if g and (g["head"] or g["rels"])
                             else "IMAGE 2 = center zoom of the same frame.")
                vprompt = (
                    f"Question: {item['q']}\n"
                    f"Question type: {qt}. Your FINAL line must be {allowed_final(qt)}.\n"
                    f"{graph_line}{det_line}{bank_line}{tpl_line}"
                    f"Perception check (grid cells): {perception}\n"
                    f"Retrieved captions of visually similar train moments:\n{caps}\n"
                    "Reason 1-2 short sentences " + cite + ", then "
                    "on its own line: FINAL: <answer>")
                n_temp = len(temp_urls)
                legend = ("IMAGE 1 = question frame with NUMBERED object masks. "
                          f"{img2_note} "
                          + (f"IMAGE 3-{2 + n_temp} = the same scene 4 and 16 "
                             "frames earlier/later (temporal context; answer "
                             "for IMAGE 1's moment). " if n_temp else "")
                          + ("The last IMAGE = motion map (pixel difference vs "
                             "4 frames later; bright = movement). "
                             if diff_url else "")
                          + "Answer ONLY about these images.\n")
                vcontent = [
                    {"type": "text", "text": legend + vprompt},
                    {"type": "image_url", "image_url": {"url": som_url}},
                    {"type": "image_url", "image_url": {"url": zoom_url}},
                ]
                for tu in temp_urls:
                    vcontent.append({"type": "image_url",
                                     "image_url": {"url": tu}})
                if diff_url:
                    vcontent.append({"type": "image_url",
                                     "image_url": {"url": diff_url}})
                if color_core_urls:
                    vcontent.append({"type": "text", "text": (
                        "The final 2 images = the referenced object's core "
                        "region, raw and illumination-corrected. Use them for "
                        "the colour judgment.\n")})
                    for cu in color_core_urls:
                        vcontent.append({"type": "image_url",
                                         "image_url": {"url": cu}})
                def voter_ask(vm, temp):
                    """One voter vote; on an empty FINAL (some routes return
                    empty on 7-image payloads) retry with main+zoom only."""
                    a, r = llm([{"role": "user", "content": vcontent}],
                               max_tokens=200, temperature=temp, model=vm)
                    m2 = re.search(r"FINAL\s*[=:]\s*(.+)", a, re.IGNORECASE)
                    fin = m2.group(1).strip().splitlines()[0][:120] if m2 else ""
                    if not fin:
                        core = [vcontent[0], vcontent[1], vcontent[2]]
                        a2, _ = llm([{"role": "user", "content": core}],
                                    max_tokens=200, temperature=temp, model=vm)
                        m3 = re.search(r"FINAL\s*[=:]\s*(.+)", a2, re.IGNORECASE)
                        fin = (m3.group(1).strip().splitlines()[0][:120]
                               if m3 else "")
                    return fin

                for vi, vm in enumerate(VOTE_MODELS):
                    temp = 0.7 if "qwen" in vm else 0.2
                    fin = voter_ask(vm, temp)
                    nv = norm_vote(fin, qt)
                    votes_raw.append({"model": vm, "final": fin, "norm": nv})
                    if nv != "?":
                        votes_norm.append((nv, vm))
                # v6 extra voters: glm-5.3-flash, 4th 235b, minimax-m3
                # (each probed live for vision support before wiring)
                for vm in EXTRA_VOTERS:
                    fin = voter_ask(vm, 0.3)
                    nv = norm_vote(fin, qt)
                    votes_raw.append({"model": vm, "final": fin, "norm": nv})
                    if nv != "?":
                        votes_norm.append((nv, "xvoter"))
                # local surgical voter (llama-server GGUF of NVIDIA
                # Qwen2.5-VL-7B-Surg-CholecT50) - one vote, prio 2
                if voter is not None:
                    va = llm_voter([{"role": "user", "content": vcontent}])
                    m4 = re.search(r"FINAL\s*[=:]\s*(.+)", va, re.IGNORECASE)
                    vfin = m4.group(1).strip().splitlines()[0][:120] if m4 else ""
                    vnv = norm_vote(vfin, qt)
                    votes_raw.append({"model": args.voter_model, "final": vfin,
                                      "norm": vnv})
                    if vnv != "?":
                        votes_norm.append((vnv, "surg"))

                # detector vote (tools): concepts among instrument vocab
                det_vote = None
                if qt == "tool" and som_meta:
                    dts = sorted({m["canon"] for m in som_meta
                                  if m["canon"] in TOOL_VOCAB})
                    if dts:
                        det_vote = ",".join(dts)
                        votes_norm.append((det_vote, "detector"))
                # bool presence vote (asymmetric): if the question asks whether
                # an object exists and the detector SEES it -> deterministic
                # True; absence stays with the ensemble (detectors miss things)
                if qt == "bool" and som_meta:
                    ql_b = item["q"].lower()
                    seen = sorted({m["canon"] for m in som_meta
                                   if m["canon"] in ql_b
                                   or m["canon"].replace("_", " ") in ql_b})
                    if seen:
                        votes_norm.append(("true", "detector"))
                        det_vote = det_vote or ",".join(seen)
                # graph vote: relation chain narrows to a single (or all-in-vocab)
                # survivor set -> vote it (deterministic geometry)
                gv = None
                if qt in ("tool", "anatomy") and g and g["rels"] and g["survivors"]:
                    vocab = TOOL_VOCAB if qt == "tool" else ANATOMY_VOCAB
                    cands = [o["canon"] for o in g["survivors"]]
                    if len(cands) == 1 and cands[0] in vocab:
                        gv = cands[0]
                    elif 1 < len(cands) <= 4 and all(c in vocab for c in cands):
                        gv = ",".join(sorted(cands))
                    if gv:
                        votes_norm.append((gv, "graph"))
                # region vote (spatial): centroid cell of referenced concept
                if qt == "spatial" and som_meta:
                    ql = item["q"].lower()
                    cand = [m for m in som_meta if m["canon"] in ql]
                    if cand:
                        row, col = cand[0]["cell"].split("-")
                        rv = row if row in SPATIAL_VOCAB else (col if col in SPATIAL_VOCAB else None)
                        if rv:
                            votes_norm.append((rv, "region"))
                # programmatic count: number of instrument masks / enumerated objects
                enum_count = None
                if qt == "count":
                    ql = item["q"].lower()
                    if ("instrument" in ql or "tool" in ql or "object" in ql
                            or "thing" in ql) and som_meta:
                        n_inst = sum(1 for m in som_meta if m["canon"] in TOOL_VOCAB)
                        enum_count = str(n_inst)
                    else:
                        m3 = re.search(r'"objects"\s*:\s*\[(.*?)\]', perception, re.S)
                        if m3:
                            enum_count = str(m3.group(1).count('"id"'))
                    if enum_count:
                        votes_norm.append((enum_count, "enumeration"))
                if bank_pred and qt in ("tool", "anatomy", "action"):
                    votes_norm.append((norm_vote(bank_pred, qt), "bank"))

                # v6 two-pass perception: votes disagree or a hard bucket ->
                # luna re-reads a tight zoom of the detected objects
                if TWOPASS_ON and som_meta and votes_norm:
                    top_c = Counter(n for n, _ in votes_norm).most_common(1)[0][1]
                    if top_c < 4 or qt in ("anatomy", "other"):
                        tight = directed_crop(
                            q_png, som_meta, pad_frac=0.15,
                            clahe=CLAHE_ON and qt != "color")
                        a2, _ = llm([{"role": "user", "content": [
                            {"type": "text", "text": (
                                "IMAGE 1 = full frame with numbered masks. "
                                "IMAGE 2 = tight zoom on the detected objects. "
                                "Re-read carefully.\n" + vprompt)},
                            {"type": "image_url",
                             "image_url": {"url": som_url}},
                            {"type": "image_url",
                             "image_url": {"url": tight}},
                        ]}], max_tokens=200, model="gpt-6-luna")
                        m5 = re.search(r"FINAL\s*[=:]\s*(.+)", a2, re.IGNORECASE)
                        nv2 = norm_vote(
                            m5.group(1).strip().splitlines()[0][:120]
                            if m5 else "", qt)
                        votes_raw.append({"model": "twopass", "final": nv2,
                                          "norm": nv2})
                        if nv2 != "?":
                            votes_norm.append((nv2, "twopass"))

                # v6 paraphrase voting: text model rephrases the question,
                # luna answers each rephrasing against the same images
                if PARAPHRASE_ON:
                    try:
                        pa, _ = llm(
                            [{"role": "user", "content": [
                                {"type": "text", "text": (
                                    "Rewrite this surgical QA question in 2 "
                                    "different ways, preserving the exact "
                                    "meaning and every entity, colour and "
                                    "region word:\n" + item["q"]
                                    + "\nReturn ONLY the two rewritten "
                                      "questions, one per line, no numbering.")}]}],
                            max_tokens=100, temperature=0.3,
                            model="deepseek-v4-flash-0731")
                        pqs = [l.strip(" -.0123456789)") for l in
                               pa.strip().splitlines()
                               if len(l.strip()) > 12][:2]
                        for pq in pqs:
                            vp = vprompt.replace(f"Question: {item['q']}",
                                                 f"Question: {pq}", 1)
                            ap2, _ = llm(
                                [{"role": "user", "content": [
                                    {"type": "text", "text": (
                                        legend + "The question below is a "
                                        "rephrasing of the original; answer it "
                                        "against the same images.\n" + vp)},
                                    *vcontent[1:]]}],
                                max_tokens=200, temperature=0.2,
                                model="gpt-6-luna")
                            m6 = re.search(r"FINAL\s*[=:]\s*(.+)", ap2,
                                           re.IGNORECASE)
                            nv3 = norm_vote(
                                m6.group(1).strip().splitlines()[0][:120]
                                if m6 else "", qt)
                            votes_raw.append({"model": "para", "final": nv3,
                                              "norm": nv3})
                            if nv3 != "?":
                                votes_norm.append((nv3, "para"))
                    except Exception:
                        pass

                # v6 self-consistency on the noisy buckets (luna's endpoint
                # rejects temperature, so sampling only works on 235b)
                selfcons_vote = None
                if SELFCONS_ON and qt in ("count", "color"):
                    sc = []
                    for _ in range(SELFCONS_N):
                        a3, _ = llm([{"role": "user", "content": vcontent}],
                                    max_tokens=200, temperature=0.7,
                                    model="qwen3-vl-235b-a22b-instruct")
                        m7 = re.search(r"FINAL\s*[=:]\s*(.+)", a3, re.IGNORECASE)
                        nv4 = norm_vote(
                            m7.group(1).strip().splitlines()[0][:120]
                            if m7 else "", qt)
                        if nv4 != "?":
                            sc.append(nv4)
                    if sc:
                        selfcons_vote = Counter(sc).most_common(1)[0][0]
                        votes_raw.append({"model": "selfcons",
                                          "final": selfcons_vote,
                                          "norm": selfcons_vote})
                        votes_norm.append((selfcons_vote, "selfcons"))

                # verify pass: a DIFFERENT model checks the provisional answer
                # against IMAGE 1/2 (self-verification with the same model just
                # rubber-stamps its own output)
                verify_vote = None
                if VERIFY_ON and votes_norm:
                    pc = Counter(n for n, _ in votes_norm)
                    prov = pc.most_common(1)[0][0] if pc else ""
                    if prov:
                        vtxt = (
                            "IMAGE 1 = question frame with NUMBERED object "
                            "masks; IMAGE 2 = zoom/crop of the referenced "
                            "object. Verify the proposed answer against these "
                            "images only.\n"
                            f"Question: {item['q']}\n"
                            f"Proposed answer: {prov}\n"
                            f"If the proposed answer is correct reply exactly: "
                            f"CONFIRM\nIf it is wrong reply: CORRECTED: "
                            f"<answer> ({allowed_final(qt)})")
                        av, _ = llm([{"role": "user", "content": [
                            {"type": "text", "text": vtxt},
                            {"type": "image_url", "image_url": {"url": som_url}},
                            {"type": "image_url", "image_url": {"url": zoom_url}},
                        ]}], max_tokens=120, temperature=0.1,
                            model="qwen3-vl-235b-a22b-instruct")
                        mc = re.search(r"CORRECTED\s*[=:]\s*(.+)", av, re.I)
                        if mc:
                            cv_ = mc.group(1).strip().splitlines()[0][:120]
                            cnv = norm_vote(cv_, qt)
                            if cnv != "?":
                                verify_vote = cnv
                                votes_norm.append((cnv, "verify"))
                        elif "CONFIRM" in av.upper():
                            verify_vote = prov
                            votes_norm.append((prov, "verify"))

                prio = {"gpt-6-luna": 3, "detector": 3, "graph": 2,
                        "qwen3-vl-235b-a22b-instruct": 2, "surg": 2,
                        "verify": 2, "twopass": 2, "selfcons": 2, "region": 2,
                        "xvoter": 1, "para": 1, "enumeration": 1, "bank": 0}
                cnt = Counter(n for n, _ in votes_norm)
                top = cnt.most_common()
                if not top:
                    final = ""
                else:
                    best_n = top[0][1]
                    cands = [n for n, c in top if c == best_n]
                    final = max(cands, key=lambda n: max(
                        (prio.get(src, 0) for nn, src in votes_norm if nn == n),
                        default=-1))
                # precision-first list answers: strict scoring is token-subset,
                # so extra structures silently fail a row. Drop tokens that
                # only <=1 vote supports when a stronger core remains.
                if PRECISION_FIRST and qt in ("tool", "anatomy") and "," in final:
                    toks = [t for t in final.split(",") if t]
                    sup = {t: sum(1 for n, _ in votes_norm if t in n)
                           for t in toks}
                    strong = [t for t in toks if sup[t] > 1]
                    if strong and len(strong) < len(toks):
                        final = ",".join(strong)
                ok = exact_ok(item["a"], final) if final else False
            except Exception as e:
                print(f"[{i+1}/{len(sample)}] FAIL {item['vid']}:{item['frame']} {str(e)[:120]}")
                time.sleep(2)
                continue
            stat[1] += 1
            stat[0] += 1 if ok else 0
            out.write(json.dumps({
                "vid": item["vid"], "frame": item["frame"], "q": item["q"],
                "qtype": qt, "ref": item["a"], "final": final, "correct": bool(ok),
                "arm": "v6",
                "levers": {"main_dim": IMAGE_MAIN_DIM, "clahe": CLAHE_ON,
                           "crop_max": CROP_MAX_DIM,
                           "temporal": [t for t in temp_urls] and len(temp_urls),
                           "diff": bool(diff_url), "exemplars": bool(tpl_line),
                           "verify": verify_vote,
                           "geo_head": bool(g and g["head"]),
                           "color_core": len(color_core_urls),
                           "twopass": any(v["model"] == "twopass"
                                          for v in votes_raw),
                           "paraphrase": sum(1 for v in votes_raw
                                             if v["model"] == "para"),
                           "selfcons": bool(selfcons_vote),
                           "reason_boost": REASON_BOOST},
                "perception": perception, "bank_pred": bank_pred,
                "graph_deriv": (g or {}).get("deriv", ""),
                "graph_surv": [(o["id"], o["canon"])
                               for o in ((g or {}).get("survivors") or [])],
                "detector_pred": det_vote, "graph_pred": gv,
                "som_objects": [{"id": m["id"], "canon": m["canon"], "cell": m["cell"],
                                 "score": m["score"]} for m in som_meta],
                "votes": votes_raw, "answer_model": "ensemble(luna x3 + 235b x4 + glm-5.3-flash + minimax-m3 + SAM + graph + 9 v6 levers)",
                "evidence": [(h.get("id"), round(h.get("score", 0), 4)) for h in neigh],
            }) + "\n")
            out.flush()
            acc = stat[0] / max(stat[1], 1)
            print(f"[{i+1}/{len(sample)}] {qt:8s} {item['vid']}:{item['frame']} ok={ok} "
                  f"ref={item['a'][:30]!r} final={final[:40]!r} "
                  f"votes={[v['norm'][:14] for v in votes_raw]} ({acc:.2f})")
            time.sleep(0.2)
    out.close()
    print(f"STRICT-EXACT v6: {stat[0]}/{stat[1]} = {stat[0]/max(stat[1],1):.3f}")


if __name__ == "__main__":
    raise SystemExit(main())
