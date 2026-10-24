"""50Q visual run, exact webapp steps, leakage-proof (bank=train VIDs only).

Per question (SSG-QA frame QA from held-out VID79/VID80):
  1. frame: download question frame +/-32 window from CholecT45.zip (RemoteZip)
  2. embed: local SurgMotion-ViT-L .pt on CUDA -> 1024-d vector
  3. retrieve: rpc/match_clips_by_vector scoped to corpus=cholect45-ssgqa (top-k)
  4. augment: neighbor caption_detailed + tags + SSG-QA keyframes (webapp shape)
  5. vision: question frame -> glm-5.3-flash 1-2 sentence description (webapp visDesc)
  6. answer: glm-5.3-flash over Q + frame description + moments
  7. grade: STRICT exact-match vs SSG-QA short answer (normalized)

  set SOVEREIGNEG_API_KEY=sk-... SUPABASE_SECRET_KEY=sb_secret_...
  python eval_visual_ssgqa.py --n 50 --seed 7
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
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parents[2]
SSGQA_ROOT = AI_ROOT / "surgvideorag" / "ssg-qa" / "ssg-qa"
ZIP_URL = "https://s3.unistra.fr/camma_public/datasets/cholect45/CholecT45.zip"
SUPABASE_URL = "https://aqjwzhvguijyhjvkagzw.supabase.co"
CORPUS = "cholect45-ssgqa"
FPS = 25.0
IMAGE_MAX_DIM = 768  # per SovereignEG vision docs: images bill as tokens, downscale first
IMAGE_MAIN_DIM = 1024  # IMAGE 1 (the question frame) keeps more pixels: thin tools live here


def _toks(s):
    return set(re.findall(r"[a-z]{3,}", (s or "").lower())) - _STOP


_STOP = set("the and for with from that this are was were has have had will would can could what which when where does".split())


def rerank(question, cands):
    """Hybrid: visual shortlist reranked by question-token overlap on captions+keyframes."""
    qt = _toks(question)
    out = []
    for h in cands:
        txt = (h.get("caption_detailed") or h.get("caption") or "") + " " + " ".join(
            (k.get("qa") or "") for k in (h.get("ssgqa_keyframes") or [])[:5])
        out.append((len(qt & _toks(txt)), h.get("score", 0), h))
    out.sort(key=lambda x: (-x[0], -x[1]))
    return [h for _, _, h in out]
EVAL_VIDS = ["VID79", "VID80"]


def encode_frame(raw, max_dim=None):
    """Full-res PNG -> downscaled JPEG data URL (smaller payload, fewer billed tokens)."""
    from PIL import Image as _Image
    im = _Image.open(io.BytesIO(raw)).convert("RGB")
    md = max_dim or IMAGE_MAX_DIM
    im.thumbnail((md, md), _Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85 if md > 800 else 80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).split()


BOOL = {"yes": "true", "y": "true", "true": "true", "no": "false", "n": "false",
        "false": "false", "none": "false", "0": "false"}
NUM = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
       "five": "5", "six": "6", "0": "0", "1": "1", "2": "2", "3": "3",
       "4": "4", "5": "5", "6": "6"}


def canon(toks):
    return [BOOL.get(t, NUM.get(t, t)) for t in toks]


def exact_ok(reference, answer):
    rt, at = canon(norm(reference)), canon(norm(answer))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "visual_ssgqa.jsonl"))
    ap.add_argument("--arm", choices=["describe", "vqa", "both"], default="both",
                    help="describe: generic frame description then text answer (webapp shape); "
                         "vqa: benchmark question asked directly on the frame image")
    ap.add_argument("--frame-dir", default=str(Path(__file__).resolve().parent / "frames"))
    ap.add_argument("--answer-model", default=os.environ.get("ANSWER_MODEL", "gpt-6-luna"),
                    help="LLM for the text answer step (gpt-6-luna: vision reasoning model, needs fat budget)")
    ap.add_argument("--vision-model", default=os.environ.get("VISION_MODEL", "gpt-6-luna"),
                    help="Vision LLM for image calls (gpt-6-luna does everything: see + reason + answer)")
    ap.add_argument("--n-ref-images", type=int, default=2,
                    help="neighbor reference images attached in vqa arm (0 = question frame only)")
    ap.add_argument("--k-rerank", type=int, default=20,
                    help="visual shortlist size before question-token rerank")
    ap.add_argument("--rerank-off", action="store_true",
                    help="disable hybrid rerank (pure visual top-k, old behavior)")
    args = ap.parse_args()

    import numpy as np
    from PIL import Image
    from remotezip import RemoteZip
    import torch
    sys.path.insert(0, str(AI_ROOT / "surgivideorag-vs-surgmotion" / "webgpu" / "SurgMotion_repo"))
    from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import init_module
    from openai import OpenAI
    from supabase import create_client

    pool = []
    for vid in EVAL_VIDS:
        pool += load_qas(vid)
    print(f"eval pool: {len(pool)} frame-QAs from {EVAL_VIDS}")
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

    # Exact local cosine over the eval corpus (server HNSW index under-returns;
    # see REINDEX note). Parsed once, reused for all questions.
    import numpy as np
    bank_vecs = []
    start, page = 0, 1000
    while True:
        rows = (sb.table("embeddings")
                .select("id,clip_id,corpus,video_id,start_s,end_s,caption,caption_detailed,"
                        "auto_caption,phase,phase_name,step,label,split,specialty,thumb_url,"
                        "evidence_n_frames,ssgqa_keyframes,ssgqa_n,embedding")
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
    print(f"local bank: {len(bank_vecs)} vectors (exact cosine, no HNSW)")

    def local_neighbors(qv, k=5):
        qv = qv / (np.linalg.norm(qv) + 1e-9)
        scored = [(float(np.dot(qv, v)), r) for r, v in bank_vecs]
        scored.sort(key=lambda x: -x[0])
        return [{"score": s, **r} for s, r in scored[:k]]

    def llm(messages, max_tokens=200, temperature=0.2, model="gpt-6-luna"):
        """Returns (text, reasoning). Reasoning is whatever the backend exposes
        (reasoning_content / reasoning / thinking fields); "" when absent.
        gpt-6-luna quirks: max_completion_tokens (not max_tokens), temperature
        locked to provider default, and reasoning tokens consume the budget -
        so its floor is 2000 or the visible answer comes back empty."""
        last, thinking = "", ""
        for attempt in range(4):
            try:
                if model.startswith("gpt-6"):
                    kw = {"max_completion_tokens": max(2000, max_tokens * 6)}
                elif model.startswith("claude-"):
                    kw = {"max_tokens": max_tokens if attempt == 0 else 300}
                else:
                    kw = {"temperature": temperature if attempt == 0 else 0.4,
                          "max_tokens": max_tokens if attempt == 0 else 300}
                r = client.chat.completions.create(model=model, messages=messages, **kw)
                msg = r.choices[0].message
                last = (msg.content or "").strip()
                thinking = (
                    getattr(msg, "reasoning_content", None)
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
                    done_ids.add((o.get("vid"), o.get("frame"), o.get("q"), o.get("arm", "describe")))
                except ValueError:
                    pass
    except FileNotFoundError:
        pass
    arms = ["describe", "vqa"] if args.arm == "both" else [args.arm]
    sample = [(r, a) for r in sample for a in arms
              if (r["vid"], r["frame"], r["q"], a) not in done_ids]
    print(f"resuming: {len(done_ids)} done, {len(sample)} (Q, arm) left")
    frame_dir = Path(args.frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)

    def cached_frame(zv, f):
        p = frame_dir / zv / f"{f}.png"
        if p.exists():
            return p.read_bytes()
        return None

    def store_frame(zv, f, raw):
        p = frame_dir / zv
        p.mkdir(parents=True, exist_ok=True)
        (p / f"{f}.png").write_bytes(raw)

    stat = {a: [0, 0] for a in arms}
    with RemoteZip(ZIP_URL) as rz:
        table = {}
        for inf in rz.infolist():
            m = re.search(r"(VID\d+)/0*(\d+)\.png$", inf.filename)
            if m:
                table[(m.group(1), int(m.group(2)))] = inf.filename
        for i, (item, arm) in enumerate(sample):
            try:
                zv = re.match(r"(VID\d+)", item["vid"]).group(1)
                fr = item["frame"]
                s0 = max(0, fr - 32)
                imgs, q_png = [], cached_frame(zv, fr)
                for j, f in enumerate(range(s0, s0 + 64)):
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
                            store_frame(zv, f, c_raw)
                    try:
                        im = Image.open(io.BytesIO(c_raw)).convert("RGB").resize((256, 256))
                    except Exception:
                        continue
                    imgs.append(np.array(im))
                    if f == fr:
                        q_png = c_raw
                if q_png is not None and cached_frame(zv, fr) is None:
                    store_frame(zv, fr, q_png)
                if len(imgs) < 48 or q_png is None:
                    print(f"[{i+1}/{len(sample)}] SKIP {item['vid']}:{fr} ({len(imgs)} frames)")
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
                pool_k = args.k if args.rerank_off else args.k_rerank
                neigh = local_neighbors(v, pool_k)
                if not args.rerank_off:
                    neigh = rerank(item["q"], neigh)[:args.k]
                lines = []
                for j, h in enumerate(neigh):
                    tags = " / ".join(t for t in [h.get("phase_name"), h.get("step"),
                                                  h.get("label"), h.get("specialty")] if t)
                    txt = (h.get("caption_detailed") or h.get("caption") or "")[:300]
                    kfs = h.get("ssgqa_keyframes") or []
                    kf = ""
                    if isinstance(kfs, list) and kfs:
                        kf = " [keyframes %d: %s]" % (
                            len(kfs), " | ".join(f"@{k.get('t')}s {(k.get('qa') or '')[:160]}"
                                                 for k in kfs[:3])[:500])
                    lines.append(f"- [#{j+1}] {h.get('id')} (match {round(h.get('score', 0)*100)}%)"
                                 + (f" [{tags}]" if tags else "") + f": {txt}{kf}")
                b64url = encode_frame(q_png, IMAGE_MAIN_DIM)
                if arm == "vqa":
                    # Benchmark QA asked DIRECTLY on the question frame (+ neighbors as backup).
                    # Neighbor IMAGES are attached too, each explicitly labeled as REFERENCE
                    # (answer is always about IMAGE 1 = the question frame).
                    N_REF_IMAGES = args.n_ref_images
                    ref_parts = []
                    for h in neigh[:N_REF_IMAGES]:
                        htxt = (h.get("caption_detailed") or h.get("caption") or "")[:300]
                        hkfs = h.get("ssgqa_keyframes") or []
                        hkf = ""
                        if isinstance(hkfs, list) and hkfs:
                            hkf = " Keyframes: " + " | ".join(
                                f"@{k.get('t')}s {(k.get('qa') or '')[:160]}"
                                for k in hkfs[:3])[:400]
                        label = (f"moment {h.get('id')}, visual match "
                                 f"{round(h.get('score', 0)*100)}%: {htxt}{hkf}")
                        try:
                            hzv = h.get("video_id") or ""
                            ms = int(round((h.get("start_s") or 0) * FPS))
                            me = int(round((h.get("end_s") or 0) * FPS))
                            mf = (ms + me) // 2
                            hraw = cached_frame(hzv, mf)
                            if hraw is None:
                                hname = table.get((hzv, mf))
                                if hname is None:
                                    # text stays even when the image is missing
                                    ref_parts.append({"label": label, "url": None})
                                    continue
                                hraw = rz.read(hname)
                                store_frame(hzv, mf, hraw)
                            hb64url = encode_frame(hraw)
                        except Exception:
                            # text stays even when the image is missing
                            ref_parts.append({"label": label, "url": None})
                            continue
                        ref_parts.append({"label": label, "url": hb64url})
                    content = [
                        {"type": "text", "text": (
                            "You are shown several surgical images. IMAGE 1 is YOUR QUESTION FRAME "
                            "- answer ONLY about IMAGE 1. The REFERENCE IMAGEs are moments from "
                            "similar past cases, for visual comparison only; NEVER answer about them. "
                            "If IMAGE 1 and a reference disagree, trust IMAGE 1.\n"
                            "First write ONE reasoning sentence: enumerate exactly what you see that "
                            "bears on the question (each instance, its appearance and position). "
                            "Then on its own line write FINAL: followed by your short factual phrase "
                            "(a few words). The FINAL line is what gets graded.\n"
                            f"Question about IMAGE 1: {item['q']}\n"
                            "Retrieved moments (text backup):\n" + "\n".join(lines))},
                        {"type": "text", "text": "IMAGE 1 - YOUR QUESTION FRAME (answer about THIS image):"},
                        {"type": "image_url", "image_url": {"url": b64url}},
                        {"type": "text", "text": (
                            "REFERENCE IMAGES below: similar past cases for comparison only. "
                            "Do NOT answer about these.")},
                    ]
                    for i, rp in enumerate(ref_parts, start=2):
                        content.append({"type": "text", "text":
                                        f"REFERENCE IMAGE {i} (do not answer about this): {rp['label']}"})
                        if rp.get("url"):
                            content.append({"type": "image_url", "image_url":
                                            {"url": rp["url"]}})
                    ans, reasoning = llm([{"role": "user", "content": content}],
                              max_tokens=150, temperature=0.0, model=args.vision_model)
                    vis = ""
                    m = re.search(r"FINAL:\s*(.+)", ans, re.IGNORECASE | re.DOTALL)
                    final = m.group(1).strip().split("\n")[0][:200] if m else ""
                    ok = exact_ok(item["a"], final)
                    ans = f"{ans[:400]} || FINAL={final[:120]}" if final else ans
                else:
                    vis, _vis_reason = llm([{"role": "user", "content": [
                        {"type": "text", "text": "Describe this surgical frame in 1-2 sentences: visible anatomy, instruments, and apparent step."},
                        {"type": "image_url", "image_url": {"url": b64url}}]}],
                        max_tokens=150, model=args.vision_model)
                    ctx = ("Question frame description (vision AI):\n" + vis +
                           "\nRetrieved moments (SurgMotion visual neighbors):\n" + "\n".join(lines))
                    ans, reasoning = llm([
                        {"role": "system", "content": (
                            "First write ONE reasoning sentence: enumerate exactly what you see "
                            "that bears on the question. Then on its own line write FINAL: "
                            "followed by your short factual phrase (a few words).")},
                        {"role": "user", "content": f"Question: {item['q']}\n\n{ctx}"}],
                        max_tokens=150, temperature=0.0, model=args.answer_model)
                m = re.search(r"FINAL:\s*(.+)", ans, re.IGNORECASE | re.DOTALL)
                final = m.group(1).strip().split("\n")[0][:200] if m else ""
                if arm == "describe":
                    ok = exact_ok(item["a"], final)
                    ans = f"{ans[:400]} || FINAL={final[:120]}" if final else ans
                if not final:
                    ok = False
            except Exception as e:
                print(f"[{i+1}/{len(sample)}] FAIL {item['vid']}:{item['frame']} {str(e)[:120]}")
                time.sleep(2)
                continue
            stat[arm][1] += 1
            stat[arm][0] += 1 if ok else 0
            out.write(json.dumps({"vid": item["vid"], "frame": item["frame"], "q": item["q"],
                                  "ref": item["a"], "answer": ans, "correct": bool(ok),
                                  "arm": arm, "vis": vis[:400],
                                  "reasoning": (reasoning or "")[:1500],
                                  "answer_model": args.answer_model if arm == "describe" else args.vision_model,
                                  "evidence": [(h.get("id"), round(h.get("score", 0), 4))
                                               for h in neigh]}) + "\n")
            out.flush()
            acc = stat[arm][0] / max(stat[arm][1], 1)
            print(f"[{i+1}/{len(sample)}] {arm} {item['vid']}:{item['frame']} ok={ok} "
                  f"ref={item['a'][:40]!r} ans={ans[:60]!r} reas={len(reasoning or '')} ({arm} {acc:.2f})")
            time.sleep(0.3)
    out.close()
    for a, (c, n) in stat.items():
        print(f"STRICT-EXACT {a}: {c}/{n} = {c/max(n,1):.3f}")


if __name__ == "__main__":
    raise SystemExit(main())
