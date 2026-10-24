"""Ingest CholecT45 + SSG-QA as the retrieval dataset into Supabase.

Bank VIDs (train): VID01 VID02_clean VID04 VID05 VID06 VID08 VID10 VID12
(VID79/VID80 held out for the 50Q visual eval). Greedy 64-frame QA-dense
windows, cap --max-clips per VID. Per clip: partial frames via RemoteZip,
SurgMotion-ViT-L embed (local .pt, CUDA), glm-5.3-flash vision caption of the
middle frame, SSG-QA keyframes linked by time. Upload corpus='cholect45-ssgqa'.

  pip install remotezip pillow numpy openai supabase
  set SOVEREIGNEG_API_KEY=sk-... SUPABASE_SECRET_KEY=sb_secret_...
  python ingest_cholect45_ssgqa.py --max-clips 8 --dry-run   # plan only
  python ingest_cholect45_ssgqa.py --max-clips 8 --apply     # download+embed+upload
"""
import argparse
import base64
import glob
import io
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
SOURCE = "cholect45-ssgqa-ingest"
CLIP_LEN = 64
FPS = 25.0

TRAIN_VIDS = ["VID01", "VID02_clean", "VID04", "VID05", "VID06", "VID08", "VID10", "VID12"]


def norm_vid(name):
    m = re.match(r"(VID\d+)", name)
    return m.group(1) if m else name


def qa_frames(vid):
    out = {}
    for fp in glob.glob(os.path.join(str(SSGQA_ROOT), vid, "*.txt")):
        try:
            fr = int(os.path.splitext(os.path.basename(fp))[0])
        except ValueError:
            continue
        try:
            lines = open(fp, encoding="utf-8", errors="replace").read().splitlines()
        except OSError:
            continue
        qs = []
        for ln in lines:
            p = [x.strip() for x in ln.split("|")]
            if len(p) >= 2 and len(p[0]) > 8 and p[1] and p[1].upper() != "NA":
                qs.append((p[0], p[1]))
        if qs:
            out[fr] = qs
    return out


def plan_clips(vid, max_clips):
    frames = sorted(qa_frames(vid).items())
    if not frames:
        return []
    wins, cur, start = [], [], frames[0][0]
    for fr, qs in frames:
        if fr - start >= CLIP_LEN:
            wins.append(cur)
            cur, start = [], fr
        cur.append((fr, qs))
    if cur:
        wins.append(cur)
    wins = sorted(wins, key=len, reverse=True)[:max_clips]
    clips = []
    for w in wins:
        s = min(fr for fr, _ in w)
        clips.append((s, w))
    return sorted(clips)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-clips", type=int, default=8)
    ap.add_argument("--vids", nargs="*", default=TRAIN_VIDS)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--model", default="SurgMotion-vitl.pt")
    args = ap.parse_args()

    plan = {}
    for vid in args.vids:
        clips = plan_clips(vid, args.max_clips)
        plan[vid] = clips
        print(f"{vid}: {len(clips)} clips " +
              " ".join(f"[{s}-{s+CLIP_LEN})" for s, _ in clips))
    total = sum(len(v) for v in plan.values())
    print(f"total clips: {total}")
    if not args.apply:
        print("dry run: add --apply to download+embed+upload")
        return 0

    from remotezip import RemoteZip
    import numpy as np
    from PIL import Image
    import torch
    sys.path.insert(0, str(AI_ROOT / "surgivideorag-vs-surgmotion" / "webgpu" / "SurgMotion_repo"))
    from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import init_module
    from openai import OpenAI
    from supabase import create_client

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("loading SurgMotion on", device)
    model = init_module(resolution=256, frames_per_clip=64,
        checkpoint=str(AI_ROOT / "surgivideorag-vs-surgmotion" / "webgpu" / "ckpt" / args.model),
        model_kwargs={"encoder": {"checkpoint_key": "encoder", "img_temporal_dim_size": None,
            "model_name": "vit_large", "patch_size": 16, "tubelet_size": 2,
            "uniform_power": True, "use_rope": True}},
        wrapper_kwargs={"max_frames": 128, "use_pos_embed": False})
    model = model.to(device).eval()
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)

    sb = create_client(SUPABASE_URL, os.environ["SUPABASE_SECRET_KEY"])
    have = set()
    start, page = 0, 1000
    while True:
        rows = (sb.table("embeddings").select("id").eq("corpus", CORPUS)
                .order("id").range(start, start + page - 1).execute().data or [])
        if not rows:
            break
        have.update(r["id"] for r in rows)
        start += len(rows)
        if len(rows) < page:
            break
    print(f"already in bank: {len(have)}")

    client = OpenAI(api_key=os.environ["SOVEREIGNEG_API_KEY"],
                    base_url="https://backend.sovereigneg.com/v1")

    def vision_caption(png_bytes):
        b64 = base64.b64encode(png_bytes).decode()
        for attempt in range(3):
            try:
                r = client.chat.completions.create(
                    model="glm-5.3-flash",
                    messages=[{"role": "user", "content": [
                        {"type": "text", "text": (
                            "Describe this laparoscopic cholecystectomy frame in 1-2 sentences: "
                            "visible anatomy, instruments, and apparent surgical step.")},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}],
                    max_tokens=150)
                return ((r.choices[0].message.content or "").strip()[:600])
            except Exception:
                if attempt == 2:
                    return ""
                time.sleep(2 * (attempt + 1))

    done = 0
    import socket
    socket.setdefaulttimeout(60)
    with RemoteZip(ZIP_URL) as rz:
        table = {}
        for inf in rz.infolist():
            m = re.search(r"(VID\d+)/0*(\d+)\.png$", inf.filename)
            if m:
                table[(m.group(1), int(m.group(2)))] = inf.filename
        print(f"zip index: {len(table)} frames")
        for vid, clips in plan.items():
            zv = norm_vid(vid)
            for s, w in clips:
                cid = f"{vid}:clip[{s}-{s+CLIP_LEN})"
                if cid in have:
                    continue
                t_dl = time.time()
                imgs, mid_png = [], None
                for i, fr in enumerate(range(s, s + CLIP_LEN)):
                    if time.time() - t_dl > 420:
                        print(f"  SLOW {cid}: download budget exceeded at frame {i}")
                        break
                    name = table.get((zv, fr))
                    if name is None:
                        continue
                    try:
                        raw = rz.read(name)
                    except Exception:
                        continue
                    try:
                        im = Image.open(io.BytesIO(raw)).convert("RGB").resize((256, 256))
                    except Exception:
                        continue
                    imgs.append(np.array(im))
                    if i == CLIP_LEN // 2:
                        mid_png = raw
                if len(imgs) < 48:
                    print(f"  SKIP {cid}: only {len(imgs)} frames")
                    continue
                import numpy as _np
                mid_mean = float(_np.mean(imgs[len(imgs) // 2]))
                if mid_mean < 12.0:
                    print(f"  SKIP {cid}: junk frame (middle-frame brightness {mid_mean:.1f})")
                    continue
                while len(imgs) < CLIP_LEN:
                    imgs.append(imgs[-1])
                x = torch.from_numpy(np.stack(imgs)).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
                x = ((x - MEAN) / STD).to(device)
                with torch.no_grad():
                    with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                        dtype=torch.bfloat16):
                        out = model([[x]])[0].float().cpu().numpy()
                v = out.mean(axis=1)[0]
                v = v / (np.linalg.norm(v) + 1e-9)
                cap = vision_caption(mid_png) if mid_png else ""
                kfs, chars = [], 0
                for fr, qs in sorted(w):
                    qtxt = "; ".join(f"{q} {a}" for q, a in qs[:4])[:220]
                    if chars + len(qtxt) > 1500 or len(kfs) >= 10:
                        break
                    kfs.append({"t": round(fr / FPS, 2), "frame": fr, "qa": qtxt})
                    chars += len(qtxt)
                row = {
                    "id": cid, "clip_id": cid, "source": SOURCE, "corpus": CORPUS,
                    "video_id": zv, "start_s": s / FPS, "end_s": (s + CLIP_LEN) / FPS,
                    "caption": f"cholecystectomy clip {vid} [{s}-{s+CLIP_LEN})",
                    "caption_detailed": cap, "caption_model": "sovereigneg-glm-5.3-flash",
                    "caption_source": "cholect45-ingest-vision",
                    "phase": None, "specialty": "general surgery",
                    "dim": 1024, "embedding_model": "SurgMotion-ViT-L",
                    "embedding": "[" + ",".join(repr(float(x)) for x in v) + "]",
                    "ssgqa_keyframes": kfs, "ssgqa_n": len(kfs),
                    "data": {"vid_dir": vid, "n_qa_frames": len(w)},
                }
                for attempt in range(3):
                    try:
                        sb.table("embeddings").upsert(row, on_conflict="id").execute()
                        break
                    except Exception as e:
                        if attempt == 2:
                            print(f"  UPLOAD FAIL {cid}: {str(e)[:120]}")
                        time.sleep(2 * (attempt + 1))
                done += 1
                print(f"  [{done}] {cid} dim={v.shape} cap={cap[:70]!r} kfs={len(kfs)}")
                time.sleep(0.2)
    print(f"DONE: {done} clips ingested into corpus={CORPUS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
