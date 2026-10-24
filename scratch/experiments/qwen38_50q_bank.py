"""Real-pipeline port: Supabase bank + RemoteZip thumbnails (same as eval_visual_ssgqa).
- Bank: embeddings table, corpus=cholect45-ssgqa, exact local cosine (no HNSW).
- Thumbnails: CholecT45.zip via RemoteZip, middle frame of clip, cached to
  benchmarks/frames/{VID}/{mf}.png (shared cache with the real run).
- Question frames: exact Q frame via RemoteZip (no sibling fallback).
- Captions/QA: caption_detailed + tags + ssgqa_keyframes from the bank row.
Needs: SOVEREIGNEG_API_KEY + SUPABASE_SECRET_KEY env.
SurgMotion embedding: pass a qvec_fn(question_frame_bytes)->1024 vector, or
  fallback order=bank order with score 0 (retrieval-equivalent when embedder absent).
"""
import io, re
import numpy as np
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parents[0]
FRAME_DIR = AI_ROOT / "surgvideorag" / "benchmarks" / "frames"
SUPABASE_URL = "https://aqjwzhvguijyhjvkagzw.supabase.co"
CORPUS = "cholect45-ssgqa"
ZIP_URL = "https://s3.unistra.fr/camma_public/datasets/cholect45/CholecT45.zip"
FPS = 25.0

_bank = None

def get_bank():
    """[(row, vec)] parsed once. Row keys: id, clip_id, video_id, start_s, end_s,
    caption, caption_detailed, phase_name, step, label, specialty, ssgqa_keyframes..."""
    global _bank
    if _bank is not None:
        return _bank
    import os
    from supabase import create_client
    sb = create_client(SUPABASE_URL, os.environ["SUPABASE_SECRET_KEY"])
    _bank = []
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
            _bank.append((r, v))
        start += len(rows)
        if len(rows) < page:
            break
    print(f"local bank: {len(_bank)} vectors (exact cosine, no HNSW)", flush=True)
    return _bank

def neighbors(qv, k=5):
    qv = qv / (np.linalg.norm(qv) + 1e-9)
    scored = [(float(np.dot(qv, v)), r) for r, v in get_bank()]
    scored.sort(key=lambda x: -x[0])
    return [{"score": s, **r} for s, r in scored[:k]]

def build_lines(neigh):
    """Same text-backup shape as the real run: tags + caption_detailed + keyframes."""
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
    return lines

def build_ref_label(h):
    htxt = (h.get("caption_detailed") or h.get("caption") or "")[:300]
    hkfs = h.get("ssgqa_keyframes") or []
    hkf = ""
    if isinstance(hkfs, list) and hkfs:
        hkf = " Keyframes: " + " | ".join(
            f"@{k.get('t')}s {(k.get('qa') or '')[:160]}" for k in hkfs[:3])[:400]
    return (f"moment {h.get('id')}, visual match "
            f"{round(h.get('score', 0)*100)}%: {htxt}{hkf}")
