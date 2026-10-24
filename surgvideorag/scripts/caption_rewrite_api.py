"""Caption rewriting via the server AI key (deepseek-v4-flash-0731).

Same goal as notebook_caption_rewrite.ipynb (terse bank caption -> 1-2
factual sentences saved as `caption_detailed`) but through POST /api/ai,
so the API key never leaves the server. Grounding rule: expand using ONLY
the given facts; never invent anatomy, instruments, or actions.

Usage:
  python caption_rewrite_api.py --corpus cholec80 --max 5   # smoke (default)
  python caption_rewrite_api.py --corpus cholec80 --all     # full run
  python caption_rewrite_api.py --corpus ent-youtube --all
  --force   rewrite docs already carrying caption_detailed (else skipped)
Endpoint + model must be allowlisted server-side (deepseek-v4-flash-0731 is).
"""
import argparse
import json
import sys
import time
import urllib.request

API_URL = "https://surgvideorag-web.vercel.app/api/ai"
MODEL = "deepseek-v4-flash-0731"

SYSTEM = (
    "You expand a terse surgical-video label into 1-2 plain factual sentences. "
    "RULES: use ONLY the facts given. Never invent anatomy, instruments, "
    "actions, or findings. No preamble, output only the sentences."
)


def facts_for(clip, titles):
    vid = clip.get("video_id", "")
    d = {
        "caption": clip.get("caption", ""),
        "phase": clip.get("phase_name") or clip.get("phase"),
        "specialty": clip.get("specialty", ""),
        "surgery": titles.get(vid, {}).get("surgery_name", ""),
        "video_title": titles.get(vid, {}).get("video_title", vid),
    }
    kfs = clip.get("ssgqa_keyframes") or []
    if kfs:
        d["keyframe_notes"] = " | ".join(
            f"@{k.get('t')}s {(k.get('qa') or '')[:200]}" for k in kfs[:2])
    return {k: v for k, v in d.items() if v}


def rewrite(facts):
    body = json.dumps({
        "action": "generate",
        "system": SYSTEM,
        "user": "Facts: " + json.dumps(facts)[:4000],
        "model": MODEL,
    }).encode()
    req = urllib.request.Request(API_URL, data=body,
                                 headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                j = json.loads(r.read().decode())
            return (j.get("text") or "").strip()
        except Exception as e:
            if attempt == 2:
                return f"ERROR: {type(e).__name__}: {getattr(e, 'read', lambda: b'')()[:120]}"
            time.sleep(2 ** attempt)
    return "ERROR: unreachable"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="cholec80")
    ap.add_argument("--max", type=int, default=5)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--sa", default="surgivideorag-vs-surgmotion/surgVideoRAG-firebase/serviceAccount.json")
    args = ap.parse_args()

    import firebase_admin
    from firebase_admin import credentials, firestore
    from google.cloud.firestore_v1.base_query import FieldFilter
    firebase_admin.initialize_app(credentials.Certificate(args.sa))
    db = firestore.client()

    titles = {d.id: d.to_dict() for d in
              db.collection("embedding_videos").limit(500).stream()}
    # embedding_videos doc ids are sanitized video ids; map generously
    title_by_vid = {}
    for _id, o in titles.items():
        title_by_vid[o.get("video_id", _id)] = o
        title_by_vid[_id] = o

    # Light scan (no vectors/keyframes) + throttle retries. Corpus values
    # are unique to this pipeline, so no source filter is needed.
    docs = None
    for attempt in range(4):
        try:
            docs = list(db.collection("embeddings")
                        .where(filter=FieldFilter("corpus", "==", args.corpus))
                        .select(["video_id", "caption", "phase", "phase_name",
                                 "specialty", "caption_detailed"]).stream())
            break
        except Exception as e:
            print(f"scan throttled ({type(e).__name__}), waiting...",
                  flush=True)
            time.sleep(30 * (attempt + 1))
    if docs is None:
        print("scan failed after retries — try again later")
        return 1
    print(f"{args.corpus}: {len(docs)} clip docs")
    fresh = [(d.id, d.to_dict()) for d in docs
             if args.force or not d.to_dict().get("caption_detailed")]
    n_skipped = len(docs) - len(fresh)
    todo = fresh if args.all else fresh[:args.max]
    print(f"rewriting {len(todo)} (already done: {n_skipped})")

    batch, bn, n = db.batch(), 0, 0
    for cid, o in todo:
        text = rewrite(facts_for(o, title_by_vid))
        if text.startswith("ERROR"):
            print(f"  {cid}: {text}")
            continue
        batch.set(db.collection("embeddings").document(cid),
                  {"caption_detailed": text[:1500], "caption_model": MODEL,
                   "caption_source": "api-rewrite"}, merge=True)
        bn += 1
        n += 1
        print(f"  [{n}/{len(todo)}] {cid}: {text[:110]}...")
        if bn >= 100:
            batch.commit()
            batch, bn = db.batch(), 0
        time.sleep(0.4)
    if bn:
        batch.commit()
    print(f"DONE: {n} rewritten")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
