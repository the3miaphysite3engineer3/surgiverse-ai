"""Link local SSG-QA annotations to cholec80 Firestore clips.

SSG-QA layout:  ssg-qa/ssg-qa/VID<NN>[_clean|_old]/<frame>.txt
  - <frame> = Cholec80 frame number @25fps  ->  t = frame / 25 (seconds)
  - each file ~20 QA lines:  QUESTION|ANSWER|... (answers = anatomy/tools/actions)

Join: VIDnn -> videoNN clip whose [start_s, end_s) contains t.
Write (merge=True, idempotent): {ssgqa_keyframes: [{t, frame, qa}], ssgqa_n}
onto embeddings docs. Thumbnails stay as-is (filmstrip thumb_url already
on every clip); the QA text is what powers augmentation/generation.

Variant rule: prefer VIDnn_clean over plain over VIDnn_old; skipped dirs logged.
Usage:  python ssgqa_link_clips.py            # dry run (no writes)
        python ssgqa_link_clips.py --apply    # merge into Firestore
Creds: serviceAccount.json next to surgVideoRAG-firebase (read from env
SSGQA_SERVICE_ACCOUNT or the default path below).
"""
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
AI_ROOT = HERE.parents[2]  # .../ai
SSGQA_ROOT = AI_ROOT / "surgvideorag" / "ssg-qa" / "ssg-qa"
DEFAULT_SA = (AI_ROOT / "surgivideorag-vs-surgmotion" / "surgVideoRAG-firebase"
              / "serviceAccount.json")
FPS = 25.0
QA_CHAR_CAP = 700
QA_LINES_CAP = 8

APPLY = "--apply" in sys.argv


def pick_variant(nn, dirs):
    """Prefer VIDnn_clean > VIDnn > VIDnn_old. Returns (chosen, skipped)."""
    by_name = {d.name: d for d in dirs}
    cands = [f"VID{nn:02d}{s}" for s in ("_clean", "", "_old")]
    cands += [f"VID{nn}{s}" for s in ("_clean", "", "_old")]
    for cand in cands:
        if cand in by_name:
            return by_name[cand], [d for n, d in by_name.items() if n != cand]
    return dirs[0], dirs[1:]


def qa_summary(path):
    """First informative Q|A lines, capped. Returns short string."""
    out, chars = [], 0
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    for ln in lines:
        parts = ln.split("|")
        if len(parts) < 2 or not parts[0].strip() or not parts[1].strip():
            continue
        q, a = parts[0].strip(), parts[1].strip()
        if len(a) > 120 or a.upper() == "NA":
            continue
        piece = f"{q} {a}"
        if chars + len(piece) > QA_CHAR_CAP or len(out) >= QA_LINES_CAP:
            break
        out.append(piece)
        chars += len(piece)
    return " | ".join(out)


def main():
    import firebase_admin
    from firebase_admin import credentials, firestore
    from google.cloud.firestore_v1.base_query import FieldFilter

    sa = os.environ.get("SSGQA_SERVICE_ACCOUNT", str(DEFAULT_SA))
    firebase_admin.initialize_app(credentials.Certificate(sa))
    db = firestore.client()

    # ---- 1. existing cholec80 clips: (video_id, start_s, end_s, clip_id)
    clips = []
    for d in db.collection("embeddings") \
            .where(filter=FieldFilter("source", "==", "firestore-full-v1")) \
            .where(filter=FieldFilter("corpus", "==", "cholec80")) \
            .select(["video_id", "start_s", "end_s"]).stream():
        o = d.to_dict()
        clips.append((o.get("video_id"), float(o.get("start_s", 0)),
                      float(o.get("end_s", 0)), d.id))
    by_vid = defaultdict(list)
    for vid, s0, s1, cid in clips:
        by_vid[vid].append((s0, s1, cid))
    for v in by_vid.values():
        v.sort()
    print(f"cholec80 clips in Firestore: {len(clips)} across {len(by_vid)} videos")

    # ---- 2. walk SSG-QA, map frame -> clip
    by_num = defaultdict(list)
    for d in sorted(SSGQA_ROOT.iterdir()):
        if not d.is_dir():
            continue
        m = re.fullmatch(r"VID(\d+)(?:_(clean|old))?", d.name)
        if m:
            by_num[int(m.group(1))].append(d)
    per_clip = defaultdict(list)
    n_files = n_matched = n_no_clip = 0
    for nn in sorted(by_num):
        chosen, skipped = pick_variant(nn, by_num[nn])
        for s in skipped:
            print(f"  skip variant dir: {s.name}")
        vid = f"video{nn:02d}"
        wins = by_vid.get(vid)
        if not wins:
            print(f"  WARN: {chosen.name} has no {vid} clips in Firestore")
            continue
        for fp in sorted(chosen.glob("*.txt")):
            try:
                frame = int(fp.stem)
            except ValueError:
                continue
            n_files += 1
            t = frame / FPS
            cid = next((c for s0, s1, c in wins if s0 <= t < s1), None)
            if cid is None:
                n_no_clip += 1
                continue
            qa = qa_summary(fp)
            if not qa:
                continue
            per_clip[cid].append({"t": round(t, 2), "frame": frame, "qa": qa})
            n_matched += 1
    print(f"QA files: {n_files} | matched to clips: {n_matched} | "
          f"outside any clip: {n_no_clip} | clips touched: {len(per_clip)}")
    if not APPLY:
        shown = 0
        for cid in sorted(per_clip)[:3]:
            kfs = sorted(per_clip[cid], key=lambda k: k["t"])
            print(f"  e.g. {cid}: {len(kfs)} keyframes, first qa: {kfs[0]['qa'][:160]}...")
            shown += 1
        print("DRY RUN — pass --apply to merge into Firestore")
        return 0

    # ---- 3. merge (idempotent: same content rewritten)
    import time as _time

    def commit_retry(batch, tries=4):
        for attempt in range(tries):
            try:
                batch.commit()
                return
            except Exception as e:
                wait = 2 ** attempt
                print(f"  commit failed ({type(e).__name__}), retry in {wait}s...", flush=True)
                _time.sleep(wait)
        batch.commit()  # final attempt raises

    batch, bn, n_docs = db.batch(), 0, 0
    BATCH = 25  # keyframe docs are heavy (~300KB); keep payloads small
    for cid in sorted(per_clip):
        kfs = sorted(per_clip[cid], key=lambda k: k["t"])
        batch.set(db.collection("embeddings").document(cid),
                  {"ssgqa_keyframes": kfs, "ssgqa_n": len(kfs)}, merge=True)
        bn += 1
        n_docs += 1
        if bn >= BATCH:
            commit_retry(batch)
            batch, bn = db.batch(), 0
            print(f"  ...{n_docs} docs", flush=True)
    if bn:
        commit_retry(batch)
    print(f"DONE: merged keyframes into {n_docs} clip docs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
