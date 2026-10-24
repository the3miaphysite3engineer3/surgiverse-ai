"""SSG-QA loader: question<->clip pairs with leakage-proof VID-level splits."""
from __future__ import annotations
import os, glob
import pandas as pd

CAPTION_PREFIXES = (
    "which tools are present",
    "which anatomical structures are present",
    "what is the ",
    "what is the action being performed",
    "which instruments are present",
)

SPATIAL_HINTS = ("left of", "right of", "above ", "below ", "both ", "side of", "top-", "mid")


def _parse_line(line: str):
    parts = [p.strip() for p in line.split("|")]
    if len(parts) < 2 or not parts[0] or not parts[1]:
        return None
    q, a = parts[0], parts[1]
    if len(q) < 8:
        return None
    return q, a


def _is_caption_q(q: str) -> bool:
    return q.lower().startswith(CAPTION_PREFIXES)


def _is_subtle(q: str) -> bool:
    ql = q.lower()
    return any(h in ql for h in SPATIAL_HINTS) or ql.startswith(
        ("what number", "how many", "what name", "what is the name", "what color", "there is a"))


def load_ssgqa(ssgqa_root: str, vids=None, max_frames_per_vid=None):
    """Returns (clips_df, queries_df)."""
    vid_dirs = sorted(glob.glob(os.path.join(ssgqa_root, "VID*")))
    if vids is not None:
        want = set(vids)
        vid_dirs = [d for d in vid_dirs if os.path.basename(d)[:5] in want or os.path.basename(d) in want]
    clips, queries = [], []
    qid = 0
    for vd in sorted(vid_dirs):
        vid = os.path.basename(vd)
        files = sorted(glob.glob(os.path.join(vd, "*.txt")),
                       key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
        if max_frames_per_vid:
            files = files[:max_frames_per_vid]
        for fp in files:
            frame = int(os.path.splitext(os.path.basename(fp))[0])
            clip_id = f"{vid}:{frame}"
            with open(fp, encoding="utf-8", errors="replace") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            cap_parts, tag_parts = [], []
            frame_queries = []
            for ln in lines:
                parsed = _parse_line(ln)
                if parsed is None:
                    continue
                q, a = parsed
                tag_parts.append(f"{q} {a}")
                if _is_caption_q(q):
                    cap_parts.append(f"{q} {a}.")
                else:
                    frame_queries.append((q, a))
            if not cap_parts:
                cap_parts = [tag_parts[0]] if tag_parts else [clip_id]
            clips.append({
                "clip_id": clip_id, "vid": vid, "frame": frame,
                "t_start": float(frame), "t_end": float(frame + 1),
                "caption": " ".join(cap_parts),
                "video_tags_text": " ".join(tag_parts),
            })
            for q, a in frame_queries:
                queries.append({
                    "qid": qid, "text": q, "answer": a,
                    "gold_clip_id": clip_id, "vid": vid, "frame": frame,
                    "subtle": _is_subtle(q),
                })
                qid += 1
    return pd.DataFrame(clips), pd.DataFrame(queries)


def vid_split(queries_df, train_vids, test_vids):
    tr = queries_df[queries_df["vid"].isin(train_vids)].reset_index(drop=True)
    te = queries_df[queries_df["vid"].isin(test_vids)].reset_index(drop=True)
    return tr, te


def mark_rare(queries_df, train_answers: pd.Series, min_count: int = 3) -> pd.Series:
    freq = train_answers.str.lower().value_counts()
    return queries_df["answer"].str.lower().map(lambda a: freq.get(a, 0) < min_count)
