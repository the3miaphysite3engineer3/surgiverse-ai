"""50Q text-enrichment: caption_detailed + SSG-QA keyframes per clip id.
Imported by qwen38_50q_run. No Supabase needed."""
import json
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parent
SSGQA_LOCAL = AI_ROOT / "surgvideorag" / "ssg-qa" / "ssg-qa"

CAPS = {}
try:
    for line in open(AI_ROOT / "caption_detailed.jsonl", encoding="utf-8"):
        try:
            o = json.loads(line)
            if o.get("id") and o.get("caption_detailed"):
                CAPS[o["id"]] = o["caption_detailed"]
        except ValueError:
            continue
except FileNotFoundError:
    pass
print(f"caps loaded: {len(CAPS)}", flush=True)

def clip_keyframes(clip_id):
    """SSG-QA QAs whose frame falls inside the clip window -> keyframe text."""
    import re
    m = re.match(r"(VID\d+):clip\[(\d+)-(\d+)\)", clip_id or "")
    if not m:
        return []
    vid, s0, s1 = m.group(1), int(m.group(2)), int(m.group(3))
    out = []
    for fp in sorted((SSGQA_LOCAL / vid).glob("*.txt")):
        try:
            fr = int(fp.stem)
        except ValueError:
            continue
        if not (s0 * 25 <= fr <= s1 * 25):
            continue
        try:
            ls = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for ln in ls:
            p = [x.strip() for x in ln.split("|")]
            if len(p) >= 2 and len(p[0]) > 8 and p[1] and p[1].upper() != "NA":
                out.append((fr, p[0], p[1]))
        if len(out) >= 6:
            break
    return out[:3]

def enrich(evidence, k=5):
    """evidence [(clip_id, score)] -> text-backup lines + ref labels with caption+keyframes."""
    lines, refs = [], []
    for j, (cid, s) in enumerate(evidence[:k]):
        cap = CAPS.get(cid, "")
        kfs = clip_keyframes(cid)
        kf = ""
        if kfs:
            kf = " Keyframes: " + " | ".join(
                f"@{round(fr/25, 1)}s {q[:120]} -> {a[:60]}" for fr, q, a in kfs)[:400]
        txt = f"{cap[:300]}{kf}" if (cap or kf) else "(no caption cached)"
        lines.append(f"- [#{j+1}] {cid} (match {round(s*100)}%): {txt}")
        if j < 2:
            refs.append(f"moment {cid}, visual match {round(s*100)}%: {txt}")
    return lines, refs
