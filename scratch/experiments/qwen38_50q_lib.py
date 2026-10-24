"""50Q helpers: sampling + grading + encode (imported by qwen38_50q_run)."""
import base64, glob, io, os, random
from pathlib import Path
from PIL import Image

AI_ROOT = Path(__file__).resolve().parent
SSGQA_ROOT = AI_ROOT / "surgvideorag" / "ssg-qa" / "ssg-qa"
FRAME_DIR = AI_ROOT / "surgvideorag" / "benchmarks" / "frames"
SEED, N = 7, 50

def norm(s):
    import re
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
    return all(t in " ".join(at) for t in rt)

def load_qas(vid):
    out = []
    for fp in glob.glob(os.path.join(str(SSGQA_ROOT), vid, "*.txt")):
        try:
            fr = int(os.path.splitext(os.path.basename(fp))[0])
        except ValueError:
            continue
        for ln in open(fp, encoding="utf-8", errors="replace").read().splitlines():
            p = [x.strip() for x in ln.split("|")]
            if len(p) >= 2 and len(p[0]) > 8 and p[1] and p[1].upper() != "NA" and len(p[1]) <= 120:
                out.append({"vid": vid, "frame": fr, "q": p[0], "a": p[1]})
    return out

def get_sample():
    pool = load_qas("VID79") + load_qas("VID80")
    return pool, random.Random(SEED).sample(pool, min(N, len(pool)))

def encode_frame(raw: bytes) -> str:
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    im.thumbnail((768, 768), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

def q_frame_bytes(vid, fr):
    p = FRAME_DIR / vid / f"{fr}.png"
    if p.exists():
        return p.read_bytes(), False
    sibs = sorted((FRAME_DIR / vid).glob("*.png"))
    if not sibs:
        sibs = sorted((FRAME_DIR / "VID79").glob("*.png"))
    return sibs[0].read_bytes(), True
