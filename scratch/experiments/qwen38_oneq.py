"""1-question proof on qwen3.8-flash, NO Supabase needed.
Same pipeline shape as eval_visual_ssgqa.py, retrieval replaced with the
cached evidence from a prior row + cached frames:
  Q frame VID79:3317 -> describe(qwen vision) -> answer(qwen text) [describe arm]
  Q frame + 2 REF text labels, no ref images (their frames aren't cached) [vqa-text shape]
Question: resampled with seed 7 from the eval pool (same sampling as the eval).
"""
import base64, glob, io, json, os, random, re
from pathlib import Path
from PIL import Image
from openai import OpenAI

AI_ROOT = Path(__file__).resolve().parent
SSGQA_ROOT = AI_ROOT / "surgvideorag" / "ssg-qa" / "ssg-qa"
M = "qwen3.8-flash"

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

pool = load_qas("VID79") + load_qas("VID80")
print(f"eval pool: {len(pool)} frame-QAs")
item = random.Random(7).sample(pool, 50)[0]
print(f"Q1: {item['vid']}:{item['frame']} Q={item['q']!r} ref={item['a']!r}")

def encode_frame(raw: bytes) -> str:
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    im.thumbnail((768, 768), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

qframe = AI_ROOT / "surgvideorag" / "benchmarks" / "frames" / item["vid"] / f"{item['frame']}.png"
if not qframe.exists():
    # fall back to a cached neighbor frame so the proof still runs
    sib = sorted((AI_ROOT / "surgvideorag" / "benchmarks" / "frames" / item["vid"]).glob("*.png"))
    print(f"question frame {item['frame']}.png NOT cached; using {sib[0].name} for the proof")
    qraw = sib[0].read_bytes()
else:
    qraw = qframe.read_bytes()
b64url = encode_frame(qraw)
print(f"frame {len(qraw)} bytes raw -> {len(b64url)} chars data url")

# text backup: reuse evidence ids from a prior describe row (retrieval needs supabase)
prev = None
with open(AI_ROOT / "surgvideorag" / "benchmarks" / "visual_ssgqa.jsonl", encoding="utf-8") as f:
    for line in f:
        try:
            o = json.loads(line)
        except ValueError:
            continue
        if o.get("arm", "describe") == "describe" and o.get("evidence"):
            prev = o
            break
lines = [f"- [#{j+1}] {cid} (match {round(s*100)}%)" for j, (cid, s) in enumerate(prev["evidence"][:5])]
print("text backup:", lines[0], "...")

client = OpenAI(api_key=os.environ["SOVEREIGNEG_API_KEY"],
                base_url="https://backend.sovereigneg.com/v1")

def llm(messages, max_tokens):
    r = client.chat.completions.create(model=M, messages=messages,
                                       max_tokens=max_tokens, temperature=0.0)
    ans = (r.choices[0].message.content or "").strip()
    return ans, r.usage

vis, u1 = llm([{"role": "user", "content": [
    {"type": "text", "text": "Describe this surgical frame in 1-2 sentences: visible anatomy, instruments, and apparent step."},
    {"type": "image_url", "image_url": {"url": b64url}}]}], 150)
print(f"DESCRIBE [{M}] vis={vis!r} (len={len(vis)}) [p={u1.prompt_tokens} c={u1.completion_tokens}]")

ctx = ("Question frame description (vision AI):\n" + vis +
       "\nRetrieved moments (SurgMotion visual neighbors):\n" + "\n".join(lines))
ans, u2 = llm([
    {"role": "system", "content": "Answer the surgical question with a short factual phrase (a few words), grounded in the frame description and retrieved moments."},
    {"role": "user", "content": f"Question: {item['q']}\n\n{ctx}"}], 60)
print(f"ANSWER   [{M}] ans={ans!r} ref={item['a']!r} [p={u2.prompt_tokens} c={u2.completion_tokens}]")
