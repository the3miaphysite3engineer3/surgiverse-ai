"""One-question Haiku vision upload test. Cached frame only, no Supabase/RemoteZip."""
import base64, io, os
from pathlib import Path
from PIL import Image
from openai import OpenAI

AI_ROOT = Path(__file__).resolve().parent
FRAME = AI_ROOT / "surgvideorag" / "benchmarks" / "frames" / "VID79" / "3317.png"
QUESTION = "What instruments are visible?"

def encode_frame(raw: bytes) -> str:
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    im.thumbnail((768, 768), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

raw = FRAME.read_bytes()
print(f"frame: {FRAME} ({len(raw)} bytes raw)")
b64url = encode_frame(raw)
print(f"data url: {len(b64url)} chars, prefix={b64url[:30]!r}")

client = OpenAI(api_key=os.environ["SOVEREIGNEG_API_KEY"],
                base_url="https://backend.sovereigneg.com/v1")
content = [
    {"type": "text", "text": (
        "You are shown several surgical images. IMAGE 1 is YOUR QUESTION FRAME "
        "- answer ONLY about IMAGE 1. Answer with a short factual phrase (a few words).\n"
        f"Question about IMAGE 1: {QUESTION}")},
    {"type": "text", "text": "IMAGE 1 - YOUR QUESTION FRAME (answer about THIS image):"},
    {"type": "image_url", "image_url": {"url": b64url}},
]
print("sending to claude-haiku-5.5 (no temperature) ...")
# NOTE: no temperature kwarg - Haiku 400s on it
r = client.chat.completions.create(model="claude-haiku-5.5",
                                   messages=[{"role": "user", "content": content}],
                                   max_tokens=80)
ans = (r.choices[0].message.content or "")
print(f"answer: {ans!r} (len={len(ans.strip())})")
try:
    print(f"usage: {r.usage}")
except Exception as e:
    print(f"no usage: {e}")
