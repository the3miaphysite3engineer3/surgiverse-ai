"""Haiku vision via NATIVE Anthropic shape (your snippet), same cached frame.
Tries native /v1/messages first; falls back to OpenAI-shape for comparison.
Key: SOVEREIGNEG_API_KEY env (sk-...)."""
import base64, io, os
from PIL import Image

FRAME = r"C:\Users\HP DRAGONFLY\Downloads\SurgiVerse\ai\surgvideorag\benchmarks\frames\VID79\3317.png"
API_KEY = os.environ["SOVEREIGNEG_API_KEY"]
BASE = "https://backend.sovereigneg.com"

def frame_b64():
    im = Image.open(FRAME).convert("RGB")
    im.thumbnail((768, 768), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()

b64 = frame_b64()
print(f"frame bytes: {len(b64)} b64 chars")

from anthropic import Anthropic
client = Anthropic(api_key=API_KEY, base_url=BASE)
try:
    r = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=150,
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64",
                                         "media_type": "image/jpeg", "data": b64}},
            {"type": "text", "text": "Describe this surgical frame in 1-2 sentences: visible anatomy, instruments, and apparent step."}]}])
    txt = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    print(f"NATIVE /v1/messages haiku: {txt!r} (len={len(txt.strip())}) usage={r.usage}")
except Exception as e:
    print(f"NATIVE /v1/messages FAILED: {type(e).__name__}: {str(e)[:300]}")
