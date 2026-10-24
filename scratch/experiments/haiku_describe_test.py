"""Haiku describe-image only (qwen provider 503, skip)."""
import base64, io, os
from openai import OpenAI
from PIL import Image

FRAME = r"C:\Users\HP DRAGONFLY\Downloads\SurgiVerse\ai\surgvideorag\benchmarks\frames\VID79\3317.png"

def encode_frame(raw: bytes) -> str:
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    im.thumbnail((768, 768), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

b64url = encode_frame(open(FRAME, "rb").read())
client = OpenAI(api_key=os.environ["SOVEREIGNEG_API_KEY"],
                base_url="https://backend.sovereigneg.com/v1")
r = client.chat.completions.create(
    model="claude-haiku-5.5",
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "Describe this surgical frame in 1-2 sentences: visible anatomy, instruments, and apparent step."},
        {"type": "image_url", "image_url": {"url": b64url}}]}],
    max_tokens=150)
ans = (r.choices[0].message.content or "")
u = r.usage
print(f"3-haiku-describe: answer={ans!r} (len={len(ans.strip())}) [prompt={u.prompt_tokens} compl={u.completion_tokens}]")
