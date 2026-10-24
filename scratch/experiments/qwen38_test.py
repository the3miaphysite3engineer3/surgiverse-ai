"""qwen3.8-flash for everything: text-only | short image Q | long describe.
Same frame VID79/3317.png, same shapes as before."""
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
M = "qwen3.8-flash"

def call(label, messages, max_tokens):
    r = client.chat.completions.create(model=M, messages=messages,
                                       max_tokens=max_tokens, temperature=0.0)
    ans = (r.choices[0].message.content or "")
    u = r.usage
    print(f"{label}: answer={ans[:200]!r} (len={len(ans.strip())}) [p={u.prompt_tokens} c={u.completion_tokens}]")
    return ans

call("1-text", [{"role": "user", "content": "What instruments are used in laparoscopic cholecystectomy? Answer with a short factual phrase."}], 60)
call("2-image-short", [{"role": "user", "content": [
    {"type": "text", "text": "What instruments are visible? Answer with a short factual phrase."},
    {"type": "image_url", "image_url": {"url": b64url}}]}], 80)
call("3-image-describe", [{"role": "user", "content": [
    {"type": "text", "text": "Describe this surgical frame in 1-2 sentences: visible anatomy, instruments, and apparent step."},
    {"type": "image_url", "image_url": {"url": b64url}}]}], 150)
