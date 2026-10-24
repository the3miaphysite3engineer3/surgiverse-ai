"""Model-matrix vision probe: is empty-on-image haiku-specific or gateway-wide?
Same frame, same short Q, OpenAI shape, temperature where allowed."""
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
content = [
    {"type": "text", "text": "What instruments are visible? Answer with a short factual phrase."},
    {"type": "image_url", "image_url": {"url": b64url}}]
MODELS = ["claude-haiku-5.5", "claude-sonnet-5.5", "qwen3-vl-30b-a3b-instruct",
          "qwen2.5-vl-72b-instruct", "glm-4.5v"]
for m in MODELS:
    try:
        kw = {} if m.startswith("claude-") else {"temperature": 0.0}
        r = client.chat.completions.create(model=m, messages=[
            {"role": "user", "content": content}], max_tokens=80, **kw)
        ans = (r.choices[0].message.content or "")
        u = r.usage
        print(f"{m}: answer={ans[:100]!r} (len={len(ans.strip())}) [p={u.prompt_tokens} c={u.completion_tokens}]")
    except Exception as e:
        print(f"{m}: FAILED {type(e).__name__}: {str(e)[:160]}")
