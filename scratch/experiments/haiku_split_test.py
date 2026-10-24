"""3-way split: haiku text-only | qwen image | haiku describe-image."""
import base64, io, os
from pathlib import Path
from PIL import Image
from openai import OpenAI

FRAME = Path(__file__).resolve().parent / "surgvideorag" / "benchmarks" / "frames" / "VID79" / "3317.png"

def encode_frame(raw: bytes) -> str:
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    im.thumbnail((768, 768), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

b64url = encode_frame(FRAME.read_bytes())
client = OpenAI(api_key=os.environ["SOVEREIGNEG_API_KEY"],
                base_url="https://backend.sovereigneg.com/v1")

def call(label, model, messages, max_tokens, **kw):
    r = client.chat.completions.create(model=model, messages=messages,
                                       max_tokens=max_tokens, **kw)
    ans = (r.choices[0].message.content or "")
    u = r.usage
    print(f"{label}: model={model} answer={ans!r} (len={len(ans.strip())}) "
          f"[prompt={u.prompt_tokens} compl={u.completion_tokens}]")
    return ans

# 1. haiku text-only (your known-good path)
call("1-haiku-text", "claude-haiku-5.5",
     [{"role": "user", "content": "What instruments are used in laparoscopic cholecystectomy? Answer with a short factual phrase."}],
     60)
# 2. qwen sees the SAME image (known-good vision path)
call("2-qwen-image", "qwen3-vl-8b-instruct",
     [{"role": "user", "content": [
         {"type": "text", "text": "Answer with a short factual phrase. Question about IMAGE 1: What instruments are visible?"},
         {"type": "text", "text": "IMAGE 1:"},
         {"type": "image_url", "image_url": {"url": b64url}}]}],
     80, temperature=0.0)
# 3. haiku long-form describe on the SAME image (does length change anything?)
call("3-haiku-describe", "claude-haiku-5.5",
     [{"role": "user", "content": [
         {"type": "text", "text": "Describe this surgical frame in 1-2 sentences: visible anatomy, instruments, and apparent step."},
         {"type": "image_url", "image_url": {"url": b64url}}]}],
     150)
