"""50Q run: qwen3.8-flash does everything, REAL pipeline (Supabase bank +
RemoteZip frames, same as eval_visual_ssgqa.py).
Needs SOVEREIGNEG_API_KEY + SUPABASE_SECRET_KEY.
Writes surgvideorag/benchmarks/visual_ssgqa_qwen38_50.jsonl"""
import json, os, re, sys, time
import numpy as np
from pathlib import Path
from openai import OpenAI
from qwen38_50q_lib import AI_ROOT, get_sample, encode_frame, exact_ok
from qwen38_50q_bank import get_bank, neighbors, build_lines, build_ref_label
from qwen38_50q_frames import fetch_frame, neighbor_frame

M = "qwen3.8-flash"
START = int(sys.argv[1]) if len(sys.argv) > 1 else 0
COUNT = int(sys.argv[2]) if len(sys.argv) > 2 else 5
OUT = AI_ROOT / "surgvideorag" / "benchmarks" / "visual_ssgqa_qwen38_50.jsonl"
pool, sample = get_sample()
chunk = sample[START:START + COUNT]
print(f"chunk start={START} n={len(chunk)}", flush=True)

from PIL import Image as _Image
import io as _io
import torch as _torch
sys.path.insert(0, str(AI_ROOT / "surgivideorag-vs-surgmotion" / "webgpu" / "SurgMotion_repo"))
from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import init_module as _init
_device = "cuda" if _torch.cuda.is_available() else "cpu"
_model = _init(resolution=256, frames_per_clip=64,
    checkpoint=str(AI_ROOT / "surgivideorag-vs-surgmotion" / "webgpu" / "ckpt" / "SurgMotion-vitl.pt"),
    model_kwargs={"encoder": {"checkpoint_key": "encoder", "img_temporal_dim_size": None,
        "model_name": "vit_large", "patch_size": 16, "tubelet_size": 2,
        "uniform_power": True, "use_rope": True}},
    wrapper_kwargs={"max_frames": 128, "use_pos_embed": False}).to(_device).eval()
_MEAN = _torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
_STD = _torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
print(f"embedder on {_device}", flush=True)

def embed_window(zv, fr):
    import remotezip as _rzmod
    s0 = max(0, fr - 32)
    imgs, raws = [], {}
    for f in range(s0, s0 + 64):
        c = fetch_frame(zv, f)[0]
        if c is None:
            continue
        raws[f] = c
        try:
            im = _Image.open(_io.BytesIO(c)).convert("RGB").resize((256, 256))
        except Exception:
            continue
        imgs.append(np.array(im))
    if len(imgs) < 48:
        return None, raws
    while len(imgs) < 64:
        imgs.append(imgs[-1])
    x = _torch.from_numpy(np.stack(imgs)).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
    x = ((x - _MEAN) / _STD).to(_device)
    with _torch.no_grad():
        with _torch.autocast(device_type="cuda" if _device == "cuda" else "cpu",
                             dtype=_torch.bfloat16):
            o = _model([[x]])[0].float().cpu().numpy()
    v = o.mean(axis=1)[0]
    return v / (np.linalg.norm(v) + 1e-9), raws

get_bank()  # fail fast on missing SUPABASE_SECRET_KEY

client = OpenAI(api_key=os.environ["SOVEREIGNEG_API_KEY"],
                base_url="https://backend.sovereigneg.com/v1")

def llm(messages, max_tokens, retries=3):
    last, rsn = "", ""
    for a in range(retries):
        try:
            r = client.chat.completions.create(
                model=M, messages=messages, max_tokens=max_tokens,
                temperature=0.0 if a == 0 else 0.4)
            m = r.choices[0].message
            last = (m.content or "").strip()
            # qwen3 emits its chain-of-thought here; reasoning_content may be a plain
            # attribute or only present via model_dump() depending on SDK build.
            rsn = (getattr(m, "reasoning_content", None)
                   or (m.model_dump() or {}).get("reasoning_content") or "")
            rsn = (rsn or "").strip()
            if last:
                return last, rsn
        except Exception as e:
            print(f"  LLM err attempt {a}: {str(e)[:100]}", flush=True)
            time.sleep(2 * (a + 1))
    return last, rsn

stat = {"describe": [0, 0], "vqa": [0, 0]}
empt = {"describe": 0, "vqa": 0}
# resume: load completed (vid, frame, arm) keys from existing output; NEVER truncate.
# Running `... 0 50` again now appends and skips what's already done instead of wiping.
done = set()
if OUT.exists():
    for ln in open(OUT, encoding="utf-8"):
        try:
            r = json.loads(ln)
        except Exception:
            continue
        done.add((r.get("vid"), r.get("frame"), r.get("arm")))
        if r.get("arm") in stat:
            stat[r["arm"]][1] += 1
            stat[r["arm"]][0] += 1 if r.get("correct") else 0
            if not r.get("answer"):
                empt[r["arm"]] += 1
out = open(OUT, "a", encoding="utf-8")
print(f"resume: {len(done)} rows already done; appending", flush=True)
for k, item in enumerate(chunk):
    i = START + k
    if all((item["vid"], item["frame"], arm) in done for arm in ("describe", "vqa")):
        continue
    # per-question guard: a France S3 timeout on any frame fetch skips THIS question,
    # it does not crash the whole benchmark.
    try:
        zv = re.match(r"(VID\d+)", item["vid"]).group(1)
        qv, raws = embed_window(zv, item["frame"])
        if qv is None:
            print(f"[{i+1}/50] SKIP {item['vid']}:{item['frame']} (<48 frames)", flush=True)
            continue
        q_png = raws.get(item["frame"]) or fetch_frame(zv, item["frame"])[0]
        if q_png is None:
            print(f"[{i+1}/50] SKIP {item['vid']}:{item['frame']} (no Q frame)", flush=True)
            continue
        b64url = encode_frame(q_png)
        neigh = neighbors(qv, 5)
        lines = build_lines(neigh)
        # ref parts: label always, image when the middle frame resolves (text stays)
        N_REF = 2
        ref_parts = []
        for h in neigh[:N_REF]:
            label = build_ref_label(h)
            hraw, missed = neighbor_frame(h)
            ref_parts.append({"label": label,
                              "url": encode_frame(hraw) if hraw is not None else None})
        n_img = sum(1 for rp in ref_parts if rp["url"])
    except Exception as e:
        print(f"[{i+1}/50] SKIP {item['vid']}:{item['frame']} (fetch error: {str(e)[:80]})", flush=True)
        continue
    for arm in ("describe", "vqa"):
        if (item["vid"], item["frame"], arm) in done:
            continue
        try:
            if arm == "vqa":
                content = [
                    {"type": "text", "text": (
                        "You are shown several surgical images. IMAGE 1 is YOUR QUESTION FRAME "
                        "- answer ONLY about IMAGE 1. The REFERENCE IMAGEs are moments from "
                        "similar past cases, for visual comparison only; NEVER answer about them. "
                        "If IMAGE 1 and a reference disagree, trust IMAGE 1. "
                        "Answer with a short factual phrase (a few words).\n"
                        f"Question about IMAGE 1: {item['q']}\n"
                        "Retrieved moments (text backup):\n" + "\n".join(lines))},
                    {"type": "text", "text": "IMAGE 1 - YOUR QUESTION FRAME (answer about THIS image):"},
                    {"type": "image_url", "image_url": {"url": b64url}},
                    {"type": "text", "text": (
                        "REFERENCE IMAGES below: similar past cases for comparison only. "
                        "Do NOT answer about these.")},
                ]
                for j, rp in enumerate(ref_parts, start=2):
                    content.append({"type": "text", "text":
                                    f"REFERENCE IMAGE {j} (do not answer about this): {rp['label']}"})
                    if rp["url"]:
                        content.append({"type": "image_url", "image_url": {"url": rp["url"]}})
                ans, ans_rsn = llm([{"role": "user", "content": content}], 80)
                vis, vis_rsn = "", ""
            else:
                vis, vis_rsn = llm([{"role": "user", "content": [
                    {"type": "text", "text": "Describe this surgical frame in 1-2 sentences: visible anatomy, instruments, and apparent step."},
                    {"type": "image_url", "image_url": {"url": b64url}}]}], 150)
                ctx = ("Question frame description (vision AI):\n" + vis +
                       "\nRetrieved moments (SurgMotion visual neighbors):\n" + "\n".join(lines))
                ans, ans_rsn = llm([
                    {"role": "system", "content": "Answer the surgical question with a short factual phrase (a few words), grounded in the frame description and retrieved moments."},
                    {"role": "user", "content": f"Question: {item['q']}\n\n{ctx}"}], 60)
            if not ans:
                empt[arm] += 1
            ok = exact_ok(item["a"], ans)
        except Exception as e:
            print(f"[{i+1}/{len(sample)}] FAIL {arm} {str(e)[:100]}", flush=True)
            time.sleep(2)
            continue
        stat[arm][1] += 1
        stat[arm][0] += 1 if ok else 0
        out.write(json.dumps({"vid": item["vid"], "frame": item["frame"], "q": item["q"],
                              "ref": item["a"], "answer": ans, "correct": bool(ok),
                              "arm": arm, "model": M, "frame_sub": False,
                              "n_ref_images": n_img if arm == "vqa" else 0,
                              "evidence": [(h.get("id"), round(h.get("score", 0), 4))
                                           for h in neigh],
                              "vis": vis[:400],
                              "reasoning": (ans_rsn or "")[:1500]}) + "\n")
        out.flush()
        acc = stat[arm][0] / max(stat[arm][1], 1)
        print(f"[{i+1}/50] {arm} {item['vid']}:{item['frame']} ok={ok} "
              f"ref={item['a'][:30]!r} ans={ans[:50]!r} ({arm} {acc:.2f})", flush=True)
        time.sleep(0.3)
out.close()
for a, (c, n) in stat.items():
    print(f"STRICT-EXACT {a}: {c}/{n} = {c/max(n,1):.3f} (empties={empt[a]})", flush=True)
