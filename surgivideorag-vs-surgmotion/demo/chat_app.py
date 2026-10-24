"""SurgVideoRAG video-chat demo (local, offline-first).

Upload a surgical video -> frozen SurgMotion ViT-L embeds 64s clips ->
nearest-neighbor evidence from the chole (22) + ENT (191) reference banks ->
structured feedback (phases/moments, timeline) + evidence-grounded chat.
LLM summaries are OPTIONAL: paste a Google AI Studio key to upgrade the
templated feedback with Gemini prose. Nothing is uploaded anywhere.

Setup (once):
  1. git clone https://github.com/CAIR-HKISI/SurgMotion.git SurgMotion_repo
  2. Download SurgMotion-vitl.pt (HF, gated) -> ./ckpts/SurgMotion-vitl.pt
  3. pip install gradio opencv-python-headless sentence-transformers
Run: python demo/chat_app.py  -> http://127.0.0.1:7860
"""
import os, sys, glob, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SurgMotion_repo"))
os.environ.setdefault("WANDB_MODE", "disabled")

CKPT = os.path.join(ROOT, "demo", "ckpts", "SurgMotion-vitl.pt")
DEVICE = "cpu"  # local demo; GPU used automatically if torch.cuda.is_available()
CLIP_FRAMES, RES = 64, 256

_model, _st = None, None
VID_BANK, CAP_BANK = [], []  # (emb, label, caption)


def load_text():
    global _st
    if _st is None:
        try:
            from sentence_transformers import SentenceTransformer
            _st = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            _st = None
    return _st


def load_reference_banks():
    """Chole + ENT npz banks with readable captions (SSG-QA text for chole)."""
    global VID_BANK, CAP_BANK
    if VID_BANK:
        return
    from surgrag_pilot.data_loader import load_ssgqa
    ssg = os.path.join(ROOT, "..", "surgiVideoRAG", "ssg-qa", "ssg-qa")
    # VID subset first: only caption the videos the bank references (full parse = 27k files)
    need_vids = set()
    _plan = []
    for npz_path in [os.path.join(ROOT, "results_real", "surgmotion_embs.npz"),
                     os.path.join(ROOT, "results_ent", "surgmotion_ent_embs.npz")]:
        if not os.path.isfile(npz_path):
            continue
        _d = np.load(npz_path, allow_pickle=True)
        _ids = [str(i) for i in _d["ids"]]
        _plan.append((npz_path, _ids))
        for cid in _ids:
            need_vids.add(cid.split(":")[0])
    cap_of = {}
    frame_q = {}
    if os.path.isdir(ssg) and need_vids:
        _, queries = load_ssgqa(ssg, vids=sorted(need_vids))
        for _, r in queries.iterrows():
            cap_of.setdefault(r["gold_clip_id"], []).append(r["text"])
            frame_q.setdefault((r["vid"], int(r["frame"])), []).append(r["text"])
    import re as _re
    def window_cap(cid, tag):
        m = _re.match(r"(VID\d+)[^\[]*\[(\d+)-(\d+)\)", cid)
        if m:
            vid, s, e = m.group(1), int(m.group(2)), int(m.group(3))
            texts = []
            for fr in range(s, e):
                texts += frame_q.get((vid, fr), [])
            if texts:
                return "; ".join(texts[:3])
        return "; ".join(cap_of.get(cid, [])[:3])
    for npz_path, _ids in _plan:
        d = np.load(npz_path, allow_pickle=True)
        for i, e in zip(d["ids"], d["embs"]):
            cid = str(i)
            tag = cid.split(":")[0]
            cap = window_cap(cid, tag) or ("ENT narration window" if ":w" in cid else tag)
            VID_BANK.append(e.astype(np.float32))
            CAP_BANK.append((cid, tag, cap))
    print("reference bank:", len(VID_BANK), "clips")


def load_encoder():
    global _model
    if _model is not None:
        return _model
    assert os.path.isfile(CKPT), f"Missing checkpoint: {CKPT} (see setup step 2)"
    import torch
    from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import init_module
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = init_module(resolution=256, frames_per_clip=64, checkpoint=CKPT,
                    model_kwargs={"encoder": {"checkpoint_key": "encoder",
                                              "img_temporal_dim_size": None, "model_name": "vit_large",
                                              "patch_size": 16, "tubelet_size": 2,
                                              "uniform_power": True, "use_rope": True}},
                    wrapper_kwargs={"max_frames": 128, "use_pos_embed": False})
    _model = (m.to(dev).eval(), dev)
    return _model


def embed_video(path, trim_s=600, progress=None):
    import cv2, torch
    model, dev = load_encoder()
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = min(total / fps, trim_s)
    spans, embs = [], []
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
    from PIL import Image
    nwin = max(1, int(dur // 64))
    with torch.no_grad():
        for w in range(nwin):
            t0, t1 = w * 64, min((w + 1) * 64, dur)
            idx = np.linspace(int(t0 * fps), max(int(t0 * fps) + 1, int(t1 * fps) - 1), 64).astype(int)
            arr = []
            for fi in idx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                ok, fr = cap.read()
                if not ok:
                    continue
                arr.append(np.array(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).resize((256, 256))))
            if len(arr) < 8:
                continue
            while len(arr) < 64:
                arr.append(arr[-1])
            t = torch.from_numpy(np.stack(arr[:64])).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
            x = ((t - MEAN) / STD).to(dev)
            out = model([[x]])[0].float().cpu().numpy()
            v = out.mean(axis=1)[0]
            embs.append((v / (np.linalg.norm(v) + 1e-9)).astype(np.float32))
            spans.append((t0, t1))
            if progress:
                progress((w + 1) / nwin, desc=f"Embedding clip {w+1}/{nwin}")
    cap.release()
    return spans, embs, dur


STATE = {"spans": [], "embs": [], "report": "Analyze a video first."}


def fmt_ts(s):
    return f"{int(s//60)}:{int(s%60):02d}"


def analyze(video, gemini_key=""):
    if not video:
        return "Upload a video first.", STATE["report"]
    load_reference_banks()
    if not VID_BANK:
        return "Reference banks missing (results_real/results_ent npz).", STATE["report"]
    import gradio as gr
    spans, embs, dur = embed_video(video, progress=gr.Progress())
    V = np.stack(VID_BANK)
    lines = [f"### Structured feedback — {os.path.basename(video)}",
             f"Duration analyzed: {fmt_ts(dur)} | {len(spans)} clips (64s) | Evidence bank: {len(V)} clips"]
    chat_ctx = []
    for (t0, t1), e in zip(spans, embs):
        sims = V @ e
        j = int(np.argmax(sims))
        cid, tag, cap = CAP_BANK[j]
        lines.append(f"- **{fmt_ts(t0)}–{fmt_ts(t1)}** ~ *{tag}* (nearest: `{cid}`, sim={sims[j]:.2f}): {cap[:220]}")
        chat_ctx.append({"span": (t0, t1), "neighbor": cid, "tag": tag, "cap": cap, "sim": float(sims[j])})
    lines.append("\n*AI-assisted draft for clinician review — confirm boundaries before export.*")
    gem = ""
    if gemini_key.strip():
        try:
            import google.generativeai as genai
            genai.configure(api_key=gemini_key.strip())
            m = genai.GenerativeModel("gemini-2.0-flash")
            r = m.generate_content("Summarize this surgical video analysis for a clinician in 6 bullet "
                                   "points with timestamps:\n" + "\n".join(lines))
            gem = "\n\n### Gemini summary\n" + r.text
        except Exception as e:
            gem = f"\n\n*Gemini unavailable ({type(e).__name__}).*"
    STATE.update(spans=spans, embs=embs)
    report = "\n".join(lines) + gem
    STATE["report"] = report
    with open(os.path.join(ROOT, "demo", "last_report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    return report, report


def chat(msg, history):
    if not STATE["embs"]:
        return "Analyze a video first (tab 1), then ask about it."
    st = load_text()
    import numpy as np
    global _CAPE
    try:
        _CAPE
    except NameError:
        _CAPE = None
    if st is not None:
        # text-to-text: query vs bank CAPTIONS (never matmul text into video space)
        if _CAPE is None:
            _CAPE = st.encode([c[2] for c in CAP_BANK],
                              normalize_embeddings=True).astype(np.float32)
        q = st.encode([msg], normalize_embeddings=True).astype(np.float32)[0]
        sims = _CAPE @ q
        j = int(np.argmax(sims))
        cid, tag, cap = CAP_BANK[j]
        return (f"Closest bank evidence: `{cid}` ({tag}, sim={sims[j]:.2f}): {cap[:300]}\n\n"
                f"Your video has {len(STATE['embs'])} analyzed clips — nearest by content: "
                + ", ".join(f"{fmt_ts(s)}–{fmt_ts(e)}" for s, e in STATE["spans"][:6])
                + ("…" if len(STATE["spans"]) > 6 else ""))
    kw = msg.lower().split()
    best, bi = -1, 0
    for i, (_, _, cap) in enumerate(CAP_BANK):
        s = sum(1 for w in kw if w in cap.lower())
        if s > best:
            best, bi = s, i
    cid, tag, cap = CAP_BANK[bi]
    return f"Keyword evidence: `{cid}` ({tag}): {cap[:300]}"


def main():
    import gradio as gr
    os.makedirs(os.path.join(ROOT, "demo", "ckpts"), exist_ok=True)
    with gr.Blocks(title="SurgVideoRAG video copilot") as app:
        gr.Markdown("# SurgVideoRAG video copilot\nUpload a surgical video → frozen SurgMotion evidence → structured feedback + chat.")
        with gr.Tab("1. Analyze"):
            vid = gr.Video(label="Surgical video")
            key = gr.Textbox(label="Gemini key (optional, for prose summary)", type="password")
            btn = gr.Button("Analyze", variant="primary")
            out = gr.Markdown()
            btn.click(analyze, [vid, key], [out, out])
        with gr.Tab("2. Chat about the video"):
            gr.ChatInterface(chat, title="Ask about the analyzed video")
    app.launch()


if __name__ == "__main__":
    main()
