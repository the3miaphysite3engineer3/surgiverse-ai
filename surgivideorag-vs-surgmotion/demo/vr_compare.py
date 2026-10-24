"""VR-compare: VR simulator video vs ENT memory, explained in words.

Pipeline (SurgVideoRAG's real purpose):
  VR clip -> SurgMotion tokens -> nearest ENT clips (pooled bank) ->
  neighbor video + moment + transcript -> token-grid differences (16x16) ->
  Gemini narrates the moment AND the VR-vs-real differences.

Files needed in ai/ (see checklist printed with --check):
  surgmotion_ent_embs.npz   (have)   pooled ENT bank
  surgmotion_ent_spatial.npz (fetch) 16x16 time-averaged tokens per clip
  plan.json                 (fetch) clip -> (video, t0) map
  transcript_<video>.json   (fetch) narration per video
  demo/ckpts/SurgMotion-vitl.pt + SurgMotion_repo/ (local ckpt, one-time)

Usage:
  python demo/vr_compare.py --check
  python demo/vr_compare.py --video vr_clip.mp4 [--gemini-key KEY] [--topk 3]
"""
import os, sys, glob, json, argparse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
AI = os.path.join(ROOT, "..")
os.environ.setdefault("WANDB_MODE", "disabled")

ZONES = ["upper-left", "upper-center", "upper-right",
         "mid-left", "center", "mid-right",
         "lower-left", "lower-center", "lower-right"]


def check():
    print("ai/ file checklist:")
    for f in ["surgmotion_ent_embs.npz", "surgmotion_ent_spatial.npz", "plan.json"]:
        p = os.path.join(AI, f)
        print(f"  [{'OK' if os.path.isfile(p) else '--'}] {f}")
    tr = sorted(glob.glob(os.path.join(AI, "transcript_*.json")))
    print(f"  [{'OK' if tr else '--'}] transcript_*.json ({len(tr)} files)")
    ck = os.path.join(ROOT, "demo", "ckpts", "SurgMotion-vitl.pt")
    print(f"  [{'OK' if os.path.isfile(ck) else '--'}] demo/ckpts/SurgMotion-vitl.pt")
    print(f"  [{'OK' if os.path.isdir(os.path.join(ROOT, 'SurgMotion_repo')) else '--'}] SurgMotion_repo/")


def load_bank():
    d = np.load(os.path.join(AI, "surgmotion_ent_embs.npz"), allow_pickle=True)
    ids = [str(i) for i in d["ids"]]
    return ids, d["embs"].astype(np.float32)


def load_spatial():
    p = os.path.join(AI, "surgmotion_ent_spatial.npz")
    if not os.path.isfile(p):
        return None
    d = np.load(p, allow_pickle=True)
    return {str(i): t for i, t in zip(d["ids"], d["toks"])}


def load_transcripts():
    pj = os.path.join(AI, "plan.json")
    plan = json.load(open(pj)) if os.path.isfile(pj) else {"clips": {}}
    segs = {}
    for tf in glob.glob(os.path.join(AI, "transcript_*.json")):
        name = os.path.basename(tf)[len("transcript_"):-len(".json")]
        segs[name] = json.load(open(tf))
    return plan.get("clips", {}), segs


def moment_transcript(cid, clips, segs, width=64):
    if cid not in clips:
        return "(plan.json missing: moment transcript unavailable)"
    name, s0 = clips[cid]
    out = [s["text"].strip() for s in segs.get(name, [])
           if s["start"] < s0 + width and s["end"] > s0 and len(s["text"].split()) >= 3]
    return " ".join(out) if out else "(unnarrated window)"


def vr_tokens(path, t0=0, dur=64):
    """Raw 8192-token SurgMotion output for one VR span (local ckpt)."""
    import demo.chat_app as C
    import cv2, torch
    from PIL import Image
    model, dev = C.load_encoder()
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    idx = np.linspace(int(t0 * fps), int(min((t0 + dur) * fps, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1)), 64).astype(int)
    arr = []
    for fi in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if not ok:
            continue
        arr.append(np.array(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).resize((256, 256))))
    cap.release()
    while len(arr) < 64:
        arr.append(arr[-1])
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
    t = torch.from_numpy(np.stack(arr[:64])).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
    x = ((t - MEAN) / STD).to(dev)
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if dev == "cuda" else "cpu", dtype=torch.bfloat16):
            out = model([[x]])[0].float().cpu().numpy()[0]
    return out  # (8192,1024)


def zone_diffs(sim16):
    """Name the 3x3 zones where VR and reference differ most."""
    # exact thirds of 16: [0:5],[5:11],[11:16]
    cuts = [(0, 5), (5, 11), (11, 16)]
    rows = []
    for i, (a, b) in enumerate(cuts):
        for j, (c, d) in enumerate(cuts):
            rows.append((ZONES[i * 3 + j], float(sim16[a:b, c:d].mean())))
    avg = float(sim16.mean())
    bad = [(zn, s) for zn, s in sorted(rows, key=lambda r: r[1]) if s < avg - float(sim16.std())]
    return rows, avg, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--video", default="")
    ap.add_argument("--t0", type=float, default=0)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--gemini-key", default="")
    a = ap.parse_args()
    if a.check:
        check()
        return
    assert a.video and os.path.isfile(a.video), "pass --video <vr clip>"
    ids, E = load_bank()
    spat = load_spatial()
    clips, segs = load_transcripts()
    print("embedding VR span… (local ckpt, CPU is slow)", flush=True)
    tok = vr_tokens(a.video, a.t0)
    q = tok.mean(axis=0)
    q = (q / (np.linalg.norm(q) + 1e-9)).astype(np.float32)
    sims = E @ q
    top = np.argsort(-sims)[:a.topk]
    print(f"\nVR span [{a.t0:.0f}s] vs {len(ids)} ENT moments:")
    ctx = []
    for r, i in enumerate(top):
        cid = ids[i]
        tr = moment_transcript(cid, clips, segs)
        print(f"\n[{r+1}] {cid} sim={sims[i]:.3f}\n    transcript: {tr[:400]}")
        rec = {"cid": cid, "sim": float(sims[i]), "transcript": tr, "zones": [], "avg": None}
        if spat is not None and cid in spat:
            g = tok.reshape(32, 16, 16, 1024).mean(axis=0)
            g = g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-9)
            s16 = (g.reshape(256, 1024) * spat[cid].reshape(256, 1024)).sum(axis=1).reshape(16, 16)
            rows, avg, bad = zone_diffs(s16)
            rec["zones"], rec["avg"] = rows, avg
            print(f"    zones: " + ", ".join(f"{zn}={s:.2f}" for zn, s in rows))
            if bad:
                print(f"    DIFFERS: " + ", ".join(f"{zn} ({s:.2f})" for zn, s in bad))
            else:
                print("    no strongly divergent zone")
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(s16, vmin=0, vmax=1)
            ax.set_title(f"VR-vs-ref similarity: {cid[:40]}")
            fig.tight_layout()
            png = os.path.join(ROOT, "demo", f"vrdiff_{r+1}.png")
            fig.savefig(png, dpi=100)
            print("    heatmap:", png)
        else:
            print("    (spatial npz missing: pooled match only)")
        ctx.append(rec)
    if a.gemini_key.strip():
        try:
            import google.generativeai as genai
            genai.configure(api_key=a.gemini_key.strip())
            m = genai.GenerativeModel("gemini-2.0-flash")
            prompt = ("You compare a VR surgery-simulator clip against reference real-surgery moments.\n"
                      "VR span starts at %.0fs of the uploaded clip.\n" % a.t0)
            for r in ctx:
                prompt += (f"\nReference {r['cid']} (sim {r['sim']:.2f}): {r['transcript'][:600]}\n")
                if r["zones"]:
                    prompt += "Regional similarity VR-vs-reference: " + \
                              ", ".join(f"{zn}={s:.2f}" for zn, s in r["zones"]) + "\n"
            prompt += ("\nDescribe: (1) what the VR moment most likely shows, citing the reference; "
                       "(2) where VR differs from the reference and what that implies for technique.")
            print("\n### Gemini comparison\n" + m.generate_content(prompt).text)
        except Exception as e:
            print(f"\nGemini unavailable ({type(e).__name__}: {str(e)[:150]})")
    print("\ndone.")


if __name__ == "__main__":
    main()
