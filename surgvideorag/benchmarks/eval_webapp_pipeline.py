"""Webapp-faithful RAG eval (SurgCoT chole slice as CholeVidQA-32K stand-in).

CholeVidQA-32K is unreleased, so questions come from the SurgCoT chole slice
(same anatomy/procedures). Per question, the exact webapp steps
(Validate.jsx + supabase.js + match_clips_by_id RPC):

  seed:   text shortlist over caption_detailed (entry point; webapp seeds this
          with a picked/uploaded video moment, unavailable for benchmark Qs)
  visual: rpc/match_clips_by_id(seed, k) = SurgMotion 1024-d cosine kNN
  augment: caption_detailed + tags + auto_caption + SSG-QA keyframes per moment
  answer: SovereignEG DeepSeek over that context

Ablation arm TEXT-ONLY skips the visual step (top-k text hits straight to
context). Same LLM, same judge: isolates SurgMotion's contribution (plan S4).

  set SOVEREIGNEG_API_KEY=sk-... SUPABASE_SECRET_KEY=sb_secret_...
  python eval_webapp_pipeline.py --n 50 --seed 7
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from surgbank import fetch_bank
from surgbot import judge

SUPABASE_URL = "https://aqjwzhvguijyhjvkagzw.supabase.co"


def tokens(s):
    return set(re.findall(r"[a-z]{3,}", (s or "").lower()))


STOP = set("the and for with from that this are was were has have had will would can could what which when where does".split())


def text_shortlist(question, bank, k=5):
    qt = tokens(question) - STOP
    scored = []
    for b in bank:
        ov = len(qt & (tokens(b["text"]) - STOP))
        if ov:
            scored.append((ov, b))
    scored.sort(key=lambda x: -x[0])
    return [b for _, b in scored[:k]]


def visual_neighbors(sb, seed_id, k=5):
    res = sb.rpc("match_clips_by_id", {
        "q_id": seed_id, "k": k, "corpora": None,
        "exclude_video": None, "scope_mode": "all", "scope_ref": None}).execute()
    return res.data or []


def fmt_moment(o, i, score=None):
    tags = " / ".join(x for x in [o.get("phase_name"), o.get("step"),
                                  o.get("label"), o.get("specialty")] if x)
    txt = (o.get("caption_detailed") or o.get("caption") or "")[:300]
    auto = f" [captioner: {(o.get('auto_caption') or '')[:160]}]" if o.get("auto_caption") else ""
    kfs = o.get("ssgqa_keyframes") or []
    kf = ""
    if isinstance(kfs, list) and kfs:
        kf = " [annotated keyframes %d (SSG-QA): %s]" % (
            len(kfs), " | ".join(f"@{k.get('t')}s {(k.get('qa') or '')[:160]}"
                                 for k in kfs[:3])[:500])
    sc = f", match {round(score * 100)}%" if score is not None else ""
    return f"- [#{i+1}] {o.get('id')} ([{o.get('start_s')}-{o.get('end_s')}s]{sc})" + \
        (f" [{tags}]" if tags else "") + f": {txt}{auto}{kf}"


def ask(client, model, question, ctx):
    for attempt in range(4):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": (
                        "You answer surgical questions using the retrieved video moments. "
                        "Ground every claim in the moments; if they do not contain the answer, "
                        "say so instead of guessing. Answer in 1-3 factual sentences.")},
                    {"role": "user", "content": f"Question: {question}\n\n{ctx}"}],
                temperature=0.2, max_tokens=200,
                extra_body={"prompt_cache_key": "benchmark-webapp-pipe-v1"})
            return (r.choices[0].message.content or "").strip()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--model", default=os.environ.get("SOVEREIGNEG_MODEL", "deepseek-v4-flash-0731"))
    ap.add_argument("--out", default="webapp_pipeline.jsonl")
    args = ap.parse_args()

    from surgcot import fetch, load, is_chole
    fetch()
    chole = [r for r in load() if is_chole(r)]
    import random
    sample = random.Random(args.seed).sample(chole, min(args.n, len(chole)))
    print(f"chole questions: {len(chole)}, sample: {len(sample)} (CholeVidQA stand-in)")

    bank = fetch_bank()
    print(f"bank: {len(bank)} captioned clips")
    by_id = {b["id"]: b for b in bank}

    from supabase import create_client
    sb = create_client(SUPABASE_URL, os.environ["SUPABASE_SECRET_KEY"])
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["SOVEREIGNEG_API_KEY"],
                    base_url="https://backend.sovereigneg.com/v1")

    out = open(args.out, "a", encoding="utf-8")
    stat = {"text": [0, 0], "visual": [0, 0]}
    for i, r in enumerate(sample):
        try:
            short = text_shortlist(r["question"], bank, args.k)
            if not short:
                print(f"[{i+1}/{len(sample)}] NO-SEED {r['id']}")
                continue
            seed = short[0]["id"]
            neigh = visual_neighbors(sb, seed, args.k)
            # text arm: shortlist rows shaped as moments
            t_moments = []
            for s in short:
                t_moments.append({"id": s["id"], "start_s": s.get("start_s"),
                                  "end_s": s.get("end_s"), "caption_detailed": s["text"]})
            ctx_t = "Retrieved surgical-video moments:\n" + "\n".join(
                fmt_moment(m, j) for j, m in enumerate(t_moments))
            ctx_v = "Retrieved surgical-video moments:\n" + "\n".join(
                fmt_moment(h, j, h.get("score")) for j, h in enumerate(neigh))
            ans_t = ask(client, args.model, r["question"], ctx_t)
            ans_v = ask(client, args.model, r["question"], ctx_v)
            ok_t = judge(client, args.model, r["question"], r["reference"], ans_t)
            ok_v = judge(client, args.model, r["question"], r["reference"], ans_v)
        except Exception as e:
            print(f"[{i+1}/{len(sample)}] FAIL {r['id']} {str(e)[:120]}")
            time.sleep(2)
            continue
        stat["text"][1] += 1
        stat["text"][0] += 1 if ok_t else 0
        stat["visual"][1] += 1
        stat["visual"][0] += 1 if ok_v else 0
        out.write(json.dumps({"id": r["id"], "procedure": r["procedure"],
                              "question": r["question"], "reference": r["reference"],
                              "seed": seed, "text_ok": bool(ok_t), "visual_ok": bool(ok_v),
                              "visual_evidence": [(h.get("id"), round(h.get("score", 0), 4))
                                                  for h in neigh]}) + "\n")
        out.flush()
        print(f"[{i+1}/{len(sample)}] {r['procedure']} text_ok={ok_t} visual_ok={ok_v} "
              f"(text {stat['text'][0]/stat['text'][1]:.2f} visual {stat['visual'][0]/stat['visual'][1]:.2f})")
        time.sleep(0.3)
    out.close()
    for arm in ("text", "visual"):
        c, n = stat[arm]
        print(f"{arm}: {c}/{n} = {c/max(n,1):.3f}")


if __name__ == "__main__":
    raise SystemExit(main())
