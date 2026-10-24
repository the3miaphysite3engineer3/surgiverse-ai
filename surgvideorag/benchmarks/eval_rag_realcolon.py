"""REAL-Colon-VQA vs SurgVideoRAG bank (no colonoscopy in bank: pure OOD test).

Questions ask about a SPECIFIC clip ("in this sequence?"). Reader must answer
from retrieved moments only, else ABSTAIN (plan's abstention-accuracy metric).
Metrics: short-answer exact match, long-answer LLM judge, abstention rate.

  set SOVEREIGNEG_API_KEY=sk-...
  set SUPABASE_SECRET_KEY=sb_secret_...
  python eval_rag_realcolon.py --n 25 --mode rag         # 25 in + 25 out template
  python eval_rag_realcolon.py --n 25 --mode nocontext   # parametric control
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

HERE = Path(__file__).resolve().parent / "realcolon"


def load_all():
    rows = []
    for name, style in (("in_template.jsonl", "in"), ("out_template.jsonl", "out")):
        with open(HERE / name, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                r["style"] = style
                rows.append(r)
    return rows


def tokens(s):
    return set(re.findall(r"[a-z]{3,}", (s or "").lower()))


STOP = set("the and for with from that this are was were has have had will would can could what which when where does видимого".split())


def retrieve(question, bank, k=5):
    qt = tokens(question) - STOP
    scored = []
    for b in bank:
        ov = len(qt & (tokens(b["text"]) - STOP))
        if ov:
            scored.append((ov, b))
    scored.sort(key=lambda x: -x[0])
    return [b for _, b in scored[:k]]


def ask_clip(client, model, question, hits):
    lines = [f"- [#{i+1}] {h['id']} [{h.get('start_s')}-{h.get('end_s')}s]: {h['text'][:300]}"
             for i, h in enumerate(hits)]
    ctx = "Retrieved surgical-video moments:\n" + ("\n".join(lines) if lines else "(none)")
    for attempt in range(4):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": (
                        "You answer ONLY from the retrieved surgical-video moments below. "
                        "The question is about a specific colonoscopy clip you cannot see. "
                        "Our bank has no colonoscopy footage, so the moments are usually irrelevant. "
                        "If no moment shows the queried clip's content, reply with exactly: ABSTAIN. "
                        "Otherwise answer in one short factual phrase.")},
                    {"role": "user", "content": f"Question: {question}\n\n{ctx}"}],
                temperature=0.0, max_tokens=60,
                extra_body={"prompt_cache_key": "benchmark-reader-v1"})
            return (r.choices[0].message.content or "").strip()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def ask_nocontext(client, model, question):
    for attempt in range(4):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Answer surgical questions in one short factual phrase."},
                    {"role": "user", "content": question}],
                temperature=0.0, max_tokens=60)
            return (r.choices[0].message.content or "").strip()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", (s or "").lower()).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25, help="questions per style (in/out)")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--mode", choices=["rag", "nocontext"], default="rag")
    ap.add_argument("--model", default=os.environ.get("SOVEREIGNEG_MODEL", "deepseek-v4-flash-0731"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.out = args.out or f"realcolon_{args.mode}.jsonl"

    all_q = load_all()
    import random
    rnd = random.Random(args.seed)
    sample = []
    for style in ("in", "out"):
        pool = [r for r in all_q if r["style"] == style]
        sample += rnd.sample(pool, min(args.n, len(pool)))
    rnd.shuffle(sample)
    print(f"sample: {len(sample)} QA")

    bank = []
    if args.mode == "rag":
        bank = fetch_bank()
        print(f"bank: {len(bank)} captioned clips (no colonoscopy)")

    from openai import OpenAI
    client = OpenAI(api_key=os.environ["SOVEREIGNEG_API_KEY"],
                    base_url="https://backend.sovereigneg.com/v1")
    out = open(args.out, "a", encoding="utf-8")
    stat = {"n": 0, "short_ok": 0, "judge_ok": 0, "abstain": 0}
    for i, r in enumerate(sample):
        try:
            if args.mode == "rag":
                hits = retrieve(r["question"], bank, args.k)
                ans = ask_clip(client, args.model, r["question"], hits)
                ev = [h["id"] for h in hits]
            else:
                ans, ev = ask_nocontext(client, args.model, r["question"]), []
            abst = norm(ans) == "abstain"
            short_ok = (not abst) and norm(ans) == norm(r.get("short_answer", ""))
            judge_ok = False
            if not abst:
                judge_ok = judge(client, args.model, r["question"], r.get("answer", ""), ans)
        except Exception as e:
            print(f"[{i+1}/{len(sample)}] FAIL {r['id']} {str(e)[:100]}")
            time.sleep(2)
            continue
        stat["n"] += 1
        stat["short_ok"] += 1 if short_ok else 0
        stat["judge_ok"] += 1 if judge_ok else 0
        stat["abstain"] += 1 if abst else 0
        out.write(json.dumps({"id": r["id"], "style": r["style"], "video": r.get("video_id"),
                              "qtype": r.get("question_type"), "question": r["question"],
                              "short_ref": r.get("short_answer"), "long_ref": r.get("answer"),
                              "answer": ans, "short_ok": bool(short_ok),
                              "judge_ok": bool(judge_ok), "abstain": bool(abst),
                              "evidence": ev}) + "\n")
        out.flush()
        print(f"[{i+1}/{len(sample)}] {r['style']}:{r.get('question_type')} "
              f"ans={ans[:60]!r} short_ok={short_ok} abstain={abst}")
        time.sleep(0.3)
    out.close()
    n = max(stat["n"], 1)
    print(f"{args.mode}: n={stat['n']} short_exact={stat['short_ok']/n:.3f} "
          f"judge={stat['judge_ok']/n:.3f} abstain={stat['abstain']/n:.3f}")


if __name__ == "__main__":
    raise SystemExit(main())
