"""Pilot: SurgVideoRAG-as-reader on SurgCoT questions (no SurgCoT videos needed).

For each question: keyword retrieval over our Supabase bank (caption_detailed),
RAG context (same shape as webapp buildContextText), answer via SovereignEG,
LLM-judge vs reference. Reports accuracy overall + chole (in-domain) vs
non-chole (OOD) split.

  set SOVEREIGNEG_API_KEY=sk-...
  set SUPABASE_SECRET_KEY=sb_secret_...
  python eval_rag_surgcot.py --n 25 --seed 7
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

from surgbot import ask, judge


def tokens(s):
    return set(re.findall(r"[a-z]{3,}", (s or "").lower()))


STOP = set("the and for with from that this are was were has have had will would can could".split())


def retrieve(question, bank, k=5):
    qt = tokens(question) - STOP
    scored = []
    for b in bank:
        bt = tokens(b["text"]) - STOP
        ov = len(qt & bt)
        if ov:
            scored.append((ov, b))
    scored.sort(key=lambda x: -x[0])
    return [b for _, b in scored[:k]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25, help="questions per split (chole / non-chole)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--model", default=os.environ.get("SOVEREIGNEG_MODEL", "deepseek-v4-flash-0731"))
    ap.add_argument("--out", default="surgcot_pilot.jsonl")
    args = ap.parse_args()

    from surgcot import fetch, load, is_chole
    fetch()
    all_q = load()
    chole = [r for r in all_q if is_chole(r)]
    other = [r for r in all_q if not is_chole(r)]
    print(f"surgcot: {len(all_q)} QA ({len(chole)} chole, {len(other)} other)")
    import random
    rnd = random.Random(args.seed)
    sample = ([{**r, "split": "chole"} for r in rnd.sample(chole, min(args.n, len(chole)))] +
              [{**r, "split": "ood"} for r in rnd.sample(other, min(args.n, len(other)))])
    rnd.shuffle(sample)

    bank = fetch_bank()
    print(f"bank: {len(bank)} captioned clips")

    from openai import OpenAI
    client = OpenAI(api_key=os.environ["SOVEREIGNEG_API_KEY"],
                    base_url="https://backend.sovereigneg.com/v1")
    out = open(args.out, "a", encoding="utf-8")
    res = {"chole": [0, 0], "ood": [0, 0]}
    for i, r in enumerate(sample):
        hits = retrieve(r["question"], bank, args.k)
        try:
            ans = ask(client, args.model, r["question"], hits)
            ok = judge(client, args.model, r["question"], r["reference"], ans)
        except Exception as e:
            print(f"[{i+1}/{len(sample)}] FAIL {r['id']} {str(e)[:100]}")
            time.sleep(2)
            continue
        res[r["split"]][1] += 1
        res[r["split"]][0] += 1 if ok else 0
        out.write(json.dumps({"id": r["id"], "split": r["split"], "procedure": r["procedure"],
                              "question": r["question"], "reference": r["reference"],
                              "answer": ans, "correct": bool(ok),
                              "evidence": [h["id"] for h in hits]}) + "\n")
        out.flush()
        acc_c = res["chole"][0] / max(res["chole"][1], 1)
        acc_o = res["ood"][0] / max(res["ood"][1], 1)
        print(f"[{i+1}/{len(sample)}] {r['split']}:{r['procedure']} correct={ok} "
              f"(chole {acc_c:.2f} ood {acc_o:.2f})")
        time.sleep(0.3)
    out.close()
    for s in ("chole", "ood"):
        c, n = res[s]
        print(f"{s}: {c}/{n} = {c/max(n,1):.3f}")
    allt = res["chole"][0] + res["ood"][0]
    alln = res["chole"][1] + res["ood"][1]
    print(f"overall: {allt}/{alln} = {allt/max(alln,1):.3f}")


if __name__ == "__main__":
    raise SystemExit(main())
