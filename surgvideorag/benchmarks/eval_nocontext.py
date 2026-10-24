"""Control: same questions, NO retrieval context. Measures parametric baseline."""
import argparse, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from surgcot import load
from surgbot import judge

def ask_nocontext(client, model, question):
    for attempt in range(4):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You answer surgical questions concisely in 1-3 factual sentences."},
                    {"role": "user", "content": question}],
                temperature=0.2, max_tokens=200)
            return (r.choices[0].message.content or "").strip()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", default="surgcot_pilot.jsonl")
    ap.add_argument("--model", default=os.environ.get("SOVEREIGNEG_MODEL", "deepseek-v4-flash-0731"))
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.infile, encoding="utf-8")]
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["SOVEREIGNEG_API_KEY"],
                    base_url="https://backend.sovereigneg.com/v1")
    res = {"chole": [0, 0], "ood": [0, 0]}
    for i, r in enumerate(rows):
        try:
            ans = ask_nocontext(client, args.model, r["question"])
            ok = judge(client, args.model, r["question"], r["reference"], ans)
        except Exception as e:
            print(f"[{i+1}/{len(rows)}] FAIL {str(e)[:100]}")
            time.sleep(2)
            continue
        res[r["split"]][1] += 1
        res[r["split"]][0] += 1 if ok else 0
        print(f"[{i+1}/{len(rows)}] {r['split']} correct={ok}")
        time.sleep(0.3)
    for s in ("chole", "ood"):
        c, n = res[s]
        print(f"NO-RETRIEVAL {s}: {c}/{n} = {c/max(n,1):.3f}")
asyncio_marker = None

if __name__ == "__main__":
    raise SystemExit(main())
