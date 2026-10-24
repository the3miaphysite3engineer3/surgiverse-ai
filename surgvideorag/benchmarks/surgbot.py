"""Shared helpers: SovereignEG ask/judge for benchmark readers."""
import time


def ask(client, model, question, hits, cache_key="benchmark-reader-v1"):
    lines = []
    for i, h in enumerate(hits):
        lines.append(f"- [#{i+1}] {h['id']} [{h.get('start_s')}-{h.get('end_s')}s]: {h['text'][:300]}")
    ctx = "Retrieved surgical-video moments:\n" + ("\n".join(lines) if lines else "(none)")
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
                extra_body={"prompt_cache_key": cache_key})
            return (r.choices[0].message.content or "").strip()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def judge(client, model, question, reference, answer):
    for attempt in range(4):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": (
                        "You grade a surgical QA answer. Reply with exactly one word: "
                        "CORRECT if the answer states the same key clinical fact as the reference, "
                        "else INCORRECT. Ignore verbosity; judge the core claim.")},
                    {"role": "user", "content": (
                        f"Question: {question}\nReference: {reference}\nAnswer: {answer}")}],
                temperature=0.0, max_tokens=10)
            return "CORRECT" in (r.choices[0].message.content or "").upper()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
