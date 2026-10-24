# Notebook guide: `chat-logic-test` (headless test of the video-chat demo)

**Question it answers:** does `demo/chat_app.py`'s pipeline work — bank assembly,
nearest-neighbor coherence, caption coverage, and `chat()` answers — without a
browser, GPU video encoding, or secrets? (v5: all green.)

## Background you need
Unit vs integration testing (test pieces in isolation, then together); leave-one-out
evaluation (hide each clip from itself, check its nearest neighbor — measures
whether the embedding space has temporal structure); the modality-gap bug class
(never matmul text vectors into video space — TEST 4 caught exactly this).

## Cell-by-cell
1. **Deps** — `sentence-transformers` (MiniLM for the ST branch) + sklearn.
2. **Staging** — recreates `/kaggle/working/{results_real,results_ent,surgrag_pilot,demo}`;
   prefers the attached `surgrag-embeddings` dataset, else decodes the **embedded
   base64 payload** (full chole 22 + 74-clip ENT subset = 96; keeps the notebook
   pushable). Lesson learned: brand-new private datasets often won't mount on the
   first kernel that references them — embedding ≤600 KB payloads is the robust path.
3. **Write package files** — `data_loader.py` verbatim + `chat_app.py` with the SSG-QA
   path patched to `/kaggle/input/ssg-qa/ssg-qa`.
4. **TEST 1 (assembly)** — bank loads to exactly the expected count (96). Asserts.
5. **TEST 2 (coherence)** — leave-one-out nearest neighbor; reports same-video rate
   (0.188 vs ~0.01 random — modest but real temporal structure).
6. **TEST 3 (captions)** — counts thin captions (18/96, mostly unnarrated ENT windows).
7. **TEST 4 (chat)** — injects a fake analyzed video into `STATE` (chat() otherwise
   correctly refuses), then asks three questions through the **fixed** text-vs-caption
   path. First version of this test passed vacuously (guard blocked everything);
   the fixed version caught the 384-vs-1024 matmul bug.

## Reading the numbers
- TEST 2 ≈ 0.19: neighbors are same-video far above chance — the bank has signal.
- Chat sims ~0.12–0.14 look low because MiniLM general-English meets surgical
  jargon; ranking quality (Recall) matters, not absolute cosine values.
- `Keyword evidence:` prefix = MiniLM download failed and the fallback answered.

## If it fails
- Bank ≠ expected → payload cell didn't run before the test cell (order matters).
- MiniLM download stalls → internet toggle; fallback still tests logic.
- `matmul` shape error → someone reintroduced a cross-space comparison; see fix log.
