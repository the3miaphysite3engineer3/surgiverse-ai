# Notebook guide: `cap-bridge` (ClipCap: making SurgMotion "speak")

**Question it answers:** how can a vision-only encoder with no text space whatsoever
describe video in English? Answer: it can't — so we train a small *translator* and
keep everything else frozen. Status: v2 pushed; v1 failed on dataset mounting (see below).

## Background you need
Autoregressive LLM (GPT-2 predicts next token from previous ones); frozen weights
(nothing inside GPT-2 changes — it keeps its English); prefix/prompt embeddings
(GPT-2 also accepts *vectors* as starting context, not just words); the mapper
(MLP: 1024-dim clip → 10 × 768-dim prefix; ~5M params — the ONLY thing that trains);
teacher forcing (train by predicting each caption word given the previous ones);
greedy decoding (generate by always picking the top token, stop at EOS or 40 tokens).

## Cell-by-cell
1. **Deps** — `transformers` (GPT-2 tokenizer + weights, ~500 MB download).
2. **Staging** — `surgrag-embeddings` via attached dataset, else the **embedded
   base64 payload** (93 KB chole npz — same mount-flakiness lesson as guide 06:
   brand-new private datasets often don't mount; ≤600 KB payloads ride in-code).
   `ssg-qa` attach asserted (29 MB — too big to embed).
3. **Package + pairs** — `data_loader` written in; every (clip, Q+A caption) pair
   built by matching SSG-QA frames into the clip's 64-frame window (≤12 per clip);
   **VID-level split** (VID79/80 held out). Pair count printed — small data is the
   known weakness, stated upfront.
4. **Mapper training** — frozen GPT-2, MLP mapper, AdamW, 25 epochs × 60 batches ×
   32 pairs, loss = cross-entropy on caption tokens after the 10-vector prefix.
   Falling loss = the translator learning; flat loss = capacity/data problem.
5. **Generation** — reloads `mapper.pt`, greedy-decodes 8 held-out clips, prints
   CLIP / REF / GEN triples + saves `samples.json`. Judge GEN vs REF yourself:
   instrument names right? actions right? hallucinations?

## Reading the numbers
- No Recall here — read triples qualitatively (does it say "grasper" when the
  reference does?). With ~22 clips of supervision, expect rough but on-topic prose.
- Scaling path (stated in paper): +ENT pairs (191 clips + transcripts), bigger
  mapper, beam search, then ROUGE/METEOR + clinician ratings.

## If it fails
- `Attach the ssg-qa dataset` → Add Data on your copy (v2 fixed embeddings via
  payload; ssg-qa must still attach — it mounts reliably, unlike fresh datasets).
- GPT-2 download stalls → internet toggle; rerun resumes nothing (retrains — cheap).
- Gibberish GEN → under-training (more epochs) or data sparsity (add ENT pairs).
