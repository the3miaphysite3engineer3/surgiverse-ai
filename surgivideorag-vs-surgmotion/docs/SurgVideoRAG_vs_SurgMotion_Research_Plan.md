# SurgVideoRAG vs. SurgMotion: Research & Evaluation Plan

## 1. Background

**SurgMotion** is a V-JEPA2-based surgical video foundation model, pretrained on the broader SurgMotion-15M collection. Key facts:

- Not explicitly trained on a dedicated ENT/otolaryngology dataset — the closest related domains in its pretraining mix are endonasal pituitary surgery (categorized as neurosurgery) and bronchoscopy.
- No reported parameter count in the paper — architecture and training setup (V-JEPA-style encoder/predictor with an EMA target encoder, trained on 4x NVIDIA H800 GPUs) are described, but model size is only compared qualitatively.
- Evaluated primarily as a **frozen visual representation model** via lightweight probing heads across workflow recognition, action/triplet recognition, skill assessment, segmentation, and depth estimation (benchmarks: Cholec80, AutoLaparo, PitVis, EgoSurgery, Atlas-Neurosurgical, OphNet, PMLR50, CholecT50, JIGSAWS, C3VD/polyp datasets).
- **It is not an LLM and not a text-aligned embedding model.** It only produces video/spatiotemporal embeddings — it cannot answer questions or be plugged into a retrieval pipeline without additional components.

---

## 2. Where SurgVideoRAG Could Plausibly Beat SurgMotion

SurgMotion is optimized for short-clip, frame-level visual representation. SurgVideoRAG (retrieval-augmented) is expected to win on **evidence-grounded, long-horizon reasoning** — not on dense visual perception.

| # | Domain | Why RAG helps |
|---|--------|----------------|
| 1 | **Long-horizon surgical workflow understanding** | Full-case (30 min+) reasoning about stage, history, and next steps — beyond SurgMotion's fixed-clip probing setup |
| 2 | **Rare-procedure / OOD generalization** | Retrieval can pull in procedural knowledge for ENT, endonasal skull-base, bronchoscopy, or unseen institutions without retraining |
| 3 | **Surgical video question answering** | Evidence-grounded QA (instrument purpose, complication risk, rationale) — not covered by SurgMotion's reported benchmarks |
| 4 | **Temporal localization / evidence retrieval** | Directly tests retrieval (Recall@K, temporal IoU) rather than classification |
| 5 | **Procedure-aware next-step prediction** | Retrieval of similar past cases / textbook workflows for clinically meaningful forecasting |
| 6 | **Cross-modal reasoning (video + transcripts + operative notes)** | Video–text discrepancy detection (e.g., "report says X was clipped at 42:10 — does the video confirm?") |

**Where SurgMotion likely stays stronger:** frame-level segmentation, depth estimation, dense pixel prediction, short-clip action recognition, instrument localization, low-latency real-time inference.

**Positioning:** Treat SurgMotion as a complementary visual encoder inside SurgVideoRAG, not purely as a competing baseline.

---

## 3. Recommended Benchmark Suite

| Priority | Benchmark | Tests | Key Metrics |
|----------|-----------|-------|--------------|
| Primary | **SurgCoT** | Causal action ordering, cue–action alignment, tool affordances, micro-transition localization, anomaly onset — 7 specialties, 35 procedures | Accuracy, temporal IoU, localization accuracy, stage-wise accuracy |
| Primary | **CholeVidQA-32K** | Tool/action/anatomy perception, Critical View of Safety, adverse events, skill, rationale, planning | Accuracy/F1, BLEU, METEOR, ROUGE-L, CIDEr, clinician/LLM-judge scores |
| Primary | **Colon-LQA / REAL-Colon-VQA** | Query-conditioned temporal retrieval and video QA | Keyword accuracy, F1, BLEU-4, ROUGE-L, METEOR, temporal Recall@K |
| Secondary | Cholec80, PitVis, EgoSurgery, OphNet | Phase/workflow recognition (control benchmarks) | Accuracy, macro-F1, Jaccard |
| Secondary | CholecT50 | Instrument–verb–target triplets | AP-I, AP-V, AP-T, AP-IVT |
| Secondary | JIGSAWS | Skill assessment | MAE, Spearman correlation |
| Secondary | C3VD / polyp datasets | Dense perception & depth | Dice/MAE, RMSE, AbsRel |

### New contribution: retrieval-quality benchmark
Require every answer to include `answer`, `evidence: [(start,end),...]`, `confidence`. Measure:
- Temporal Recall@1/5/10, temporal IoU
- Evidence precision/recall, unsupported-answer rate, abstention accuracy
- Latency, memory/index size

### Splits (leakage-proof)
Split at the **case/operation level**, not clip level. Use:
- In-distribution (unseen videos, same procedure)
- Unseen-case (whole operations held out)
- Cross-institution
- Leave-one-procedure/specialty-out (e.g., train on general/GI/ophthalmic/neuro, test on ENT/endonasal/bronchoscopy)

Keep test-procedure videos fully isolated from both training **and** the retrieval index — don't call it zero-shot otherwise.

---

## 4. Baselines (What Each Isolates)

| Baseline | Video evidence | External text | Encoder | Purpose |
|---|---|---|---|---|
| Random retrieval | Random | No | Fixed | Lower bound / sanity check |
| Uniform temporal sampling + LLM | Uniform samples | No | General/fixed | Tests value of retrieval vs. fixed sampling |
| Video-only (no retrieval) | Original video | No | Fixed | Isolates retrieval's contribution |
| Text-only RAG | Original video | Yes | Fixed | Tests value of surgical knowledge alone |
| Video retrieval only | Yes | No | Fixed | Tests visual memory alone |
| Video + text RAG | Yes | Yes | Fixed | Strong full-RAG baseline |
| SurgMotion + QA head | No | No | SurgMotion | Tests raw surgical representation |
| SurgMotion + SurgVideoRAG | Yes | Yes | SurgMotion | **Proposed system** |
| Strong general video-language model | No | No | General | Tests whether surgical specialization matters |
| Clinician/expert reference | Human | Optional | Human | Upper bound; use ≥2 raters, report inter-rater agreement |

**Fairness rule:** keep the answering LLM fixed while varying retrieval; keep retrieval fixed while varying the encoder — never vary both at once.

---

## 5. Making a Defensible "More Effective" Claim

Avoid: *"SurgVideoRAG is better than SurgMotion."*
Use instead:

> "SurgVideoRAG is more effective than SurgMotion for evidence-grounded surgical video QA and temporal retrieval under long-context and unseen-procedure conditions."

Requirements for credibility:
- **Matched comparisons** — hold the encoder constant (SurgMotion + QA head vs. SurgMotion + SurgVideoRAG) so gains are attributable to retrieval/reasoning, not a different encoder.
- **Tasks that need retrieval** (not phase recognition, where SurgMotion already excels).
- **Four metric categories**: answer quality, temporal grounding, evidence faithfulness, practical performance (latency, memory).
- **Leakage-proof, case-level splits.**
- **Statistical significance**: paired bootstrap CIs, McNemar's test, or Wilcoxon signed-rank, clustered by patient/operation.
- **Report absolute point gains with CIs**, e.g., "Recall@5 improved from 41.2% → 55.8% (+14.6 pts, 95% CI [9.1, 20.0])."
- Show SurgMotion **remaining stronger** on dense perception tasks — this is a feature of a well-scoped paper, not a weakness.

---

## 6. System Architecture: SurgMotion, Gemini/Claude, or Both?

**Use SurgMotion as the video encoder; use an open-source LLM as the primary reasoning decoder; use Gemini/Claude as external baselines or LLM-judges — not as the core reproducible system.**

Reasons to avoid Gemini/Claude as the core:
- Can't swap in SurgMotion as their internal visual encoder
- Weights/training data unavailable → not reproducible
- API versions can silently change; long-video inference cost is high
- Hard to attribute gains to your RAG method vs. the proprietary model

Three setups:
- **Option A (recommended):** SurgMotion → temporal index → retriever → open-source LLM
- **Option B:** General video encoder + LLM + RAG (tests whether surgical pretraining matters, by comparing against Option A)
- **Option C:** Gemini/Claude-centered prototype — useful for early proof-of-concept only, not the primary reported result

### Important clarification: SurgMotion ≠ LLM or embedding model
A RAG system needs three separate things: a video **encoder**, a text/query **embedding model**, and an **LLM** for generation. SurgMotion only supplies the first. You **cannot** feed a raw SurgMotion vector into a standard text embedding model — they don't share a representation space.

---

## 7. Three Retrieval-Architecture Strategies

### Strategy 1 — Separate retrieval spaces (easiest, best first baseline)
- SurgMotion embeds video clips → video vector DB.
- A standard text embedding model embeds questions and documents → text vector DB, independently.
- Bridge video and text via **independently generated clip captions** (not derived from test labels — avoid leakage) so text queries can reach relevant timestamps.
- Pros: simple, reproducible, easy to ablate. Cons: caption errors propagate; can't do true text→video search without captions.

### Strategy 2 — Learned shared text–SurgMotion embedding space (strongest research contribution)
- Freeze SurgMotion and a text encoder; train small **projection layers** with a symmetric contrastive (InfoNCE-style) loss on question–clip pairs.
- Formally: $z_v = P_v(E_{\text{SurgMotion}}(v))$, $z_q = P_q(E_{\text{text}}(q))$, trained with
  $$\mathcal{L} = \tfrac{1}{2}(\mathcal{L}_{q\to v} + \mathcal{L}_{v\to q})$$
- Needs timestamped question–clip pairs (from phase/action annotations, transcripts, operative reports, or clinician-written questions) plus **hard negatives** (same instrument/different action, same action/different anatomy, temporally adjacent clips, cross-case lookalikes).
- Staged training: (1) frozen encoders, train projections only → (2) light text-encoder fine-tuning (or LoRA) → (3) SurgMotion adapters/LoRA if needed → (4) full end-to-end only last.
- Evaluate retrieval **independently of the LLM first**: Recall@1/5/10, MRR, median temporal error, temporal IoU, nDCG, recall on rare/unseen procedures.

### Strategy 3 — Pretrained video–text model as a bridge, with SurgMotion reranking
- Question → general pretrained video–text model → top-N candidate clips → **SurgMotion reranks** using surgical-specific features → top-k clips + text evidence → LLM.
- Good practical starting point when you lack paired question–clip data yet. Treat as **Phase 1** of a progression, not the final contribution, since a general video–text model may miss subtle surgical distinctions (grasping vs. retracting, bleeding onset vs. red tissue, etc.).

### Recommended progression
1. **Strategy 1** — transparent baseline (fast to build, easy to debug)
2. **Strategy 3** — practical retrieval prototype (bridges video–text gap without training data)
3. **Strategy 2** — the actual novel contribution: a learned, surgery-specific text–video retrieval space

---

## 8. Compute & Cost Estimate (2× T4 GPUs, 16 GB each)

**Feasible on 2× T4:**
- Frozen SurgMotion + frozen text encoder + trainable projection layers + contrastive loss + FAISS/Qdrant index.
- Critical optimization: **precompute and cache** SurgMotion and text embeddings once — don't recompute every epoch. Alignment training on cached embeddings is cheap (can even run on CPU or one modest GPU).
- Use fp16, small per-GPU batch (1–4 clips) with gradient accumulation to reach effective batch sizes of 64–128; use a memory queue or cross-batch negatives for contrastive learning.

**Not realistic on 2× T4:**
- Pretraining SurgMotion from scratch, full end-to-end fine-tuning, long-video (hundreds of frames) processing, or fully fine-tuning a 7B+ multimodal model in full precision.

**Rough cost pattern:**

| Component | 2×T4 feasible? | Cost driver |
|---|---|---|
| Video preprocessing | Yes | CPU/GPU time, storage |
| SurgMotion embedding extraction | Yes, but slow | Main GPU cost |
| Projection/alignment training | Yes, easily | Low |
| FAISS/Qdrant index | Yes, easily | Very low |
| LLM inference | Use API or quantized model | Scales with # questions |
| Full SurgMotion fine-tuning | Not recommended | Expensive/slow |

A pilot on a few thousand clips: likely tens of dollars in GPU time (a handful to a few dozen GPU-hours). Scaling to tens/hundreds of thousands of clips: likely hundreds of dollars, mostly from embedding extraction and LLM evaluation. These are rough planning estimates, not fixed cloud pricing.

**Suggested order of operations:** preprocess → extract & cache frozen SurgMotion embeddings → train projection/reranking layers → evaluate retrieval (Recall@K, temporal IoU) *before* spending on LLM generation or scaling up. Start with 1,000–5,000 clips, not the full SurgMotion-15M set, and confirm `learned alignment > caption-only retrieval > random retrieval` before scaling.

---

## 9. Bottom-Line Recommendation

1. **Claim scope:** SurgVideoRAG improves evidence-grounded, long-horizon surgical QA and temporal retrieval, especially for rare/unseen procedures (e.g., ENT) — not universal superiority over SurgMotion.
2. **Architecture:** SurgMotion (frozen initially) as video encoder → Strategy 1 baseline → Strategy 3 bridge → Strategy 2 learned alignment as the core contribution → open-source LLM for generation, Gemini/Claude as external baseline/judge only.
3. **Benchmarks:** SurgCoT + CholeVidQA-32K + Colon-LQA as primary, SurgMotion's own benchmarks (Cholec80, CholecT50, JIGSAWS, etc.) as secondary controls, plus a new held-out-procedure temporal-retrieval benchmark as the paper's distinguishing contribution.
4. **Compute:** 2× T4 GPUs are sufficient for the projection-training pipeline if embeddings are precomputed and SurgMotion stays frozen through the first research phase.
Yes — and honestly, that comparison (Strategy 2's learned projection vs. Strategy 1's separate spaces) is exactly the ablation that would make a good conference paper story. Let me lay out what that would look like.

## The core ablation

| System | How text reaches video | Trained? |
|---|---|---|
| **Strategy 1** (baseline) | Question → text embedding → matched against *captions* of clips (SurgMotion embeddings sit unused for text search) | No training |
| **Strategy 2** (your contribution) | Question → text encoder → projection → directly matched against SurgMotion embeddings via *projection* | Small projection layers trained |

## Why this is a legitimate paper-worthy comparison

Both systems answer the same question — *"find the video clip relevant to this text query"* — but by fundamentally different mechanisms:

- **Strategy 1** never lets the text touch the video representation directly. It goes through a middleman (the caption), so if the caption misses a detail ("grasper retracts" vs. "grasper is just visible"), retrieval fails no matter how good SurgMotion's actual features are.
- **Strategy 2** lets the text query search SurgMotion's *raw* representation directly, so it can pick up on subtle visual distinctions never captured in a caption.

Your hypothesis for the paper: **"learned direct alignment beats caption-mediated retrieval,"** especially on cases where captions are vague, wrong, or missing detail (rare events, subtle instrument-tissue interactions).

## How to run it as a fair ablation

1. Use the **same test set, same questions, same SurgMotion checkpoint** for both.
2. Report retrieval-only metrics first (before any LLM is involved): Recall@1/5/10, temporal IoU, MRR.
3. Break results down by category — e.g., "common events" vs. "rare/subtle events" — since Strategy 2's advantage should be largest exactly where captions are weakest.
4. Report where Strategy 1 might actually win — it could be more robust when you have very little training data for the projection layers, since it needs zero paired question–clip data to work at all.

## What makes it a strong result

> "Learned text–SurgMotion alignment (Strategy 2) improves Recall@5 by X points over caption-based retrieval (Strategy 1), with the largest gains on subtle/rare surgical events where captions under-specify visual detail."

That's a clean, defensible, single-figure result — a table or bar chart of Recall@K for both strategies, split by event type — and it directly justifies why the extra training effort (projection layers) is worth it.