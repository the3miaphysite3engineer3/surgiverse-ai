# Glossary: deep-learning ideas behind every notebook (read this first)

## Embedding
A list of numbers (a vector) that represents something — a video clip, a sentence —
as a point in a high-dimensional space. Similar things sit close together.
Example: our video vectors have 1,024 numbers each.

## Cosine similarity
A score from -1 to 1 measuring how much two vectors point the same way.
1 = identical direction, 0 = unrelated. Retrieval = "rank everything by this score."

## Frozen encoder
A neural network whose weights are locked (no training). We use SurgMotion only to
*compute* vectors, never to learn. Cheap and stable.

## SurgMotion (frozen video encoder)
A Vision Transformer (ViT-Large: 24 blocks, 1024-dim) pretrained on 3,658 hours of
surgery video. Input: 64 frames at 256×256. Output: 8,192 tokens × 1024-dim, which we
average into ONE 1024-dim vector per clip. It understands pixels, not words.

## Text encoder (MiniLM / TF-IDF / Contriever)
Turns a sentence into a vector. MiniLM (384-dim, pretrained on general English) is our
default; TF-IDF is a cheap word-count fallback. Neither knows surgery specifically.

## Modality gap
Video vectors and text vectors live in *different* spaces — you cannot compare them
directly (384 vs 1024 numbers, different meanings). Every "bridge" in this project
exists to cross that gap. Forgetting this causes `matmul` shape errors.

## Strategy 1 (caption-mediated retrieval, zero training)
Match the question against *text descriptions* of clips (captions/transcripts).
The video vectors are never touched. Simple, robust, blind to visual details the
caption omitted.

## Strategy 2 (learned alignment, our contribution)
Train two small matrices, P_q and P_v, that project text and video vectors into ONE
shared space where cosine similarity works. Encoders stay frozen; only the
projections learn, using the InfoNCE loss below.

## InfoNCE / symmetric contrastive loss
Training rule: for a batch of (question, correct-clip) pairs, pull each question
toward its own clip and push it away from all other clips in the batch (and vice
versa). Temperature (0.07) sharpens the competition. Loss falling = dictionary forming.

## Strategy 3 (bridge + rerank, zero training)
Shortlist with Strategy 1, then re-rank using frozen *visual* similarity.
No training, usually slightly better than S1.

## Recall@K, MRR, temporal IoU
- **Recall@K**: fraction of questions whose correct clip lands in the top-K results.
- **MRR**: average of 1/rank — rewards putting answers first, not just top-10.
- **Temporal IoU**: overlap between predicted and true time spans (1.0 = exact).

## Case-level (VID-level) split
Train and test on *different videos* (not different clips of the same video).
Prevents leakage: the model can't memorize a video's look. Harder, honest.

## ClipCap bridge (cap-bridge kernel)
Frozen LLM (GPT-2) + a trained mapper: clip vector → 10 fake "prefix" embeddings
the LLM continues as English. Only the mapper trains. This is how a vision-only
model is made to "speak" without retraining the language model.

## Attentive probing (their paradigm, not ours)
SurgMotion's official numbers come from supervised classifier heads trained on
labels (16-hyperparameter search, best reported). Our work tests the *retrieval*
paradigm instead — different game, complementary claim.
