# Notebook guide: `surgmotion-ckpt-smoke` (real checkpoint: load + smoke test)

**Question it answers:** does the gated SurgMotion ViT-L checkpoint load, and what
shape do its embeddings really have? (Answer: yes — `All keys matched`; output
is 1 × 8192 tokens × 1024-dim per 64-frame clip.)

## Background you need
Frozen encoder, ViT basics (patches → tokens), bf16 autocast (half-precision math
that fits big models on GPU), HuggingFace gated repos (need an access token).

## Cell-by-cell
1. **Secrets + env** — reads `HF_TOKEN` from Kaggle user secrets (never hardcode
   tokens), disables Weights & Biases (avoids login prompts). Tries three checkpoint
   sources in order: attached input dataset → secret download → anonymous (expected
   401 on a gated repo, reported clearly instead of crashing cryptically).
2. **Clone + install** — `git clone CAIR-HKISI/SurgMotion`, `pip install -e .`.
   Skips both if the repo already exists (re-runs are cheap).
3. **Download checkpoint** — `hf_hub_download(...SurgMotion-vitl.pt...)` into
   `ckpts/`; prints size (~1.13 GB). This is the ViT-Large variant (24 blocks,
   patch 16, tubelet 2, RoPE attention — printed by the loader).
4. **Smoke test** — builds the encoder via the repo's own `init_module`, feeds a
   RANDOM 64-frame clip (no real video needed — shape is what we're testing),
   prints `Embedding shape: (1, 8192, 1024)`. Why 8192? 32 temporal positions ×
   16×16 spatial patches. We later mean-pool tokens → one 1024-dim clip vector.
   Saves `surgmotion_probe.npz` as proof.
5. **Optional AutoLaparo probing** — runs the repo's own eval ONLY if
   `/kaggle/input/autolaparo` is attached; otherwise prints SKIP (not an error).

## Reading the numbers
- `All keys matched successfully` = checkpoint ↔ code agree. Anything else =
  wrong file or version drift.
- 8192 = 32×16×16: temporal × spatial token grid. Pooled mean → 1024-dim.
- P100 GPUs (sm_60) crash with `no kernel image available` — needs T4+ or CPU.

## If it fails
- `Missing HF_TOKEN` → Add-ons → Secrets → toggle HF_TOKEN on *this* kernel's page
  (API-pushed kernels don't inherit toggles from your other notebooks).
- 401 anonymous → normal for gated repos; attach the secret.
- CUDA sm_60 error → switch accelerator to T4, or force `device="cpu"`.
