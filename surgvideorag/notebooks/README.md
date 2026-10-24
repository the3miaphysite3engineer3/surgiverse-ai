# notebooks/

Kaggle/Colab notebooks. The Kaggle-pushed ones have matching metadata in
`kaggle_push/` (kernel ids under the `georgtawadrous` account).

| Notebook | Purpose |
|---|---|
| `firestore-full-embed-*.ipynb` | Embed all Firestore clips (base model / cholec80) |
| `notebook_firestore_embeddings.ipynb` | Firestore embedding pipeline |
| `notebook_base_model.ipynb` / `_openrouter.ipynb` | Base model experiments |
| `notebook_captioner.ipynb` | Vision captioning of clips |
| `notebook_caption_rewrite*.ipynb` | Caption rewrite iterations; `_supabase` is the current version (SovereignEG API + Supabase) |
| `notebook_ent_vqa.ipynb` | ENT corpus VQA experiments |
| `notebook_probe_ent.ipynb` / `notebook_probe_frozen.ipynb` | Train the ONNX probe heads in `../models/` |
| `notebook_whisper_transcripts.ipynb` | Whisper transcripts for transcript-grounded captions |

Secrets: notebooks read keys from Kaggle secrets / env - never hardcode.
