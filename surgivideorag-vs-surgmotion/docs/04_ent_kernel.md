# Notebook guide: `ent-pilot` (unseen-specialty ENT retrieval + VR export)

**Question it answers:** does the retrieval story hold on a specialty the model never
trained on (37 ENT procedures, 191 clips, Whisper narration as queries)?
(Yes: S1 R@5 0.696 vs S2 0.419, n=372 — same ordering, new domain.)

## Background you need
Whisper (speech→text with timestamps), 1-fps frame extraction (ffmpeg), narration
windows (64 s spans; caption = transcript inside; queries = transcript segments),
temporal pooling of tokens (32×16×16 → mean over time → 16×16 spatial grid).

## Cell-by-cell
1. **Env/deps** — `yt-dlp`, `gdown`, `openai-whisper`, `sentence-transformers`.
2. **Repo/ckpt** — same 3-source resolve as guide 03.
3. **Corpus fetch** — Drive file is *sniffed* (PK=zip→extract mp4s; ftyp=mp4→use;
   else quarantine once, never re-download 5 GB). Stale files from old runs get the
   same sniff-or-quarantine sweep. YouTube leg runs ONLY if Drive yields nothing
   (needs Deno for signatures; age-gated videos need a `cookies.txt` dataset).
   Pilot caps: 5 videos × first 20 min.
4. **Frames + audio** — ffmpeg 1-fps JPGs + 16 kHz mono WAV per valid video;
   per-video try/except so one bad file can't kill the batch.
5. **Whisper-base transcription** — per-video segments cached as
   `transcript_<video>.json`. Base model = speed over accuracy (disclosed).
6. **Clip planner** — 64 s windows; windows with <5 transcript words skipped
   (unnarrated); queries = segments ≥4 words, gold = overlapping clip.
7. **Embeddings** — same encoder call as guide 03; short clips sampled/padded to 64
   frames; saves `surgmotion_ent_embs.npz`.
8. **S1 vs S2** — MiniLM query-vs-transcript (S1) vs InfoNCE on an ENT 80/20 split
   (S2) + random; `ent_results.csv` + bars.
9. **VR export (v8+)** — re-runs encoder outputs into **time-averaged 16×16 spatial
   tokens** (~1 MB/clip) saved as `surgmotion_ent_spatial.npz`, and prints the
   download manifest (`plan.json`, `transcript_*.json`). These files power the
   local VR-compare demo (region-level "where does VR differ" heatmaps).

## Reading the numbers
- S1 dominates because narration queries match narration captions near-verbatim —
  expected, and exactly why the paper frames S1 as the robust baseline.
- S2−S1 ≈ −28 pts on ENT: learned alignment without in-specialty pairs can't
  compete. Leave-one-procedure-out over the 37 filenames is the flagged follow-up.

## If it fails
- `moov atom not found` → partial Drive download; v5+ quarantines automatically.
- `No valid videos` → check `youtube http:` line (internet toggle) and yt-dlp tail
  (age-gate → cookies dataset; JS → Deno auto-installs).
- Whisper slow → GPU on; base model is the floor, not the ceiling.
