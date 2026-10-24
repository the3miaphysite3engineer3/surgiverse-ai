"""End-to-end pilot: Strategy 1 vs 2 vs 3 + baselines on SSG-QA, VID-level split.

Example:
  python run_pilot.py --train_vids VID80 --test_vids VID79 --max_frames 60 --epochs 40
"""
from __future__ import annotations
import os, json, argparse
import numpy as np
import pandas as pd
from surgrag_pilot.data_loader import load_ssgqa, vid_split, mark_rare
from surgrag_pilot.encoders import TextEncoder, SurgMotionSurrogate
from surgrag_pilot.strategies import (strategy1_caption, zero_shot_bridge_rerank,
                                      random_retrieval, uniform_temporal)
from surgrag_pilot.train_alignment import train_alignment, project_all
from surgrag_pilot.evaluate import summarize, temporal_iou_top1, bootstrap_recall_diff

DEFAULT_SSGQA = r"C:\Users\HP DRAGONFLY\Downloads\SurgiVerse\ai\surgiVideoRAG\ssg-qa\ssg-qa"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssgqa_root", default=DEFAULT_SSGQA)
    ap.add_argument("--train_vids", nargs="+", default=["VID80"])
    ap.add_argument("--test_vids", nargs="+", default=["VID79"])
    ap.add_argument("--max_frames", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--proj_dim", type=int, default=128)
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    print(f"Loading SSG-QA from {args.ssgqa_root} ...", flush=True)
    clips_df, queries_df = load_ssgqa(args.ssgqa_root, vids=args.train_vids + args.test_vids,
                                      max_frames_per_vid=args.max_frames)
    print(f"clips={len(clips_df)} queries={len(queries_df)}")
    # Retrieval index = TEST clips only (test videos isolated from train AND index)
    test_clips = clips_df[clips_df["vid"].isin(args.test_vids)].reset_index(drop=True)
    tr_q, te_q = vid_split(queries_df, args.train_vids, args.test_vids)
    te_q = te_q[te_q["gold_clip_id"].isin(set(test_clips["clip_id"]))].reset_index(drop=True)
    tr_q = tr_q.merge(clips_df[["clip_id"]], left_on="gold_clip_id", right_on="clip_id").drop(columns=["clip_id"])
    print(f"train_q={len(tr_q)} test_q={len(te_q)} test_clips={len(test_clips)}")
    if len(te_q) == 0:
        raise SystemExit("No test queries — check VID names / ssg-qa path.")

    # --- Encoders (fit text on train+test captions+queries = transductive vocab; vectors frozen) ---
    txt = TextEncoder().fit(list(clips_df["caption"]) + list(queries_df["text"]))
    sur = SurgMotionSurrogate(dim=128).fit(list(clips_df["video_tags_text"]))

    C_cap = txt.encode(list(test_clips["caption"]))
    V_all = sur.encode(list(test_clips["video_tags_text"]))
    Qte_txt = txt.encode(list(te_q["text"]))
    Qtr_txt = txt.encode(list(tr_q["text"]))
    clip_pos = {c: i for i, c in enumerate(test_clips["clip_id"])}
    gold_te = np.array([clip_pos[g] for g in te_q["gold_clip_id"]])
    # train pairs: gold clip must be in FULL clips table for alignment training
    full_pos = {c: i for i, c in enumerate(clips_df["clip_id"])}
    V_full = sur.encode(list(clips_df["video_tags_text"]))
    gold_tr_full = np.array([full_pos[g] for g in tr_q["gold_clip_id"]])
    V_tr_pairs = V_full[gold_tr_full]

    # --- Strategy 1 ---
    s1_idx, _ = strategy1_caption(Qte_txt, C_cap, k=10)
    # --- Baselines ---
    rand_idx, _ = random_retrieval(len(te_q), len(test_clips), k=10)
    uni_idx, _ = uniform_temporal(len(te_q), len(test_clips), k=10)
    # --- Strategy 3 (zero-shot bridge + SurgMotion rerank) ---
    Qte_vid = sur.encode_text_as_video(list(te_q["text"]))
    s3_idx, _ = zero_shot_bridge_rerank(Qte_txt, C_cap, Qte_vid, V_all, k=10, shortlist=20, alpha=0.5)
    # --- Strategy 2 (learned alignment; trained on TRAIN vids only) ---
    print("Training Strategy-2 projections (InfoNCE, train VIDs only) ...", flush=True)
    net = train_alignment(Qtr_txt, V_tr_pairs, d=args.proj_dim, epochs=args.epochs)
    Zq_te, Zv_all = project_all(net, Qte_txt, V_all)
    s2_idx = np.argsort(-(Zq_te @ Zv_all.T), axis=1)[:, :10]

    systems = {"random": rand_idx, "uniform": uni_idx, "S1_caption": s1_idx,
               "S3_bridge_rerank": s3_idx, "S2_learned_align": s2_idx}
    rows = []
    for name, idx in systems.items():
        r = summarize(idx, gold_te, name)
        r["tIoU_top1"] = temporal_iou_top1(idx, test_clips, te_q)
        rows.append(r)
    res = pd.DataFrame(rows)
    print(res.round(4).to_string(index=False))

    # stratified: subtle/rare vs common
    te_q = te_q.copy()
    te_q["rare"] = mark_rare(te_q, tr_q["answer"]).values
    for mask_name, mask in [("common", ~(te_q["subtle"] | te_q["rare"])),
                            ("subtle_or_rare", (te_q["subtle"] | te_q["rare"]))]:
        m = mask.values
        if m.sum() == 0:
            continue
        print(f"\n--- stratum: {mask_name} (n={m.sum()}) ---")
        for name, idx in systems.items():
            r = summarize(idx[m], gold_te[m], f"{name}/{mask_name}")
            print(f"  {r['system']:28s} R@1={r['R@1']:.3f} R@5={r['R@5']:.3f} R@10={r['R@10']:.3f} MRR={r['MRR']:.3f}")

    diff, lo, hi = bootstrap_recall_diff(s1_idx, s2_idx, gold_te, k=5)
    print(f"\nS2-S1 Recall@5 gain: {diff*100:+.1f} pts, 95% CI [{lo*100:+.1f}, {hi*100:+.1f}]")
    res.to_csv(os.path.join(args.outdir, "retrieval_results.csv"), index=False)
    with open(os.path.join(args.outdir, "retrieval_results.json"), "w") as f:
        json.dump({"overall": rows,
                   "s2_minus_s1_R5": {"diff": diff, "lo": lo, "hi": hi},
                   "train_vids": args.train_vids, "test_vids": args.test_vids,
                   "n_train_q": len(tr_q), "n_test_q": len(te_q),
                   "n_test_clips": len(test_clips)}, f, indent=1)
    print(f"\nWrote {args.outdir}/retrieval_results.csv + .json")


if __name__ == "__main__":
    main()
