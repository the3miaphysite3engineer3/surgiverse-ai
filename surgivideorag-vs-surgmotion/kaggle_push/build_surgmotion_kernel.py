"""Builds the real-SurgMotion Kaggle kernel: clone repo, pull checkpoint via
Kaggle Secret HF_TOKEN, encoder smoke test, optional AutoLaparo probing.

The HF token is NEVER embedded here — the kernel reads it at runtime from
Kaggle user secrets (Add-ons -> Secrets -> attach HF_TOKEN).

Push: kaggle kernels push -p kaggle_push/surgmotion_kernel
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(HERE, "surgmotion_kernel")

cells = []

def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})

def code(text):
    cells.append({"cell_type": "code", "metadata": {},
                  "execution_count": None, "outputs": [], "source": text})

md("""# SurgMotion (real checkpoint) — smoke test + embeddings

1. Clones `CAIR-HKISI/SurgMotion`, installs it.
2. Downloads `SurgMotion-vitl.pt` from HuggingFace using the **`HF_TOKEN` user secret**.
3. Runs the frozen ViT-L encoder on a dummy 64-frame clip, prints embedding shape.
4. Optionally runs AutoLaparo foundation probing if `/kaggle/input/autolaparo` is attached.

> **Setup:** before running, attach the secret — right panel **Add-ons → Secrets →
> HF_TOKEN** (create it under Kaggle → Settings → Secrets with a HuggingFace
> read token that has access to `CAIR-HKISI/SurgMotion`).
""")

code("""import os, glob
os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_SILENT"] = "true"

# Source 1: user secret (attach via Add-ons -> Secrets -> HF_TOKEN)
HF_TOKEN = None
try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN") or None
    print("HF_TOKEN secret:", "present" if HF_TOKEN else "EMPTY")
except Exception as e:
    print("HF_TOKEN secret: unavailable (%s). Continuing without it." % type(e).__name__)

# Source 2: pre-uploaded checkpoint dataset (any attachment containing the file)
CKPT_INPUTS = glob.glob("/kaggle/input/**/SurgMotion-vitl.pt", recursive=True)
print("checkpoint in inputs:", CKPT_INPUTS if CKPT_INPUTS else "none")
""")

code("""import os
%cd /kaggle/working
if not os.path.isdir("SurgMotion"):
    !git clone https://github.com/CAIR-HKISI/SurgMotion.git
%cd /kaggle/working/SurgMotion
!pip install -q -e .
print("installed")
""")

code("""import os, shutil
from huggingface_hub import hf_hub_download
%cd /kaggle/working/SurgMotion
os.makedirs("ckpts", exist_ok=True)
CKPT = "ckpts/SurgMotion-vitl.pt"
if CKPT_INPUTS:
    print("using checkpoint from inputs:", CKPT_INPUTS[0])
    shutil.copy(CKPT_INPUTS[0], CKPT)
else:
    # gated repo: secret token first, then anonymous attempt
    err = None
    for tok, label in ([(HF_TOKEN, "secret")] if HF_TOKEN else []) + [(None, "anonymous")]:
        try:
            print("trying HF download (%s)…" % label)
            checkpoint_path = hf_hub_download(
                repo_id="CAIR-HKISI/SurgMotion",
                filename="SurgMotion-vitl.pt",
                token=tok, local_dir="ckpts")
            CKPT = checkpoint_path
            break
        except Exception as e:
            err = e
            print("  failed (%s): %s" % (label, str(e)[:200]))
    else:
        raise SystemExit(
            "Checkpoint unavailable. Either attach HF_TOKEN secret, or upload "
            f"SurgMotion-vitl.pt as a Kaggle dataset and attach it. Last error: {err}")
print("checkpoint:", CKPT)
print("Exists:", os.path.exists(CKPT))
print("Size (GB):", round(os.path.getsize(CKPT) / 1024**3, 3))
""")

code("""import torch
from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import init_module
%cd /kaggle/working/SurgMotion
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)
model = init_module(
    resolution=256,
    frames_per_clip=64,
    checkpoint=CKPT,
    model_kwargs={
        "encoder": {
            "checkpoint_key": "encoder",
            "img_temporal_dim_size": None,
            "model_name": "vit_large",
            "patch_size": 16,
            "tubelet_size": 2,
            "uniform_power": True,
            "use_rope": True,
        }
    },
    wrapper_kwargs={"max_frames": 128, "use_pos_embed": False},
)
model = model.to(device)
model.eval()
video = torch.randn(1, 3, 64, 256, 256, device=device)
video_input = [[video]]
with torch.no_grad():
    with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                        dtype=torch.bfloat16):
        output = model(video_input)
print("Number of output views:", len(output))
print("Embedding shape:", tuple(output[0].shape))
print("Embedding dtype:", output[0].dtype, "| device:", output[0].device)
import numpy as np
np.savez("/kaggle/working/surgmotion_probe.npz",
         emb=output[0].float().cpu().numpy())
print("saved surgmotion_probe.npz")
""")

code("""import os
from pathlib import Path
# Optional: foundation probing on AutoLaparo — runs only if dataset attached.
SRC = Path("/kaggle/input/autolaparo/task1")
if SRC.exists():
    %cd /kaggle/working/SurgMotion
    expected_root = Path("/kaggle/working/SurgMotion/data/Landscopy/autolaparo/task1")
    expected_root.mkdir(parents=True, exist_ok=True)
    for name in ["videos", "labels"]:
        tgt = expected_root / name
        if tgt.is_symlink():
            tgt.unlink()
        if not tgt.exists():
            os.symlink(SRC / name, tgt, target_is_directory=True)
    print("linked:", expected_root)
    !python -m evals.main --fname configs/foundation_model_probing/surgmotion/AutoLaparo/surgmotion_vitl_64f_autolaparo.yaml --devices cuda:0
else:
    print("SKIP probing: /kaggle/input/autolaparo not attached (attach dataset to enable).")
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}},
      "nbformat": 4, "nbformat_minor": 5}

os.makedirs(KDIR, exist_ok=True)
with open(os.path.join(KDIR, "surgmotion_ckpt_smoke.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
with open(os.path.join(KDIR, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump({"id": "georgtawadrous/surgmotion-ckpt-smoke",
               "title": "SurgMotion ckpt smoke",
               "code_file": "surgmotion_ckpt_smoke.ipynb",
               "language": "python", "kernel_type": "notebook",
               "is_private": "true", "enable_gpu": "true",
               "enable_internet": "true",
               "dataset_sources": [], "competition_sources": [],
               "kernel_sources": []}, f, indent=1)
print("Wrote", len(cells), "cells to", KDIR)
