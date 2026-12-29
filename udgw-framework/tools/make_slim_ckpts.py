"""Create inference-only slim checkpoints (best_infer.pt) from training best.pt.

Keeps exactly the fields read by evaluation/inference code:
model_state, config, config_hash, preprocess_state, epoch, best.
Writes to /root/udgw_ckpt_backup_slim/<arm>/fold_k/best.pt on the server system disk.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import torch

RUNS = Path("/hy-tmp/udgw-work/udgw-framework/runs")
DST = Path("/root/udgw_ckpt_backup_slim")
KEEP = ("model_state", "config", "config_hash", "preprocess_state", "epoch", "best")

for arm in ("p2_scale_u03_16", "m1_phys_x1"):
    for k in range(5):
        src = RUNS / arm / f"fold_{k}" / "best.pt"
        out_dir = DST / arm / f"fold_{k}"
        out_dir.mkdir(parents=True, exist_ok=True)
        ck = torch.load(src, map_location="cpu", weights_only=False)
        slim = {key: ck[key] for key in KEEP if key in ck}
        torch.save(slim, out_dir / "best.pt")
        # also back up full best.pt + history on system disk (idempotent)
        full_dir = Path("/root/udgw_ckpt_backup") / arm / f"fold_{k}"
        full_dir.mkdir(parents=True, exist_ok=True)
        if not (full_dir / "best.pt").exists():
            shutil.copy2(src, full_dir / "best.pt")
        shutil.copy2(RUNS / arm / f"fold_{k}" / "history.jsonl", full_dir / "history.jsonl")
        mb = (out_dir / "best.pt").stat().st_size / 1e6
        print(f"{arm}/fold_{k}: slim {mb:.1f} MB", flush=True)
print("SLIM_DONE", flush=True)
