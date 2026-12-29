"""Generate S3a configs: frequency-domain arms on top of the L0 plain U-Net.

Two data/loss-level arms, both architecture-identical to L0 (maxpool plain
U-Net), so any difference is attributable to the frequency-domain operator:

  hf_aug     high-pass emphasis augmentation of training patches
             (x -> clip(x + alpha * (x - gaussian(x)), 0, 1), alpha ~ U(0, 1))
  band_loss  BCE+Dice plus lambda * L1(Haar level-1 detail of pred, gt)

Everything else (split seed, preprocessing, budget, selection, threshold) is
identical to S2a L0 (PROTOCOL.md v1.1).

Usage:
  python tools/make_s3_configs.py --out configs/s3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = ("hf_aug", "band_loss")
N_FOLDS = 5


def base_config(arm: str, fold: int, epochs: int, patches: int, batch: int, accum: int,
                base_channels: int) -> dict:
    cfg = {
        "name": f"s3a_{arm}",
        "seed": 1,
        "dataset": "DRIVE",
        "data_root": None,
        "output_dir": "runs",
        "protocol_dir": None,
        "split": {"strategy": "image", "val_fraction": 0.2, "split_seed": 3407,
                  "n_folds": N_FOLDS, "fold": fold},
        "preprocess": {"mode": "green", "clahe_clip": 3.0, "clahe_tile": 16, "gamma": 1.5},
        "model": {"name": "unet", "params": {"in_channels": 1, "out_channels": 1,
                                            "base_channels": base_channels, "down": "maxpool"}},
        "loss": {"name": "bce_dice", "dice_weight": 1.0},
        "optim": {"name": "adam", "lr": 5e-4, "weight_decay": 1e-5, "grad_clip": 0.0},
        "schedule": {"name": "cosine", "unit": "update", "eta_min": 1e-6, "warmup_updates": 0},
        "train": {"epochs": epochs, "patches_per_epoch": patches, "batch_size": batch,
                  "grad_accum": accum, "amp": False, "num_workers": 0,
                  "early_stop_patience": 0, "ema_decay": 0.0, "deterministic": True,
                  "save_every": epochs, "init_from": None},
        "patch": {"size": 128, "foreground_fraction": 0.5, "augment": True},
        "infer": {"patch_size": 128, "stride": 64, "batch_size": 16, "amp": False},
        "select": {"metric": "macro_auc", "threshold": 0.5},
    }
    if arm == "hf_aug":
        cfg["freq_aug"] = {"mode": "hf_boost", "probability": 0.5,
                           "lp_sigma": 2.0, "alpha_max": 1.0}
    elif arm == "band_loss":
        cfg["loss"] = {"name": "bce_dice_band", "dice_weight": 1.0, "band_weight": 2.0}
    else:
        raise SystemExit(f"unknown arm {arm!r}")
    return cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="configs/s3")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patches", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--base-channels", type=int, default=64)
    args = ap.parse_args(argv)

    if args.patches % (args.batch * args.accum):
        raise SystemExit("patches must be divisible by batch*accum")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for arm in ARMS:
        for fold in range(N_FOLDS):
            cfg = base_config(arm, fold, args.epochs, args.patches, args.batch,
                              args.accum, args.base_channels)
            path = out / f"{arm}_fold{fold}.json"
            path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            written.append(path)
    print(f"wrote {len(written)} configs to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
