"""Generate the S2a attribution-ladder configs (L0/L1/L2 x 5-fold OOF on DRIVE).

S2a answers one question: is the legacy DWT topology gain anti-aliasing or
lossless decomposition?  L3/L4 (the method arms) are deliberately NOT
generated here — they are designed after S2a/S3 give evidence, so that the
method is not invented before the diagnosis.

All arms share everything except the downsampling operator: same split seed,
same preprocessing, same budget, same selection rule (PROTOCOL.md §8).

Usage:
  python tools/make_s2_configs.py --out configs/s2 [--epochs 40] [--patches 16000]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = {"l0_maxpool": "maxpool", "l1_blurpool": "blurpool", "l2_dwt": "dwt"}
N_FOLDS = 5


def base_config(arm: str, down: str, fold: int, epochs: int, patches: int, batch: int,
                accum: int, base_channels: int) -> dict:
    return {
        "name": f"s2a_{arm}",
        "seed": 1,
        "dataset": "DRIVE",
        "data_root": None,
        "output_dir": "runs",
        "protocol_dir": None,
        "split": {"strategy": "image", "val_fraction": 0.2, "split_seed": 3407,
                  "n_folds": N_FOLDS, "fold": fold},
        "preprocess": {"mode": "green", "clahe_clip": 3.0, "clahe_tile": 16, "gamma": 1.5},
        "model": {"name": "unet", "params": {"in_channels": 1, "out_channels": 1,
                                            "base_channels": base_channels, "down": down}},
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="configs/s2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patches", type=int, default=16000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--base-channels", type=int, default=64)
    args = ap.parse_args(argv)

    if args.patches % (args.batch * args.accum):
        raise SystemExit(f"patches must be divisible by batch*accum ({args.batch * args.accum})")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for arm, down in ARMS.items():
        for fold in range(N_FOLDS):
            cfg = base_config(arm, down, fold, args.epochs, args.patches, args.batch,
                              args.accum, args.base_channels)
            path = out / f"{arm}_fold{fold}.json"
            path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            written.append(path)
    print(f"wrote {len(written)} configs to {out}")
    print("run order: for each arm, folds 0..4; then `udgw eval --split val` per fold;")
    print("then `udgw oof --runs runs/s2a_<arm>/fold_{0..4} --out runs/oof_<arm>.csv`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
