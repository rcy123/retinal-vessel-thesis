"""Run one S3a arm: 5-fold fit -> eval -> OOF CSV + OOF probability map.

Mirrors tools/run_s2a.py so the bookkeeping is identical (records every event
to a JSONL log, merges the per-fold evaluation CSVs with stats.merge_oof and
also merges the saved probability maps so working-point analysis needs no
re-inference).

Re-entrant: a fold whose ``summary.json`` already reports the final epoch is
skipped; a fold with an unfinished ``latest.pt`` is resumed (same config hash
required by fit).  This makes a long arm safe to split across background
windows.

Usage:
  python tools/run_s3.py --arm hf_aug --device cuda [--folds 0,1,2,3,4]
"""

from __future__ import annotations

import argparse
import csv as _csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from udgw.config import RunConfig  # noqa: E402
from udgw.evaluate import evaluate_run  # noqa: E402
from udgw.metrics import METRIC_KEYS  # noqa: E402
from udgw.stats import merge_oof  # noqa: E402
from udgw.train import fit  # noqa: E402

ARMS = ("hf_aug", "band_loss", "spectral_band", "dirband_x1", "band_spec_loss")
N_FOLDS = 5
METRICS = ("f1", "cl_dice", "auc_roc", "hd95", "thin_recall", "thick_recall")


def emit(log_path: Path, event: dict) -> None:
    event["ts"] = time.strftime("%H:%M:%S")
    line = json.dumps(event, ensure_ascii=False)
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def merge_probs(npz_paths: list[Path], out_path: Path) -> None:
    probs, masks, fovs, ids = [], [], [], []
    for p in npz_paths:
        z = np.load(p, allow_pickle=False)
        probs.append(z["probs"])
        masks.append(z["masks"])
        fovs.append(z["fovs"])
        ids.extend(str(x) for x in z["image_ids"])
    order = np.argsort(np.asarray(ids))
    np.savez_compressed(
        out_path,
        probs=np.concatenate(probs, axis=0)[order],
        masks=np.concatenate(masks, axis=0)[order],
        fovs=np.concatenate(fovs, axis=0)[order],
        image_ids=np.asarray(ids)[order],
    )


def fold_complete(run_dir: Path, epochs: int) -> bool:
    s = run_dir / "summary.json"
    if not s.exists():
        return False
    try:
        doc = json.loads(s.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return doc.get("last_epoch") == epochs


def run_arm(arm: str, config_dir: Path, device: str, log_path: Path,
            folds: list[int] | None = None) -> dict | None:
    folds = list(range(N_FOLDS)) if folds is None else folds
    dirs, csvs, npzs = [], [], []
    for fold in range(N_FOLDS):
        cfg = RunConfig.load(config_dir / f"{arm}_fold{fold}.json")
        cfg.validate()
        run_dir = cfg.resolve_run_dir()
        ev_dir = run_dir / "eval_val"
        if fold in folds and not fold_complete(run_dir, cfg.train.epochs):
            resume = (run_dir / "latest.pt").exists()
            emit(log_path, {"event": "fit_start", "arm": arm, "fold": fold,
                            "resume": resume, "epochs": cfg.train.epochs,
                            "patches": cfg.train.patches_per_epoch})
            t0 = time.time()
            res = fit(cfg, device=device, resume=resume)
            elapsed = time.time() - t0
            hist = res["history"]
            best_ep = res["best"]["epoch"]
            emit(log_path, {
                "event": "fit_done", "arm": arm, "fold": fold, "seconds": round(elapsed, 1),
                "sec_per_epoch": round(elapsed / max(len(hist), 1), 1),
                "best_epoch": best_ep, "best_value": round(res["best"]["value"], 5),
                "last_auc": round(hist[-1]["macro_auc"], 5),
                "last_f1": round(hist[-1]["macro_f1"], 5),
                "last_cl_dice": round(hist[-1]["macro_cl_dice"], 5),
                "auc_gap_from_best": round(res["best"]["value"] - hist[-1]["macro_auc"], 5),
                "epochs_past_best": len(hist) - best_ep,
            })
        if fold in folds and fold_complete(run_dir, cfg.train.epochs):
            ev = evaluate_run(run_dir, checkpoint="best", split="val", device=device,
                              save_probs=True)
            emit(log_path, {"event": "eval_done", "arm": arm, "fold": fold,
                            "n_images": ev["n_images"], "role": ev["role"],
                            **{k: round(ev["metrics"][k]["mean"], 5) for k in METRICS}})
        if (ev_dir / "per_image_val.csv").exists() and fold_complete(run_dir, cfg.train.epochs):
            dirs.append(run_dir)
            csvs.append(ev_dir / "per_image_val.csv")
            npzs.append(ev_dir / "probs_val.npz")

    if len(dirs) < N_FOLDS:
        emit(log_path, {"event": "partial", "arm": arm, "complete_folds": len(dirs)})
        return None

    merged = merge_oof(csvs)
    out = Path("runs") / f"oof_s3a_{arm}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = _csv.DictWriter(handle, fieldnames=["image_id"] + METRIC_KEYS, extrasaction="ignore")
        writer.writeheader()
        for image_id in sorted(merged):
            writer.writerow({"image_id": image_id, **merged[image_id]})
    summary = {k: sum(r[k] for r in merged.values()) / len(merged) for k in METRICS}
    emit(log_path, {"event": "oof_done", "arm": arm, "n_images": len(merged),
                    "out": str(out), **{k: round(v, 5) for k, v in summary.items()}})

    prob_out = Path("runs") / f"oof_probs_s3a_{arm}.npz"
    merge_probs(npzs, prob_out)
    emit(log_path, {"event": "oof_probs_done", "arm": arm, "out": str(prob_out)})
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=(*ARMS, "all"))
    ap.add_argument("--config-dir", default="configs")  # <dir>/<arm>_fold<k>.json
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log", default="runs/s3a_progress.jsonl")
    ap.add_argument("--folds", default="0,1,2,3,4")
    args = ap.parse_args(argv)

    folds = [int(x) for x in args.folds.split(",") if x.strip() != ""]
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    arms = ARMS if args.arm == "all" else (args.arm,)
    for arm in arms:
        sub = {"spectral_band": "s3b", "dirband_x1": "s4", "band_spec_loss": "s4"}.get(arm, "s3")
        cdir = Path(args.config_dir) / sub
        run_arm(arm, cdir, args.device, log_path, folds=folds)
    emit(log_path, {"event": "sweep_done", "arms": list(arms), "folds": folds})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
