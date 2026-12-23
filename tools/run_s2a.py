"""Run the S2a attribution sweep: fit each fold, evaluate it, merge the OOF table.

One arm at a time (5 folds) so a sweep fits inside a background time limit and
can be stopped between arms.  Progress is printed as one line per event and
appended to a JSONL log so it can be monitored while running.

Usage:
  python tools/run_s2a.py --arm l0_maxpool --device cuda
  python tools/run_s2a.py --arm all --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from udgw.config import RunConfig  # noqa: E402
from udgw.evaluate import evaluate_run  # noqa: E402
from udgw.stats import merge_oof  # noqa: E402
from udgw.train import fit  # noqa: E402

ARMS = ("l0_maxpool", "l1_blurpool", "l2_dwt")
N_FOLDS = 5
METRICS = ("f1", "cl_dice", "auc_roc", "hd95", "thin_recall", "thick_recall")


def emit(log_path: Path, event: dict) -> None:
    event["ts"] = time.strftime("%H:%M:%S")
    line = json.dumps(event, ensure_ascii=False)
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def run_arm(arm: str, config_dir: Path, device: str, log_path: Path) -> dict:
    dirs, csvs = [], []
    for fold in range(N_FOLDS):
        cfg = RunConfig.load(config_dir / f"{arm}_fold{fold}.json")
        cfg.validate()
        run_dir = cfg.resolve_run_dir()
        emit(log_path, {"event": "fit_start", "arm": arm, "fold": fold,
                        "epochs": cfg.train.epochs, "patches": cfg.train.patches_per_epoch})
        t0 = time.time()
        res = fit(cfg, device=device)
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
            # degradation from the selected peak, not the peak's position: a
            # mid-run best with a flat tail is a plateau, not overfitting
            "auc_gap_from_best": round(res["best"]["value"] - hist[-1]["macro_auc"], 5),
            "epochs_past_best": len(hist) - best_ep,
        })
        ev = evaluate_run(run_dir, checkpoint="best", split="val", device=device,
                          save_probs=True)
        dirs.append(run_dir)
        csvs.append(Path(ev["per_image_csv"]))
        emit(log_path, {"event": "eval_done", "arm": arm, "fold": fold,
                        "n_images": ev["n_images"], "role": ev["role"],
                        **{k: round(ev["metrics"][k]["mean"], 5) for k in METRICS}})

    merged = merge_oof(csvs)
    out = Path("runs") / f"oof_{arm}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    import csv as _csv

    from udgw.metrics import METRIC_KEYS

    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = _csv.DictWriter(handle, fieldnames=["image_id"] + METRIC_KEYS, extrasaction="ignore")
        writer.writeheader()
        for image_id in sorted(merged):
            writer.writerow({"image_id": image_id, **merged[image_id]})
    summary = {k: sum(r[k] for r in merged.values()) / len(merged) for k in METRICS}
    emit(log_path, {"event": "oof_done", "arm": arm, "n_images": len(merged),
                    "out": str(out), **{k: round(v, 5) for k, v in summary.items()}})
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=(*ARMS, "all"))
    ap.add_argument("--config-dir", default="configs/s2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log", default="runs/s2a_progress.jsonl")
    args = ap.parse_args(argv)

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    arms = ARMS if args.arm == "all" else (args.arm,)
    for arm in arms:
        run_arm(arm, Path(args.config_dir), args.device, log_path)
    emit(log_path, {"event": "sweep_done", "arms": list(arms)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
