"""P2 random scale-augmentation control arm: 5-fold fit on DRIVE dev pool + OOF eval.

Same budget, split, selection, loss, model, preprocessing as L0 (s2a_l0_maxpool);
only addition is scale_aug = uniform U(0.3, 1.6) (PRE_REGISTRATION_P1_P2.md).
Re-entrant per fold.

Usage:
  UDGW_DATA_ROOT=D:/.../dataset python tools/run_p2.py --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from udgw.config import RunConfig  # noqa: E402
from udgw.evaluate import evaluate_run  # noqa: E402
from udgw.metrics import METRIC_KEYS  # noqa: E402
from udgw.stats import merge_oof  # noqa: E402
from udgw.train import fit  # noqa: E402
from working_point import analyse as wp_analyse  # noqa: E402

N_FOLDS = 5
EPOCHS = 12


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--config-dir", default="configs/p2")
    ap.add_argument("--log", default="runs/p2_scale_u03_16_progress.jsonl")
    args = ap.parse_args(argv)

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(ev: dict) -> None:
        ev["ts"] = time.strftime("%H:%M:%S")
        line = json.dumps(ev, ensure_ascii=False)
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    csvs, npzs = [], []
    for fold in range(N_FOLDS):
        cfg = RunConfig.load(Path(args.config_dir) / f"scale_u03_16_fold{fold}.json")
        cfg.validate()
        assert cfg.scale_aug.mode == "uniform" and cfg.scale_aug.scale_min == 0.3 and cfg.scale_aug.scale_max == 1.6
        assert cfg.train.epochs == EPOCHS and cfg.train.patches_per_epoch == 8000
        run_dir = cfg.resolve_run_dir()
        summary_p = run_dir / "summary.json"
        done = summary_p.exists() and json.loads(summary_p.read_text(encoding="utf-8")).get("last_epoch") == EPOCHS
        if not done:
            t0 = time.time()
            emit({"event": "fit_start", "fold": fold, "resume": (run_dir / "latest.pt").exists()})
            res = fit(cfg, device=args.device, resume=(run_dir / "latest.pt").exists())
            emit({"event": "fit_done", "fold": fold, "seconds": round(time.time() - t0, 1),
                  "best_epoch": res["best"]["epoch"], "best_val_auc": round(res["best"]["value"], 5),
                  "last_auc": round(res["history"][-1]["macro_auc"], 5)})
        ev_dir = run_dir / "eval_val"
        csv_p = ev_dir / "per_image_val.csv"
        npz_p = ev_dir / "probs_val.npz"
        if not (csv_p.exists() and npz_p.exists()):
            ev = evaluate_run(run_dir, checkpoint="best", split="val", device=args.device, save_probs=True)
            emit({"event": "eval_done", "fold": fold, "n_images": ev["n_images"], "role": ev["role"],
                  "f1": round(ev["metrics"]["f1"]["mean"], 5), "cl_dice": round(ev["metrics"]["cl_dice"]["mean"], 5),
                  "auc": round(ev["metrics"]["auc_roc"]["mean"], 5)})
        csvs.append(csv_p)
        npzs.append(npz_p)

    merged = merge_oof(csvs, expected_ids=None)
    out_csv = Path("runs/oof_p2_scale_u03_16.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image_id"] + METRIC_KEYS, extrasaction="ignore")
        writer.writeheader()
        for iid in sorted(merged):
            writer.writerow({"image_id": iid, **merged[iid]})

    probs, masks, fovs, ids = [], [], [], []
    for p in npzs:
        z = np.load(p, allow_pickle=False)
        probs.append(z["probs"])
        masks.append(z["masks"])
        fovs.append(z["fovs"])
        ids.extend(str(x) for x in z["image_ids"])
    order = np.argsort(np.asarray(ids))
    out_npz = Path("runs/oof_probs_p2_scale_u03_16.npz")
    np.savez_compressed(out_npz, probs=np.concatenate(probs, axis=0)[order],
                        masks=np.concatenate(masks, axis=0)[order],
                        fovs=np.concatenate(fovs, axis=0)[order], image_ids=np.asarray(ids)[order])

    z = np.load(out_npz)
    wp = wp_analyse(z["probs"], z["masks"], z["fovs"], {}, target_spec=None, sweep=0)
    wp["target_spec_self_at_0.5"] = wp["at_0.5"]["specificity"]
    Path("runs/oof_wp_p2_scale_u03_16.json").write_text(json.dumps(wp, indent=2) + "\n", encoding="utf-8")
    emit({"event": "oof_done", "arm": "p2_scale_u03_16", "n_images": len(merged),
          **{k: round(wp["at_0.5"][k], 5) for k in ("f1", "cl_dice", "specificity", "thin_recall")},
          "auc_roc": round(wp["threshold_free"]["auc_roc"], 5)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
