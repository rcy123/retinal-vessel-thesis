"""Cross-domain baseline screening with the existing L0 5-fold checkpoints.

For each target dataset (STARE, CHASEDB1 — both exploratory), evaluate every
L0 fold model on *all* images of the target (split="all"), then average the
five probability maps into one ensemble map per image and score it per image.
Also lists the in-domain L0 OOF reference for comparison.

A temporary protocol directory is used so the real evaluation ledger and the
HRF blind registry are never touched.  HRF must never be passed to this tool.

Usage:
  python tools/cross_baseline.py --targets STARE,CHASEDB1 --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from udgw.evaluate import evaluate_run  # noqa: E402
from udgw.metrics import METRIC_KEYS, evaluate_image, summarize  # noqa: E402

KEYS = ("f1", "cl_dice", "auc_roc", "hd95", "thin_recall", "thick_recall", "se", "sp")
N_FOLDS = 5
TMP_PROTOCOL = Path("runs/_cross_tmp/protocol")


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="STARE,CHASEDB1")
    ap.add_argument("--source-root", default="runs/s2a_l0_maxpool")
    ap.add_argument("--out-root", default="runs/cross_baseline")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    if "HRF" in targets:
        raise SystemExit("HRF is blind: never evaluate it here")

    report = {"in_domain_l0": {}, "targets": {}}
    in_domain_csv = Path("runs/oof_l0_maxpool.csv")
    if in_domain_csv.exists():
        rows = list(csv.DictReader(in_domain_csv.open(encoding="utf-8")))
        report["in_domain_l0"] = {k: round(float(np.mean([float(r[k]) for r in rows])), 4) for k in KEYS}

    for target in targets:
        per_fold = []
        prob_maps = []
        for fold in range(N_FOLDS):
            out_dir = Path(args.out_root) / target / f"fold_{fold}"
            res = evaluate_run(
                Path(args.source_root) / f"fold_{fold}", checkpoint="best", split="all",
                target_dataset=target, device=args.device, out_dir=out_dir,
                protocol_dir=TMP_PROTOCOL, save_probs=True,
            )
            per_fold.append({k: round(res["metrics"][k]["mean"], 4) for k in KEYS})
            prob_maps.append(res["probs_npz"])
            print(f"{target} fold{fold}: " + " ".join(f"{k}={per_fold[-1][k]}" for k in KEYS), flush=True)

        # average probabilities over the 5 folds (same image order in every fold)
        zs = [np.load(p, allow_pickle=False) for p in prob_maps]
        ids = [str(x) for x in zs[0]["image_ids"]]
        for z in zs[1:]:
            assert [str(x) for x in z["image_ids"]] == ids, "fold image order differs"
        ens = np.mean([z["probs"].astype(np.float32) for z in zs], axis=0)
        masks, fovs = zs[0]["masks"], zs[0]["fovs"]

        rows, kept = [], {"probs": [], "masks": [], "fovs": [], "image_ids": []}
        for i, sid in enumerate(ids):
            row = {"image_id": sid}
            row.update(evaluate_image(ens[i].astype(np.float64), masks[i], fovs[i].astype(bool), 0.5))
            rows.append(row)
            kept["probs"].append(ens[i].astype(np.float16))
            kept["masks"].append(masks[i])
            kept["fovs"].append(fovs[i])
            kept["image_ids"].append(sid)
        summ = summarize(rows)
        ens_metrics = {k: round(float(summ[k]["mean"]), 4) for k in KEYS}

        tdir = Path(args.out_root) / target
        with open(tdir / "per_image_ensemble.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id"] + METRIC_KEYS, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        np.savez_compressed(tdir / "probs_ensemble.npz", probs=np.stack(kept["probs"]),
                            masks=np.stack(kept["masks"]), fovs=np.stack(kept["fovs"]),
                            image_ids=np.array(kept["image_ids"]))

        fold_means = {k: round(float(np.mean([f[k] for f in per_fold])), 4) for k in KEYS}
        report["targets"][target] = {
            "n_images": len(ids),
            "per_fold": per_fold,
            "fold_mean": fold_means,
            "ensemble": ens_metrics,
            "source": str(args.source_root),
        }
        print(f"{target} ENSEMBLE: " + " ".join(f"{k}={ens_metrics[k]}" for k in KEYS), flush=True)

    out = Path(args.out_root) / "cross_baseline_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
