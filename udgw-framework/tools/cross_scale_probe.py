"""Scale probe: is the cross-domain gap explained by resolution (FOV scale)?

Resize the target dataset so its FOV diameter matches the source (DRIVE) FOV
diameter, then evaluate one L0 fold model on the resized target (native
preprocessing, native threshold 0.5).  Compare with the same fold's
native-resolution cross-domain result.  Screening only (fold 0); uses a
temporary protocol dir and never touches HRF.

Usage:
  python tools/cross_scale_probe.py --folds 0 --targets CHASEDB1,STARE
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from udgw.config import RunConfig  # noqa: E402
from udgw.data import (  # noqa: E402
    PreprocessState, apply_preprocessor, discover, load_fov, load_mask, load_rgb,
)
from udgw.infer import sliding_window_predict  # noqa: E402
from udgw.metrics import evaluate_image, summarize  # noqa: E402
from udgw.models import build_model  # noqa: E402
from udgw.train import load_checkpoint  # noqa: E402

# FOV equivalent diameters measured from the actual FOV masks (px)
FOV_DIAM = {"DRIVE": 537.7, "CHASEDB1": 919.9, "STARE": 623.0}
KEYS = ("f1", "cl_dice", "auc_roc", "hd95", "thin_recall", "thick_recall", "se", "sp")


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="CHASEDB1,STARE")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--source-root", default="runs/s2a_l0_maxpool")
    ap.add_argument("--out", default="runs/cross_baseline/scale_probe.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    if "HRF" in targets:
        raise SystemExit("HRF is blind: never evaluate it here")
    folds = [int(x) for x in args.folds.split(",")]

    report = {}
    for target in targets:
        scale = FOV_DIAM["DRIVE"] / FOV_DIAM[target]
        rows_all = []
        for fold in folds:
            ck = load_checkpoint(Path(args.source_root) / f"fold_{fold}" / "best.pt")
            cfg = RunConfig.from_dict(ck["config"])
            state = PreprocessState.from_dict(ck["preprocess_state"])
            dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
            model = build_model(cfg.model.name, cfg.model.params).to(dev)
            model.load_state_dict(ck["model_state"])
            model.eval()
            index = discover(cfg.resolve_data_root(), target)
            rows = []
            for sid in index.ids():
                sample = index.get(sid)
                rgb = load_rgb(sample.image)
                mask = load_mask(sample.mask)
                fov = load_fov(sample.fov)
                if fov is None:
                    fov = np.ones(mask.shape, dtype=bool)
                h, w = mask.shape
                nh, nw = int(round(h * scale)), int(round(w * scale))
                rgb_s = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
                mask_s = cv2.resize(mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
                fov_s = cv2.resize(fov.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
                img = apply_preprocessor(rgb_s, state)
                prob = sliding_window_predict(model, img, patch_size=cfg.infer.patch_size,
                                              stride=cfg.infer.stride, device=dev,
                                              batch_size=cfg.infer.batch_size, amp=cfg.infer.amp)
                row = {"image_id": sid, "fold": fold, "scale": round(scale, 4)}
                row.update(evaluate_image(prob, mask_s, fov_s, cfg.select.threshold,
                                          **cfg.caliber.metric_kwargs()))
                rows.append(row)
            rows_all.extend(rows)
            summ = summarize(rows)
            m = {k: round(float(summ[k]["mean"]), 4) for k in KEYS}
            print(f"{target} fold{fold} scale={scale:.3f} RESIZED: " + " ".join(f"{k}={m[k]}" for k in KEYS), flush=True)
            report.setdefault(target, {}).setdefault("resized", []).append({"fold": fold, **m})

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "fold", "scale"] + list(KEYS),
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows_all)

    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
