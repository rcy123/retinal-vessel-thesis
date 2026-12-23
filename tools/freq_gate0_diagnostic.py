"""Gate 0 frequency diagnostics on existing 5-fold OOF probability maps.

Two zero-training questions:

1. Error band profile.  Decompose the ground-truth mask, true positives, false
   negatives and false positives of the L0 OOF predictions by radial spatial
   frequency and report each band's share of energy.  If missed vessels (FN)
   are shifted toward high frequencies relative to the vessel energy, then a
   frequency-targeted remedy has a mechanism to attack.

2. Low-frequency shortcut probe.  How well can the raw image predict the vessel
   mask from its low-pass band alone versus its high-pass residual?  If the
   low-pass band alone separates vessels nearly as well as the high-pass band,
   then a model has a low-frequency shortcut to exploit, which motivates
   randomising low-frequency amplitude during training.

Usage:
  python tools/freq_gate0_diagnostic.py --npz runs/oof_probs_l0_maxpool.npz \
      --data-root "$UDGW_DATA_ROOT" --out runs/gate0_freq_diagnostic.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

BANDS = ((0.0, 0.0625), (0.0625, 0.125), (0.125, 0.25), (0.25, 0.7072))
BAND_LABELS = ("<1/16", "1/16-1/8", "1/8-1/4", "1/4-1/2")


def radial_energy_share(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Share of AC power per radial frequency band, inside ``valid``."""
    h, w = image.shape
    x = image.astype(np.float64)
    x = (x - x[valid].mean()) * valid
    f = np.fft.rfft2(x)
    p = np.abs(f) ** 2
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    total = p[r > 0].sum()
    if total <= 0:
        return np.zeros(len(BANDS))
    return np.array([p[(r >= lo) & (r < hi)].sum() / total for lo, hi in BANDS])


def pixel_auc(score: np.ndarray, label: np.ndarray, valid: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    s = score[valid].reshape(-1)
    y = label[valid].reshape(-1)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="runs/oof_probs_l0_maxpool.npz")
    ap.add_argument("--data-root", default=os.environ.get("UDGW_DATA_ROOT", ""))
    ap.add_argument("--out", default="runs/gate0_freq_diagnostic.json")
    ap.add_argument("--lp-sigma", type=float, default=8.0)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    root = Path(args.data_root)
    if not root.exists():
        raise SystemExit("set --data-root or UDGW_DATA_ROOT")
    z = np.load(args.npz)
    probs, masks, fovs = z["probs"].astype(np.float32), z["masks"].astype(np.uint8), z["fovs"].astype(bool)
    ids = [str(x) for x in z["image_ids"]]

    rows = []
    for i, sid in enumerate(ids):
        img_path = root / "DRIVE" / "training" / "images" / f"{sid}_training.tif"
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f"cannot read {img_path}")
        green = bgr[:, :, 1].astype(np.float32) / 255.0
        fov = fovs[i]
        gt = masks[i].astype(bool)
        pred = probs[i] >= args.threshold
        tp, fn, fp = gt & pred, gt & ~pred, pred & ~gt

        shares = {
            "mask": radial_energy_share(gt.astype(np.float32), fov),
            "tp": radial_energy_share(tp.astype(np.float32), fov),
            "fn": radial_energy_share(fn.astype(np.float32), fov),
            "fp": radial_energy_share(fp.astype(np.float32), fov),
        }
        lp = cv2.GaussianBlur(green, (0, 0), args.lp_sigma)
        hp = green - lp
        rows.append({
            "image_id": sid,
            "shares": {k: v.tolist() for k, v in shares.items()},
            "auc_lowpass": pixel_auc(-lp, gt, fov),
            "auc_highpass": pixel_auc(-hp, gt, fov),
            "auc_raw": pixel_auc(-green, gt, fov),
            "mean_green_gt": float(green[gt].mean()),
            "mean_green_bg": float(green[fov & ~gt].mean()),
        })

    def mean_share(key):
        return np.mean([r["shares"][key] for r in rows], axis=0)

    summary = {
        "n_images": len(rows),
        "bands": BAND_LABELS,
        "mean_energy_share": {k: [round(float(x), 4) for x in mean_share(k)]
                              for k in ("mask", "tp", "fn", "fp")},
        "mean_auc": {
            "lowpass": round(float(np.mean([r["auc_lowpass"] for r in rows])), 4),
            "highpass": round(float(np.mean([r["auc_highpass"] for r in rows])), 4),
            "raw": round(float(np.mean([r["auc_raw"] for r in rows])), 4),
        },
        "mean_pixel_recall": round(float(np.mean(
            [(masks[i].astype(bool) & (probs[i] >= args.threshold)).sum() / max(masks[i].sum(), 1)
             for i in range(len(ids))])), 4),
        "per_image": rows,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("band shares (mean over %d images), bands = %s" % (len(rows), " | ".join(BAND_LABELS)))
    for k in ("mask", "tp", "fn", "fp"):
        print(f"  {k:4s}: " + "  ".join(f"{x:6.3f}" for x in summary["mean_energy_share"][k]))
    print("mean pixel AUC: lowpass %.4f | highpass %.4f | raw %.4f" % (
        summary["mean_auc"]["lowpass"], summary["mean_auc"]["highpass"], summary["mean_auc"]["raw"]))
    print("mean pixel recall @%.2f: %.4f" % (args.threshold, summary["mean_pixel_recall"]))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
