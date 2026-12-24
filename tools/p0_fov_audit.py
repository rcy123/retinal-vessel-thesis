"""P0 FOV audit: validate RGB-only FOV estimation against official FOV masks and
pre-generate HRF geometric FOV masks + overlay audit images WITHOUT reading HRF
ground truth or running any model.

Outputs under runs/p0_fov_audit/:
  summary.json                 IoU stats, measured diameters, ppd / k / s table
  overlays/<name>_overlay.png  audit overlays (DRIVE/STARE/CHASE 3 samples + HRF 9 samples)
HRF official FOV masks (for reproducible caching at future blind-test time) are
written to runs/p0_fov_audit/hrf_fov_masks/<subset>_<stem>.png and verified to
equal estimate_fov(rgb) bit-for-bit.

Usage:
  UDGW_DATA_ROOT=D:/.../dataset python tools/p0_fov_audit.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from udgw.data import discover, load_fov, load_rgb  # noqa: E402
from udgw.fov import estimate_fov, fit_circle_interior, resolve_fov  # noqa: E402

THETA_DEG = {"DRIVE": 45.0, "STARE": 35.0, "CHASEDB1": 30.0, "HRF": 60.0}


def equiv_diameter(mask: np.ndarray) -> float:
    return float(np.sqrt(4.0 * np.count_nonzero(mask) / np.pi))


def overlay(rgb: np.ndarray, fov: np.ndarray, official: np.ndarray | None = None) -> np.ndarray:
    vis = rgb.copy()
    out = vis.copy()
    out[~fov] = (out[~fov] * 0.25).astype(np.uint8)
    # contour of estimated mask in green, official (if any) in red dashed-equivalent dots
    contours, _ = cv2.findContours(fov.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, (0, 255, 0), 3)
    if official is not None:
        oc, _ = cv2.findContours(official.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, oc, -1, (255, 0, 0), 2)
    # downscale to max width 900 for audit convenience
    h, w = out.shape[:2]
    if w > 900:
        nh = int(round(h * 900.0 / w))
        out = cv2.resize(out, (900, nh), interpolation=cv2.INTER_AREA)
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    root = Path("D:/undergraduate_files/paper/VesselSeg-Pytorch-master/dataset")
    out_root = Path("runs/p0_fov_audit")
    ov_dir = out_root / "overlays"
    hrf_mask_dir = out_root / "hrf_fov_masks"
    for d in (ov_dir, hrf_mask_dir):
        d.mkdir(parents=True, exist_ok=True)

    report = {"note": "RGB-only geometric FOV; HRF ground truth never read, no model run.", "datasets": {}}

    for ds in ("DRIVE", "STARE", "CHASEDB1"):
        index = discover(root, ds)
        ids = index.ids()
        ious, diffs = [], []
        diams_est, diams_off = [], []
        for sid in ids:
            sample = index.get(sid)
            rgb = load_rgb(sample.image)
            off = load_fov(sample.fov)
            est = estimate_fov(rgb)
            inter = np.count_nonzero(est & off)
            union = np.count_nonzero(est | off)
            ious.append(inter / union)
            diffs.append(abs(np.count_nonzero(est) - np.count_nonzero(off)) / np.count_nonzero(off))
            diams_est.append(2.0 * fit_circle_interior(rgb)[2])
            diams_off.append(equiv_diameter(off))
        # 3 deterministic audit overlays: first, middle, last
        for i in sorted({0, len(ids) // 2, len(ids) - 1}):
            sample = index.get(ids[i])
            rgb = load_rgb(sample.image)
            off = load_fov(sample.fov)
            vis = overlay(rgb, estimate_fov(rgb), off)
            safe = ids[i].replace("/", "_")
            Image.fromarray(vis).save(ov_dir / f"{ds}_{safe}_overlay.png")
        mean_d_off = float(np.mean(diams_off))
        report["datasets"][ds] = {
            "n": len(ids),
            "shape_hw": list(rgb.shape[:2]),
            "iou_min": round(float(np.min(ious)), 5),
            "iou_mean": round(float(np.mean(ious)), 5),
            "area_rel_diff_max": round(float(np.max(diffs)), 5),
            "official_diam_mean_px": round(mean_d_off, 2),
            "fitted_circle_diam_mean_px": round(float(np.mean(diams_est)), 2),
        }
        print(f"{ds}: IoU mean={np.mean(ious):.5f} min={np.min(ious):.5f}, official D={mean_d_off:.2f} px", flush=True)

    # HRF: read ONLY rgb paths via direct directory listing (never touch *_manualsegm)
    hrf_base = root / "HRF"
    hrf_paths = []
    for subset in ("healthy", "diabetic_retinopathy", "glaucoma"):
        by_stem = {}
        for p in (hrf_base / subset).glob("*"):
            if p.suffix.lower() == ".jpg":
                by_stem.setdefault(p.stem, p)
        for stem in sorted(by_stem):
            hrf_paths.append((subset, stem, by_stem[stem]))

    diams, centers, radii = [], [], []
    for idx, (subset, stem, path) in enumerate(hrf_paths):
        rgb = load_rgb(path)  # RGB only
        cx, cy, r = fit_circle_interior(rgb)
        est = estimate_fov(rgb)
        # save mask PNG; re-load to verify exact round-trip equality
        mpath = hrf_mask_dir / f"{subset}_{stem}_fov.png"
        Image.fromarray(est.astype(np.uint8) * 255, mode="L").save(mpath)
        reloaded = np.asarray(Image.open(mpath), dtype=np.uint8) > 0
        assert np.array_equal(est, reloaded), f"mask round-trip mismatch on {path}"
        diams.append(2.0 * r)
        radii.append(r)
        centers.append([cx, cy])
        if idx % 5 == 0 or idx in (0, len(hrf_paths) - 1):  # 9 deterministic audit overlays (1st of each group of 5 + endpoints)
            Image.fromarray(overlay(rgb, est)).save(ov_dir / f"HRF_{subset}_{stem}_overlay.png")

    mean_d = float(np.mean(diams))
    report["datasets"]["HRF"] = {
        "n": len(hrf_paths),
        "fitted_circle_diam_mean_px": round(mean_d, 2),
        "fitted_circle_diam_min_px": round(float(np.min(diams)), 2),
        "fitted_circle_diam_max_px": round(float(np.max(diams)), 2),
        "circle_center_mean_xy": [round(float(np.mean([c[0] for c in centers])), 1),
                                  round(float(np.mean([c[1] for c in centers])), 1)],
        "masks_saved_dir": str(hrf_mask_dir),
        "gt_read": False,
        "model_run": False,
    }
    # verify framework resolver agrees with saved audited masks on HRF samples
    hrf_index = discover(root, "HRF")
    for sample in hrf_index.samples[:3]:
        rgb = load_rgb(sample.image)
        f = resolve_fov(rgb, None)
        subset, stem = sample.id.split("/")
        saved = np.asarray(Image.open(hrf_mask_dir / f"{subset}_{stem}_fov.png"), dtype=np.uint8) > 0
        assert np.array_equal(f, saved), f"resolver != audited mask on {sample.id}"
        assert 0.5 < f.mean() < 0.96

    ppd = {}
    for ds in ("DRIVE", "STARE", "CHASEDB1"):
        ppd[ds] = report["datasets"][ds]["official_diam_mean_px"] / THETA_DEG[ds]
    ppd["HRF"] = mean_d / THETA_DEG["HRF"]
    ppd0 = ppd["DRIVE"]
    d_opt = {ds: report["datasets"][ds]["fitted_circle_diam_mean_px"] for ds in ("DRIVE", "STARE", "CHASEDB1", "HRF")}
    ppd_opt = {ds: d_opt[ds] / THETA_DEG[ds] for ds in d_opt}
    report["angular_scale"] = {
        ds: {
            "theta_deg": THETA_DEG[ds],
            "official_diam_px": report["datasets"][ds]["official_diam_mean_px"] if ds != "HRF" else None,
            "optical_circle_diam_px": round(d_opt[ds], 2),
            "ppd_official_basis": round(ppd[ds], 4) if ds != "HRF" else None,
            "ppd_optical_basis": round(ppd_opt[ds], 4),
            "s_align_official_basis": round(ppd0 / ppd[ds], 4) if ds != "HRF" else None,
            "s_align_optical_basis": round(ppd_opt["DRIVE"] / ppd_opt[ds], 4),
            "k_vs_drive_optical": round(ppd_opt[ds] / ppd_opt["DRIVE"], 4),
            "s_fov_diam_to_drive": round(report["datasets"]["DRIVE"]["official_diam_mean_px"] / report["datasets"][ds]["official_diam_mean_px"], 4) if ds != "HRF" else round(report["datasets"]["DRIVE"]["official_diam_mean_px"] / d_opt["HRF"], 4),
        }
        for ds in ("DRIVE", "STARE", "CHASEDB1", "HRF")
    }

    (out_root / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["angular_scale"], indent=2, ensure_ascii=False), flush=True)
    print("HRF fitted circle diam:", report["datasets"]["HRF"]["fitted_circle_diam_mean_px"],
          "min/max:", report["datasets"]["HRF"]["fitted_circle_diam_min_px"], report["datasets"]["HRF"]["fitted_circle_diam_max_px"], flush=True)
    print("wrote", out_root / "summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
