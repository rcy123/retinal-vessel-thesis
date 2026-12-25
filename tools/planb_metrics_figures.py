"""Plan B Supplement 3: full offline metrics tables and pre-registered overlay/zoom figures.

Implements PRE_REGISTRATION_SUPP3_METRICS.md strictly. CPU only; never touches HRF.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, binary_erosion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from udgw.data import discover, load_fov, load_mask, load_rgb  # noqa: E402
from udgw.fov import resolve_fov  # noqa: E402
from udgw.metrics import evaluate_image, vessel_caliber  # noqa: E402
from udgw.stats import bootstrap_ci, holm_adjust, paired_test  # noqa: E402
from cross_scale_eval import TARGET_SPEC, threshold_for_spec_fast  # noqa: E402

WORKERS = int(os.environ.get("SUP3_WORKERS", "5"))

# Keys included in full tables (all present in evaluate_image)
TABLE_KEYS = ["f1", "cl_dice", "se", "sp", "auc_roc", "auc_pr", "hd95",
              "thin_recall", "thin_dice", "mid_recall", "mid_dice", "thick_recall", "thick_dice"]
SUPP_TEST_METRICS = ["se", "sp", "auc_pr", "hd95", "thin_dice", "thin_eq_recall"]

# Cross-domain arm registry (all local probs_ens.npz)
CROSS_ARMS = {
    "L0-native": ("L0", "native"),          # filled dynamically by target
    "L0-s_fov": ("L0", "s_fov"),
    "L0-s_theta": ("L0", "s_theta"),
    "B1-P2-native": ("P2", "native"),
    "B3-P2-s_theta": ("P2", "s_theta"),
    "M1-T1": ("M1", "M1-T1"),
    "M1-T2": ("M1", "M1-T2"),
    "M1-T4a": ("M1", "M1-T4a"),
}


def cross_npz_path(target: str, arm_key: str, audit: dict) -> Path:
    src_type, sub = CROSS_ARMS[arm_key]
    s_th = round(float(audit["angular_scale"][target]["s_align_official_basis"]), 4)
    s_fov = round(float(audit["angular_scale"][target]["s_fov_diam_to_drive"]), 4)
    if src_type == "L0":
        s = {"native": 1.0, "s_fov": s_fov, "s_theta": s_th}[sub]
        return ROOT / "runs/p1_scale/L0" / target / f"s_{s:.4f}" / "probs_ens.npz"
    if src_type == "P2":
        s = {"native": 1.0, "s_fov": s_fov, "s_theta": s_th}[sub]
        return ROOT / "runs/p2_cross/P2" / target / f"s_{s:.4f}" / "probs_ens.npz"
    return ROOT / "runs/m1_k_eval/M1" / target / sub / "probs_ens.npz"


# ---------------- Worker functions (module-level for pickling) ----------------
def _eval_one(args):
    p, gt, fov, t, k_eq = args
    r = evaluate_image(np.asarray(p, dtype=np.float64), gt, fov, float(t))
    # Additional DRIVE-equivalent physical caliber layer via evaluate_image kwargs
    r2 = evaluate_image(np.asarray(p, dtype=np.float64), gt, fov, float(t),
                        thin_max=3.0 * k_eq, mid_max=6.0 * k_eq)
    out = {k: float(r[k]) for k in TABLE_KEYS}
    out["thin_eq_recall"] = float(r2["thin_recall"])
    out["thin_eq_dice"] = float(r2["thin_dice"])
    return out


def compute_rows(probs, masks, fovs, ids, subjs, k_eq, t, pool) -> list[dict]:
    tasks = [(probs[i], masks[i], fovs[i], t, k_eq) for i in range(len(ids))]
    vals = list(pool.map(_eval_one, tasks, chunksize=2))
    for v, sid, sub in zip(vals, ids, subjs):
        v["image_id"], v["subject"] = sid, sub
    return vals


def unit_vec(rows: list[dict], metric: str, unit: str) -> np.ndarray:
    if unit == "subject":
        subs = sorted({r["subject"] for r in rows})
        return np.array([np.mean([r[metric] for r in rows if r["subject"] == s]) for s in subs], dtype=np.float64)
    rs = sorted(rows, key=lambda x: x["image_id"])
    return np.array([r[metric] for r in rs], dtype=np.float64)


def macro_rows(rows: list[dict]) -> dict:
    keys = TABLE_KEYS + ["thin_eq_recall", "thin_eq_dice"]
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if k in r and r[k] is not None and np.isfinite(r[k])]
        out[k] = float(np.mean(vals)) if vals else None
    return out


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image_id", "subject"] + TABLE_KEYS + ["thin_eq_recall", "thin_eq_dice"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ---------------- Overlay rendering (PIL) ----------------
def _font(size: int):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def overlay_tile(rgb: np.ndarray, pred: np.ndarray, gt: np.ndarray, fov: np.ndarray,
                 f1_val: float, t_val: float, col_title: str, is_gt_panel: bool = False) -> Image.Image:
    h, w = gt.shape
    base = (rgb.astype(np.float32) * 0.45).astype(np.uint8)
    fv = fov.astype(bool)
    arr = base.astype(np.float32).copy()

    def blend(mask, color, alpha):
        nonlocal arr
        m = mask & fv
        a = alpha
        arr[m] = arr[m] * (1.0 - a) + np.asarray(color, dtype=np.float32) * a

    if is_gt_panel:
        gt_b = (gt > 0) & fv
        # tint GT green lightly and draw bright green contour
        blend(gt_b, (0, 200, 90), 0.35)
        bnd = gt_b & ~binary_erosion(gt_b)
        arr[bnd] = np.array([0, 255, 100], dtype=np.float32)
    else:
        p_b = (pred > 0) & fv
        g_b = (gt > 0) & fv
        tp, fp, fn = p_b & g_b, p_b & ~g_b, ~p_b & g_b
        blend(tp, (0, 210, 90), 0.68)
        blend(fp, (240, 60, 30), 0.78)
        blend(fn, (40, 130, 255), 0.85)

    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    canvas = Image.new("RGB", (w, h + 58), (24, 26, 32))
    canvas.paste(img, (0, 58))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), col_title, fill=(245, 245, 245), font=_font(19))
    if is_gt_panel:
        draw.text((8, 30), f"GT contour | size {w}x{h}", fill=(140, 235, 165), font=_font(15))
    else:
        draw.text((8, 30), f"F1={f1_val:.4f}  t={t_val:.3f} (TP green/FP red/FN blue)",
                  fill=(220, 225, 235), font=_font(14))
    return canvas


def grid_canvas(tiles: list[Image.Image], n_cols: int, gap: int = 6) -> Image.Image:
    n_rows = len(tiles) // n_cols
    tw, th = tiles[0].size
    W = n_cols * tw + (n_cols + 1) * gap
    H = n_rows * th + (n_rows + 1) * gap
    out = Image.new("RGB", (W, H), (12, 14, 18))
    for i, t in enumerate(tiles):
        r, c = divmod(i, n_cols)
        out.paste(t, (gap + c * (tw + gap), gap + r * (th + gap)))
    return out


def pick_zoom_window(gt: np.ndarray, fov: np.ndarray, p_base_bin: np.ndarray, k_tgt: float, win: int = 128) -> tuple[int, int]:
    cal = vessel_caliber(gt, fov)
    thin_gt = (cal > 0) & (cal <= 3.0 * k_tgt) & fov.astype(bool)
    miss = thin_gt & (p_base_bin == 0)
    h, w = gt.shape
    if not miss.any():
        ys, xs = np.where(fov)
        cy, cx = int(np.mean(ys)), int(np.mean(xs))
        x0 = min(max(0, cx - win // 2), max(0, w - win))
        y0 = min(max(0, cy - win // 2), max(0, h - win))
        return int(x0), int(y0)
    best_score, best_xy = -1, (0, 0)
    for y in range(0, max(1, h - win + 1), 16):
        for x in range(0, max(1, w - win + 1), 16):
            sc = int(miss[y:y + win, x:x + win].sum())
            if sc > best_score:
                best_score, best_xy = sc, (x, y)
    # also test exact right/bottom flush edges
    for y in (max(0, h - win), best_xy[1]):
        for x in (max(0, w - win), best_xy[0]):
            sc = int(miss[y:y + win, x:x + win].sum())
            if sc > best_score:
                best_score, best_xy = sc, (x, y)
    return int(best_xy[0]), int(best_xy[1])


def build_bar_svg(target: str, labels: list[str], data: dict[str, dict[str, float]]) -> str:
    W, H = 980, 450
    x0, y0, pw, ph = 70, 45, 860, 330
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Arial, Microsoft YaHei, sans-serif">',
             f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
             f'<text x="{W/2}" y="26" text-anchor="middle" font-size="17" font-weight="bold" fill="#222">'
             f'{target}: Vessel Caliber-Stratified Dice (t=0.5, native GT)</text>']
    for v in np.linspace(0.0, 1.0, 6):
        yy = y0 + ph - v * ph
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{x0-10}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#444">{v:.2f}</text>')
    parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#333" stroke-width="1.2"/>')
    parts.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#333" stroke-width="1.2"/>')
    cols = {"thin_dice": "#2563eb", "mid_dice": "#16a34a", "thick_dice": "#ea580c"}
    names = {"thin_dice": "Thin (&lt;=3 native px)", "mid_dice": "Mid (3-6 native px)", "thick_dice": "Thick (&gt;6 native px)"}
    ng = len(labels)
    gw = pw / ng
    bw = min(34.0, (gw - 40) / 3.0)
    for gi, lab in enumerate(labels):
        cx = x0 + gi * gw + gw / 2.0
        for mi, mkey in enumerate(("thin_dice", "mid_dice", "thick_dice")):
            val = data[lab].get(mkey) or 0.0
            bh = val * ph
            bx = cx - 1.5 * bw - 3 + mi * (bw + 3)
            by = y0 + ph - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{cols[mkey]}"/>')
            parts.append(f'<text x="{bx+bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-size="10" fill="#333">{val:.3f}</text>')
        short = lab.replace("L0-native", "L0 native").replace("B1-P2-native", "B1(P2) native").replace(
            "B3-P2-s_theta", "B3(P2 s_theta)").replace("L0-s_theta", "L0 s_theta").replace("L0-s_fov", "L0 s_fov")
        parts.append(f'<text x="{cx:.1f}" y="{y0+ph+22}" text-anchor="middle" font-size="12" fill="#222">{short}</text>')
    lx = x0 + 120
    for mi, mkey in enumerate(("thin_dice", "mid_dice", "thick_dice")):
        x = lx + mi * 250
        parts.append(f'<rect x="{x}" y="{H-48}" width="18" height="14" fill="{cols[mkey]}"/>')
        parts.append(f'<text x="{x+26}" y="{H-36}" font-size="13" fill="#222">{names[mkey]}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_svg_png(svg_path: Path, png_path: Path, width: int, height: int) -> bool:
    edge = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
    if not edge.exists():
        edge = Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe")
    if not edge.exists():
        return False
    subprocess.run([
        str(edge), "--headless", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
        f"--window-size={width},{height}", f"--screenshot={png_path}", svg_path.as_uri(),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    return png_path.exists()


def main():
    from concurrent.futures import ProcessPoolExecutor

    audit = json.loads((ROOT / "runs/p0_fov_audit/summary.json").read_text(encoding="utf-8"))
    ppd_drive = float(audit["angular_scale"]["DRIVE"]["ppd_official_basis"])
    fig_dir = ROOT.parent / "毕业论文" / "figures_planb"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_dir = ROOT / "runs/planb/supp3_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    doc = {"protocol": "PRE_REGISTRATION_SUPP3_METRICS.md", "domain_oof": {}, "cross_domain": {}, "figures": {}}
    selfchecks = []

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        # ---------------- A. In-domain DRIVE 5-fold OOF ----------------
        oof_files = {"L0": ROOT / "runs/oof_probs_l0_maxpool.npz",
                     "B1-P2": ROOT / "runs/oof_probs_p2_scale_u03_16.npz",
                     "M1": ROOT / "runs/oof_probs_m1_phys_x1.npz"}
        oof_rows_all = {}
        for arm, fp in oof_files.items():
            z = np.load(fp)
            ids_all = [str(x) for x in z["image_ids"]]
            order = sorted(range(len(ids_all)), key=lambda i: ids_all[i])
            probs = z["probs"][order].astype(np.float64)
            masks, fovs = z["masks"][order], z["fovs"][order]
            ids = [ids_all[i] for i in order]
            subjs = list(ids)
            r05 = compute_rows(probs, masks, fovs, ids, subjs, 1.0, 0.5, pool)
            tm = threshold_for_spec_fast(probs, masks, fovs, TARGET_SPEC)
            rms = compute_rows(probs, masks, fovs, ids, subjs, 1.0, tm, pool)
            oof_rows_all[arm] = {"t05": r05, "mspec": rms, "t_m": float(tm)}
            write_csv(r05, out_dir / f"OOF_{arm}_t05.csv")
            write_csv(rms, out_dir / f"OOF_{arm}_mspec.csv")
        ids_oof = sorted(r["image_id"] for r in oof_rows_all["L0"]["t05"])
        # collect ordered vectors by image_id for paired tests
        def oof_vec(rows, met):
            d = {r["image_id"]: r[met] for r in rows}
            return np.array([d[i] for i in ids_oof], dtype=np.float64)
        tests_oof = {}
        comps_oof = [("P2_minus_L0", "B1-P2", "L0"), ("M1_minus_L0", "M1", "L0"), ("M1_minus_P2", "M1", "B1-P2")]
        ps_flat, meta_flat = [], []
        for clab, ca, cb in comps_oof:
            for met in SUPP_TEST_METRICS:
                a = oof_vec(oof_rows_all[ca]["mspec"], met)
                b = oof_vec(oof_rows_all[cb]["mspec"], met)
                st = paired_test(a, b)
                lo, hi = bootstrap_ci(a - b, n_boot=5000, alpha=0.05, seed=0)
                ps_flat.append(float(st["p_value"]))
                meta_flat.append((f"{clab}:{met}", {"mean_diff": float((a - b).mean()), "ci95": [float(lo), float(hi)],
                                                    "p": float(st["p_value"]), "r": float(st["effect_size"])}))
        for (lab, e), ph in zip(meta_flat, holm_adjust(ps_flat)):
            e["p_holm_global_family"] = float(ph)
            tests_oof[lab] = e

        doc["domain_oof"] = {
            "n": len(ids_oof),
            "macro_t05": {a: macro_rows(v["t05"]) for a, v in oof_rows_all.items()},
            "macro_mspec": {a: macro_rows(v["mspec"]) for a, v in oof_rows_all.items()},
            "t_m": {a: v["t_m"] for a, v in oof_rows_all.items()},
            "tests_mspec_global_holm_family_size": len(ps_flat), "tests_mspec": tests_oof,
        }

        # ---------------- B. Cross-domain full metrics ----------------
        cross_rows = {}  # (target, arm, mode) -> rows list
        for target in ("STARE", "CHASEDB1"):
            unit = "subject" if target == "CHASEDB1" else "image"
            k_tgt = float(audit["angular_scale"][target]["ppd_official_basis"]) / ppd_drive
            ids, subjs, gts, fovs = [], [], [], []
            for ak in CROSS_ARMS:
                p = cross_npz_path(target, ak, audit)
                assert p.exists(), f"missing local npz {p}"
                z = np.load(p)
                if not ids:
                    ids = [str(x) for x in z["image_ids"]]
                    subjs = [str(x) for x in z["subjects"]]
                    gts = z["masks"]
                    fovs = z["fovs"]
                else:
                    assert set(str(x) for x in z["image_ids"]) == set(ids)
            cross_rows[target] = {}
            doc["cross_domain"][target] = {"unit": unit, "k_eq": k_tgt, "arms": {}}
            for ak in CROSS_ARMS:
                p = cross_npz_path(target, ak, audit)
                z = np.load(p)
                z_ids = [str(x) for x in z["image_ids"]]
                order = [z_ids.index(i) for i in ids]
                probs = z["probs"][order].astype(np.float64)
                r05 = compute_rows(probs, gts, fovs, ids, subjs, k_tgt, 0.5, pool)
                tm = threshold_for_spec_fast(probs, gts, fovs, TARGET_SPEC)
                rms = compute_rows(probs, gts, fovs, ids, subjs, k_tgt, tm, pool)
                cross_rows[target][(ak, "t05")] = r05
                cross_rows[target][(ak, "mspec")] = rms
                write_csv(r05, out_dir / f"{target}_{ak}_t05.csv")
                write_csv(rms, out_dir / f"{target}_{ak}_mspec.csv")
                m05, mms = macro_rows(r05), macro_rows(rms)
                doc["cross_domain"][target]["arms"][ak] = {"macro_t05": m05, "macro_mspec": mms, "t_m": float(tm)}
                # self-check against saved metrics.json at_0.5 F1 (float16 quantization tolerant <0.001)
                mj = p.parent / "metrics.json"
                if mj.exists():
                    ref = json.loads(mj.read_text(encoding="utf-8"))
                    ref_f1 = ref.get("at_0.5", {}).get("f1")
                    if ref_f1 is not None:
                        sc = {"arm": ak, "target": target, "f1_t05_from_npz": m05["f1"], "ref_at05_f1": ref_f1,
                              "abs_diff": abs(m05["f1"] - ref_f1)}
                        selfchecks.append(sc)
                        assert sc["abs_diff"] < 0.001, f"selfcheck failed: {sc}"

            comps = [("L0sTheta_minus_L0native", "L0-s_theta", "L0-native"),
                     ("B3_minus_B1native", "B3-P2-s_theta", "B1-P2-native"),
                     ("M1T2_minus_M1T1", "M1-T2", "M1-T1"),
                     ("M1T2_minus_B1native", "M1-T2", "B1-P2-native")]
            ps_flat, meta_flat = [], []
            for clab, ca, cb in comps:
                for met in SUPP_TEST_METRICS:
                    a = unit_vec(cross_rows[target][(ca, "mspec")], met, unit)
                    b = unit_vec(cross_rows[target][(cb, "mspec")], met, unit)
                    st = paired_test(a, b)
                    lo, hi = bootstrap_ci(a - b, n_boot=5000, alpha=0.05, seed=0)
                    ps_flat.append(float(st["p_value"]))
                    meta_flat.append((f"{clab}:{met}", {"mean_diff": float((a - b).mean()), "ci95": [float(lo), float(hi)],
                                                        "p": float(st["p_value"]), "r": float(st["effect_size"])}))
            tdict = {}
            for (lab, e), ph in zip(meta_flat, holm_adjust(ps_flat)):
                e["p_holm_global_family"] = float(ph)
                tdict[lab] = e
            doc["cross_domain"][target]["tests_mspec_global_holm_family_size"] = len(ps_flat)
            doc["cross_domain"][target]["tests_mspec"] = tdict

        doc["selfchecks_npz_vs_metrics_json"] = selfchecks

        # ---------------- C. Figures ----------------
        # C1. In-domain DRIVE OOF overlay figure (fixed positions 2, 10, 18)
        # discover DRIVE via data root from env or known path
        data_root = Path(os.environ.get("UDGW_DATA_ROOT", "D:/undergraduate_files/paper/VesselSeg-Pytorch-master/dataset"))
        dr_index = discover(data_root, "DRIVE")
        sorted_oof_ids = sorted(ids_oof)
        pick_oof = [sorted_oof_ids[1], sorted_oof_ids[9], sorted_oof_ids[17]]
        oof_bins = {}
        for arm in ("L0", "B1-P2", "M1"):
            oof_bins[arm] = {r["image_id"]: r for r in oof_rows_all[arm]["t05"]}
        tiles = []
        fig_meta_oof = {"selected_ids": pick_oof, "rule": "image_id lexicographic positions 2,10,18 (1-based)"}
        probs_oof_map = {}
        for arm, fp in oof_files.items():
            z = np.load(fp)
            probs_oof_map[arm] = {str(sid): z["probs"][i].astype(np.float64) for i, sid in enumerate(z["image_ids"])}
        for sid in pick_oof:
            smp = dr_index.get(sid)
            rgb = load_rgb(smp.image)
            gt = load_mask(smp.mask)
            fov = resolve_fov(rgb, load_fov(smp.fov))
            tiles.append(overlay_tile(rgb, np.zeros_like(gt), gt, fov, 0.0, 0.0, f"DRIVE OOF {sid} | 1.GT", is_gt_panel=True))
            for j, arm in enumerate(("L0", "B1-P2", "M1")):
                f1v = oof_bins[arm][sid]["f1"]
                tiles.append(overlay_tile(rgb, probs_oof_map[arm][sid] >= 0.5, gt, fov, f1v, 0.5, f"{j+2}.{arm} OOF (t=0.5)"))
        p_oof_png = fig_dir / "OOF_DRIVE_overlay.png"
        grid_canvas(tiles, 4).save(p_oof_png)
        doc["figures"]["OOF_DRIVE_overlay"] = {**fig_meta_oof, "png": str(p_oof_png)}

        # C2. Cross-domain overlay figures + zoom figures
        fig_cols = ["L0-native", "B1-P2-native", "L0-s_theta", "B3-P2-s_theta", "M1-T2"]
        for target in ("STARE", "CHASEDB1"):
            k_tgt = float(audit["angular_scale"][target]["ppd_official_basis"]) / ppd_drive
            # load ensemble probs and thresholds from computed cross_rows
            probs_map, tm_map, t05_map = {}, {}, {}
            zref = np.load(cross_npz_path(target, "L0-native", audit))
            ids = [str(x) for x in zref["image_ids"]]
            gts, fovs = zref["masks"], zref["fovs"]
            for ak in ["L0-native", "B1-P2-native", "L0-s_theta", "B3-P2-s_theta", "M1-T2"]:
                z = np.load(cross_npz_path(target, ak, audit))
                z_ids = [str(x) for x in z["image_ids"]]
                order = [z_ids.index(i) for i in ids]
                probs_map[ak] = z["probs"][order].astype(np.float64)
                tm_map[ak] = doc["cross_domain"][target]["arms"][ak]["t_m"]
            # per-image f1 & cl_dice from rows
            r_rows = {(ak): {r["image_id"]: r for r in cross_rows[target][(ak, "mspec")]} for ak in fig_cols}
            base_order = sorted(ids, key=lambda sid: r_rows["B3-P2-s_theta"][sid]["f1"] - r_rows["L0-native"][sid]["f1"])
            fail_order = sorted(ids, key=lambda sid: r_rows["B3-P2-s_theta"][sid]["cl_dice"] - r_rows["L0-native"][sid]["cl_dice"])
            n = len(ids)
            picks = [
                (base_order[int(round(0.25 * (n - 1)))], f"P25 benefit ({base_order.index(base_order[int(round(0.25 * (n - 1)))])+1}/{n})"),
                (base_order[int(round(0.50 * (n - 1)))], f"Median benefit (rank {int(round(0.50 * (n - 1)))+1}/{n})"),
                (base_order[int(round(0.75 * (n - 1)))], f"P75 benefit (rank {int(round(0.75 * (n - 1)))+1}/{n})"),
                (fail_order[0], "Failure case 1 (worst clDice delta)"),
                (fail_order[1], "Failure case 2 (2nd worst clDice delta)"),
            ]
            idx_t = discover(data_root, target)
            tiles_full, tiles_zoom = [], []
            zoom_meta = []
            for sid, tag in picks:
                i_idx = ids.index(sid)
                gt, fov = gts[i_idx], fovs[i_idx]
                rgb = load_rgb(idx_t.get(sid).image)
                # zoom window driven by L0 native FN_thin at mspec
                p_base_bin = (probs_map["L0-native"][i_idx] >= tm_map["L0-native"]).astype(np.uint8)
                x0z, y0z = pick_zoom_window(gt, fov, p_base_bin, k_tgt, win=128)
                zoom_meta.append({"image_id": sid, "tag": tag, "zoom_xy": [x0z, y0z],
                                  "B3_minus_L0native_F1_ms": float(r_rows["B3-P2-s_theta"][sid]["f1"] - r_rows["L0-native"][sid]["f1"]),
                                  "B3_minus_L0native_clD_ms": float(r_rows["B3-P2-s_theta"][sid]["cl_dice"] - r_rows["L0-native"][sid]["cl_dice"])})
                # GT panel
                t_gt = overlay_tile(rgb, np.zeros_like(gt), gt, fov, 0.0, 0.0, f"{target} {sid} | 1.GT ({tag})", is_gt_panel=True)
                z_gt = t_gt.crop((x0z, y0z + 58, x0z + 128, y0z + 58 + 128)).resize((384, 384), Image.Resampling.NEAREST)
                # rebuild labeled crop canvas for clean header alignment
                tiles_full.append(t_gt)
                cz_gt = Image.new("RGB", (384, 430), (24, 26, 32))
                cz_gt.paste(t_gt.crop((x0z, y0z + 58, x0z + 128, y0z + 58 + 128)).resize((384, 384), Image.Resampling.NEAREST), (0, 46))
                d = ImageDraw.Draw(cz_gt)
                d.text((6, 4), f"1.GT zoom ({sid})", fill=(245, 245, 245), font=_font(16))
                d.text((6, 23), tag[:36], fill=(140, 235, 165), font=_font(12))
                tiles_zoom.append(cz_gt)

                for ci, ak in enumerate(fig_cols):
                    tm = tm_map[ak]
                    pb = probs_map[ak][i_idx] >= tm
                    f1v = r_rows[ak][sid]["f1"]
                    short = {"L0-native": "L0 native", "B1-P2-native": "B1(P2 native)", "L0-s_theta": "L0 s_theta",
                             "B3-P2-s_theta": "B3(P2 s_theta)", "M1-T2": "M1-T2 (k=k_phys)"}[ak]
                    tf = overlay_tile(rgb, pb, gt, fov, f1v, tm, f"{ci+2}.{short} ({target} {sid})")
                    tiles_full.append(tf)
                    cz = Image.new("RGB", (384, 430), (24, 26, 32))
                    cz.paste(tf.crop((x0z, y0z + 58, x0z + 128, y0z + 58 + 128)).resize((384, 384), Image.Resampling.NEAREST), (0, 46))
                    dz = ImageDraw.Draw(cz)
                    dz.text((6, 4), f"{ci+2}.{short} zoom", fill=(245, 245, 245), font=_font(16))
                    dz.text((6, 23), f"F1={f1v:.4f} t={tm:.3f}", fill=(220, 225, 235), font=_font(13))
                    tiles_zoom.append(cz)
            p_full = fig_dir / f"{target}_overlay_5rows.png"
            p_zoom = fig_dir / f"{target}_zoom_5rows.png"
            grid_canvas(tiles_full, 6).save(p_full)
            grid_canvas(tiles_zoom, 6).save(p_zoom)
            doc["figures"][f"{target}_overlay"] = {"png": str(p_full), "zoom_png": str(p_zoom), "picks": zoom_meta}

            # C3. Caliber-stratified dice bar chart (t=0.5)
            bar_labels = ["L0-native", "B1-P2-native", "L0-s_theta", "B3-P2-s_theta", "M1-T2"]
            bar_data = {ak: {m: doc["cross_domain"][target]["arms"][ak]["macro_t05"][m] for m in ("thin_dice", "mid_dice", "thick_dice")} for ak in bar_labels}
            svg_p = fig_dir / f"{target}_caliber_dice.svg"
            png_p = fig_dir / f"{target}_caliber_dice.png"
            svg_p.write_text(build_bar_svg(target, bar_labels, bar_data), encoding="utf-8")
            render_svg_png(svg_p, png_p, 980, 450)
            doc["figures"][f"{target}_caliber_bar"] = {"svg": str(svg_p), "png": str(png_p) if png_p.exists() else None}

    (out_dir / "supp3_metrics.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUPP 3 METRICS & FIGURES DONE. Saved JSON and figures to", fig_dir, flush=True)


if __name__ == "__main__":
    main()
