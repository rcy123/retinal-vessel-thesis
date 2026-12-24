"""Analyse P1 (and optionally P2) results: curves, paired tests, G1 gate evaluation, SVG plots.

Pure-Python SVG plotting (matplotlib not required).
Usage:
  python tools/analyze_p1_p2.py --stage p1
  python tools/analyze_p1_p2.py --stage all
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from udgw.metrics import METRIC_KEYS  # noqa: E402
from udgw.stats import bootstrap_ci, holm_adjust, paired_test  # noqa: E402
from cross_scale_eval import KEYS, TARGET_SPEC, macro_dict, threshold_for_spec_fast  # noqa: E402

GRID = [round(0.20 + 0.05 * i, 4) for i in range(21)]
KEY_METRICS = ("f1", "cl_dice")


def load_metrics_json(target_dir: Path, s: float) -> dict | None:
    p = target_dir / f"s_{s:.4f}" / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_rows(target_dir: Path, s: float, kind: str) -> dict[str, dict]:
    p = target_dir / f"s_{s:.4f}" / f"per_image_{kind}.csv"
    out = {}
    with open(p, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[r["image_id"]] = {k: float(r[k]) for k in KEYS}
            out[r["image_id"]]["subject"] = r["subject"]
    return out


def aggregate_rows(rows: dict[str, dict], target: str, unit: str) -> dict[str, np.ndarray]:
    """Return arrays of metric values aligned by sorted unit id."""
    if unit == "subject":
        subs = sorted({r["subject"] for r in rows.values()})
        vals = {k: [] for k in KEY_METRICS}
        for s in subs:
            for k in KEY_METRICS:
                vals[k].append(np.mean([r[k] for r in rows.values() if r["subject"] == s]))
        return {k: np.asarray(v, dtype=float) for k, v in vals.items()}
    ids = sorted(rows)
    return {k: np.asarray([rows[i][k] for i in ids], dtype=float) for k in KEY_METRICS}


def pair_stats(a: np.ndarray, b: np.ndarray) -> dict:
    st = paired_test(a, b)
    lo, hi = bootstrap_ci(a - b, n_boot=5000, alpha=0.05, seed=0)
    st["ci95_low"], st["ci95_high"] = round(lo, 5), round(hi, 5)
    for k in ("mean_a", "mean_b", "mean_diff"):
        st[k] = round(st[k], 5)
    st["p_value"] = round(st["p_value"], 6)
    st["effect_size"] = round(st["effect_size"], 4)
    return st


def compare_family(cand_rows_list: list[dict], ref_rows: dict, target: str, unit: str,
                   labels: list[str]) -> dict:
    ref_arr = aggregate_rows(ref_rows, target, unit)
    results = {}
    for metric in KEY_METRICS:
        tests, raw_p = [], []
        for cand_rows, label in zip(cand_rows_list, labels):
            c_arr = aggregate_rows(cand_rows, target, unit)[metric]
            st = pair_stats(c_arr, ref_arr[metric])
            tests.append(st)
            raw_p.append(st["p_value"])
        p_adj = holm_adjust(raw_p)
        for st, padj, lab in zip(tests, p_adj, labels):
            st["p_holm"] = round(float(padj), 6)
            st["significant_holm_0.05"] = bool(padj < 0.05)
            results[f"{lab}__{metric}"] = st
    return results


def plot_curve_svg(target: str, docs: list[dict], anchors: dict, out_path: Path) -> None:
    docs = sorted(docs, key=lambda d: d["s"])
    s_vals = [d["s"] for d in docs]
    panels = [("F1", "f1"), ("clDice", "cl_dice")]
    W, H = 980, 465
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;font-size:12px;fill:#222}.ax{stroke:#333;stroke-width:1} .grid{stroke:#e3e3e3;stroke-width:1}</style>',
        f'<text x="{W/2}" y="24" text-anchor="middle" font-size="15" font-weight="bold">{target} — L0 5-fold ensemble metric vs test scale s (native GT, prob resampled back)</text>',
    ]
    for pi, (title, key) in enumerate(panels):
        x0 = 70 + pi * 470
        y0, pw, ph = 60, 390, 290
        vals_t = [d["at_0.5"][key] for d in docs]
        vals_m = [d["matched_spec"][key] for d in docs]
        ymin = min(min(vals_t), min(vals_m)) - 0.015
        ymax = max(max(vals_t), max(vals_m)) + 0.015
        smin, smax = 0.15, 1.25

        def X(s):
            return x0 + (s - smin) / (smax - smin) * pw

        def Y(v):
            return y0 + ph - (v - ymin) / (ymax - ymin) * ph

        parts.append(f'<text x="{x0 + pw/2}" y="{y0 - 10}" text-anchor="middle" font-size="14" font-weight="bold">{title}</text>')
        for gv in np.linspace(round(ymin, 2), ymax, 5):
            y = Y(gv)
            parts.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}"/>')
            parts.append(f'<text x="{x0-6}" y="{y+4:.1f}" text-anchor="end">{gv:.3f}</text>')
        for sv in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2):
            x = X(sv)
            parts.append(f'<line class="grid" x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0+ph}"/>')
            parts.append(f'<text x="{x:.1f}" y="{y0+ph+18}" text-anchor="middle">{sv:.1f}</text>')
        parts.append(f'<line class="ax" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}"/>')
        parts.append(f'<line class="ax" x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}"/>')
        parts.append(f'<text x="{x0+pw/2}" y="{y0+ph+36}" text-anchor="middle">image scale s</text>')

        pts_t = " ".join(f"{X(s):.1f},{Y(v):.1f}" for s, v in zip(s_vals, vals_t))
        pts_m = " ".join(f"{X(s):.1f},{Y(v):.1f}" for s, v in zip(s_vals, vals_m))
        parts.append(f'<polyline points="{pts_m}" fill="none" stroke="#d9822b" stroke-width="1.8" stroke-dasharray="5,4"/>')
        parts.append(f'<polyline points="{pts_t}" fill="none" stroke="#1f6fb2" stroke-width="2.2"/>')

        # vertical reference lines
        refs = [(anchors["s_theta"], "#c0392b", f"sθ={anchors['s_theta']:.3f}", 16, "start"),
                (anchors["s_fov_diam"], "#27ae60", f"s_fov={anchors['s_fov_diam']:.3f}", 34, "start")]
        for sv, col, lab, yoff, anchor_mode in refs:
            x = X(sv)
            parts.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0+ph}" stroke="{col}" stroke-width="1.4" stroke-dasharray="3,3"/>')
            parts.append(f'<text x="{x+4:.1f}" y="{y0+yoff}" fill="{col}" font-size="11" text-anchor="{anchor_mode}">{lab}</text>')
        # highlight anchor point
        s_th = anchors["s_theta"]
        for d in docs:
            if abs(d["s"] - s_th) < 1e-4:
                for v, col in ((d["at_0.5"][key], "#1f6fb2"), (d["matched_spec"][key], "#d9822b")):
                    parts.append(f'<circle cx="{X(d["s"]):.1f}" cy="{Y(v):.1f}" r="5" fill="{col}" stroke="#c0392b" stroke-width="2"/>')

        ly = y0 + ph + 58
        parts.append(f'<line x1="{x0}" y1="{ly-4}" x2="{x0+24}" y2="{ly-4}" stroke="#1f6fb2" stroke-width="2.2"/>')
        parts.append(f'<text x="{x0+30}" y="{ly}">t = 0.5</text>')
        parts.append(f'<line x1="{x0+90}" y1="{ly-4}" x2="{x0+114}" y2="{ly-4}" stroke="#d9822b" stroke-width="1.8" stroke-dasharray="5,4"/>')
        parts.append(f'<text x="{x0+120}" y="{ly}">matched sp = 0.9728</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def analyse_p1(p1_root: Path) -> dict:
    audit = json.loads(Path("runs/p0_fov_audit/summary.json").read_text(encoding="utf-8"))
    report = {"datasets": {}}
    for target in ("STARE", "CHASEDB1"):
        tdir = p1_root / "L0" / target
        info = audit["angular_scale"][target]
        anchors = {
            "s_theta": round(float(info["s_align_official_basis"]), 4),
            "s_theta_optical": round(float(info["s_align_optical_basis"]), 4),
            "s_fov_diam": round(float(info["s_fov_diam_to_drive"]), 4),
        }
        s_th = anchors["s_theta"]
        # collect grid points
        grid_docs = [load_metrics_json(tdir, s) for s in GRID]
        if any(d is None for d in grid_docs):
            raise SystemExit(f"{target} curve incomplete")
        docs_all = []
        for s in sorted({d["s"] for d in grid_docs} | set(anchors.values()) | {1.0}):
            d = load_metrics_json(tdir, s)
            if d is not None:
                docs_all.append(d)
        # theta+-5 sensitivity docs from summary_scales labels
        extra = []
        import csv as _csv
        with open(tdir / "summary_scales.csv", encoding="utf-8") as fh:
            for r in _csv.DictReader(fh):
                # use corrected theta±5 points run with source ppd (buggy earlier points excluded explicitly)
                if "theta_sens_exact" in r["labels"]:
                    d = load_metrics_json(tdir, float(r["s"]))
                    if d is not None:
                        extra.append(d)

        # peak on 21-point uniform grid
        best_t05 = max(grid_docs, key=lambda d: (round(d["at_0.5"]["f1"], 6), -abs(d["s"] - s_th)))
        best_ms = max(grid_docs, key=lambda d: (round(d["matched_spec"]["f1"], 6), -abs(d["s"] - s_th)))
        s_star = best_t05["s"]
        s_star_m = best_ms["s"]
        d_th = next(d for d in docs_all if abs(d["s"] - s_th) < 1e-4)
        d_opt = next(d for d in docs_all if abs(d["s"] - anchors["s_theta_optical"]) < 1e-4)
        d_fov = next(d for d in docs_all if abs(d["s"] - anchors["s_fov_diam"]) < 1e-4)
        d_nat = next(d for d in docs_all if abs(d["s"] - 1.0) < 1e-4)

        unit_main = "subject" if target == "CHASEDB1" else "image"
        tests = {}
        for kind, mdir in (("t05", "per_image_t05"), ("mspec", "per_image_mspec")):
            rows_by_s = {s: load_rows(tdir, s, kind) for s in sorted({1.0, s_th, anchors["s_theta_optical"], anchors["s_fov_diam"], s_star, s_star_m})}
            res = compare_family(
                [rows_by_s[s_th], rows_by_s[anchors["s_theta_optical"]], rows_by_s[anchors["s_fov_diam"]]],
                rows_by_s[1.0], target, unit_main,
                [f"s_theta({s_th}) vs native", f"s_theta_opt vs native", f"s_fov({anchors['s_fov_diam']}) vs native"],
            )
            res_vs_fov = compare_family(
                [rows_by_s[s_th], rows_by_s[s_star]],
                rows_by_s[anchors["s_fov_diam"]], target, unit_main,
                [f"s_theta({s_th}) vs s_fov", f"best_grid_s({s_star}) vs s_fov"],
            )
            tests[f"{kind}_{unit_main}"] = {**res, **res_vs_fov}
        # CHASE also image-level for reference
        if target == "CHASEDB1":
            rows_s = {s: load_rows(tdir, s, "t05") for s in (1.0, s_th, anchors["s_fov_diam"])}
            tests["t05_image"] = compare_family([rows_s[s_th]], rows_s[1.0], target, "image", [f"s_theta vs native (image n=28)"])

        c1 = {
            "chase_f1_th_gt_native": None,  # filled globally below when both datasets present
            "s_theta_minus_native_f1_t05": round(d_th["at_0.5"]["f1"] - d_nat["at_0.5"]["f1"], 5),
            "s_theta_minus_native_cldice_t05": round(d_th["at_0.5"]["cl_dice"] - d_nat["at_0.5"]["cl_dice"], 5),
            "s_theta_minus_native_f1_mspec": round(d_th["matched_spec"]["f1"] - d_nat["matched_spec"]["f1"], 5),
            "s_theta_minus_native_cldice_mspec": round(d_th["matched_spec"]["cl_dice"] - d_nat["matched_spec"]["cl_dice"], 5),
            "s_theta_minus_sfov_f1_t05": round(d_th["at_0.5"]["f1"] - d_fov["at_0.5"]["f1"], 5),
            "s_theta_minus_sfov_cldice_t05": round(d_th["at_0.5"]["cl_dice"] - d_fov["at_0.5"]["cl_dice"], 5),
            "s_theta_minus_sfov_f1_mspec": round(d_th["matched_spec"]["f1"] - d_fov["matched_spec"]["f1"], 5),
            "s_theta_minus_sfov_cldice_mspec": round(d_th["matched_spec"]["cl_dice"] - d_fov["matched_spec"]["cl_dice"], 5),
        }
        tol = max(0.06, 0.25 * s_th)
        c2 = {
            "s_star_grid_t05": s_star, "f1_at_s_star_t05": best_t05["at_0.5"]["f1"], "f1_at_s_th_t05": d_th["at_0.5"]["f1"],
            "s_star_grid_mspec": s_star_m, "f1_at_s_star_mspec": best_ms["matched_spec"]["f1"], "f1_at_s_th_mspec": d_th["matched_spec"]["f1"],
            "tol_s": round(tol, 4),
            "peak_dev_t05": round(abs(s_star - s_th), 4),
            "pass_t05": bool(abs(s_star - s_th) <= tol or d_th["at_0.5"]["f1"] >= best_t05["at_0.5"]["f1"] - 0.01),
            "pass_mspec": bool(abs(s_star_m - s_th) <= tol or d_th["matched_spec"]["f1"] >= best_ms["matched_spec"]["f1"] - 0.01),
        }
        anchors_tab = {}
        for name, d in (("native(1.0)", d_nat), ("s_theta", d_th), ("s_theta_optical", d_opt),
                        ("s_fov_diam", d_fov), ("grid_best_t05", best_t05), ("grid_best_mspec", best_ms)):
            anchors_tab[f"{name}@s={d['s']:.4f}"] = {
                "t05": {k: round(d["at_0.5"][k], 5) for k in ("f1", "cl_dice", "auc_roc", "thin_recall", "sp")},
                "mspec": {k: round(d["matched_spec"][k], 5) for k in ("f1", "cl_dice", "thin_recall", "sp")},
                "mspec_t": round(d["mspec_threshold"], 4),
            }
        sens_tab = {f"s={d['s']:.4f}": {"f1_t05": round(d["at_0.5"]["f1"], 5), "f1_mspec": round(d["matched_spec"]["f1"], 5)}
                    for d in sorted(extra, key=lambda x: x["s"])}
        selfcheck = d_nat.get("selfcheck")
        report["datasets"][target] = {
            "anchors_s": anchors, "anchor_table": anchors_tab, "theta_pm5_sensitivity": sens_tab,
            "curve_points": [{"s": d["s"], "labels": d["labels"], "f1_t05": round(d["at_0.5"]["f1"], 5),
                              "cl_dice_t05": round(d["at_0.5"]["cl_dice"], 5), "thin_t05": round(d["at_0.5"]["thin_recall"], 5),
                              "auc_t05": round(d["at_0.5"]["auc_roc"], 5),
                              "f1_mspec": round(d["matched_spec"]["f1"], 5),
                              "cl_dice_mspec": round(d["matched_spec"]["cl_dice"], 5)} for d in docs_all],
            "c1_sub": c1, "c2_sub": c2, "paired_tests": tests, "selfcheck_s1": selfcheck,
        }
        plot_curve_svg(target, docs_all, anchors, p1_root / f"{target}_curve.svg")
    return report


def evaluate_c1_global(p1: dict) -> dict:
    ch = p1["datasets"]["CHASEDB1"]["c1_sub"]
    st = p1["datasets"]["STARE"]["c1_sub"]
    res = {}
    for mode, sfx in (("t05", "t05"), ("mspec", "mspec")):
        ch_f1_imp = ch[f"s_theta_minus_native_f1_{sfx}"] > 0
        ch_cd_imp = ch[f"s_theta_minus_native_cldice_{sfx}"] > 0
        ch_f1_vs_fov = ch[f"s_theta_minus_sfov_f1_{sfx}"]
        ch_cd_vs_fov = ch[f"s_theta_minus_sfov_cldice_{sfx}"]
        vs_fov_ok = ((ch_f1_vs_fov > 0 and ch_cd_vs_fov >= -0.005) or (ch_cd_vs_fov > 0 and ch_f1_vs_fov >= -0.005))
        st_ok = st[f"s_theta_minus_native_f1_{sfx}"] >= -0.02
        res[mode] = {
            "chase_f1_gt_native": ch_f1_imp, "chase_cldice_gt_native": ch_cd_imp,
            "chase_ok_vs_sfov": vs_fov_ok, "stare_drop_ok": st_ok,
            "pass": bool(ch_f1_imp and ch_cd_imp and vs_fov_ok and st_ok),
        }
    return res


def analyse_p2(p1: dict) -> dict:
    from cross_scale_eval import _row_one
    out = {}
    # in-domain OOF P2 vs L0
    l0_oof = np.load("runs/oof_probs_l0_maxpool.npz")
    p2_oof = np.load("runs/oof_probs_p2_scale_u03_16.npz")
    l0_ids = sorted(str(x) for x in l0_oof["image_ids"])

    def aligned(z):
        ids = [str(x) for x in z["image_ids"]]
        assert set(ids) == set(l0_ids) and len(ids) == len(l0_ids), "OOF image id sets mismatch"
        order = [ids.index(i) for i in l0_ids]
        return z["probs"][order].astype(np.float32), z["masks"][order], z["fovs"][order]

    oof_in = {}
    for tag, z in (("L0", l0_oof), ("P2", p2_oof)):
        probs, m, f = aligned(z)
        r05 = [_row_one(probs[i], m[i], f[i], 0.5, l0_ids[i], l0_ids[i]) for i in range(len(l0_ids))]
        tm = threshold_for_spec_fast(probs, m, f, 0.9728)
        rm = [_row_one(probs[i], m[i], f[i], tm, l0_ids[i], l0_ids[i]) for i in range(len(l0_ids))]
        oof_in[tag] = {"at_0.5": macro_dict(r05), "matched_spec": macro_dict(rm), "mspec_t": round(tm, 4),
                       "rows05": r05, "rows_m": rm}
    oof_cmp = {}
    for kind, k05 in (("t05", "rows05"), ("mspec", "rows_m")):
        l0map = {r["image_id"]: r for r in oof_in["L0"][k05]}
        p2map = {r["image_id"]: r for r in oof_in["P2"][k05]}
        for mname in KEY_METRICS:
            a = np.asarray([p2map[i][mname] for i in sorted(l0map)])
            b = np.asarray([l0map[i][mname] for i in sorted(l0map)])
            oof_cmp[f"{kind}_P2_minus_L0_{mname}"] = pair_stats(a, b)
    out["in_domain_oof"] = {
        "L0": {k: oof_in["L0"][k] for k in ("at_0.5", "matched_spec", "mspec_t")},
        "P2": {k: oof_in["P2"][k] for k in ("at_0.5", "matched_spec", "mspec_t")},
        "comparisons": oof_cmp,
    }

    # cross-domain ladder
    cross = {}
    s_th_map = {t: p1["datasets"][t]["anchors_s"]["s_theta"] for t in ("STARE", "CHASEDB1")}
    s_fov_map = {t: p1["datasets"][t]["anchors_s"]["s_fov_diam"] for t in ("STARE", "CHASEDB1")}
    for target in ("STARE", "CHASEDB1"):
        l0_dir = Path("runs/p1_scale/L0") / target
        p2_dir = Path("runs/p2_cross/P2") / target
        sth, sfov = s_th_map[target], s_fov_map[target]
        cell_dirs = {
            "B0_L0_native": (l0_dir, 1.0),
            "L0_at_s_theta": (l0_dir, sth),
            "L0_at_s_fov": (l0_dir, sfov),
            "B1_P2_native": (p2_dir, 1.0),
            "B2aug_P2_s_fov": (p2_dir, sfov),
            "B3_P2_s_theta": (p2_dir, sth),
        }
        cell_metrics = {}
        rows_cache = {}
        for name, (d, s) in cell_dirs.items():
            mj = load_metrics_json(d, s)
            if mj is None:
                raise SystemExit(f"missing P2 cross cell {target} {name} s={s}")
            cell_metrics[name] = {
                "s": s,
                "t05": {k: round(mj["at_0.5"][k], 5) for k in ("f1", "cl_dice", "auc_roc", "thin_recall", "sp")},
                "mspec": {k: round(mj["matched_spec"][k], 5) for k in ("f1", "cl_dice", "thin_recall", "sp")},
                "mspec_t": round(mj["mspec_threshold"], 4),
            }
            rows_cache[(name, "t05")] = load_rows(d, s, "t05")
            rows_cache[(name, "mspec")] = load_rows(d, s, "mspec")

        unit_main = "subject" if target == "CHASEDB1" else "image"
        tests = {}
        pairs = [
            ("B1_P2_native", "B0_L0_native"),
            ("B3_P2_s_theta", "B0_L0_native"),
            ("L0_at_s_theta", "B0_L0_native"),
            ("B3_P2_s_theta", "B1_P2_native"),
            ("L0_at_s_theta", "B1_P2_native"),
            ("B2aug_P2_s_fov", "B1_P2_native"),
        ]
        for kind in ("t05", "mspec"):
            for metric in KEY_METRICS:
                fam_p = []
                fam_st = []
                for cand, ref in pairs:
                    ca = aggregate_rows(rows_cache[(cand, kind)], target, unit_main)[metric]
                    ra = aggregate_rows(rows_cache[(ref, kind)], target, unit_main)[metric]
                    st = pair_stats(ca, ra)
                    fam_st.append(st)
                    fam_p.append(st["p_value"])
                padj = holm_adjust(fam_p)
                for st, pa, (cand, ref) in zip(fam_st, padj, pairs):
                    st["p_holm"] = round(float(pa), 6)
                    st["significant_holm_0.05"] = bool(pa < 0.05)
                    tests[f"{kind}__{cand}_vs_{ref}__{metric}"] = st
        cross[target] = {"cells": cell_metrics, "unit_main": unit_main, "paired_tests": tests}
    out["cross"] = cross

    # G1 gate C3
    c3 = {}
    for mode in ("t05", "mspec"):
        b1_ch = cross["CHASEDB1"]["cells"]["B1_P2_native"][mode]
        b3_ch = cross["CHASEDB1"]["cells"]["B3_P2_s_theta"][mode]
        b1_st = cross["STARE"]["cells"]["B1_P2_native"][mode]
        b3_st = cross["STARE"]["cells"]["B3_P2_s_theta"][mode]
        ch_d_f1 = round(b3_ch["f1"] - b1_ch["f1"], 5)
        ch_d_cd = round(b3_ch["cl_dice"] - b1_ch["cl_dice"], 5)
        c3[mode] = {
            "chase_B3_minus_B1_f1": ch_d_f1, "chase_B3_minus_B1_cldice": ch_d_cd,
            "stare_B3_minus_B1_f1": round(b3_st["f1"] - b1_st["f1"], 5),
            "stare_B3_minus_B1_cldice": round(b3_st["cl_dice"] - b1_st["cl_dice"], 5),
            "pass": bool(ch_d_f1 >= 0.01 or ch_d_cd >= 0.01),
        }
    out["c3"] = c3
    c1g = evaluate_c1_global(p1)
    out["c1_global"] = c1g
    out["g1_decision"] = {}
    for mode in ("t05", "mspec"):
        c1_ok = c1g[mode]["pass"]
        c2_ok = p1["datasets"]["CHASEDB1"]["c2_sub"][f"pass_{mode}"] or p1["datasets"]["STARE"]["c2_sub"][f"pass_{mode}"]
        c3_ok = c3[mode]["pass"]
        verdict = "GO" if (c1_ok and c2_ok and c3_ok) else ("CAUTION" if c1_ok else "RETHINK")
        out["g1_decision"][mode] = {"c1_ok": c1_ok, "c2_ok": c2_ok, "c3_ok": c3_ok, "verdict": verdict}
    return out


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["p1", "all"], default="all")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    p1 = analyse_p1(Path("runs/p1_scale"))
    doc = {"p1": p1, "c1_global_p1": evaluate_c1_global(p1)}
    if args.stage == "all":
        doc["p2_and_g1"] = analyse_p2(p1)
    out = Path(args.out) if args.out else Path("runs/p1_scale/p1_analysis.json" if args.stage == "p1" else "runs/g1_analysis.json")
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # concise human-readable summary
    for t in ("STARE", "CHASEDB1"):
        d = p1["datasets"][t]
        print(f"\n=== P1 {t} ===")
        print("anchors s:", d["anchors_s"], "| grid peak s*(t05)=", d["c2_sub"]["s_star_grid_t05"],
              "s*(mspec)=", d["c2_sub"]["s_star_grid_mspec"])
        for k, v in d["anchor_table"].items():
            print(f"  {k:28s} t05 F1={v['t05']['f1']:.4f} clD={v['t05']['cl_dice']:.4f} thin={v['t05']['thin_recall']:.4f} "
                  f"| ms F1={v['mspec']['f1']:.4f} clD={v['mspec']['cl_dice']:.4f} (t={v['mspec_t']})")
        print("theta+-5:", d["theta_pm5_sensitivity"])
        print("C2:", d["c2_sub"])
    print("\nC1 global:", json.dumps(doc["c1_global_p1"], ensure_ascii=False))
    if "p2_and_g1" in doc:
        g = doc["p2_and_g1"]
        print("\n=== P2 OOF ===")
        print("L0:", g["in_domain_oof"]["L0"]["at_0.5"], g["in_domain_oof"]["L0"]["matched_spec"])
        print("P2:", g["in_domain_oof"]["P2"]["at_0.5"], g["in_domain_oof"]["P2"]["matched_spec"])
        for t in ("STARE", "CHASEDB1"):
            print(f"\n=== Ladder {t} ===")
            for name, c in g["cross"][t]["cells"].items():
                print(f"  {name:18s} t05 F1={c['t05']['f1']:.4f} clD={c['t05']['cl_dice']:.4f} | "
                      f"ms F1={c['mspec']['f1']:.4f} clD={c['mspec']['cl_dice']:.4f}")
        print("C3:", json.dumps(g["c3"], ensure_ascii=False))
        print("G1 decision:", json.dumps(g["g1_decision"], ensure_ascii=False))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
