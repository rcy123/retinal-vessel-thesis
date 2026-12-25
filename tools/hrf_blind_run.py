"""One-shot pre-registered HRF blind evaluation (and --smoke rehearsal on non-blind data).

Strict separation enforced by code structure:
  1. Compute geometry s_theta_i and k_i purely from RGB optical circle fits + audited P0 FOV PNGs (NO GT read).
  2. Run all model inference ensembles and R1 calibration (NO GT read).
  3. ONLY AFTER all 9 arm probability maps are in memory, load GT and compute all metrics & pre-registered tests.
  4. Write & verify all CSV/JSON/NPZ/PNG outputs.
  5. Finally (and ONLY if not --smoke), append ONE blind-batch record to evaluation_ledger.jsonl and mark
     registry.json HRF as probed/exploratory, so no second blind run can ever be executed.

Implements PRE_REGISTRATION_PLAN_B.md §5 plus the dedicated HRF blind pre-registration file committed before use.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from udgw.data import load_fov, load_mask, load_rgb  # noqa: E402
from udgw.fov import estimate_fov, fit_circle_interior  # noqa: E402
from udgw.metrics import evaluate_image, vessel_caliber  # noqa: E402
from udgw.protocol import BlindReuseError, EvaluationLedger, RoleRegistry  # noqa: E402
from udgw.stats import bootstrap_ci, holm_adjust, paired_test  # noqa: E402
from udgw.infer import sliding_window_predict  # noqa: E402
from udgw.data import apply_preprocessor, discover  # noqa: E402
from udgw.train import load_checkpoint  # noqa: E402
from udgw.models import build_model  # noqa: E402
from udgw.config import RunConfig  # noqa: E402
from cross_scale_eval import TARGET_SPEC, resize_for_scale, threshold_for_spec_fast  # noqa: E402
from module_b_calibration import calibrate_map, load_source_ref_quantiles  # noqa: E402
from planb_metrics_figures import grid_canvas, overlay_tile, pick_zoom_window  # noqa: E402
from planb_supp_12 import load_fold_models  # noqa: E402

TABLE_KEYS = ["f1", "cl_dice", "se", "sp", "auc_roc", "auc_pr", "hd95",
              "thin_recall", "thin_dice", "mid_recall", "mid_dice", "thick_recall", "thick_dice"]

ARM_ORDER = [
    "H-L0-NATIVE", "H-B1-NATIVE", "H-L0-S_TH", "H-B3",
    "H-Mstar-K", "H-Mstar-S_TH", "H-Mstar-K-R1", "H-Mstar-S_TH-R1", "H-Mstar-K1",
]


def _eval_metrics_worker(args):
    p, gt, fov, t, k_eq = args
    r = evaluate_image(np.asarray(p, dtype=np.float64), gt, fov, float(t))
    r2 = evaluate_image(np.asarray(p, dtype=np.float64), gt, fov, float(t),
                        thin_max=3.0 * k_eq, mid_max=6.0 * k_eq)
    out = {k: float(r[k]) for k in TABLE_KEYS}
    out["thin_eq_recall"] = float(r2["thin_recall"])
    out["thin_eq_dice"] = float(r2["thin_dice"])
    return out


def compute_rows(probs, masks, fovs, ids, subjs, k_eq, t, pool) -> list[dict]:
    tasks = [(probs[i], masks[i], fovs[i], t, k_eq) for i in range(len(ids))]
    vals = list(pool.map(_eval_metrics_worker, tasks, chunksize=1))
    for v, sid, sub in zip(vals, ids, subjs):
        v["image_id"], v["subject"] = sid, sub
    return vals


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image_id", "subject"] + TABLE_KEYS + ["thin_eq_recall", "thin_eq_dice"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def macro_rows(rows: list[dict]) -> dict:
    keys = TABLE_KEYS + ["thin_eq_recall", "thin_eq_dice"]
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r[k] is not None and np.isfinite(r[k])]
        out[k] = float(np.mean(vals)) if vals else None
    return out


def unit_vec(rows: list[dict], metric: str, unit: str) -> np.ndarray:
    if unit == "subject":
        subs = sorted({r["subject"] for r in rows})
        return np.array([np.mean([r[metric] for r in rows if r["subject"] == s]) for s in subs], dtype=np.float64)
    d = {r["image_id"]: r[metric] for r in rows}
    return np.array([d[k] for k in sorted(d)], dtype=np.float64)


def run_holm_family(rows_by_arm: dict[str, list[dict]], comps: list[tuple[str, str, str]],
                    unit: str, mode: str) -> dict:
    out = {}
    for met in ("f1", "cl_dice"):
        ps, items = [], []
        for label, ca, cb in comps:
            a = unit_vec(rows_by_arm[ca], met, unit)
            b = unit_vec(rows_by_arm[cb], met, unit)
            st = paired_test(a, b)
            lo, hi = bootstrap_ci(a - b, n_boot=5000, alpha=0.05, seed=0)
            items.append((label, {"mean_diff": float((a - b).mean()), "ci95": [float(lo), float(hi)],
                                  "p": float(st["p_value"]), "r": float(st["effect_size"]),
                                  "mean_a": float(a.mean()), "mean_b": float(b.mean()),
                                  "n": int(len(a)), "mode": mode, "metric": met}))
            ps.append(float(st["p_value"]))
        for (label, e), ph in zip(items, holm_adjust(ps)):
            e["p_holm"] = float(ph)
            e["sig_holm_0p05"] = bool(ph < 0.05)
            out[f"{met}:{label}"] = e
    return out


def infer_ensemble(models, states, cfg, rgbs, s_list, k_list, device: str) -> np.ndarray:
    """Per-image predict across all folds and average (back-resize probs to native if s != 1)."""
    n = len(rgbs)
    h0, w0 = rgbs[0].shape[:2]
    ens = np.zeros((n, h0, w0), dtype=np.float32)
    for i, rgb in enumerate(rgbs):
        s = float(s_list[i]) if isinstance(s_list, (list, tuple, np.ndarray)) else float(s_list)
        kv = float(k_list[i]) if k_list is not None else None
        acc = np.zeros((h0, w0), dtype=np.float64)
        for m, st in zip(models, states):
            rgb_s = resize_for_scale(rgb, s) if abs(s - 1.0) > 1e-12 else rgb
            im_s = apply_preprocessor(rgb_s, st)
            p = sliding_window_predict(m, im_s, patch_size=cfg.infer.patch_size, stride=cfg.infer.stride,
                                       device=device, batch_size=48, amp=False, k_value=kv)
            if abs(s - 1.0) > 1e-12:
                p = __import__("cv2").resize(p, (w0, h0), interpolation=__import__("cv2").INTER_LINEAR)
            acc += np.asarray(p, dtype=np.float64)
        ens[i] = (acc / float(len(models))).astype(np.float32)
    return ens


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mstar-dir", required=True)
    ap.add_argument("--mstar-tag", required=True)
    ap.add_argument("--l0-dir", default="runs/s2a_l0_maxpool")
    ap.add_argument("--b1-dir", default="runs/p2_scale_u03_16")
    ap.add_argument("--target", default="HRF")
    ap.add_argument("--data-root", required=True, help="Root dir containing <target>/ (and DRIVE/ for rho_ref)")
    ap.add_argument("--drive-data-root", default=None, help="Root containing DRIVE/ (defaults to --data-root)")
    ap.add_argument("--fov-dir", default=None, help="Dir of audited FOV PNGs named <sid with _>_fov.png (for HRF)")
    ap.add_argument("--theta-target", type=float, default=60.0)
    ap.add_argument("--protocol-dir", default=None, help="Dir with registry.json and evaluation_ledger.jsonl (real HRF)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true", help="Rehearsal on non-blind data: never touches ledger/registry")
    ap.add_argument("--smoke-max-images", type=int, default=4)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--pr-commit", default=None, help="Git commit hash of frozen PRE_REGISTRATION_HRF_BLIND.md")
    args = ap.parse_args()

    if args.smoke and args.target == "HRF":
        raise SystemExit("Refusing --smoke on HRF: smoke must use non-blind data (e.g. CHASEDB1)")

    from concurrent.futures import ProcessPoolExecutor

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    proto_dir = Path(args.protocol_dir) if args.protocol_dir else None
    if not args.smoke:
        if proto_dir is None:
            raise SystemExit("Real blind run requires --protocol-dir")
        reg = RoleRegistry.load(proto_dir / "registry.json")
        if reg.role(args.target) != "blind":
            raise SystemExit(f"Registry role for {args.target} is not 'blind' — refusing blind run")
        ledger = EvaluationLedger(proto_dir / "evaluation_ledger.jsonl")
        if ledger.has_blind(args.target):
            raise BlindReuseError(f"{args.target} has already been used as blind: refusing second evaluation")

    t_start = datetime.datetime.now()
    data_root = Path(args.data_root)
    drive_root = Path(args.drive_data_root) if args.drive_data_root else data_root

    # ---- Step 0: Exact reference rho_ref from DRIVE optical circle (all 40 images as in P0 audit) ----
    dr_index = discover(drive_root, "DRIVE")
    dr_ds = [2.0 * fit_circle_interior(load_rgb(dr_index.get(sid).image))[2] for sid in dr_index.ids()]
    D_opt_DRIVE = float(np.mean(dr_ds))
    rho_ref = D_opt_DRIVE / 45.0
    if abs(round(D_opt_DRIVE, 2) - 535.38) > 0.02:
        raise RuntimeError(f"DRIVE optical diameter {D_opt_DRIVE} inconsistent with P0 audit 535.38")

    # ---- Load frozen fold models ----
    cfg_l0, l0_m, l0_st, l0_info = load_fold_models(Path(args.l0_dir), args.device)
    cfg_b1, b1_m, b1_st, b1_info = load_fold_models(Path(args.b1_dir), args.device)
    cfg_ms, ms_m, ms_st, ms_info = load_fold_models(Path(args.mstar_dir), args.device)

    # ---- Step 1: Geometry & FOV masks from RGB / pre-audited PNGs ONLY (NO GT read) ----
    t_index = discover(data_root, args.target)
    all_ids = sorted(t_index.ids())
    ids = all_ids[: args.smoke_max_images] if args.smoke else all_ids
    subjs = [t_index.get(sid).subject for sid in ids]
    rgbs = [load_rgb(t_index.get(sid).image) for sid in ids]
    h0, w0 = rgbs[0].shape[:2]
    assert all(r.shape[:2] == (h0, w0) for r in rgbs), "mixed target native shapes"

    fov_dir = Path(args.fov_dir) if args.fov_dir else None
    if fov_dir is None:
        # smoke convenience: create deterministic FOV PNGs from RGB geometry and load them via exact same path
        fov_dir = out_dir / "_smoke_fov_pngs"
        fov_dir.mkdir(parents=True, exist_ok=True)
        for sid, rgb in zip(ids, rgbs):
            fp = fov_dir / f"{sid.replace('/', '_')}_fov.png"
            if not fp.exists():
                Image.fromarray(estimate_fov(rgb).astype(np.uint8) * 255, mode="L").save(fp)

    fovs, d_opt_list = [], []
    ious_est = []
    for sid, rgb in zip(ids, rgbs):
        fp = fov_dir / f"{sid.replace('/', '_')}_fov.png"
        if not fp.exists():
            raise FileNotFoundError(f"Missing pre-audited FOV mask: {fp}")
        f = np.asarray(Image.open(fp).convert("L")) > 0
        assert f.shape == (h0, w0), f"FOV shape mismatch {fp}"
        if args.target == "HRF":
            est = estimate_fov(rgb)
            iou = np.count_nonzero(f & est) / max(1, np.count_nonzero(f | est))
            ious_est.append(iou)
            if iou < 0.99:
                raise RuntimeError(f"FOV PNG mismatches RGB geometry on {sid}: IoU={iou}")
        fovs.append(f)
        _, _, r_fit = fit_circle_interior(rgb)
        d_opt_list.append(2.0 * r_fit)
    fovs = np.stack(fovs)

    rho_tgt = np.array([d / args.theta_target for d in d_opt_list], dtype=np.float64)
    k_list = (rho_tgt / rho_ref).tolist()       # k_HRF,i
    s_list = (rho_ref / rho_tgt).tolist()       # s_theta,i = 1/k_HRF,i
    k_eq_const = float(np.mean(k_list))

    manifest = {
        "smoke": bool(args.smoke), "target": args.target, "mstar_tag": args.mstar_tag, "mstar_dir": str(args.mstar_dir),
        "n_images": len(ids), "theta_target_deg": args.theta_target,
        "D_opt_DRIVE_exact": D_opt_DRIVE, "rho_ref_drive_optical_px_per_deg": rho_ref,
        "D_opt_target_mean_px": float(np.mean(d_opt_list)), "D_opt_target_min_max": [float(min(d_opt_list)), float(max(d_opt_list))],
        "k_phys_mean_min_max": [float(np.mean(k_list)), float(min(k_list)), float(max(k_list))],
        "s_theta_mean_min_max": [float(np.mean(s_list)), float(min(s_list)), float(max(s_list))],
        "k_eq_const_for_thin_eq": k_eq_const,
        "fov_png_dir": str(fov_dir),
        "fov_iou_vs_reestimated_min_mean": [float(min(ious_est)), float(np.mean(ious_est))] if ious_est else None,
        "checkpoints": {"L0": l0_info, "B1(P2)": b1_info, "Mstar": ms_info},
        "start_time": t_start.isoformat(), "pr_commit": args.pr_commit,
    }
    (out_dir / "manifest_before_gt_read.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("GEOMETRY & MODELS READY (GT NOT YET READ): k mean=", round(float(np.mean(k_list)), 4),
          "s_theta mean=", round(float(np.mean(s_list)), 4), flush=True)

    # ---- Step 2: Inference ensembles & R1 calibration (STILL NO GT read) ----
    ones_s = [1.0] * len(rgbs)
    ones_k = [1.0] * len(rgbs)
    base_probs = {}
    print("Inferring 7 base ensemble conditions...", flush=True)
    base_probs["P_L0_nat"] = infer_ensemble(l0_m, l0_st, cfg_l0, rgbs, ones_s, None, args.device)
    print("  P_L0_nat done", flush=True)
    base_probs["P_B1_nat"] = infer_ensemble(b1_m, b1_st, cfg_b1, rgbs, ones_s, None, args.device)
    print("  P_B1_nat done", flush=True)
    base_probs["P_L0_sth"] = infer_ensemble(l0_m, l0_st, cfg_l0, rgbs, s_list, None, args.device)
    print("  P_L0_sth done", flush=True)
    base_probs["P_B3"] = infer_ensemble(b1_m, b1_st, cfg_b1, rgbs, s_list, None, args.device)
    print("  P_B3 done", flush=True)
    base_probs["P_MS_K"] = infer_ensemble(ms_m, ms_st, cfg_ms, rgbs, ones_s, k_list, args.device)
    print("  P_MS_K done", flush=True)
    base_probs["P_MS_K1"] = infer_ensemble(ms_m, ms_st, cfg_ms, rgbs, ones_s, ones_k, args.device)
    print("  P_MS_K1 done", flush=True)
    base_probs["P_MS_sth"] = infer_ensemble(ms_m, ms_st, cfg_ms, rgbs, s_list, [s * k for s, k in zip(s_list, k_list)], args.device)
    print("  P_MS_sth done (all inference complete before GT read)", flush=True)

    # Self-reference Q_ref from M_star's OWN source-domain validation folds
    ms_qref = load_source_ref_quantiles(Path(args.mstar_dir), [0.5, 0.95, 0.98])
    print("M_star self-reference quantiles:", ms_qref, flush=True)

    arm_probs = {
        "H-L0-NATIVE": base_probs["P_L0_nat"],
        "H-B1-NATIVE": base_probs["P_B1_nat"],
        "H-L0-S_TH": base_probs["P_L0_sth"],
        "H-B3": base_probs["P_B3"],
        "H-Mstar-K": base_probs["P_MS_K"],
        "H-Mstar-S_TH": base_probs["P_MS_sth"],
        "H-Mstar-K1": base_probs["P_MS_K1"],
    }
    # R1 applied per arm ensemble probability map inside FOV
    r1_k = np.empty_like(base_probs["P_MS_K"])
    r1_sth = np.empty_like(base_probs["P_MS_sth"])
    for i in range(len(rgbs)):
        f = fovs[i].astype(bool)
        r1_k[i] = calibrate_map(base_probs["P_MS_K"][i], f, ms_qref, "R1")[0]
        r1_sth[i] = calibrate_map(base_probs["P_MS_sth"][i], f, ms_qref, "R1")[0]
    arm_probs["H-Mstar-K-R1"] = r1_k
    arm_probs["H-Mstar-S_TH-R1"] = r1_sth
    assert set(arm_probs.keys()) == set(ARM_ORDER) and len(arm_probs) == 9

    # ---- Step 3: GT read for the FIRST time -> compute all metrics & tests ----
    masks = np.stack([load_mask(t_index.get(sid).mask) for sid in ids])
    unit = "subject" if args.target == "CHASEDB1" else "image"
    if args.smoke:
        unit = "image"

    subgroups = {}
    if args.target == "HRF":
        for grp in ("healthy", "glaucoma", "diabetic_retinopathy"):
            subgroups[grp] = [i for i, sid in enumerate(ids) if sid.startswith(grp + "/")]
    else:
        subgroups["all"] = list(range(len(ids)))

    from concurrent.futures import ProcessPoolExecutor
    rows_store = {mode: {} for mode in ("t05", "mspec")}
    macro_store = {mode: {} for mode in ("t05", "mspec")}
    tm_map = {}
    probs_dir = out_dir / "probs_float16"
    probs_dir.mkdir(exist_ok=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for arm in ARM_ORDER:
            p = arm_probs[arm]
            r05 = compute_rows(p, masks, fovs, ids, subjs, k_eq_const, 0.5, pool)
            tm = threshold_for_spec_fast(p, masks, fovs, TARGET_SPEC)
            rms = compute_rows(p, masks, fovs, ids, subjs, k_eq_const, tm, pool)
            rows_store["t05"][arm] = r05
            rows_store["mspec"][arm] = rms
            macro_store["t05"][arm] = macro_rows(r05)
            macro_store["mspec"][arm] = macro_rows(rms)
            tm_map[arm] = float(tm)
            write_csv(r05, out_dir / f"{arm}_per_image_t05.csv")
            write_csv(rms, out_dir / f"{arm}_per_image_mspec.csv")
            np.savez_compressed(probs_dir / f"{arm}_ens.npz", probs=p.astype(np.float16),
                                masks=masks, fovs=fovs, image_ids=np.array(ids))
            print(f"[{args.target} {arm}] t05 F1={macro_store['t05'][arm]['f1']:.4f} clD={macro_store['t05'][arm]['cl_dice']:.4f} | "
                  f"ms F1={macro_store['mspec'][arm]['f1']:.4f} clD={macro_store['mspec'][arm]['cl_dice']:.4f}", flush=True)

        comps_a = [
            ("A1_L0sth_minus_L0nat", "H-L0-S_TH", "H-L0-NATIVE"),
            ("A2_B3_minus_B1nat", "H-B3", "H-B1-NATIVE"),
            ("A3_L0sth_minus_B1nat", "H-L0-S_TH", "H-B1-NATIVE"),
            ("A4_B3_minus_L0sth", "H-B3", "H-L0-S_TH"),
        ]
        comps_b = [
            ("B1_MstarK_minus_MstarK1", "H-Mstar-K", "H-Mstar-K1"),
            ("B2_MstarK_minus_B1nat", "H-Mstar-K", "H-B1-NATIVE"),
        ]
        fam_main = {
            "Family_A_t05_primary": run_holm_family(rows_store["t05"], comps_a, unit, "t05"),
            "Family_A_mspec_ref": run_holm_family(rows_store["mspec"], comps_a, unit, "mspec"),
            "Family_B_t05_primary": run_holm_family(rows_store["t05"], comps_b, unit, "t05"),
            "Family_B_mspec_ref": run_holm_family(rows_store["mspec"], comps_b, unit, "mspec"),
        }

        subgroup_results = {}
        for gname, idxs in subgroups.items():
            g_ids = [ids[i] for i in idxs]
            g_subjs = [subjs[i] for i in idxs]
            g_masks, g_fovs = masks[idxs], fovs[idxs]
            r_t05, r_ms, m_t05, m_ms = {}, {}, {}, {}
            for arm in ARM_ORDER:
                p_sub = arm_probs[arm][idxs]
                rt = compute_rows(p_sub, g_masks, g_fovs, g_ids, g_subjs, k_eq_const, 0.5, pool)
                rm = compute_rows(p_sub, g_masks, g_fovs, g_ids, g_subjs, k_eq_const, tm_map[arm], pool)
                r_t05[arm], r_ms[arm] = rt, rm
                m_t05[arm], m_ms[arm] = macro_rows(rt), macro_rows(rm)
            subgroup_results[gname] = {
                "n_images": len(g_ids), "unit": unit, "macro_t05": m_t05, "macro_mspec": m_ms,
                "tests_t05_secondary": {
                    "Family_A": run_holm_family(r_t05, comps_a, unit, "t05"),
                    "Family_B": run_holm_family(r_t05, comps_b, unit, "t05"),
                },
            }

    # ---- Step 4: Save summary JSON and render post-blind overlays (PIL) ----
    import subprocess as _sp
    git_sha = _sp.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    summary_doc = {
        "manifest": manifest, "mstar_qref_self_ref": ms_qref, "t_m_per_arm": tm_map,
        "unit": unit, "macro_t05": macro_store["t05"], "macro_mspec": macro_store["mspec"],
        "confirmatory_tests": fam_main, "subgroup_secondary": subgroup_results,
        "git_commit_at_run": git_sha,
        "end_time": datetime.datetime.now().isoformat(),
    }
    (out_dir / "hrf_blind_summary.json").write_text(json.dumps(summary_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render overlay figure (t=0.5 primary endpoint) on HRF (or smoke subset)
    fig_cols = ["H-L0-NATIVE", "H-B1-NATIVE", "H-L0-S_TH", "H-Mstar-K", "H-Mstar-S_TH-R1"]
    r05_by = {arm: {r["image_id"]: r for r in rows_store["t05"][arm]} for arm in ARM_ORDER}
    base_order = sorted(ids, key=lambda sid: r05_by["H-Mstar-S_TH-R1"][sid]["f1"] - r05_by["H-L0-NATIVE"][sid]["f1"])
    fail_order = sorted(ids, key=lambda sid: r05_by["H-Mstar-S_TH-R1"][sid]["cl_dice"] - r05_by["H-L0-NATIVE"][sid]["cl_dice"])
    if args.smoke:
        picks = [(ids[0], "smoke img0"), (ids[-1], "smoke last")]
    else:
        n = len(ids)
        picks = [
            (base_order[int(round(0.25 * (n - 1)))], "P25 benefit"),
            (base_order[int(round(0.50 * (n - 1)))], "Median benefit"),
            (base_order[int(round(0.75 * (n - 1)))], "P75 benefit"),
            (fail_order[0], "Failure case 1"),
            (fail_order[1], "Failure case 2"),
        ]
    tiles = []
    for sid, tag in picks:
        i_idx = ids.index(sid)
        gt, f = masks[i_idx], fovs[i_idx]
        rgb = rgbs[i_idx]
        tiles.append(overlay_tile(rgb, np.zeros_like(gt), gt, f, 0.0, 0.0, f"{args.target} {sid} | 1.GT ({tag})", is_gt_panel=True))
        for ci, arm in enumerate(fig_cols):
            pb = arm_probs[arm][i_idx] >= 0.5
            tiles.append(overlay_tile(rgb, pb, gt, f, r05_by[arm][sid]["f1"], 0.5, f"{ci+2}.{arm} (t=0.5)"))
    fig_png = out_dir / f"{args.target}_blind_overlay_t05.png"
    grid_canvas(tiles, 6).save(fig_png)

    # ---- Step 5: Commit ledger atomically AFTER all outputs verified ----
    verify_files = [out_dir / "hrf_blind_summary.json", fig_png] + [out_dir / f"{a}_per_image_t05.csv" for a in ARM_ORDER] + [
        probs_dir / f"{a}_ens.npz" for a in ARM_ORDER
    ]
    for vf in verify_files:
        if not vf.exists() or vf.stat().st_size == 0:
            raise RuntimeError(f"Output verification failed for {vf}")

    if not args.smoke:
        entry = {
            "dataset": args.target, "target_dataset": args.target, "role": "blind", "split": "test",
            "batch_id": f"HRF_BLIND_{t_start.strftime('%Y%m%d_%H%M%S')}",
            "n_arms": len(ARM_ORDER), "arm_names": ARM_ORDER, "n_images": len(ids),
            "mstar_tag": args.mstar_tag, "mstar_dir": str(args.mstar_dir),
            "git_commit": git_sha,
            "pre_registration_file": "PRE_REGISTRATION_HRF_BLIND.md",
            "pre_registration_commit": manifest.get("pr_commit"),
            "out_dir": str(out_dir), "summary_json": str(out_dir / "hrf_blind_summary.json"),
            "note": "Single pre-registered blind batch of all 9 frozen arms; no prior HRF model evaluation.",
        }
        ledger.append(entry)
        reg.data["datasets"]["HRF"] = {
            "role": "exploratory", "status": "probed", "recorded_at": datetime.date.today().isoformat(),
            "reason": f"Consumed as pre-registered one-shot blind test ({entry['batch_id']}); all subsequent evaluations are exploratory.",
        }
        reg.save(proto_dir / "registry.json")
        (out_dir / "BLIND_BATCH_COMPLETE.json").write_text(json.dumps({
            "batch_id": entry["batch_id"], "ledger_record": entry, "completed_at": datetime.datetime.now().isoformat(),
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print("BLIND LEDGER WRITTEN AND REGISTRY MARKED PROBED. Batch:", entry["batch_id"], flush=True)
    else:
        (out_dir / "SMOKE_REHEARSAL_OK.json").write_text(json.dumps({
            "ok": True, "note": "End-to-end smoke rehearsal completed; ledger and registry untouched.",
            "time": datetime.datetime.now().isoformat(),
        }, indent=2), encoding="utf-8")
        print("SMOKE REHEARSAL OK (ledger/registry untouched).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
