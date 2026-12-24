"""Unified Module B evaluation strictly following PRE_REGISTRATION_MODULE_B.md.

Covers every saved ensemble probability condition for L0, P2, and M1 (no cherry-picking),
both reference modes:
  - shared_L0_ref: Q_ref from L0 source-val folds (literal pre-registration §1)
  - self_ref:      Q_ref from the evaluated model's own source-val folds (supplement)
Rules: uncal, R1(q1=0.5), R2(q1=0.5,q2=0.95), R2b(q1=0.5,q2=0.98), fixed threshold t=0.5.
Family for Holm: 3 rules vs uncal per metric (f1, cl_dice), alpha=0.05.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from udgw.metrics import evaluate_image  # noqa: E402
from udgw.stats import bootstrap_ci, holm_adjust, paired_test  # noqa: E402
from module_b_calibration import logit, sigmoid, calibrate_map, load_source_ref_quantiles  # noqa: E402

KEYS = ("f1", "cl_dice", "thin_recall", "se", "sp", "auc_roc", "auc_pr")


def _eval_one(task):
    p, m, f, rule, ref = task
    if rule == "uncal":
        mp = p
    else:
        mp, _ = calibrate_map(p, f, ref, rule)
    r = evaluate_image(mp, m, f, 0.5)
    return {k: float(r[k]) for k in KEYS}


def subject_or_image_vec(rows: list[dict], metric: str, unit: str) -> np.ndarray:
    if unit == "subject":
        subs = sorted({x["subject"] for x in rows})
        return np.array([np.mean([x[metric] for x in rows if x["subject"] == s]) for s in subs], dtype=np.float64)
    return np.array([x[metric] for x in sorted(rows, key=lambda x: x["image_id"])], dtype=np.float64)


def eval_condition(probs, masks, fovs, sids, subjs, ref, unit, pool) -> dict:
    rules = ("uncal", "R1", "R2", "R2b")
    rowsets = {}
    auc_max_dev = 0.0
    for r in rules:
        tasks = [(probs[i], masks[i], fovs[i], r, ref) for i in range(len(sids))]
        vals = list(pool.map(_eval_one, tasks))
        for v, sid, sub in zip(vals, sids, subjs):
            v["image_id"], v["subject"] = sid, sub
        rowsets[r] = vals
    for r in ("R1", "R2", "R2b"):
        for a, b in zip(rowsets[r], rowsets["uncal"]):
            auc_max_dev = max(auc_max_dev, abs(a["auc_roc"] - b["auc_roc"]))
    macro = {r: {k: float(np.mean([x[k] for x in rowsets[r]])) for k in KEYS} for r in rules}
    tests = {}
    for metric in ("f1", "cl_dice"):
        b = subject_or_image_vec(rowsets["uncal"], metric, unit)
        ps, sts = [], []
        for r in ("R1", "R2", "R2b"):
            a = subject_or_image_vec(rowsets[r], metric, unit)
            st = paired_test(a, b)
            lo, hi = bootstrap_ci(a - b, n_boot=5000, alpha=0.05, seed=0)
            sts.append({"mean_diff": float(np.mean(a - b)), "ci95": [float(lo), float(hi)],
                        "p": float(st["p_value"]), "r": float(st["effect_size"])})
            ps.append(float(st["p_value"]))
        for r, s, ph in zip(("R1", "R2", "R2b"), sts, holm_adjust(ps)):
            s["p_holm"] = float(ph)
            tests[f"{metric}:{r}_vs_uncal"] = s
    return {"macro_t05": macro, "unit": unit, "tests": tests, "auc_max_abs_dev": auc_max_dev}


def main() -> None:
    audit = json.loads((ROOT / "runs/p0_fov_audit/summary.json").read_text(encoding="utf-8"))
    refs_L0 = load_source_ref_quantiles(ROOT / "runs/s2a_l0_maxpool", [0.5, 0.95, 0.98])
    refs_P2 = load_source_ref_quantiles(ROOT / "runs/p2_scale_u03_16", [0.5, 0.95, 0.98])
    refs_M1 = load_source_ref_quantiles(ROOT / "runs/m1_phys_x1", [0.5, 0.95, 0.98])

    models = {
        "L0": {"root": ROOT / "runs/s2a_l0_maxpool", "q_ref": refs_L0},
        "P2": {"root": ROOT / "runs/p2_scale_u03_16", "q_ref": refs_P2},
        "M1": {"root": ROOT / "runs/m1_phys_x1", "q_ref": refs_M1},
    }

    jobs = []  # (model, target, cond_label, npz_path)
    for target in ("STARE", "CHASEDB1"):
        s_th = round(float(audit["angular_scale"][target]["s_align_official_basis"]), 4)
        s_fov = round(float(audit["angular_scale"][target]["s_fov_diam_to_drive"]), 4)
        for mname in ("L0", "P2"):
            if mname == "L0":
                base = ROOT / "runs/p1_scale/L0" / target
                if not (base / "s_1.0000" / "probs_ens.npz").exists():
                    base = ROOT / "runs/l0_server_check/L0" / target
            else:
                base = ROOT / "runs/p2_cross/P2" / target
            for tag, s in (("native(s=1)", 1.0), ("s_fov", s_fov), ("s_theta", s_th)):
                jobs.append((mname, target, f"{tag}@s={s:.4f}", base / f"s_{s:.4f}" / "probs_ens.npz"))
        for cond in ("M1-T1", "M1-T2", "M1-T3", "M1-T4a"):
            jobs.append(("M1", target, cond, ROOT / "runs/m1_k_eval/M1" / target / cond / "probs_ens.npz"))

    out = {"q_ref_shared_L0": refs_L0, "q_ref_self": {m: models[m]["q_ref"] for m in models}, "results": {}}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("MB_WORKERS", "10"))) as pool:
        for mname, target, label, npz_path in jobs:
            if not npz_path.exists():
                print(f"MISSING {npz_path}", flush=True)
                continue
            z = np.load(npz_path)
            probs = z["probs"].astype(np.float64)
            masks, fovs = z["masks"], z["fovs"]
            sids, subjs = [str(x) for x in z["image_ids"]], [str(x) for x in z["subjects"]]
            unit = "subject" if target == "CHASEDB1" else "image"
            refs_to_run = [("shared_L0_ref", refs_L0)] if mname == "L0" else [
                ("shared_L0_ref", refs_L0), ("self_ref", models[mname]["q_ref"])
            ]
            for rmode, ref in refs_to_run:
                key = f"{mname}|{target}|{label}|{rmode}"
                res = eval_condition(probs, masks, fovs, sids, subjs, ref, unit, pool)
                out["results"][key] = res
                print(f"DONE {key} uncal F1={res['macro_t05']['uncal']['f1']:.4f} "
                      f"R1 F1={res['macro_t05']['R1']['f1']:.4f} R2 F1={res['macro_t05']['R2']['f1']:.4f} "
                      f"R2b F1={res['macro_t05']['R2b']['f1']:.4f} maxAUCdev={res['auc_max_abs_dev']:.2e}", flush=True)

    (ROOT / "runs/module_b_unified.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    max_dev = max(v["auc_max_abs_dev"] for v in out["results"].values())
    print(f"ALL MODULE B UNIFIED DONE; global max AUC deviation = {max_dev:.3e}")


if __name__ == "__main__":
    main()
