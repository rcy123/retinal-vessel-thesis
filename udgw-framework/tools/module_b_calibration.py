"""Module B: training-free, label-free operating-point calibration (pre-registered).

Implements PRE_REGISTRATION_MODULE_B.md exactly. Uses only:
  - source reference quantiles from each fold's own DRIVE eval_val probabilities
  - target ensemble probability maps (probs_ens.npz) and native GT / FOV for scoring only.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from udgw.metrics import evaluate_image  # noqa: E402
from udgw.stats import bootstrap_ci, holm_adjust, paired_test  # noqa: E402

OUT_KEYS = ("f1", "cl_dice", "thin_recall", "sp", "se", "auc_roc", "auc_pr")


def logit(p: np.ndarray) -> np.ndarray:
    c = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(c / (1.0 - c))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def load_source_ref_quantiles(run_root: Path, qs: list[float]) -> dict[float, float]:
    per_fold = {q: [] for q in qs}
    for f in range(5):
        z = np.load(run_root / f"fold_{f}" / "eval_val" / "probs_val.npz")
        probs, fovs = z["probs"], z["fovs"]
        for q in qs:
            img_q = []
            for p, fv in zip(probs, fovs):
                vals = p[fv.astype(bool)].astype(np.float64)
                img_q.append(float(np.quantile(vals, q)))
            per_fold[q].append(float(np.mean(img_q)))
    return {q: float(np.mean(per_fold[q])) for q in qs}


def calibrate_map(p: np.ndarray, fov: np.ndarray, ref: dict[float, float], rule: str) -> tuple[np.ndarray, dict]:
    vals = p[fov].astype(np.float64)
    if rule == "uncal":
        return p.copy(), {}
    q1 = 0.5
    lq1_ref, lq1_tgt = float(logit(ref[q1])), float(logit(np.quantile(vals, q1)))
    if rule == "R1":
        d = lq1_ref - lq1_tgt
        return sigmoid(logit(p) + d), {"delta_logit": d}
    q2 = 0.98 if rule == "R2b" else 0.95
    lq2_ref = float(logit(ref[q2]))
    lq2_tgt = float(logit(np.quantile(vals, q2)))
    a = float(np.clip((lq2_ref - lq1_ref) / max(lq2_tgt - lq1_tgt, 0.05), 0.25, 4.0))
    b = lq1_ref - a * lq1_tgt
    return sigmoid(a * logit(p) + b), {"a": a, "b": b, "delta_logit": b}


def aggregate(rows: list[dict], keys=KEYS if (KEYS := OUT_KEYS) else None) -> dict[str, float]:
    return {k: float(np.mean([r[k] for r in rows if np.isfinite(r[k])])) for k in keys}


def unit_series(rows: list[dict], unit: str, metric: str) -> np.ndarray:
    if unit == "subject":
        subs = sorted({r["subject"] for r in rows})
        return np.asarray([np.mean([r[metric] for r in rows if r["subject"] == s]) for s in subs], dtype=float)
    return np.asarray([r[metric] for r in sorted(rows, key=lambda r: r["image_id"])], dtype=float)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    root = Path("runs/p1_scale/L0")
    rules = ["uncal", "R1", "R2", "R2b"]
    qs = [0.5, 0.95, 0.98]
    ref = load_source_ref_quantiles(Path("runs/s2a_l0_maxpool"), qs)
    audit = json.loads(Path("runs/p0_fov_audit/summary.json").read_text(encoding="utf-8"))

    report = {"q_ref": ref, "conditions": {}}
    for target in ("STARE", "CHASEDB1"):
        s_th = round(float(audit["angular_scale"][target]["s_align_official_basis"]), 4)
        scales = {"native_s1.0": 1.0, f"s_theta({s_th})": s_th}
        report["conditions"][target] = {}
        unit_main = "subject" if target == "CHASEDB1" else "image"

        for cond_name, s in scales.items():
            z = np.load(root / target / f"s_{s:.4f}" / "probs_ens.npz")
            probs = z["probs"].astype(np.float64)
            masks, fovs = z["masks"], z["fovs"]
            sids = [str(x) for x in z["image_ids"]]
            subjs = [str(x) for x in z["subjects"]]

            rows_by_rule = {r: [] for r in rules}
            params_sample = {}
            for i in range(len(sids)):
                for r in rules:
                    pc, par = calibrate_map(probs[i], fovs[i].astype(bool), ref, r)
                    m = evaluate_image(pc, masks[i], fovs[i], 0.5)
                    row = {"image_id": sids[i], "subject": subjs[i], "rule": r, "scale_s": s}
                    row.update({k: m[k] for k in OUT_KEYS})
                    rows_by_rule[r].append(row)
                    if i == 0:
                        params_sample.setdefault(r, {}).update(par)
            auc_diffs = [abs(rows_by_rule["R1"][i]["auc_roc"] - rows_by_rule["uncal"][i]["auc_roc"])
                         for i in range(len(sids))]
            assert max(auc_diffs) < 1e-5, f"AUC invariance check failed: {max(auc_diffs)}"

            # per-image CSV for all rules
            cdir = Path("runs/module_b") / target / f"s_{s:.4f}"
            cdir.mkdir(parents=True, exist_ok=True)
            all_flat = [r for rule in rules for r in rows_by_rule[rule]]
            with open(cdir / "per_image_calibrated.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["image_id", "subject", "rule", "scale_s"] + list(OUT_KEYS))
                w.writeheader()
                w.writerows(all_flat)

            macro = {r: aggregate(rows_by_rule[r]) for r in rules}
            tests = {}
            for metric in ("f1", "cl_dice"):
                fam_p, fam_st = [], []
                b_arr = unit_series(rows_by_rule["uncal"], unit_main, metric)
                for r in ("R1", "R2", "R2b"):
                    a_arr = unit_series(rows_by_rule[r], unit_main, metric)
                    st = pair_stat(a_arr, b_arr)
                    fam_st.append((r, st))
                    fam_p.append(st["p_value"])
                padj = holm_adjust(fam_p)
                for (r, st), pa in zip(fam_st, padj):
                    st["p_holm"] = round(float(pa), 6)
                    st["sig_holm_0.05"] = bool(pa < 0.05)
                    tests[f"{r}_vs_uncal__{metric}"] = st

            report["conditions"][target][cond_name] = {
                "s": s, "unit_main": unit_main, "macro_t0.5": macro, "paired_tests": tests,
                "first_image_params": params_sample,
                "auc_invariance_max_diff": max(auc_diffs),
            }
            print(f"\n=== {target} {cond_name} ({unit_main}) ===")
            for r in rules:
                m = macro[r]
                print(f"  {r:6s} F1={m['f1']:.4f} clD={m['cl_dice']:.4f} thin={m['thin_recall']:.4f} "
                      f"se={m['se']:.4f} sp={m['sp']:.4f} AUC={m['auc_roc']:.4f}")
            for k, v in tests.items():
                print(f"  test {k:20s} diff={v['mean_diff']:+.4f} CI=[{v['ci95_low']:+.4f},{v['ci95_high']}] "
                      f"p={v['p_value']:.4g} p_holm={v['p_holm']:.4g}")

    out = Path("runs/module_b/module_b_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nwrote", out)
    return 0


def pair_stat(a: np.ndarray, b: np.ndarray) -> dict:
    st = paired_test(a, b)
    lo, hi = bootstrap_ci(a - b, n_boot=5000, alpha=0.05, seed=0)
    st.update({"ci95_low": round(lo, 5), "ci95_high": round(hi, 5),
               "mean_a": round(st["mean_a"], 5), "mean_b": round(st["mean_b"], 5),
               "mean_diff": round(st["mean_diff"], 5), "p_value": round(st["p_value"], 6),
               "effect_size": round(st["effect_size"], 4)})
    return st


if __name__ == "__main__":
    raise SystemExit(main())
