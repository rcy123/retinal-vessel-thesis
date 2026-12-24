"""Apply the FROZEN Module B rules (PRE_REGISTRATION_MODULE_B.md: uncal, R1, R2, R2b) to P2 cross-domain probabilities.

No new rules, no parameter search. Runs on server (or local) where P2 probs_ens.npz
and fold source-val probs_val.npz exist. Scores on native GT and native official FOV at t=0.5.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from udgw.metrics import evaluate_image  # noqa: E402
from udgw.stats import bootstrap_ci, holm_adjust, paired_test  # noqa: E402
from module_b_calibration import calibrate_map, load_source_ref_quantiles  # noqa: E402

KEYS = ("f1", "cl_dice", "thin_recall", "sp", "se", "auc_roc")


def _one(args):
    p, m, f, rule, ref = args
    pc, _ = calibrate_map(p, f, ref, rule)
    res = evaluate_image(pc, m, f, 0.5)
    return {k: res[k] for k in KEYS}


def main() -> int:
    audit = json.loads(Path("runs/p0_fov_audit/summary.json").read_text(encoding="utf-8"))
    ref = load_source_ref_quantiles(Path("runs/s2a_l0_maxpool"), [0.5, 0.95, 0.98])
    out = {"q_ref": ref, "conditions": {}}
    with ProcessPoolExecutor(max_workers=16) as pool:
        for target in ("STARE", "CHASEDB1"):
            s_th = round(float(audit["angular_scale"][target]["s_align_official_basis"]), 4)
            scales = {"B1_native_s1.0": 1.0, f"B3_s_theta({s_th})": s_th}
            out["conditions"][target] = {}
            for label, s in scales.items():
                z = np.load(Path("runs/p2_cross/P2") / target / f"s_{s:.4f}" / "probs_ens.npz")
                probs = z["probs"].astype(np.float64)
                masks, fovs = z["masks"], z["fovs"]
                sids = [str(x) for x in z["image_ids"]]
                subjs = [str(x) for x in z["subjects"]]
                rules = ("uncal", "R1", "R2", "R2b")
                rowsets = {}
                for r in rules:
                    tasks = [(probs[i], masks[i], fovs[i], r, ref) for i in range(len(sids))]
                    vals = list(pool.map(_one, tasks))
                    for v, sid, sub in zip(vals, sids, subjs):
                        v["image_id"], v["subject"] = sid, sub
                    rowsets[r] = vals
                macro = {r: {k: float(np.mean([x[k] for x in rowsets[r]])) for k in KEYS} for r in rules}
                unit = "subject" if target == "CHASEDB1" else "image"
                tests = {}
                for metric in ("f1", "cl_dice"):
                    def vec(r):
                        if unit == "subject":
                            subs = sorted({x["subject"] for x in rowsets[r]})
                            return np.array([np.mean([x[metric] for x in rowsets[r] if x["subject"] == s]) for s in subs])
                        return np.array([x[metric] for x in sorted(rowsets[r], key=lambda x: x["image_id"])])
                    b = vec("uncal")
                    ps, sts = [], []
                    for r in ("R1", "R2", "R2b"):
                        a = vec(r)
                        st = paired_test(a, b)
                        lo, hi = bootstrap_ci(a - b, n_boot=5000, alpha=0.05, seed=0)
                        ps.append(st["p_value"])
                        sts.append((r, st, lo, hi))
                    pa = holm_adjust(ps)
                    for (r, st, lo, hi), padj in zip(sts, pa):
                        tests[f"{r}_vs_uncal__{metric}"] = {
                            "mean_diff": round(st["mean_diff"], 5), "ci95": [round(lo, 5), round(hi, 5)],
                            "p": round(st["p_value"], 6), "p_holm": round(float(padj), 6),
                        }
                out["conditions"][target][label] = {"s": s, "unit": unit, "macro": macro, "tests": tests}
                print(f"{target} {label}: " + " | ".join(f"{r} F1={macro[r]['f1']:.4f} clD={macro[r]['cl_dice']:.4f}" for r in rules), flush=True)
    Path("runs/module_b/module_b_on_p2.json").parent.mkdir(parents=True, exist_ok=True)
    Path("runs/module_b/module_b_on_p2.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
