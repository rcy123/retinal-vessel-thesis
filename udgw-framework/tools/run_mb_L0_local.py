"""Run unified Module B for L0 only using local P1 probs_ens.npz (self-contained local L0 table)."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from module_b_calibration import load_source_ref_quantiles  # noqa: E402
from module_b_unified import eval_condition  # noqa: E402
import numpy as np  # noqa: E402


def main() -> None:
    audit = json.loads((ROOT / "runs/p0_fov_audit/summary.json").read_text(encoding="utf-8"))
    ref = load_source_ref_quantiles(ROOT / "runs/s2a_l0_maxpool", [0.5, 0.95, 0.98])
    out = {}
    with ProcessPoolExecutor(max_workers=10) as pool:
        for target in ("STARE", "CHASEDB1"):
            s_th = round(float(audit["angular_scale"][target]["s_align_official_basis"]), 4)
            s_fov = round(float(audit["angular_scale"][target]["s_fov_diam_to_drive"]), 4)
            unit = "subject" if target == "CHASEDB1" else "image"
            for tag, s in (("native(s=1)", 1.0), ("s_fov", s_fov), ("s_theta", s_th)):
                p = ROOT / "runs/p1_scale/L0" / target / f"s_{s:.4f}" / "probs_ens.npz"
                z = np.load(p)
                res = eval_condition(z["probs"].astype(np.float64), z["masks"], z["fovs"],
                                     [str(x) for x in z["image_ids"]], [str(x) for x in z["subjects"]],
                                     ref, unit, pool)
                key = f"L0|{target}|{tag}@s={s:.4f}|shared_L0_ref"
                out[key] = res
                print(f"{key}: uncal F1={res['macro_t05']['uncal']['f1']:.4f} clD={res['macro_t05']['uncal']['cl_dice']:.4f} "
                      f"R1 F1={res['macro_t05']['R1']['f1']:.4f} (p_holm={res['tests']['f1:R1_vs_uncal']['p_holm']:.4g})", flush=True)
    (ROOT / "runs/module_b_L0_local.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
