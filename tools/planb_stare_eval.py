"""Plan B Supplement 4 cross-domain evaluation for STARE-source P2 model (runs on server).

Pre-registered in PRE_REGISTRATION_PLAN_B.md §3. Never touches HRF.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from udgw.data import STARE_OFFICIAL_TEST, discover, load_fov, load_mask, load_rgb  # noqa: E402
from udgw.fov import resolve_fov  # noqa: E402
from planb_supp_12 import (  # noqa: E402
    eval_prob_set, infer_scaled, load_fold_models, macro, run_family, score_condition, sig_pos,
)


def load_subset_samples(cfg, root_data: Path, dataset: str, ids: list[str]):
    index = discover(root_data, dataset)
    sids = sorted(ids)
    subjs = [index.get(sid).subject for sid in sids]
    rgbs, gts, fovs = [], [], []
    for sid in sids:
        smp = index.get(sid)
        rgb = load_rgb(smp.image)
        rgbs.append(rgb)
        gts.append(load_mask(smp.mask))
        fovs.append(resolve_fov(rgb, load_fov(smp.fov)))
    return sids, subjs, rgbs, np.stack(gts), np.stack(fovs)


def main():
    out_root = Path("runs/planb/stare_src")
    out_root.mkdir(parents=True, exist_ok=True)
    audit = json.loads(Path("runs/p0_fov_audit/summary.json").read_text(encoding="utf-8"))
    cfg, models, states, ck_info = load_fold_models(Path("runs/stare_src_p2"), "cuda")
    root_data = Path(cfg.resolve_data_root())

    # Leakage audit: no training/val id may belong to official_test_ids or CHASE/DRIVE
    st_index = discover(root_data, "STARE")
    st_official = set(st_index.official_test_ids)
    for f in range(5):
        sp = json.loads(Path(f"runs/stare_src_p2/fold_{f}/split.json").read_text(encoding="utf-8"))
        tr = set(sp["train_ids"])
        va = set(sp["val_ids"])
        assert not (tr & st_official) and not (va & st_official), f"STARE official test leak in fold {f}"
        assert tr.isdisjoint(va), f"train/val overlap in fold {f}"

    # Source OOF summary on STARE 16 dev images
    oof_rows = list(csv.DictReader(open("runs/oof_stare_src_p2.csv", encoding="utf-8")))
    oof_summary = {k: float(np.mean([float(r[k]) for r in oof_rows])) for k in ("f1", "cl_dice", "auc_roc", "thin_recall")}

    ppd_st = float(audit["angular_scale"]["STARE"]["ppd_official_basis"])
    ppd_opt_st = float(audit["angular_scale"]["STARE"]["ppd_optical_basis"])
    d_off_st = float(audit["angular_scale"]["STARE"]["official_diam_px"])

    doc = {"checkpoints": ck_info, "source_stare_dev_oof_macro": oof_summary, "source_n_oof": len(oof_rows)}

    with ThreadPoolExecutor(max_workers=16) as pool:
        # Main target: CHASEDB1 full 28 images
        ch_sids, ch_subjs, ch_rgbs, ch_masks, ch_fovs = load_subset_samples(
            cfg, root_data, "CHASEDB1", discover(root_data, "CHASEDB1").ids()
        )
        ch_unit = "subject"
        s_grid = [round(0.35 + 0.05 * i, 2) for i in range(12)]
        s_th = ppd_st / float(audit["angular_scale"]["CHASEDB1"]["ppd_official_basis"])
        s_fov = d_off_st / float(audit["angular_scale"]["CHASEDB1"]["official_diam_px"])
        s_th_opt = ppd_opt_st / float(audit["angular_scale"]["CHASEDB1"]["ppd_optical_basis"])
        anchors = [(1.0, "s1"), (s_th, "s_theta"), (s_fov, "s_fov"), (s_th_opt, "s_theta_opt")]
        grid_scale_keys = {round(s, 4): f"G{s:.2f}" for s in s_grid}
        all_items = []  # (key, s, labels)
        for s in s_grid:
            all_items.append((grid_scale_keys[round(s, 4)], float(s), ["grid"]))
        for s, tag in anchors:
            rk = round(float(s), 4)
            if rk in grid_scale_keys:
                # share existing grid item if exact same rounded scale
                all_items = [(k, sv, lbl + [tag]) for (k, sv, lbl) in all_items if k != grid_scale_keys[rk]]
            all_items.append((tag, float(s), [tag]))

        ch_macro_t05, ch_macro_ms = {}, {}
        ch_rows_t05, ch_rows_ms = {}, {}
        scale_map_json = {}
        for key, s, labels in all_items:
            sdir = out_root / "CHASEDB1" / f"{key}_s{s:.4f}"
            ens = infer_scaled(models, states, cfg, ch_rgbs, s, "cuda")
            sc = score_condition(ens, ch_masks, ch_fovs, ch_sids, ch_subjs, pool, sdir,
                                 meta={"s": float(s), "labels": labels})
            ch_macro_t05[key] = sc["macro_t05"]
            ch_macro_ms[key] = sc["macro_ms"]
            ch_rows_t05[key] = sc["t05"]
            ch_rows_ms[key] = sc["mspec"]
            scale_map_json[key] = float(s)
            print(f"[ST-src CHASE {key} s={s:.4f}] t05 F1={sc['macro_t05']['f1']:.4f} clD={sc['macro_t05']['cl_dice']:.4f} | "
                  f"ms F1={sc['macro_ms']['f1']:.4f} clD={sc['macro_ms']['cl_dice']:.4f}", flush=True)

        # Find grid key for s=0.65 for pre-registered fixed reference (grid point 0.65 is in s_grid)
        k065 = grid_scale_keys[0.65]
        k1 = "s1" if "s1" in ch_rows_ms else grid_scale_keys.get(1.0)
        # ensure s1 key exists
        assert k1 is not None
        comps = [("sth_vs_s1", "s_theta", k1), ("sth_vs_sfov", "s_theta", "s_fov"), ("sth_vs_065", "s_theta", k065)]
        fam_ms = run_family(ch_rows_ms, comps, ch_unit)
        fam_t05 = run_family(ch_rows_t05, comps, ch_unit)

        grid_rows = {k: ch_macro_ms[k]["f1"] for k in grid_scale_keys.values()}
        best_gkey = max(grid_rows, key=lambda k: grid_rows[k])
        s_star = scale_map_json[best_gkey]
        tol = 0.25 * s_th
        peak_ok = abs(s_star - s_th) <= tol
        better_s1 = sig_pos(fam_ms["f1:sth_vs_s1"]) or sig_pos(fam_ms["cl_dice:sth_vs_s1"])
        doc["CHASEDB1"] = {
            "unit": ch_unit, "s_theta": float(s_th), "s_fov": float(s_fov), "s_theta_opt": float(s_th_opt),
            "scale_map": scale_map_json, "macro_t05": ch_macro_t05, "macro_mspec": ch_macro_ms,
            "tests_mspec": fam_ms, "tests_t05": fam_t05,
            "grid_star_s": float(s_star), "grid_star_ms_f1": float(grid_rows[best_gkey]),
            "c2_tol": float(tol), "c2_peak_in_tolerance": bool(peak_ok), "sth_better_than_s1_mspec": bool(better_s1),
        }
        doc["SOURCE_TRANSFER_VERDICT"] = "PASS" if (peak_ok and better_s1) else "PARTIAL_OR_FAIL"

        # Secondary target: DRIVE official test 20 images (exploratory)
        dr_index = discover(root_data, "DRIVE")
        dr_ids = list(dr_index.official_test_ids)
        dr_sids, dr_subjs, dr_rgbs, dr_masks, dr_fovs = load_subset_samples(cfg, root_data, "DRIVE", dr_ids)
        s_th_dr = ppd_st / float(audit["angular_scale"]["DRIVE"]["ppd_official_basis"])
        dr_res = {}
        for tag, s in (("native_s1", 1.0), ("s_theta_STsrc", s_th_dr)):
            ens = infer_scaled(models, states, cfg, dr_rgbs, s, "cuda")
            sc = score_condition(ens, dr_masks, dr_fovs, dr_sids, dr_subjs, pool,
                                 out_root / "DRIVE_official_test" / tag, meta={"s": float(s)})
            dr_res[tag] = {"macro_t05": sc["macro_t05"], "macro_mspec": sc["macro_ms"],
                           "mspec_t": sc["mspec_t"]}
        doc["DRIVE_official_test_exploratory"] = {"n": len(dr_sids), "s_theta_STsrc": float(s_th_dr), "results": dr_res}

        # STARE 4 layout test images held out from source training/val (exploratory sanity)
        st_sids, st_subjs, st_rgbs, st_masks, st_fovs = load_subset_samples(cfg, root_data, "STARE", list(STARE_OFFICIAL_TEST))
        ens_st = infer_scaled(models, states, cfg, st_rgbs, 1.0, "cuda")
        sc_st = score_condition(ens_st, st_masks, st_fovs, st_sids, st_subjs, pool, out_root / "STARE_holdout4")
        doc["STARE_holdout4_exploratory"] = {"ids": st_sids, "macro_t05": sc_st["macro_t05"], "macro_mspec": sc_st["macro_ms"]}

    (out_root / "stare_src_results.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SOURCE_TRANSFER_VERDICT =", doc["SOURCE_TRANSFER_VERDICT"],
          "s_theta=", round(s_th, 4), "s*=", s_star, flush=True)


if __name__ == "__main__":
    main()
