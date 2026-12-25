"""Plan B M2 full 5-fold evaluation, paired tests vs frozen controls, and Step 4 verdict.

Pre-registered in PRE_REGISTRATION_PLAN_B.md §4 Step 3 & Step 4. Never touches HRF.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from udgw.data import discover, load_fov, load_mask, load_rgb  # noqa: E402
from udgw.fov import resolve_fov  # noqa: E402
from udgw.stats import holm_adjust  # noqa: E402
from planb_supp_12 import infer_scaled, load_fold_models, run_family, score_condition, sig_pos  # noqa: E402


def oof_stats(npz_path: Path):
    z = np.load(npz_path)
    ids = sorted(str(x) for x in z["image_ids"])
    order = [list(map(str, z["image_ids"])).index(i) for i in ids]
    probs = z["probs"][order].astype(np.float64)
    masks, fovs = z["masks"][order], z["fovs"][order]
    subjs = list(ids)
    from concurrent.futures import ThreadPoolExecutor as TPE
    from planb_supp_12 import eval_prob_set
    from cross_scale_eval import threshold_for_spec_fast
    with TPE(max_workers=16) as pool:
        t05 = eval_prob_set(probs, masks, fovs, ids, subjs, 0.5, pool)
        tm = threshold_for_spec_fast(probs, masks, fovs, 0.9728)
        ms = eval_prob_set(probs, masks, fovs, ids, subjs, tm, pool)
    return {r["image_id"]: r for r in t05}, {r["image_id"]: r for r in ms}


def paired_simple(A: dict, B: dict, ids: list[str], key: str):
    from udgw.stats import bootstrap_ci, paired_test
    a = np.array([A[i][key] for i in ids])
    b = np.array([B[i][key] for i in ids])
    st = paired_test(a, b)
    lo, hi = bootstrap_ci(a - b, n_boot=5000, alpha=0.05, seed=0)
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "mean_diff": float((a - b).mean()),
            "ci95": [float(lo), float(hi)], "p": float(st["p_value"]), "r": float(st["effect_size"])}


def main():
    wmeta = json.loads(Path("runs/planb/m2_winner_meta.json").read_text(encoding="utf-8"))
    arch = wmeta["winner_arch_tag"]
    m2_root = Path("runs") / wmeta["run_name"]
    out_root = Path("runs/planb/m2_full")
    out_root.mkdir(parents=True, exist_ok=True)
    audit = json.loads(Path("runs/p0_fov_audit/summary.json").read_text(encoding="utf-8"))

    cfg_m2, m2_models, m2_states, m2_ck = load_fold_models(m2_root, "cuda")
    _, m1_models, m1_states, _ = load_fold_models(Path("runs/m1_phys_x1"), "cuda")
    _, b1_models, b1_states, _ = load_fold_models(Path("runs/p2_scale_u03_16"), "cuda")

    root_data = Path(cfg_m2.resolve_data_root())
    ppd_drive = float(audit["angular_scale"]["DRIVE"]["ppd_official_basis"])
    kpis = {t: float(audit["angular_scale"][t]["ppd_official_basis"]) / ppd_drive for t in ("STARE", "CHASEDB1")}

    pool = ThreadPoolExecutor(max_workers=16)
    doc = {"winner_arch": arch, "winner_run_name": wmeta["run_name"], "datasets": {}}

    for target in ("STARE", "CHASEDB1"):
        unit = "subject" if target == "CHASEDB1" else "image"
        index = discover(root_data, target)
        sids = sorted(index.ids())
        subjs = [index.get(sid).subject for sid in sids]
        rgbs, gts, fovs = [], [], []
        for sid in sids:
            smp = index.get(sid)
            rgb = load_rgb(smp.image)
            rgbs.append(rgb)
            gts.append(load_mask(smp.mask))
            fovs.append(resolve_fov(rgb, load_fov(smp.fov)))
        masks, fovs = np.stack(gts), np.stack(fovs)
        s_th = round(float(audit["angular_scale"][target]["s_align_official_basis"]), 4)

        ens_defs = {
            "M2-T1": (m2_models, m2_states, 1.0, [1.0] * len(sids)),
            "M2-T2": (m2_models, m2_states, 1.0, [kpis[target]] * len(sids)),
            "M2-T3": (m2_models, m2_states, 1.0, [1.0 / kpis[target]] * len(sids)),
            "M1-T1": (m1_models, m1_states, 1.0, [1.0] * len(sids)),
            "M1-T2": (m1_models, m1_states, 1.0, [kpis[target]] * len(sids)),
            "B1-native": (b1_models, b1_states, 1.0, None),
            "B3-P2_s_theta": (b1_models, b1_states, s_th, None),
        }
        rows_t05, rows_ms, mac_t05, mac_ms = {}, {}, {}, {}
        for cid, (ml, stl, s, kv) in ens_defs.items():
            ens = infer_scaled(ml, stl, cfg_m2, rgbs, s, "cuda", k_values=kv)
            sc = score_condition(ens, masks, fovs, sids, subjs, pool, out_root / target / cid)
            rows_t05[cid], rows_ms[cid] = sc["t05"], sc["mspec"]
            mac_t05[cid], mac_ms[cid] = sc["macro_t05"], sc["macro_ms"]
            print(f"[M2 full {target} {cid}] t05 F1={mac_t05[cid]['f1']:.4f} clD={mac_t05[cid]['cl_dice']:.4f} | "
                  f"ms F1={mac_ms[cid]['f1']:.4f} clD={mac_ms[cid]['cl_dice']:.4f}", flush=True)

        comps_main = [("M2-C-A: T2-T1", "M2-T2", "M2-T1"), ("M2-C-B1: T2-B1", "M2-T2", "B1-native"), ("M2-C-M1: T2-M1T2", "M2-T2", "M1-T2")]
        fam_ms = run_family(rows_ms, comps_main, unit)
        fam_t05 = run_family(rows_t05, comps_main, unit)

        # B3 reference family size 2 (Holm over F1 and cl_dice p-values, documented explicitly)
        from udgw.stats import paired_test, bootstrap_ci
        from planb_supp_12 import unit_vec
        b3_ms = {}
        ps = []
        tmp = []
        for met in ("f1", "cl_dice"):
            a = unit_vec(rows_ms["M2-T2"], met, unit)
            b = unit_vec(rows_ms["B3-P2_s_theta"], met, unit)
            st = paired_test(a, b)
            lo, hi = bootstrap_ci(a - b, n_boot=5000, alpha=0.05, seed=0)
            ps.append(float(st["p_value"]))
            tmp.append((met, {"mean_diff": float((a - b).mean()), "ci95": [float(lo), float(hi)], "p": float(st["p_value"]), "r": float(st["effect_size"])}))
        for (met, e), ph in zip(tmp, holm_adjust(ps)):
            e["p_holm"] = float(ph)
            b3_ms[met] = e

        doc["datasets"][target] = {
            "unit": unit, "k_phys": kpis[target], "macro_t05": mac_t05, "macro_mspec": mac_ms,
            "tests_routeII_mspec": fam_ms, "tests_routeII_t05": fam_t05,
            "M2T2_vs_B3_mspec_holm2": b3_ms,
        }

    # In-domain DRIVE OOF comparisons (M2 vs L0 and M2 vs B1)
    oof_m2 = oof_stats(Path(wmeta["out_npz"]))
    oof_l0 = oof_stats(Path("runs/oof_probs_l0_maxpool.npz"))
    oof_b1 = oof_stats(Path("runs/oof_probs_p2_scale_u03_16.npz"))
    ids = sorted(oof_m2[0].keys())
    assert set(ids) == set(oof_l0[0].keys()) == set(oof_b1[0].keys())
    oof_doc = {}
    for tag, ref in (("vs_L0", oof_l0), ("vs_B1", oof_b1)):
        d = {}
        for mode_idx, mode in ((0, "t05"), (1, "mspec")):
            for met in ("f1", "cl_dice"):
                d[f"{mode}_{met}"] = paired_simple(oof_m2[mode_idx], ref[mode_idx], ids, met)
        oof_doc[tag] = d
    doc["in_domain_oof"] = oof_doc

    # Step 4 upgrade verdict (pre-registered exact rules)
    ch_fam = doc["datasets"]["CHASEDB1"]["tests_routeII_mspec"]
    ca_ok = sig_pos(ch_fam["f1:M2-C-A: T2-T1"]) or sig_pos(ch_fam["cl_dice:M2-C-A: T2-T1"])
    cb_fam_f1_pos = sig_pos(ch_fam["f1:M2-C-B1: T2-B1"])
    cb_fam_cd_pos = sig_pos(ch_fam["cl_dice:M2-C-B1: T2-B1"])
    # C-A or C-B1 at least one sig positive in CHASE:
    cond2 = bool(ca_ok or cb_fam_f1_pos or cb_fam_cd_pos)
    # vs B1: at least one sig pos, the other mean drop <= 0.003
    d_f1 = ch_fam["f1:M2-C-B1: T2-B1"]["mean_diff"]
    d_cd = ch_fam["cl_dice:M2-C-B1: T2-B1"]["mean_diff"]
    cond3 = bool((cb_fam_f1_pos or cb_fam_cd_pos) and (d_f1 >= -0.003) and (d_cd >= -0.003))
    # Domain non-inferiority: OOF mspec F1 drop vs L0 <= 0.003 AND >= B1 - 0.001 (point estimate diff >= -0.001 relative B1)
    oof_l0_diff = oof_doc["vs_L0"]["mspec_f1"]["mean_diff"]
    oof_b1_diff = oof_doc["vs_B1"]["mspec_f1"]["mean_diff"]
    cond4 = bool(oof_l0_diff >= -0.003 and oof_b1_diff >= -0.001)

    doc["upgrade_gates"] = {"timebox_ok_assumed_by_timestamp": True, "gate2_mech_or_b1_sig": cond2,
                            "gate3_vs_B1_noninf_and_one_pos": cond3, "gate4_domain_oof_noninf": cond4,
                            "oof_mspec_f1_diff_vs_L0": oof_l0_diff, "oof_mspec_f1_diff_vs_B1": oof_b1_diff}
    import datetime
    now_dt = datetime.datetime.now()
    deadline = datetime.datetime(2026, 12, 30, 23, 59, 59)
    timebox_ok = now_dt <= deadline
    doc["upgrade_gates"]["timebox_ok_assumed_by_timestamp"] = bool(timebox_ok)
    doc["upgrade_gates"]["timebox_deadline"] = "2026-12-30 23:59:59"
    doc["verdict_timestamp_local_server"] = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    adopted = bool(timebox_ok and cond2 and cond3 and cond4)
    doc["M2_VERDICT"] = "UPGRADE_ADOPTED" if adopted else "STOP_LOSS_KEEP_M1"

    (out_root / "m2_full_results.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print("M2_VERDICT =", doc["M2_VERDICT"], "gates:", doc["upgrade_gates"], flush=True)


if __name__ == "__main__":
    main()
