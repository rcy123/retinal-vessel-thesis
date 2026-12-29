"""Plan B Supplement 1 (M1 k-specificity) and Supplement 2 (L0 scaling vs blur/direction).

Pre-registered in PRE_REGISTRATION_PLAN_B.md §1 and §2 (commit 448e180 and cleanup commit,
both strictly before this script was run).
Zero training: reuses frozen M1 and L0 5-fold weights only. Hard-blocks HRF.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from udgw.config import RunConfig  # noqa: E402
from udgw.data import apply_preprocessor, discover, load_fov, load_mask, load_rgb  # noqa: E402
from udgw.fov import resolve_fov  # noqa: E402
from udgw.infer import sliding_window_predict  # noqa: E402
from udgw.metrics import METRIC_KEYS, evaluate_image  # noqa: E402
from udgw.models import build_model  # noqa: E402
from udgw.stats import bootstrap_ci, holm_adjust, paired_test  # noqa: E402
from udgw.train import load_checkpoint  # noqa: E402
from cross_scale_eval import (  # noqa: E402
    TARGET_SPEC, resize_for_scale, scale_tag, threshold_for_spec_fast,
)


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image_id", "subject", "threshold"] + [k for k in METRIC_KEYS if k in rows[0]]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def eval_prob_set(probs, masks, fovs, sids, subjs, t, pool):
    def one(i):
        r = evaluate_image(np.asarray(probs[i], dtype=np.float64), masks[i], fovs[i], float(t))
        return {"image_id": sids[i], "subject": subjs[i], "threshold": float(t),
                **{k: float(r[k]) for k in METRIC_KEYS if r[k] is not None and np.isfinite(r[k])}}
    return list(pool.map(one, range(len(sids))))


def macro(rows: list[dict], keys=("f1", "cl_dice", "thin_recall", "se", "sp", "auc_roc")) -> dict:
    return {k: float(np.mean([r[k] for r in rows if k in r and np.isfinite(r[k])])) for k in keys}


def unit_vec(rows: list[dict], metric: str, unit: str) -> np.ndarray:
    if unit == "subject":
        subs = sorted({r["subject"] for r in rows})
        return np.array([np.mean([r[metric] for r in rows if r["subject"] == s]) for s in subs], dtype=np.float64)
    rows_s = sorted(rows, key=lambda x: x["image_id"])
    return np.array([r[metric] for r in rows_s], dtype=np.float64)


def run_family(rows_by_cond: dict[str, list[dict]], comparisons: list[tuple[str, str, str]],
               unit: str, pool_unused=None) -> dict:
    """comparisons: list of (label, cond_a, cond_b) computing a - b; Holm per metric."""
    out = {}
    for met in ("f1", "cl_dice"):
        ps, items = [], []
        for label, ca, cb in comparisons:
            a = unit_vec(rows_by_cond[ca], met, unit)
            b = unit_vec(rows_by_cond[cb], met, unit)
            st = paired_test(a, b)
            lo, hi = bootstrap_ci(a - b, n_boot=5000, alpha=0.05, seed=0)
            entry = {"mean_diff": float(np.mean(a - b)), "ci95": [float(lo), float(hi)],
                     "p": float(st["p_value"]), "r": float(st["effect_size"]),
                     "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)),
                     "n": int(len(a))}
            ps.append(float(st["p_value"]))
            items.append((label, entry))
        for (label, entry), ph in zip(items, holm_adjust(ps)):
            entry["p_holm"] = float(ph)
            out[f"{met}:{label}"] = entry
    return out


def sig_pos(entry: dict) -> bool:
    return bool(entry["p_holm"] < 0.05 and entry["mean_diff"] > 0)


def load_fold_models(source_root: Path, device: str):
    models, states, infos = [], [], []
    for f in range(5):
        d = source_root / f"fold_{f}"
        ckp = d / "best.pt"
        if not ckp.exists():
            ckp = d / "best_infer.pt"
        ck = load_checkpoint(ckp)
        cfg = RunConfig.from_dict(ck["config"])
        m = build_model(cfg.model.name, cfg.model.params).to(device)
        m.load_state_dict(ck["model_state"], strict=True)
        m.eval()
        models.append(m)
        states.append(PreprocessState.from_dict(ck["preprocess_state"]))
        infos.append({"fold": f, "ckpt_file": ckp.name, "config_hash": ck.get("config_hash"),
                      "best_epoch": (ck.get("best") or {}).get("epoch")})
    return cfg, models, states, infos


from udgw.data import PreprocessState  # noqa: E402


def load_target_data(cfg, root_data: Path, target: str):
    if target == "HRF":
        raise RuntimeError("HRF is blind and forbidden in Plan B Supplement 1/2")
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
    h0, w0 = rgbs[0].shape[:2]
    assert all(r.shape[:2] == (h0, w0) for r in rgbs)
    return sids, subjs, rgbs, np.stack(gts), np.stack(fovs), h0, w0


def infer_scaled(models, states, cfg, rgbs, s, device, k_values=None, back_resize=True):
    """s == 1 -> native resize identity; per-fold predict then mean over folds."""
    fold_probs = []
    h0, w0 = rgbs[0].shape[:2]
    for f, (m, st) in enumerate(zip(models, states)):
        fps = []
        for i, rgb in enumerate(rgbs):
            rgb_s = resize_for_scale(rgb, s) if s != 1.0 else rgb
            im_s = apply_preprocessor(rgb_s, st)
            kv = float(k_values[i]) if k_values is not None else None
            p_s = sliding_window_predict(m, im_s, patch_size=cfg.infer.patch_size,
                                         stride=cfg.infer.stride, device=device,
                                         batch_size=48, amp=False, k_value=kv)
            p_nat = cv2.resize(p_s, (w0, h0), interpolation=cv2.INTER_LINEAR) if (s != 1.0 and back_resize) else p_s
            fps.append(p_nat.astype(np.float32))
        fold_probs.append(np.stack(fps))
    return np.mean(np.stack(fold_probs), axis=0)


def score_condition(ens, masks, fovs, sids, subjs, pool, out_dir: Path, save_npz=True, meta=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    t05 = eval_prob_set(ens, masks, fovs, sids, subjs, 0.5, pool)
    t_m = threshold_for_spec_fast(ens, masks, fovs, TARGET_SPEC)
    ms = eval_prob_set(ens, masks, fovs, sids, subjs, t_m, pool)
    write_csv(t05, out_dir / "per_image_t05.csv")
    write_csv(ms, out_dir / "per_image_mspec.csv")
    if save_npz:
        np.savez_compressed(out_dir / "probs_ens.npz", probs=ens.astype(np.float16),
                            masks=masks, fovs=fovs, image_ids=np.array(sids), subjects=np.array(subjs))
    doc = {"at_0.5": macro(t05), "mspec": macro(ms), "mspec_t": float(t_m)}
    if meta:
        doc.update(meta)
    (out_dir / "metrics.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"t05": t05, "mspec": ms, "mspec_t": float(t_m), "macro_t05": doc["at_0.5"], "macro_ms": doc["mspec"]}


def m1_weight_diagnostic(source_root: Path) -> dict:
    out = {"folds": []}
    for f in range(5):
        p = source_root / f"fold_{f}"
        fp = p / "best.pt" if (p / "best.pt").exists() else p / "best_infer.pt"
        ck = load_checkpoint(fp)
        sd = ck["model_state"]
        centers = torch.sigmoid(sd["pbf.center_logits"]).cpu().numpy().tolist()
        widths = torch.exp(sd["pbf.log_widths"]).cpu().numpy().tolist()
        gr = sd["pbf.gain_real"].cpu().numpy()  # [C, 24]
        gi = sd["pbf.gain_imag"].cpu().numpy()
        mag = np.sqrt(gr ** 2 + gi ** 2)  # [C, K]
        n_orient = 4
        band_mean_mag = [float(mag[:, b * n_orient:(b + 1) * n_orient].mean()) for b in range(mag.shape[1] // n_orient)]
        out["folds"].append({
            "fold": f, "centers_init_linspace_0p05_0p85": True,
            "learned_centers_r": [round(x, 4) for x in centers],
            "learned_widths": [round(x, 4) for x in widths],
            "mean_gain_abs_per_radial_band": [round(x, 4) for x in band_mean_mag],
            "max_gain_abs": round(float(mag.max()), 4),
            "mean_gain_abs": round(float(mag.mean()), 4),
        })
    out["summary_mean_learned_centers"] = [round(float(np.mean([fd["learned_centers_r"][b] for fd in out["folds"]])), 4) for b in range(6)]
    out["summary_mean_learned_widths"] = [round(float(np.mean([fd["learned_widths"][b] for fd in out["folds"]])), 4) for b in range(6)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-root", default="runs/planb/supp_12")
    args = ap.parse_args()
    t_start = time.time()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    audit = json.loads(Path("runs/p0_fov_audit/summary.json").read_text(encoding="utf-8"))

    # M1 weight diagnostic (zero-training Step 1 of section 4)
    wdiag = m1_weight_diagnostic(Path("runs/m1_phys_x1"))
    (out_root / "m1_weight_diagnostic.json").write_text(json.dumps(wdiag, indent=2, ensure_ascii=False), encoding="utf-8")
    print("M1 weight diag centers mean:", wdiag["summary_mean_learned_centers"], flush=True)

    results = {"supplement_1_m1_k_specificity": {"datasets": {}}, "supplement_2_scale_vs_blur": {"datasets": {}}}

    # ---------------- Supplement 1: M1 k specificity ----------------
    cfg_m1, m1_models, m1_states, m1_ck_info = load_fold_models(Path("runs/m1_phys_x1"), args.device)
    root_data = cfg_m1.resolve_data_root()
    ppd_drive = float(audit["angular_scale"]["DRIVE"]["ppd_official_basis"])
    kpis = {t: float(audit["angular_scale"][t]["ppd_official_basis"]) / ppd_drive for t in ("STARE", "CHASEDB1")}

    with ThreadPoolExecutor(max_workers=8) as pool:
        for target in ("STARE", "CHASEDB1"):
            unit = "subject" if target == "CHASEDB1" else "image"
            sids, subjs, rgbs, masks, fovs, h0, w0 = load_target_data(cfg_m1, root_data, target)
            k_other = kpis["CHASEDB1"] if target == "STARE" else kpis["STARE"]
            rng = np.random.default_rng(20261225)
            k_rand = [float(x) for x in rng.uniform(0.3, 1.6, size=len(sids))]
            k_conds = {
                "K-one": [1.0] * len(sids),
                "K-true": [kpis[target]] * len(sids),
                "K-xswap": [k_other] * len(sids),
                "K-rand": k_rand,
            }
            rows_store = {"t05": {}, "mspec": {}}
            macro_store = {"t05": {}, "mspec": {}}
            cond_scales_meta = {}
            for cid, kvals in k_conds.items():
                ts = time.time()
                ens = infer_scaled(m1_models, m1_states, cfg_m1, rgbs, 1.0, args.device, k_values=kvals)
                sc = score_condition(ens, masks, fovs, sids, subjs, pool, out_root / "supp1" / target / cid)
                rows_store["t05"][cid] = sc["t05"]
                rows_store["mspec"][cid] = sc["mspec"]
                macro_store["t05"][cid] = sc["macro_t05"]
                macro_store["mspec"][cid] = sc["macro_ms"]
                cond_scales_meta[cid] = {"k_mode": cid, "k_first": round(float(kvals[0]), 5), "seconds": round(time.time() - ts, 1)}
                print(f"[Supp1 {target} {cid}] t05 F1={sc['macro_t05']['f1']:.4f} clD={sc['macro_t05']['cl_dice']:.4f} | "
                      f"ms F1={sc['macro_ms']['f1']:.4f} clD={sc['macro_ms']['cl_dice']:.4f}", flush=True)

            # self-check vs saved M1-T2
            ref_t2_path = Path("runs/m1_k_eval/M1") / target / "M1-T2" / "metrics.json"
            selfcheck = None
            if ref_t2_path.exists():
                ref_t2 = json.loads(ref_t2_path.read_text(encoding="utf-8"))
                ms_blk = ref_t2.get("mspec") or ref_t2.get("matched_spec")
                f1_ref = ms_blk["f1"]
                selfcheck = {"ref_m1_t2_ms_f1": f1_ref, "recomputed_ms_f1": macro_store["mspec"]["K-true"]["f1"],
                             "abs_diff": abs(f1_ref - macro_store["mspec"]["K-true"]["f1"])}
                assert selfcheck["abs_diff"] < 0.002, f"selfcheck mismatch: {selfcheck}"

            fam = {
                "mspec": run_family(rows_store["mspec"], [
                    ("Ktrue_minus_Kone", "K-true", "K-one"),
                    ("Ktrue_minus_Kxswap", "K-true", "K-xswap"),
                    ("Ktrue_minus_Krand", "K-true", "K-rand"),
                ], unit),
                "t05": run_family(rows_store["t05"], [
                    ("Ktrue_minus_Kone", "K-true", "K-one"),
                    ("Ktrue_minus_Kxswap", "K-true", "K-xswap"),
                    ("Ktrue_minus_Krand", "K-true", "K-rand"),
                ], unit),
            }
            def kspec_verdict(mode):
                f_ = fam[mode]
                xs_ok = sig_pos(f_["f1:Ktrue_minus_Kxswap"]) or sig_pos(f_["cl_dice:Ktrue_minus_Kxswap"])
                rd_ok = sig_pos(f_["f1:Ktrue_minus_Krand"]) or sig_pos(f_["cl_dice:Ktrue_minus_Krand"])
                return bool(xs_ok and rd_ok)
            results["supplement_1_m1_k_specificity"]["datasets"][target] = {
                "unit": unit, "n_images": len(sids), "checkpoints": m1_ck_info, "selfcheck_t2": selfcheck,
                "conditions_meta": cond_scales_meta, "macro_t05": macro_store["t05"], "macro_mspec": macro_store["mspec"],
                "tests": fam,
                "K_SPECIFICITY_mspec": "PASS" if kspec_verdict("mspec") else "FAIL",
                "K_SPECIFICITY_t05": "PASS" if kspec_verdict("t05") else "FAIL",
            }

        # ---------------- Supplement 2: L0 scaling vs blur/direction ----------------
        cfg_l0, l0_models, l0_states, l0_ck_info = load_fold_models(Path("runs/s2a_l0_maxpool"), args.device)
        for target in ("STARE", "CHASEDB1"):
            unit = "subject" if target == "CHASEDB1" else "image"
            sids, subjs, rgbs, masks, fovs, h0, w0 = load_target_data(cfg_l0, root_data, target)
            s_th = round(float(audit["angular_scale"][target]["s_align_official_basis"]), 4)

            # 1. NATIVE
            ens_native = infer_scaled(l0_models, l0_states, cfg_l0, rgbs, 1.0, args.device)
            # 2. PHYS-SCALE
            ens_phys = infer_scaled(l0_models, l0_states, cfg_l0, rgbs, s_th, args.device)
            # 3. INV-SCALE (s = k_phys)
            ens_inv = infer_scaled(l0_models, l0_states, cfg_l0, rgbs, kpis[target], args.device)

            # 4. BOTTLENECK-BLUR: resize RGB down by s_th then back to (w0,h0), run on native pixel grid
            rgbs_bot = []
            for rgb in rgbs:
                rd = resize_for_scale(rgb, s_th)
                rgbs_bot.append(cv2.resize(rd, (w0, h0), interpolation=cv2.INTER_LINEAR))
            ens_bot = infer_scaled(l0_models, l0_states, cfg_l0, rgbs_bot, 1.0, args.device)

            # 5. FOURIER-LP: ideal brick-wall low-pass on preprocessed input, cutoff r = s_th (r=1 at axis Nyquist)
            fold_lp = []
            fy = np.fft.fftfreq(h0)[:, None]
            fx = np.fft.rfftfreq(w0)[None, :]  # rfft2 returns columns [0..W//2]
            r_norm = 2.0 * np.sqrt(fy ** 2 + fx ** 2)
            lp_mask = (r_norm <= s_th).astype(np.float32)
            for f, (m, st) in enumerate(zip(l0_models, l0_states)):
                fps = []
                for rgb in rgbs:
                    im = apply_preprocessor(rgb, st)  # [1, H, W]
                    spec = np.fft.rfft2(im[0], norm="ortho")
                    lp = np.fft.irfft2(spec * lp_mask, s=(h0, w0), norm="ortho").astype(np.float32)
                    im_lp = lp[None, :, :]
                    p = sliding_window_predict(m, im_lp, patch_size=cfg_l0.infer.patch_size,
                                               stride=cfg_l0.infer.stride, device=args.device,
                                               batch_size=48, amp=False)
                    fps.append(p)
                fold_lp.append(np.stack(fps))
            ens_lp = np.mean(np.stack(fold_lp), axis=0)

            ens_map = {"NATIVE": ens_native, "PHYS-SCALE": ens_phys, "INV-SCALE": ens_inv,
                       "BOTTLENECK-BLUR": ens_bot, "FOURIER-LP": ens_lp}
            rows_store = {"t05": {}, "mspec": {}}
            macro_store = {"t05": {}, "mspec": {}}
            for cid, ens in ens_map.items():
                sc = score_condition(ens, masks, fovs, sids, subjs, pool, out_root / "supp2" / target / cid)
                rows_store["t05"][cid] = sc["t05"]
                rows_store["mspec"][cid] = sc["mspec"]
                macro_store["t05"][cid] = sc["macro_t05"]
                macro_store["mspec"][cid] = sc["macro_ms"]
                print(f"[Supp2 {target} {cid}] t05 F1={sc['macro_t05']['f1']:.4f} clD={sc['macro_t05']['cl_dice']:.4f} | "
                      f"ms F1={sc['macro_ms']['f1']:.4f} clD={sc['macro_ms']['cl_dice']:.4f}", flush=True)

            comps = [
                ("PhysScale_minus_NATIVE", "PHYS-SCALE", "NATIVE"),
                ("PhysScale_minus_BotBlur", "PHYS-SCALE", "BOTTLENECK-BLUR"),
                ("PhysScale_minus_FourierLP", "PHYS-SCALE", "FOURIER-LP"),
                ("PhysScale_minus_InvScale", "PHYS-SCALE", "INV-SCALE"),
            ]
            fam = {"mspec": run_family(rows_store["mspec"], comps, unit),
                   "t05": run_family(rows_store["t05"], comps, unit)}

            def grid_over_blur(mode):
                f_ = fam[mode]
                b_ok = sig_pos(f_["f1:PhysScale_minus_BotBlur"]) or sig_pos(f_["cl_dice:PhysScale_minus_BotBlur"])
                l_ok = sig_pos(f_["f1:PhysScale_minus_FourierLP"]) or sig_pos(f_["cl_dice:PhysScale_minus_FourierLP"])
                return bool(b_ok and l_ok)

            def dir_pass(mode):
                f_ = fam[mode]
                return bool(sig_pos(f_["f1:PhysScale_minus_InvScale"]) or sig_pos(f_["cl_dice:PhysScale_minus_InvScale"]))

            gob, dp = grid_over_blur("mspec"), dir_pass("mspec")
            results["supplement_2_scale_vs_blur"]["datasets"][target] = {
                "unit": unit, "n_images": len(sids), "s_theta": s_th, "s_inv": round(kpis[target], 5),
                "checkpoints": l0_ck_info, "macro_t05": macro_store["t05"], "macro_mspec": macro_store["mspec"],
                "tests": fam,
                "GRID_OVER_BLUR_mspec": gob, "DIRECTION_PASS_mspec": dp,
                "dataset_specificity_pass_mspec": bool(gob and dp),
            }
        results["supplement_2_scale_vs_blur"]["CHASEDB1_SCALE_SPECIFICITY_VERDICT"] = (
            "PASS" if results["supplement_2_scale_vs_blur"]["datasets"]["CHASEDB1"]["dataset_specificity_pass_mspec"] else "FAIL"
        )

    results["elapsed_min"] = round((time.time() - t_start) / 60, 2)
    (out_root / "supp_12_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SUPP 1+2 DONE in {results['elapsed_min']} min", flush=True)
    print("Supp1 K-specificity (mspec):",
          {t: results["supplement_1_m1_k_specificity"]["datasets"][t]["K_SPECIFICITY_mspec"] for t in ("STARE", "CHASEDB1")}, flush=True)
    print("Supp2 CHASE SCALE_SPECIFICITY_VERDICT:",
          results["supplement_2_scale_vs_blur"]["CHASEDB1_SCALE_SPECIFICITY_VERDICT"], flush=True)


if __name__ == "__main__":
    main()
