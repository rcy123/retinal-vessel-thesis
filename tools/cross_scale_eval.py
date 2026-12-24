"""Cross-domain evaluation at controlled image scales on the NATIVE ground truth.

For a given image scale factor ``s``:
  1. resize RGB to (round(H*s), round(W*s))  (INTER_AREA if s<1 else INTER_CUBIC)
  2. apply each fold's own saved PreprocessState
  3. sliding-window probability prediction
  4. average probabilities across folds (ensemble)
  5. resize probability map back to native (W, H) with INTER_LINEAR
  6. score on ORIGINAL mask and ORIGINAL official FOV mask (never resampled GT).

Strictly exploratory: HRF is hard-blocked; writes only under --out-root.
Pre-registered in PRE_REGISTRATION_P1_P2.md (protocol v1.2).

Usage:
  python tools/cross_scale_eval.py --arm L0 --mode curve --out-root runs/p1_scale
  python tools/cross_scale_eval.py --arm P2 --mode anchors --out-root runs/p2_cross
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from udgw.config import RunConfig  # noqa: E402
from udgw.data import (  # noqa: E402
    PreprocessState, apply_preprocessor, discover, load_fov, load_mask, load_rgb,
)
from udgw.fov import resolve_fov  # noqa: E402
from udgw.infer import sliding_window_predict  # noqa: E402
from udgw.metrics import METRIC_KEYS, evaluate_image, summarize  # noqa: E402
from udgw.models import build_model  # noqa: E402
from udgw.protocol import sha256_file  # noqa: E402
from udgw.train import load_checkpoint  # noqa: E402

KEYS = ("f1", "cl_dice", "auc_roc", "auc_pr", "thin_recall", "thick_recall", "se", "sp", "hd95")
TARGET_SPEC = 0.9728
THETA_DEG = {"STARE": 35.0, "CHASEDB1": 30.0}
FOLD_MODELS = 5


def scale_tag(s: float) -> str:
    return f"{s:.4f}"


def resize_for_scale(rgb: np.ndarray, s: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    nh, nw = max(16, int(round(h * s))), max(16, int(round(w * s)))
    interp = cv2.INTER_AREA if s < 1.0 else (cv2.INTER_CUBIC if s > 1.0 else cv2.INTER_LINEAR)
    return cv2.resize(rgb, (nw, nh), interpolation=interp)


def threshold_for_spec_fast(probs: np.ndarray, masks: np.ndarray, fovs: np.ndarray,
                            target: float = TARGET_SPEC, iters: int = 50) -> float:
    """Exact macro-specificity bisection using pre-sorted background probabilities."""
    bgs, ngts = [], []
    for p, m, f in zip(probs, masks, fovs):
        fv = f.astype(bool)
        bg = p[fv & (m == 0)]
        bgs.append(np.sort(bg))
        ngts.append(int(bg.size))

    def macro_spec(t: float) -> float:
        vals = [np.searchsorted(b, t, side="left") / n if n else np.nan for b, n in zip(bgs, ngts)]
        return float(np.nanmean(vals))

    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if macro_spec(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _row_one(p: np.ndarray, gt: np.ndarray, fov: np.ndarray, t: float, sid: str, subj: str) -> dict:
    r = evaluate_image(np.asarray(p, dtype=np.float64), gt, fov, float(t))
    out = {"image_id": sid, "subject": subj, "threshold": float(t)}
    out.update(r)
    return out


def eval_prob_set(probs: np.ndarray, masks: np.ndarray, fovs: np.ndarray, sids: list[str],
                  subjs: list[str], t: float, pool: ThreadPoolExecutor) -> list[dict]:
    futs = [pool.submit(_row_one, probs[i], masks[i], fovs[i], t, sids[i], subjs[i])
            for i in range(len(sids))]
    return [f.result() for f in futs]


def macro_dict(rows: list[dict]) -> dict:
    s = summarize(rows)
    return {k: round(float(s[k]["mean"]), 6) if np.isfinite(s[k]["mean"]) else None for k in KEYS}


def subject_means(rows: list[dict], subjects_order: list[str]) -> dict[str, dict[str, float]]:
    by_sub: dict[str, list[dict]] = {s: [] for s in subjects_order}
    for r in rows:
        by_sub[r["subject"]].append(r)
    out: dict[str, dict[str, float]] = {}
    for s in subjects_order:
        rs = by_sub[s]
        out[s] = {k: float(np.mean([r[k] for r in rs])) for k in KEYS}
    return out


def build_scale_plan(target: str, mode: str, audit: dict) -> list[dict]:
    info = audit["angular_scale"][target]
    s_th = round(float(info["s_align_official_basis"]), 4)
    s_opt = round(float(info["s_align_optical_basis"]), 4)
    s_fov = round(float(info["s_fov_diam_to_drive"]), 4)
    ppd0 = float(audit["angular_scale"]["DRIVE"]["ppd_official_basis"])
    d_off = float(info["official_diam_px"])
    anchors = [
        (1.0, "native"),
        (s_th, "s_theta"),
        (s_opt, "s_theta_optical"),
        (s_fov, "s_fov_diam"),
    ]
    if mode == "curve":
        theta = THETA_DEG[target]
        for dt in (-5.0, 5.0):
            anchors.append((round(ppd0 * (theta + dt) / d_off, 4), f"theta{dt:+.0f}"))
        grid = [(round(0.20 + 0.05 * i, 4), "grid") for i in range(21)]
        pool = anchors + grid
    else:
        pool = anchors

    # deduplicate by rounded 4-decimal scale value, keeping first label (priority to named anchors)
    seen: dict[float, str] = {}
    order: list[float] = []
    # named anchors first so labels attach to the physically meaningful names
    named = [x for x in pool if x[1] != "grid"]
    unnamed = [x for x in pool if x[1] == "grid"]
    for s, lab in named + sorted(unnamed, key=lambda x: x[0]):
        sr = round(float(s), 4)
        if sr not in seen:
            seen[sr] = lab
            order.append(sr)
    order = sorted(order)
    out = []
    for s in order:
        labs = [lab for sv, lab in pool if round(float(sv), 4) == s]
        out.append({"s": s, "labels": sorted(set(labs))})
    return out


def run_arm(arm: str, source_root: Path, mode: str, out_root: Path, device: str, audit: dict,
            extra_scales: list[float] | None = None, targets_csv: str = "STARE,CHASEDB1") -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    targets = [t.strip() for t in targets_csv.split(",") if t.strip()]
    dev = torch.device(device)

    # verify all 5 fold checkpoints share model arch, record hashes
    ckpts = []
    models = []
    states = []
    cfg0 = None
    for f in range(FOLD_MODELS):
        ckp = source_root / f"fold_{f}" / "best.pt"
        ck = load_checkpoint(ckp)
        cfg = RunConfig.from_dict(ck["config"])
        cfg.validate()
        m = build_model(cfg.model.name, cfg.model.params).to(dev)
        m.load_state_dict(ck["model_state"])
        m.eval()
        ckpts.append({"fold": f, "path": str(ckp), "sha256": sha256_file(ckp), "best_epoch": ck["best"]["epoch"]})
        models.append(m)
        states.append(PreprocessState.from_dict(ck["preprocess_state"]))
        if cfg0 is None:
            cfg0 = cfg

    manifest = {
        "arm": arm, "mode": mode, "source_root": str(source_root), "checkpoints": ckpts,
        "infer_batch_size": 48, "target_spec_matched": TARGET_SPEC,
        "eval_protocol": "resize RGB -> per-fold PreprocessState -> sliding window -> mean over 5 folds -> bilinear resize prob to native (W,H) -> score on original GT & original FOV",
        "protocol_version": "v1.2", "targets": {},
    }

    with ThreadPoolExecutor(max_workers=8) as pool:
        for target in targets:
            if target == "HRF":
                raise SystemExit("HRF is blind: forbidden")
            tdir = out_root / arm / target
            tdir.mkdir(parents=True, exist_ok=True)
            index = discover(cfg0.resolve_data_root(), target)
            sids = index.ids()
            subjs = [index.get(sid).subject for sid in sids]
            # cache native GT and FOV once
            gt_list, fov_list, shape_list = [], [], []
            for sid in sids:
                smp = index.get(sid)
                rgb = load_rgb(smp.image)
                gt = load_mask(smp.mask)
                fov = resolve_fov(rgb, load_fov(smp.fov))
                gt_list.append(gt)
                fov_list.append(fov)
                shape_list.append(rgb.shape[:2])
            masks_arr = np.stack(gt_list)
            fovs_arr = np.stack(fov_list)
            h0, w0 = shape_list[0]
            assert all(sh == (h0, w0) for sh in shape_list), "mixed native shapes"
            subj_order = sorted(set(subjs))

            plan = build_scale_plan(target, mode, audit)
            if extra_scales:
                plan = [{"s": round(float(x), 4), "labels": ["theta_sens_exact"]}
                        for x in sorted({round(float(v), 4) for v in extra_scales})]
            rows_summary = []
            t_target_start = time.time()
            for item in plan:
                s = item["s"]
                stag = scale_tag(s)
                sdir = tdir / f"s_{stag}"
                sdir.mkdir(parents=True, exist_ok=True)
                met_path = sdir / "metrics.json"
                if met_path.exists():
                    doc = json.loads(met_path.read_text(encoding="utf-8"))
                    rows_summary.append({"s": s, "labels": ",".join(item["labels"]),
                                         **{f"t05_{k}": doc["at_0.5"][k] for k in KEYS},
                                         **{f"mspec_{k}": doc["matched_spec"][k] for k in KEYS},
                                         "mspec_t": doc["mspec_threshold"]})
                    print(f"[{arm} {target} s={stag}] cached skip", flush=True)
                    continue

                ts = time.time()
                fold_probs = []
                for f in range(FOLD_MODELS):
                    fp = []
                    for sid in sids:
                        rgb = load_rgb(index.get(sid).image)
                        rgb_s = resize_for_scale(rgb, s)
                        im_s = apply_preprocessor(rgb_s, states[f])
                        p_s = sliding_window_predict(
                            models[f], im_s, patch_size=cfg0.infer.patch_size,
                            stride=cfg0.infer.stride, device=dev,
                            batch_size=48, amp=False,
                        )
                        p_native = cv2.resize(p_s, (w0, h0), interpolation=cv2.INTER_LINEAR) if s != 1.0 else p_s
                        fp.append(p_native.astype(np.float32))
                    fold_probs.append(np.stack(fp))
                ens = np.mean(np.stack(fold_probs), axis=0)

                # self-check at s=1 against cross_baseline ensemble probs
                selfcheck = None
                if s == 1.0:
                    cb = Path("runs/cross_baseline") / target / "probs_ensemble.npz"
                    if cb.exists():
                        z = np.load(cb)
                        cb_ids = [str(x) for x in z["image_ids"]]
                        cb_p = z["probs"]
                        if cb_ids == sids:
                            selfcheck = {
                                "max_abs_prob_diff_vs_cross_baseline": float(np.max(np.abs(ens - cb_p))),
                                "f1_cross_baseline_npz_at_0.5": macro_dict(
                                    eval_prob_set(cb_p.astype(np.float32), masks_arr, fovs_arr, sids, subjs, 0.5, pool)
                                )["f1"],
                            }

                rows05 = eval_prob_set(ens, masks_arr, fovs_arr, sids, subjs, 0.5, pool)
                t_m = threshold_for_spec_fast(ens, masks_arr, fovs_arr, TARGET_SPEC)
                rows_m = eval_prob_set(ens, masks_arr, fovs_arr, sids, subjs, t_m, pool)

                # secondary reference (anchors only): mean of fold-level t=0.5 macro metrics
                fold_mean_t05 = None
                if set(item["labels"]) & {"s_theta", "s_fov_diam"} or s == 1.0:
                    fold_means05 = []
                    for f in range(FOLD_MODELS):
                        fr = eval_prob_set(fold_probs[f], masks_arr, fovs_arr, sids, subjs, 0.5, pool)
                        fold_means05.append(macro_dict(fr))
                    fold_mean_t05 = {k: float(np.mean([fm[k] for fm in fold_means05 if fm[k] is not None]))
                                     for k in KEYS}

                for path, rows in ((sdir / "per_image_t05.csv", rows05), (sdir / "per_image_mspec.csv", rows_m)):
                    with open(path, "w", newline="", encoding="utf-8") as fh:
                        writer = csv.DictWriter(fh, fieldnames=["image_id", "subject", "threshold"] + list(METRIC_KEYS))
                        writer.writeheader()
                        writer.writerows(rows)

                np.savez_compressed(sdir / "probs_ens.npz", probs=ens.astype(np.float16),
                                    masks=masks_arr, fovs=fovs_arr, image_ids=np.array(sids),
                                    subjects=np.array(subjs))
                if set(item["labels"]) & {"s_theta", "s_theta_optical", "s_fov_diam"} or s == 1.0:
                    np.savez_compressed(sdir / "probs_folds.npz", fold_probs=np.stack(fold_probs).astype(np.float16),
                                        masks=masks_arr, fovs=fovs_arr, image_ids=np.array(sids),
                                        subjects=np.array(subjs))

                doc = {
                    "arm": arm, "target": target, "s": s, "labels": item["labels"],
                    "at_0.5": macro_dict(rows05),
                    "matched_spec": macro_dict(rows_m),
                    "mspec_threshold": t_m,
                    "mspec_achieved_sp": doc_sp(rows_m),
                    "subject_means_t05": subject_means(rows05, subj_order),
                    "subject_means_mspec": subject_means(rows_m, subj_order),
                    "fold_mean_t05_macro": fold_mean_t05,
                    "n_images": len(sids), "n_subjects": len(subj_order),
                    "elapsed_seconds": round(time.time() - ts, 1),
                    "selfcheck": selfcheck,
                }
                met_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                a, m = doc["at_0.5"], doc["matched_spec"]
                print(f"[{arm} {target} s={stag} {item['labels']}] "
                      f"t05 F1={a['f1']:.4f} clDice={a['cl_dice']:.4f} thin={a['thin_recall']:.4f} | "
                      f"mspec(t={t_m:.3f}) F1={m['f1']:.4f} clDice={m['cl_dice']:.4f} "
                      f"({doc['elapsed_seconds']:.0f}s)", flush=True)
                rows_summary.append({"s": s, "labels": ",".join(item["labels"]),
                                     **{f"t05_{k}": a[k] for k in KEYS},
                                     **{f"mspec_{k}": m[k] for k in KEYS},
                                     "mspec_t": round(t_m, 6)})

            # merge with any existing scale directories so partial runs never shrink summary_scales.csv
            all_rows = {float(r["s"]): r for r in rows_summary}
            for mpath in sorted(tdir.glob("s_*/metrics.json")):
                sv = round(float(json.loads(mpath.read_text(encoding="utf-8"))["s"]), 4)
                if sv not in all_rows:
                    doc = json.loads(mpath.read_text(encoding="utf-8"))
                    all_rows[sv] = {"s": sv, "labels": ",".join(doc.get("labels", [])),
                                    **{f"t05_{k}": doc["at_0.5"][k] for k in KEYS},
                                    **{f"mspec_{k}": doc["matched_spec"][k] for k in KEYS},
                                    "mspec_t": doc["mspec_threshold"]}
            rows_summary = [all_rows[k] for k in sorted(all_rows)]
            with open(tdir / "summary_scales.csv", "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows_summary[0].keys()))
                writer.writeheader()
                writer.writerows(rows_summary)
            manifest["targets"][target] = {
                "n_scales_done": len(rows_summary), "elapsed_min": round((time.time() - t_target_start) / 60.0, 2),
            }
            (out_root / arm / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"[{arm} {target}] ALL DONE in {manifest['targets'][target]['elapsed_min']} min", flush=True)

    # free GPU memory before next process
    for m in models:
        del m
    torch.cuda.empty_cache()


def doc_sp(rows: list[dict]) -> float:
    return float(np.mean([r["sp"] for r in rows]))


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["L0", "P2"])
    ap.add_argument("--mode", required=True, choices=["curve", "anchors"])
    ap.add_argument("--source-root", default=None)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--extra-scales", default=None, help="comma-separated exact scale values (overrides plan)")
    ap.add_argument("--targets", default="STARE,CHASEDB1")
    args = ap.parse_args(argv)
    src = Path(args.source_root) if args.source_root else Path(
        "runs/s2a_l0_maxpool" if args.arm == "L0" else "runs/p2_scale_u03_16"
    )
    audit = json.loads(Path("runs/p0_fov_audit/summary.json").read_text(encoding="utf-8"))
    extra = [float(x) for x in args.extra_scales.split(",")] if args.extra_scales else None
    run_arm(args.arm, src, args.mode, Path(args.out_root), args.device, audit,
            extra_scales=extra, targets_csv=args.targets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
