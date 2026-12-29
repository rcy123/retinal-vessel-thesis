"""Evaluate k-conditioned model (M1) on pre-registered test conditions (T1,T2,T3,T4a,T4b).

All scoring on ORIGINAL target GT and ORIGINAL official FOV (exploratory STARE/CHASE only;
HRF hard-blocked). Pre-registered in PRE_REGISTRATION_MODULE_A.md.

Usage:
  UDGW_DATA_ROOT=/hy-tmp/.../dataset python tools/eval_k_conditioned.py \
      --source-root runs/m1_phys_x1 --out-root runs/m1_k_eval --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from udgw.config import RunConfig  # noqa: E402
from udgw.data import PreprocessState, apply_preprocessor, discover, load_fov, load_mask, load_rgb  # noqa: E402
from udgw.fov import resolve_fov  # noqa: E402
from udgw.infer import sliding_window_predict  # noqa: E402
from udgw.models import build_model  # noqa: E402
from udgw.train import load_checkpoint  # noqa: E402
from cross_scale_eval import KEYS, TARGET_SPEC, eval_prob_set, macro_dict, resize_for_scale, threshold_for_spec_fast  # noqa: E402
from udgw.metrics import METRIC_KEYS  # noqa: E402


def run(source_root: Path, out_root: Path, device: str, audit: dict) -> None:
    if any(t == "HRF" for t in ()):
        raise SystemExit("never")
    dev = torch.device(device)
    models, states = [], []
    meta = []
    for f in range(5):
        p = source_root / f"fold_{f}" / "best.pt"
        ck = load_checkpoint(p)
        cfg = RunConfig.from_dict(ck["config"])
        m = build_model(cfg.model.name, cfg.model.params).to(dev)
        m.load_state_dict(ck["model_state"])
        m.eval()
        models.append(m)
        states.append(PreprocessState.from_dict(ck["preprocess_state"]))
        meta.append({"fold": f, "best_epoch": ck["best"]["epoch"], "n_params": sum(x.numel() for x in m.parameters() if x.requires_grad)})
    cfg0 = RunConfig.from_dict(load_checkpoint(source_root / "fold_0" / "best.pt")["config"])
    ppd_drive = float(audit["angular_scale"]["DRIVE"]["ppd_official_basis"])

    manifest = {"source_root": str(source_root), "models": meta, "conditions": {}}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for target in ("STARE", "CHASEDB1"):
            info = audit["angular_scale"][target]
            s_th = round(float(info["s_align_official_basis"]), 4)
            k_phys = float(info["ppd_official_basis"]) / ppd_drive
            # (condition_id, s_test, k_value, description)
            conds = [
                ("M1-T1", 1.0, 1.0, "native input, k=1.0 (fixed pixel-frequency grid ablation)"),
                ("M1-T2", 1.0, k_phys, f"native input, physical k={k_phys:.4f} (main route-II test)"),
                ("M1-T3", 1.0, 1.0 / k_phys, f"native input, inverse k={1.0/k_phys:.4f} (direction ablation)"),
                ("M1-T4a", s_th, s_th * k_phys, f"s_theta={s_th} pre-scaled input, k={s_th*k_phys:.4f} (residual route-I)"),
                ("M1-T4b", s_th, 1.0, f"s_theta={s_th} pre-scaled input, k=1.0 ablation"),
            ]
            tdir = out_root / "M1" / target
            tdir.mkdir(parents=True, exist_ok=True)
            index = discover(cfg0.resolve_data_root(), target)
            sids = index.ids()
            subjs = [index.get(sid).subject for sid in sids]
            masks_arr = np.stack([load_mask(index.get(sid).mask) for sid in sids])
            fovs_arr = np.stack([resolve_fov(load_rgb(index.get(sid).image), load_fov(index.get(sid).fov)) for sid in sids])
            h0, w0 = masks_arr.shape[1:]
            subj_order = sorted(set(subjs))

            manifest["conditions"][target] = {}
            for cid, s_test, k_val, desc in conds:
                cdir = tdir / cid
                cdir.mkdir(parents=True, exist_ok=True)
                met_p = cdir / "metrics.json"
                if met_p.exists():
                    print(f"[{target} {cid}] cached skip", flush=True)
                    continue
                fold_probs = []
                for f in range(5):
                    fp = []
                    for sid in sids:
                        rgb = load_rgb(index.get(sid).image)
                        rgb_in = resize_for_scale(rgb, s_test) if s_test != 1.0 else rgb
                        im = apply_preprocessor(rgb_in, states[f])
                        p_s = sliding_window_predict(models[f], im, patch_size=cfg0.infer.patch_size,
                                                     stride=cfg0.infer.stride, device=dev,
                                                     batch_size=48, amp=False, k_value=float(k_val))
                        p_native = cv2.resize(p_s, (w0, h0), interpolation=cv2.INTER_LINEAR) if s_test != 1.0 else p_s
                        fp.append(p_native.astype(np.float32))
                    fold_probs.append(np.stack(fp))
                ens = np.mean(np.stack(fold_probs), axis=0)
                rows05 = eval_prob_set(ens, masks_arr, fovs_arr, sids, subjs, 0.5, pool)
                tm = threshold_for_spec_fast(ens, masks_arr, fovs_arr, TARGET_SPEC)
                rows_m = eval_prob_set(ens, masks_arr, fovs_arr, sids, subjs, tm, pool)
                for path, rows in ((cdir / "per_image_t05.csv", rows05), (cdir / "per_image_mspec.csv", rows_m)):
                    with open(path, "w", newline="", encoding="utf-8") as fh:
                        w = csv.DictWriter(fh, fieldnames=["image_id", "subject", "threshold"] + list(METRIC_KEYS))
                        w.writeheader()
                        w.writerows(rows)
                np.savez_compressed(cdir / "probs_ens.npz", probs=ens.astype(np.float16), masks=masks_arr,
                                    fovs=fovs_arr, image_ids=np.array(sids), subjects=np.array(subjs))
                doc = {"cid": cid, "desc": desc, "s_test": s_test, "k_value": float(k_val),
                       "at_0.5": macro_dict(rows05), "matched_spec": macro_dict(rows_m), "mspec_t": round(tm, 6)}
                met_p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                print(f"[{target} {cid}] k={k_val:.4f} s={s_test:.4f} | t05 F1={doc['at_0.5']['f1']:.4f} "
                      f"clD={doc['at_0.5']['cl_dice']:.4f} | ms F1={doc['matched_spec']['f1']:.4f} clD={doc['matched_spec']['cl_dice']:.4f}", flush=True)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv := None)
    audit = json.loads(Path("runs/p0_fov_audit/summary.json").read_text(encoding="utf-8"))
    run(Path(args.source_root), Path(args.out_root), args.device, audit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
