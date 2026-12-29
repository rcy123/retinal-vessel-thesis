"""Zero-training k dose-response sweep on pre-trained M1 checkpoints (pre-registered).

Keeps target input images at native resolution (s=1); varies only the scalar k
passed to the module. Exploratory STARE/CHASEDB1 only (HRF never touched).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from udgw.config import RunConfig  # noqa: E402
from udgw.data import PreprocessState, apply_preprocessor, discover, load_fov, load_mask, load_rgb  # noqa: E402
from udgw.fov import resolve_fov  # noqa: E402
from udgw.infer import sliding_window_predict  # noqa: E402
from udgw.metrics import METRIC_KEYS  # noqa: E402
from udgw.models import build_model  # noqa: E402
from udgw.train import load_checkpoint  # noqa: E402
from cross_scale_eval import KEYS, TARGET_SPEC, eval_prob_set, macro_dict, threshold_for_spec_fast  # noqa: E402

K_GRID = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.6, 3.0]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", default="runs/m1_phys_x1")
    ap.add_argument("--out-root", default="runs/m1_ksweep")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    done_log = out_root / "done.log"
    try:
        audit = json.loads(Path("runs/p0_fov_audit/summary.json").read_text(encoding="utf-8"))
        dev = torch.device(args.device)
        src = Path(args.source_root)
        models, states = [], []
        for f in range(5):
            ck = load_checkpoint(src / f"fold_{f}" / "best.pt")
            cfg = RunConfig.from_dict(ck["config"])
            m = build_model(cfg.model.name, cfg.model.params).to(dev)
            m.load_state_dict(ck["model_state"])
            m.eval()
            models.append(m)
            states.append(PreprocessState.from_dict(ck["preprocess_state"]))
        cfg0 = RunConfig.from_dict(load_checkpoint(src / "fold_0" / "best.pt")["config"])
        ppd_drive = float(audit["angular_scale"]["DRIVE"]["ppd_official_basis"])

        summary = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            for target in ("STARE", "CHASEDB1"):
                info = audit["angular_scale"][target]
                k_phys_exact = float(info["ppd_official_basis"]) / ppd_drive
                ks = sorted({round(k, 4) for k in K_GRID} | {round(k_phys_exact, 4)})
                tdir = out_root / target
                tdir.mkdir(parents=True, exist_ok=True)
                index = discover(cfg0.resolve_data_root(), target)
                sids = index.ids()
                subjs = [index.get(sid).subject for sid in sids]
                masks_arr = np.stack([load_mask(index.get(sid).mask) for sid in sids])
                fovs_arr = np.stack([resolve_fov(load_rgb(index.get(sid).image), load_fov(index.get(sid).fov)) for sid in sids])
                prepped = [apply_preprocessor(load_rgb(index.get(sid).image), states[f]) for f in range(5) for sid in sids]

                summary[target] = []
                for k in ks:
                    fold_probs = []
                    for f in range(5):
                        fp = []
                        for i in range(len(sids)):
                            im = prepped[f * len(sids) + i]
                            p = sliding_window_predict(models[f], im, patch_size=cfg0.infer.patch_size,
                                                       stride=cfg0.infer.stride, device=dev, batch_size=48,
                                                       amp=False, k_value=float(k))
                            fp.append(p.astype(np.float32))
                        fold_probs.append(np.stack(fp))
                    ens = np.mean(np.stack(fold_probs), axis=0)
                    rows05 = eval_prob_set(ens, masks_arr, fovs_arr, sids, subjs, 0.5, pool)
                    tm = threshold_for_spec_fast(ens, masks_arr, fovs_arr, TARGET_SPEC)
                    rows_m = eval_prob_set(ens, masks_arr, fovs_arr, sids, subjs, tm, pool)
                    sdir = tdir / f"k_{k:.4f}"
                    sdir.mkdir(exist_ok=True)
                    for fname, rows in (("per_image_t05.csv", rows05), ("per_image_mspec.csv", rows_m)):
                        with open(sdir / fname, "w", newline="", encoding="utf-8") as fh:
                            w = csv.DictWriter(fh, fieldnames=["image_id", "subject", "threshold"] + list(METRIC_KEYS))
                            w.writeheader()
                            w.writerows(rows)
                    doc = {"target": target, "k": k, "k_phys_exact": k_phys_exact,
                           "is_k_phys": abs(k - round(k_phys_exact, 4)) < 1e-6,
                           "at_0.5": macro_dict(rows05), "matched_spec": macro_dict(rows_m), "mspec_t": round(tm, 6)}
                    (sdir / "metrics.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                    summary[target].append({"k": k, "is_k_phys": doc["is_k_phys"],
                                            "f1_t05": round(doc["at_0.5"]["f1"], 5), "cl_dice_t05": round(doc["at_0.5"]["cl_dice"], 5),
                                            "f1_mspec": round(doc["matched_spec"]["f1"], 5), "cl_dice_mspec": round(doc["matched_spec"]["cl_dice"], 5),
                                            "auc": round(doc["at_0.5"]["auc_roc"], 5)})
                    print(f"[{target} k={k:.4f}{' *KPHYS*' if doc['is_k_phys'] else ''}] "
                          f"t05 F1={doc['at_0.5']['f1']:.4f} clD={doc['at_0.5']['cl_dice']:.4f} | "
                          f"ms F1={doc['matched_spec']['f1']:.4f} clD={doc['matched_spec']['cl_dice']:.4f}", flush=True)

        (out_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        done_log.write_text(f"K_SWEEP_DONE rc=0 {__import__('time').strftime('%Y-%m-%dT%H:%M:%S')}\n", encoding="utf-8")
        print("ALL K-SWEEP DONE", flush=True)
        return 0
    except Exception as e:
        done_log.write_text(f"K_SWEEP_DONE rc=1 {e}\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
