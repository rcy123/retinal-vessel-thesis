"""Run N cross-validation folds concurrently on one GPU (e.g. 24GB RTX 3090).

Each fold runs in its own subprocess (`udgw train --config ...`) with its own run
directory. Because PatchDataset randomness is indexed by (seed, epoch, index) and
fit() enables deterministic algorithms, running folds concurrently does not alter
per-fold math compared with sequential execution (given sufficient free VRAM).

After all folds finish, evaluates best.pt on the source validation split
sequentially (short; writes ledger entries in one process safely) and writes the
merged OOF CSV and OOF probability NPZ, mirroring tools/run_p2.py.

Usage (Linux server):
  UDGW_DATA_ROOT=/home/user/udgw-work/dataset \
  python tools/run_folds_parallel.py --config-glob 'configs/p2/scale_u03_16_fold*.json' \
      --out-csv runs/oof_p2_scale_u03_16.csv --out-npz runs/oof_probs_p2_scale_u03_16.npz \
      --parallel 5 --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from udgw.config import RunConfig  # noqa: E402
from udgw.evaluate import evaluate_run  # noqa: E402
from udgw.metrics import METRIC_KEYS  # noqa: E402
from udgw.stats import merge_oof  # noqa: E402
from working_point import analyse as wp_analyse  # noqa: E402


def fold_done(run_dir: Path, epochs: int) -> bool:
    s = run_dir / "summary.json"
    if not s.exists():
        return False
    try:
        return json.loads(s.read_text(encoding="utf-8")).get("last_epoch") == epochs
    except json.JSONDecodeError:
        return False


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-glob", required=True)
    ap.add_argument("--parallel", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--wp-json", default=None)
    args = ap.parse_args(argv)

    cfg_paths = sorted(Path(p) for p in __import__("glob").glob(args.config_glob))
    if not cfg_paths:
        raise SystemExit(f"no configs matched {args.config_glob}")
    cfgs = [RunConfig.load(p) for p in cfg_paths]
    run_dirs = [c.resolve_run_dir() for c in cfgs]
    log_dir = run_dirs[0].parent / "_parallel_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    queue = list(range(len(cfgs)))
    running: dict[int, tuple[subprocess.Popen, object, float]] = {}
    t_all = time.time()

    while queue or running:
        while queue and len(running) < args.parallel:
            i = queue.pop(0)
            if fold_done(run_dirs[i], cfgs[i].train.epochs):
                print(f"[fold {i}] already complete -> skip", flush=True)
                continue
            log_f = open(log_dir / f"fold_{i}.log", "w", encoding="utf-8")
            py_code = (
                "import sys; from udgw.config import RunConfig; from udgw.train import fit; "
                "cfg = RunConfig.load(sys.argv[1]); "
                "fit(cfg, device=sys.argv[2], resume=( __import__('pathlib').Path(cfg.resolve_run_dir()) / 'latest.pt').exists())"
            )
            cmd = [sys.executable, "-c", py_code, str(cfg_paths[i]), args.device]
            import os
            child_env = os.environ.copy()
            src_dir = str(Path(__file__).resolve().parents[1] / "src")
            child_env["PYTHONPATH"] = src_dir + (os.pathsep + child_env["PYTHONPATH"] if child_env.get("PYTHONPATH") else "")
            proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=child_env)
            running[i] = (proc, log_f, time.time())
            print(f"[fold {i}] started pid={proc.pid} -> {log_dir / f'fold_{i}.log'}", flush=True)
            time.sleep(3.0)  # stagger CUDA init to avoid simultaneous cuDNN benchmark spikes

        done_keys = []
        for i, (proc, log_f, t0) in running.items():
            rc = proc.poll()
            if rc is not None:
                log_f.close()
                ok = rc == 0 and fold_done(run_dirs[i], cfgs[i].train.epochs)
                print(f"[fold {i}] exited rc={rc} ok={ok} in {(time.time() - t0) / 60:.1f} min", flush=True)
                if not ok:
                    raise SystemExit(f"fold {i} failed; see {log_dir / f'fold_{i}.log'}")
                done_keys.append(i)
        for i in done_keys:
            del running[i]
        if running or queue:
            time.sleep(5.0)

    # Sequential validation evaluation on source val split (no GPU memory contention)
    csvs, npzs = [], []
    for c, rd in zip(cfgs, run_dirs):
        ev_dir = rd / "eval_val"
        csv_p, npz_p = ev_dir / "per_image_val.csv", ev_dir / "probs_val.npz"
        if not (csv_p.exists() and npz_p.exists()):
            ev = evaluate_run(rd, checkpoint="best", split="val", device=args.device, save_probs=True)
            print(f"[eval {rd}] val f1={ev['metrics']['f1']['mean']:.5f} auc={ev['metrics']['auc_roc']['mean']:.5f}", flush=True)
        csvs.append(csv_p)
        npzs.append(npz_p)

    merged = merge_oof(csvs, expected_ids=None)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image_id"] + METRIC_KEYS, extrasaction="ignore")
        writer.writeheader()
        for iid in sorted(merged):
            writer.writerow({"image_id": iid, **merged[iid]})

    probs, masks, fovs, ids = [], [], [], []
    for p in npzs:
        z = np.load(p, allow_pickle=False)
        probs.append(z["probs"])
        masks.append(z["masks"])
        fovs.append(z["fovs"])
        ids.extend(str(x) for x in z["image_ids"])
    order = np.argsort(np.asarray(ids))
    out_npz = Path(args.out_npz)
    np.savez_compressed(out_npz, probs=np.concatenate(probs, axis=0)[order],
                        masks=np.concatenate(masks, axis=0)[order],
                        fovs=np.concatenate(fovs, axis=0)[order], image_ids=np.asarray(ids)[order])
    z = np.load(out_npz)
    wp = wp_analyse(z["probs"], z["masks"], z["fovs"], {}, target_spec=None, sweep=0)
    if args.wp_json:
        Path(args.wp_json).write_text(json.dumps(wp, indent=2) + "\n", encoding="utf-8")
    print(f"ALL FOLDS DONE in {(time.time() - t_all) / 60:.1f} min. OOF F1={wp['at_0.5']['f1']:.5f} "
          f"clDice={wp['at_0.5']['cl_dice']:.5f} AUC={wp['threshold_free']['auc_roc']:.5f} "
          f"sp@0.5={wp['at_0.5']['specificity']:.5f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
