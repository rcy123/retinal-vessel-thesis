"""Record a timestamped monitoring snapshot of local 4060 and remote 3090 jobs.

Appends one JSON line per call to runs/monitor/monitor_log.jsonl and prints a brief summary.
Read-only with respect to experiments and protocol ledgers.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SSH = [
    "C:/Windows/System32/OpenSSH/ssh.exe", "-F", "D:/undergraduate_files/udgw_deploy/ssh_config",
    "-o", "BatchMode=yes", "udgw3090",
]

REMOTE_PY = r"""
import json, glob, os, subprocess
snap = {}
try:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu", "--format=csv,noheader,nounits"], text=True)
    vals = [float(x.strip()) for x in out.strip().split(",")[0:4]]
    snap["gpu"] = {"mem_used_mib": vals[0], "util_pct": vals[1], "power_w": vals[2], "temp_c": vals[3]}
except Exception as e:
    snap["gpu_error"] = str(e)
def fold_stats(run_name):
    folds = {}
    base = f"/hy-tmp/udgw-work/udgw-framework/runs/{run_name}"
    for k in range(5):
        hp = os.path.join(base, f"fold_{k}", "history.jsonl")
        if os.path.exists(hp):
            lines = [l for l in open(hp).read().splitlines() if l.strip()]
            if lines:
                last = json.loads(lines[-1])
                best = max(json.loads(l)["macro_auc"] for l in lines)
                folds[str(k)] = {"ep": last["epoch"], "last_auc": round(last["macro_auc"], 5),
                                 "best_auc": round(best, 5), "best_ep": last["best_epoch"]}
                continue
        folds[str(k)] = {"ep": 0}
    return folds

snap["p2_folds"] = fold_stats("p2_scale_u03_16")
snap["m1_folds"] = fold_stats("m1_phys_x1")
for name in ("official_p2_pipeline.log", "official_p2_fit.log", "official_p2_cross.log", "m1_pipeline.log", "m1_fit.log", "m1_k_eval.log"):
    p = os.path.join("/hy-tmp/udgw-work/udgw-framework/runs", name)
    if os.path.exists(p):
        lines = [l for l in open(p, errors="ignore").read().splitlines() if l.strip()]
        snap[name] = lines[-3:]
print(json.dumps(snap))
"""


def main() -> int:
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    snap: dict = {"ts": now}
    for nv in ("C:/Windows/System32/nvidia-smi.exe", "nvidia-smi"):
        try:
            out = subprocess.check_output(
                [nv, "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu",
                 "--format=csv,noheader,nounits"], text=True, timeout=10,
            )
            def _f(tok):
                tok = tok.strip()
                return float(tok) if tok not in ("[N/A]", "N/A", "") else None
            v = [_f(x) for x in out.strip().splitlines()[0].split(",")]
            snap["local_gpu"] = {"mem_used_mib": v[0], "util_pct": v[1], "power_w": v[2], "temp_c": v[3]}
            break
        except Exception as e:
            snap["local_gpu_error"] = str(e)

    pipe_log = ROOT / "runs/p1_p2_pipeline.log"
    if pipe_log.exists():
        snap["local_pipeline_lines"] = pipe_log.read_text(encoding="utf-8", errors="ignore").splitlines()[-4:]
    flag = ROOT / "runs/local_p2_preempted_for_3090.json"
    snap["local_p2_preempted"] = flag.exists()
    try:
        r = subprocess.run(SSH + ["/hy-tmp/udgw-work/venv/bin/python -"], input=REMOTE_PY,
                           capture_output=True, text=True, timeout=30)
        if r.returncode == 0 and r.stdout.strip():
            snap["server"] = json.loads(r.stdout.strip().splitlines()[-1])
        else:
            snap["server_error"] = (r.stderr or r.stdout)[:300]
    except Exception as e:
        snap["server_error"] = str(e)

    mdir = ROOT / "runs/monitor"
    mdir.mkdir(parents=True, exist_ok=True)
    with open(mdir / "monitor_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(snap, ensure_ascii=False) + "\n")

    print(f"[{now}] local_gpu={snap.get('local_gpu')} preempted={snap['local_p2_preempted']}")
    srv = snap.get("server", {})
    if srv:
        print(f"  server_gpu={srv.get('gpu')}")
        print(f"  p2_folds={srv.get('p2_folds')}")
        if any(v.get("ep", 0) > 0 for v in srv.get("m1_folds", {}).values()):
            print(f"  m1_folds={srv.get('m1_folds')}")
        for k in ("official_p2_pipeline.log", "official_p2_cross.log", "m1_pipeline.log", "m1_k_eval.log"):
            if k in srv and srv[k]:
                print(f"  {k}: {srv[k][-1][:180]}")
    else:
        print("  server_error:", snap.get("server_error"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
