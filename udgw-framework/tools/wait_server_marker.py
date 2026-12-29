"""Resilient short-SSH monitor that waits for a server log marker.

Avoids 1-hour SSH sessions (which get reset by gateway). Each probe opens a short
SSH connection (~1 s), records GPU/fold progress to runs/monitor/server_watch.jsonl,
checks that training processes are still alive while fit is unfinished, and exits
as soon as the completion marker (or a nonzero rc marker) appears.

Usage:
  python tools/wait_server_marker.py --marker-file m1_pipeline.log --marker END_M1_K_EVAL --timeout-min 100
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

SSH = [
    "C:/Windows/System32/OpenSSH/ssh.exe", "-F", "D:/undergraduate_files/udgw_deploy/ssh_config",
    "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=5", "udgw3090",
]

REMOTE_SNAPSHOT = r"""
import json, os, subprocess
run_dir = "/hy-tmp/udgw-work/udgw-framework/runs"
out = {"ts": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z")}
try:
    g = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu", "--format=csv,noheader,nounits"], text=True).strip()
    out["gpu"] = [x.strip() for x in g.split(",")[0].split(",")]
except Exception as e:
    out["gpu_err"] = str(e)
for key, name in (("p2", "p2_scale_u03_16"), ("m1", "m1_phys_x1")):
    eps, best_aucs = [], []
    for k in range(5):
        hp = os.path.join(run_dir, name, f"fold_{k}", "history.jsonl")
        if os.path.exists(hp):
            ls = [json.loads(l) for l in open(hp) if l.strip()]
            if ls:
                eps.append(ls[-1]["epoch"])
                best_aucs.append(round(max(r["macro_auc"] for r in ls), 5))
            else:
                eps.append(0); best_aucs.append(None)
        else:
            eps.append(0); best_aucs.append(None)
    out[key + "_eps"] = eps
    out[key + "_best_aucs"] = best_aucs
for lf in ("m1_pipeline.log", "official_p2_pipeline.log"):
    p = os.path.join(run_dir, lf)
    out[lf] = open(p, errors="ignore").read() if os.path.exists(p) else ""
for lf in ("m1_fit.log", "m1_k_eval.log"):
    p = os.path.join(run_dir, lf)
    out[lf + "_tail"] = open(p, errors="ignore").read().splitlines()[-3:] if os.path.exists(p) else []
ps = subprocess.check_output(["ps", "-eo", "args"], text=True)
out["fit_procs"] = sum(1 for l in ps.splitlines() if "fit(cfg" in l and l.startswith("/") )
# more reliable count via pgrep on python procs
ps2 = subprocess.check_output(["ps", "-eo", "comm,args"], text=True).splitlines()
out["fit_py_procs"] = sum(1 for l in ps2 if l.strip().startswith("python") and "fit(cfg" in l)
out["kf_eval_procs"] = sum(1 for l in ps2 if "tools/eval_k_conditioned.py" in l and "python" in l and "ps -eo" not in l)
print(json.dumps(out))
"""


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--marker-file", default="m1_pipeline.log")
    ap.add_argument("--marker", default="END_M1_K_EVAL")
    ap.add_argument("--timeout-min", type=float, default=100.0)
    ap.add_argument("--interval-s", type=float, default=25.0)
    args = ap.parse_args()

    mdir = Path("runs/monitor")
    mdir.mkdir(parents=True, exist_ok=True)
    log_path = mdir / "server_watch.jsonl"
    t0 = time.time()
    n = 0

    while time.time() - t0 < args.timeout_min * 60:
        n += 1
        try:
            r = subprocess.run(SSH + ["/hy-tmp/udgw-work/venv/bin/python -"], input=REMOTE_SNAPSHOT,
                               capture_output=True, text=True, timeout=25)
            if r.returncode == 0 and r.stdout.strip():
                snap = json.loads(r.stdout.strip().splitlines()[-1])
            else:
                snap = {"probe_err": (r.stderr or "")[:200]}
        except Exception as e:
            snap = {"probe_exc": str(e)[:200]}

        snap["probe_wall_ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(snap, ensure_ascii=False) + "\n")

        if n % 4 == 1 or "probe_err" in snap:
            print(f"[{snap.get('probe_wall_ts')}] m1_eps={snap.get('m1_eps')} gpu={snap.get('gpu')} "
                  f"fit_py={snap.get('fit_py_procs')} kf_eval={snap.get('kf_eval_procs')}", flush=True)

        plog = snap.get(args.marker_file, "")
        for line in plog.splitlines():
            if line.startswith(args.marker + " rc="):
                rc = int(line.split("rc=")[1].split()[0])
                print(f"MARKER FOUND: {line}", flush=True)
                return 0 if rc == 0 else 3

        # crash detection: past fit start, not finished fit, and zero fit python procs and not k eval running
        if "END_M1_FIT" not in plog and "M1_FIT_START" in plog and n >= 2:
            if snap.get("fit_py_procs", 99) == 0 and snap.get("kf_eval_procs", 99) == 0 and "probe_err" not in snap and "probe_exc" not in snap:
                # could be between fit done and writing marker (val eval still running in parent python)
                # only declare crash if m1_fit.log tail shows Traceback or exited failure
                tail_txt = " ".join(snap.get("m1_fit.log_tail", []))
                if "Traceback" in tail_txt or "failed" in tail_txt.lower():
                    print("CRASH DETECTED in m1_fit.log tail:", tail_txt, flush=True)
                    return 2

        time.sleep(args.interval_s)

    print("WATCHER TIMEOUT", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
