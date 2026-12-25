"""Short-SSH resilient watcher for Plan B server orchestrator (done & fail JSON markers)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SSH = [
    "C:/Windows/System32/OpenSSH/ssh.exe", "-F", "D:/undergraduate_files/udgw_deploy/ssh_config",
    "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "udgw3090",
]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")

REMOTE_PY = r"""
import json, os, subprocess
root = "/hy-tmp/udgw-work/udgw-framework/runs"
pb = os.path.join(root, "planb")
out = {"ts": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z")}
out["done"] = None
out["fail"] = None
for key, fn in (("done", "PLANB_TRAIN_M2_DONE.json"), ("fail", "PLANB_STAGE_FAIL.json")):
    p = os.path.join(pb, fn)
    if os.path.exists(p):
        out[key] = json.load(open(p))
try:
    out["gpu"] = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu", "--format=csv,noheader"], text=True, timeout=10).strip()
except Exception as e:
    out["gpu"] = str(e)
olog = os.path.join(pb, "orchestrator.log")
out["orch_tail"] = open(olog, errors="ignore").read().splitlines()[-6:] if os.path.exists(olog) else []
# fold epoch progress across running dirs
folds = {}
for name in ("stare_src_p2", "m2_x12", "m2_x123"):
    d = os.path.join(root, name)
    if not os.path.isdir(d):
        continue
    arr = []
    for k in range(5):
        hp = os.path.join(d, f"fold_{k}", "history.jsonl")
        if os.path.exists(hp):
            lines = [l for l in open(hp) if l.strip()]
            arr.append(len(lines))
        else:
            arr.append(0)
    folds[name] = arr
# also any m2 winner run dirs
for name in os.listdir(root):
    if name.startswith("m2_") and name not in folds and os.path.isdir(os.path.join(root, name)) and name in ("m2_x12", "m2_x123", "m2_phys_x1"):
        continue
out["epochs"] = folds
ps = subprocess.check_output(["ps", "-eo", "comm,args"], text=True).splitlines()
out["fit_py_procs"] = sum(1 for l in ps if l.strip().startswith("python") and "fit(cfg" in l)
for lg in ("m2_winner_fit.log", "stare_src_fit.log", "m2_full_eval.log", "stare_src_eval.log", "m2_probe_select.log"):
    p = os.path.join(pb, lg)
    out[lg + "_tail"] = open(p, errors="ignore").read().splitlines()[-2:] if os.path.exists(p) else []
print(json.dumps(out, ensure_ascii=False))
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout-min", type=float, default=360.0)
    ap.add_argument("--interval-s", type=float, default=30.0)
    args = ap.parse_args()
    mdir = Path("runs/monitor")
    mdir.mkdir(parents=True, exist_ok=True)
    log_p = mdir / "planb_server_watch.jsonl"
    t0 = time.time()
    n = 0
    while time.time() - t0 < args.timeout_min * 60:
        n += 1
        try:
            r = subprocess.run(SSH + ["/hy-tmp/udgw-work/venv/bin/python -"], input=REMOTE_PY,
                               capture_output=True, text=True, timeout=30, env=ENV)
            snap = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else {"probe_err": (r.stderr or "")[:200]}
        except Exception as e:
            snap = {"probe_exc": str(e)[:200]}
        snap["local_probe_ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with open(log_p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(snap, ensure_ascii=False) + "\n")
        if n % 4 == 1 or snap.get("done") or snap.get("fail"):
            print(f"[{snap['local_probe_ts']}] gpu={snap.get('gpu')} fit_py={snap.get('fit_py_procs')} epochs={snap.get('epochs')}", flush=True)
            for line in snap.get("orch_tail", [])[-2:]:
                print("   orch:", line, flush=True)
        if snap.get("done"):
            print("SERVER PLAN B DONE MARKER FOUND:", json.dumps(snap["done"], ensure_ascii=False), flush=True)
            return 0
        if snap.get("fail"):
            print("SERVER PLAN B FAIL MARKER FOUND:", json.dumps(snap["fail"], ensure_ascii=False), flush=True)
            return 2
        time.sleep(args.interval_s)
    print("WATCHER TIMEOUT", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
