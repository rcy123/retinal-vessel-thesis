"""Download slim inference checkpoints from 3090 server one-by-one via scp."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCP = r"C:\Windows\System32\OpenSSH\scp.exe"
CFG = r"D:\undergraduate_files\udgw_deploy\ssh_config"
REMOTE_BASE = "/root/udgw_ckpt_backup_slim"
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")


def remote_size(remote: str) -> int:
    out = subprocess.check_output(
        [r"C:\Windows\System32\OpenSSH\ssh.exe", "-F", CFG, "-o", "ConnectTimeout=10",
         "udgw3090", f"stat -c %s {remote}"],
        text=True, timeout=30, env=ENV,
    )
    return int(out.strip())


def main() -> None:
    total_ok = 0
    for arm in ("p2_scale_u03_16", "m1_phys_x1"):
        for k in range(5):
            rel = f"{arm}/fold_{k}"
            local = ROOT / "runs" / arm / f"fold_{k}" / "best_infer.pt"
            local.parent.mkdir(parents=True, exist_ok=True)
            rsize = remote_size(f"{REMOTE_BASE}/{rel}/best.pt")
            if local.exists() and local.stat().st_size == rsize:
                print(f"SKIP {rel} (already complete, {rsize} bytes)", flush=True)
                total_ok += 1
                continue
            t0 = time.time()
            for attempt in range(3):
                tmp = local.with_suffix(".pt.part")
                r = subprocess.run(
                    [SCP, "-F", CFG, "-o", "ConnectTimeout=15",
                     f"udgw3090:{REMOTE_BASE}/{rel}/best.pt", str(tmp)],
                    timeout=1800, env=ENV,
                )
                if r.returncode == 0 and tmp.exists() and tmp.stat().st_size == rsize:
                    tmp.replace(local)
                    print(f"OK {rel} in {time.time()-t0:.0f}s ({rsize/1e6:.1f} MB)", flush=True)
                    total_ok += 1
                    break
                print(f"RETRY {rel} attempt {attempt+1} rc={r.returncode}", flush=True)
                time.sleep(5)
            else:
                print(f"FAIL {rel} after 3 attempts", flush=True)
    print(f"PULL_SLIM_FINISHED ok={total_ok}/10", flush=True)
    sys.exit(0 if total_ok == 10 else 1)


if __name__ == "__main__":
    main()
