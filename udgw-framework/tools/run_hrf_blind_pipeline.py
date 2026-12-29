"""Two-stage local driver for the one-shot HRF blind test on the 3090 server.

Stage `upload-and-run` (run AFTER PRE_REGISTRATION_HRF_BLIND.md is committed and Plan B completed):
  1. Assert local authoritative ledger has NO blind record for HRF.
  2. Assert PRE_REGISTRATION_HRF_BLIND.md is committed and clean in git.
  3. Assert server checkpoint sha256 fingerprints match frozen pre-registration meta.
  4. Upload HRF dataset & audited FOV PNGs to an ISOLATED server path (used only by blind script).
  5. Copy local authoritative registry/ledger to a fresh server blind-protocol dir (verify no blind rec there).
  6. Launch hrf_blind_run.py via nohup on server with --pr-commit = current git HEAD.
  (The blind script itself writes ledger & marks registry probed only after all outputs verified.)

Stage `collect` (run after server writes BLIND_BATCH_COMPLETE.json):
  1. Pull summary JSON, completion JSON, per-image CSVs, and blind overlay PNG from server.
  2. Merge blind ledger entry and updated HRF registry entry into local authoritative runs/protocol/.
  3. Assert local ledger now has exactly 1 blind record for HRF and framework refuses second use.
  4. Copy overlay PNG to thesis figures_planb/ directory.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from udgw.protocol import EvaluationLedger, RoleRegistry  # noqa: E402

SSH = ["C:/Windows/System32/OpenSSH/ssh.exe", "-F", "D:/undergraduate_files/udgw_deploy/ssh_config",
       "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "udgw3090"]
SCP = ["C:/Windows/System32/OpenSSH/scp.exe", "-F", "D:/undergraduate_files/udgw_deploy/ssh_config",
       "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")


def run_remote(cmd: str, timeout: int = 120) -> str:
    r = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout, env=ENV)
    if r.returncode != 0:
        raise RuntimeError(f"Remote command failed rc={r.returncode}: {cmd[:120]}\n{r.stderr}")
    return r.stdout.strip()


def stage_upload_and_run():
    ledger = EvaluationLedger(ROOT / "runs/protocol/evaluation_ledger.jsonl")
    if ledger.has_blind("HRF"):
        raise SystemExit("ABORT: local authoritative ledger ALREADY contains a blind HRF record. Refusing any second blind run.")

    # Verify prereg committed & clean
    subprocess.run(["git", "ls-files", "--error-unmatch", "PRE_REGISTRATION_HRF_BLIND.md"], cwd=ROOT, check=True, capture_output=True)
    st = subprocess.run(["git", "status", "--porcelain", "PRE_REGISTRATION_HRF_BLIND.md"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    if st:
        raise SystemExit(f"ABORT: PRE_REGISTRATION_HRF_BLIND.md is not clean in git: {st}")
    pr_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()

    meta = json.loads((ROOT / "runs/planb/hrf_prereg_meta.json").read_text(encoding="utf-8"))
    # Also confirm M2 verdict in meta matches latest m2_full_results.json
    m2f = json.loads((ROOT / "runs/planb/m2_full/m2_full_results.json").read_text(encoding="utf-8"))
    if meta["m2_verdict"] != m2f["M2_VERDICT"]:
        raise SystemExit("ABORT: hrf_prereg_meta verdict differs from latest m2_full_results.json; re-run freeze_hrf_prereg.py")

    # Verify checkpoint sha256 on server matches pre-registered fingerprints
    rel_ckpts = sorted(meta["ckpt_sha256"].keys())
    code = (
        "import sys,json,hashlib,base64\n"
        "exp=json.loads(base64.b64decode(sys.argv[1]).decode('utf-8'))\n"
        "bad=[]\n"
        "for p,e in exp.items():\n"
        "    h=hashlib.sha256()\n"
        "    with open('/hy-tmp/udgw-work/udgw-framework/'+p,'rb') as f:\n"
        "        for ch in iter(lambda: f.read(1048576), b''): h.update(ch)\n"
        "    if h.hexdigest()!=e: bad.append(p)\n"
        "print(json.dumps({'bad':bad,'n':len(exp)}))\n"
    )
    b64_args = base64.b64encode(json.dumps({p: meta["ckpt_sha256"][p] for p in rel_ckpts}).encode("utf-8")).decode("ascii")
    b64_code = base64.b64encode(code.encode("utf-8")).decode("ascii")
    cmd = f"echo {b64_code} | base64 -d | /hy-tmp/udgw-work/venv/bin/python - {b64_args}"
    r = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=180, env=ENV)
    if r.returncode != 0:
        raise SystemExit(f"ABORT: sha256 verification call failed: {r.stderr}")
    chk = json.loads(r.stdout.strip().splitlines()[-1])
    print("Checkpoint sha256 verification on server:", chk, flush=True)
    if chk["bad"] or chk["n"] != 15:
        raise SystemExit(f"ABORT: checkpoint sha256 mismatch on server: {chk}")

    # Verify server isolated dirs do not have prior blind ledger entries or prior run output
    remote_pre = run_remote(
        "python3 - <<'PY'\n"
        "import json, os\n"
        "bp = '/hy-tmp/udgw-work/hrf_blind_protocol/evaluation_ledger.jsonl'\n"
        "if os.path.exists(bp):\n"
        "    for l in open(bp):\n"
        "        if l.strip() and json.loads(l).get('role')=='blind' and json.loads(l).get('dataset')=='HRF':\n"
        "            raise SystemExit('REMOTE_LEDGER_ALREADY_HAS_BLIND')\n"
        "print('remote ledger clean check OK')\n"
        "PY"
    )
    print(remote_pre, flush=True)
    run_remote("mkdir -p /hy-tmp/udgw-work/hrf_blind_protocol /hy-tmp/udgw-work/hrf_blind_data")

    # Copy local authoritative protocol files to server isolated blind protocol dir
    subprocess.run(SCP + [str(ROOT / "runs/protocol/registry.json"), str(ROOT / "runs/protocol/evaluation_ledger.jsonl"),
                          "udgw3090:/hy-tmp/udgw-work/hrf_blind_protocol/"], check=True, env=ENV, timeout=120)
    print("Copied local registry.json and evaluation_ledger.jsonl to server isolated blind protocol dir", flush=True)

    # Confirm Plan B server training/eval is finished and GPU is idle before touching HRF
    run_remote("test -f /hy-tmp/udgw-work/udgw-framework/runs/planb/PLANB_TRAIN_M2_DONE.json")
    gpu_used = run_remote("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").strip().splitlines()[0]
    print(f"Server GPU memory used before blind run: {gpu_used} MiB", flush=True)
    if float(gpu_used) > 2000.0:
        raise SystemExit(f"ABORT: Server GPU still occupied ({gpu_used} MiB) — refusing to run blind test concurrently")

    def stream_dir(local_dir: Path, entries: list[str], remote_dest: str):
        tar_exe = r"C:\Windows\System32\tar.exe" if os.path.exists(r"C:\Windows\System32\tar.exe") else "tar"
        p_tar = subprocess.Popen([tar_exe, "-C", local_dir.resolve().as_posix(), "-cf", "-", *entries], stdout=subprocess.PIPE)
        p_ssh = subprocess.Popen(SSH + [f"mkdir -p {remote_dest} && tar -xf - -C {remote_dest}"],
                                 stdin=p_tar.stdout, env=ENV)
        p_tar.stdout.close()
        rc_ssh = p_ssh.wait(timeout=1500)
        rc_tar = p_tar.wait(timeout=60)
        if rc_ssh != 0 or rc_tar != 0:
            raise SystemExit(f"tar stream upload failed rc_tar={rc_tar}, rc_ssh={rc_ssh}")

    src_dataset = Path(os.environ.get("UDGW_DATA_ROOT", "D:/undergraduate_files/paper/VesselSeg-Pytorch-master/dataset"))
    print("Streaming HRF dataset to isolated server path (first time HRF leaves local machine)...", flush=True)
    stream_dir(src_dataset, ["HRF"], "/hy-tmp/udgw-work/hrf_blind_data")
    print("Streaming 45 audited FOV mask PNGs...", flush=True)
    stream_dir(ROOT / "runs/p0_fov_audit/hrf_fov_masks", sorted(p.name for p in (ROOT / "runs/p0_fov_audit/hrf_fov_masks").glob("*_fov.png")), "/hy-tmp/udgw-work/hrf_blind_data/fov_masks")
    cnt = run_remote("ls /hy-tmp/udgw-work/hrf_blind_data/fov_masks/*_fov.png | wc -l")
    print("Uploaded FOV PNG count on server:", cnt, flush=True)
    if int(cnt.strip()) != 45:
        raise SystemExit(f"Expected 45 FOV PNGs on server, got {cnt}")

    # Sync latest committed repo (including prereg commit) to server blind run directory via bundle
    bundle = ROOT / "runs/planb_hrf_blind.bundle"
    subprocess.run(["git", "bundle", "create", str(bundle), "main"], cwd=ROOT, check=True, capture_output=True)
    subprocess.run(SCP + [str(bundle), "udgw3090:/hy-tmp/udgw-work/planb_hrf_blind.bundle"], check=True, env=ENV, timeout=180)
    run_remote("cd /hy-tmp/udgw-work/udgw-framework && git fetch -q /hy-tmp/udgw-work/planb_hrf_blind.bundle main:refs/remotes/blind/main && git checkout -q -f refs/remotes/blind/main && git rev-parse HEAD")
    srv_head = run_remote("cd /hy-tmp/udgw-work/udgw-framework && git rev-parse HEAD")
    print("Server repo HEAD after checkout:", srv_head, "pr_commit:", pr_commit, flush=True)
    if srv_head != pr_commit:
        raise SystemExit("Server HEAD does not equal local prereg HEAD commit")

    # Launch blind run via nohup detached
    out_dir_rel = "runs/hrf_blind_final"
    run_remote(f"python3 -c \"import shutil, pathlib; p=pathlib.Path('/hy-tmp/udgw-work/udgw-framework/{out_dir_rel}'); assert p.name=='hrf_blind_final'; shutil.rmtree(p) if p.exists() else None\"", timeout=30)
    launch = (
        f"cd /hy-tmp/udgw-work/udgw-framework && "
        f"nohup env UDGW_DATA_ROOT=/hy-tmp/udgw-work/hrf_blind_data OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "
        f"/hy-tmp/udgw-work/venv/bin/python tools/hrf_blind_run.py "
        f"--target HRF --mstar-dir {meta['mstar_dir']} --mstar-tag \"{meta['mstar_tag']}\" "
        f"--data-root /hy-tmp/udgw-work/hrf_blind_data --drive-data-root /hy-tmp/udgw-work/dataset "
        f"--fov-dir /hy-tmp/udgw-work/hrf_blind_data/fov_masks --theta-target 60 "
        f"--protocol-dir /hy-tmp/udgw-work/hrf_blind_protocol --out-dir {out_dir_rel} "
        f"--device cuda --workers 32 --pr-commit {pr_commit} "
        f"> runs/hrf_blind_run.log 2>&1 < /dev/null & disown; echo BLIND_LAUNCHED_OK"
    )
    pid_out = run_remote(launch, timeout=30)
    print("Launched detached blind run on server:", pid_out, flush=True)


def stage_collect():
    # Wait for BLIND_BATCH_COMPLETE.json marker via short SSH polls (timeout 4h)
    t0 = time.time()
    while time.time() - t0 < 4 * 3600:
        try:
            r = subprocess.run(SSH + ["test -f /hy-tmp/udgw-work/udgw-framework/runs/hrf_blind_final/BLIND_BATCH_COMPLETE.json && echo YES || (test -f /hy-tmp/udgw-work/udgw-framework/runs/hrf_blind_run.log && tail -n 3 /hy-tmp/udgw-work/udgw-framework/runs/hrf_blind_run.log)"],
                               capture_output=True, text=True, timeout=30, env=ENV)
            out = r.stdout.strip()
            print(f"[collect watch {time.strftime('%H:%M:%S')}] {out[:300]}", flush=True)
            if out.startswith("YES"):
                break
        except Exception as e:
            print("watch probe exception:", str(e)[:150], flush=True)
        time.sleep(30)
    else:
        raise SystemExit("Timed out waiting for BLIND_BATCH_COMPLETE.json")

    dest = ROOT / "runs/hrf_blind_from_server"
    dest.mkdir(parents=True, exist_ok=True)
    # Pull summary, completion, manifest, CSVs and overlay PNG via tar stream (small files only)
    pull_cmd = (
        "cd /hy-tmp/udgw-work/udgw-framework/runs/hrf_blind_final && "
        "tar -cf - hrf_blind_summary.json BLIND_BATCH_COMPLETE.json manifest_before_gt_read.json "
        "HRF_blind_overlay_t05.png *_per_image_t05.csv *_per_image_mspec.csv"
    )
    tar_out = ROOT / "runs/hrf_blind_pull.tar"
    with open(tar_out, "wb") as fh:
        r = subprocess.run(SSH + [pull_cmd], stdout=fh, stderr=subprocess.PIPE, timeout=600, env=ENV)
    if r.returncode != 0:
        raise SystemExit(f"Failed to pull blind results tar rc={r.returncode}: {r.stderr[:300]}")
    with tarfile.open(tar_out, "r") as tf:
        tf.extractall(dest, filter="data")
    print("Pulled blind result files:", sorted(p.name for p in dest.iterdir()), flush=True)

    # Pull updated server blind ledger & registry and merge into local authoritative ones
    r_led = subprocess.run(SSH + ["cat /hy-tmp/udgw-work/hrf_blind_protocol/evaluation_ledger.jsonl"], capture_output=True, text=True, timeout=60, env=ENV)
    server_lines = [l for l in r_led.stdout.splitlines() if l.strip()]
    local_ledger_p = ROOT / "runs/protocol/evaluation_ledger.jsonl"
    local_lines = [l for l in local_ledger_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    local_ledger = EvaluationLedger(local_ledger_p)
    if not local_ledger.has_blind("HRF"):
        srv_blind = [l for l in server_lines if json.loads(l).get("role") == "blind" and json.loads(l).get("dataset") == "HRF"]
        assert len(srv_blind) == 1, f"Expected exactly 1 blind record on server ledger, got {len(srv_blind)}"
        with open(local_ledger_p, "a", encoding="utf-8") as fh:
            fh.write(srv_blind[0] + "\n")
        print("Appended 1 blind record from server to local authoritative ledger.", flush=True)

    r_reg = subprocess.run(SSH + ["cat /hy-tmp/udgw-work/hrf_blind_protocol/registry.json"], capture_output=True, text=True, timeout=60, env=ENV)
    srv_reg = json.loads(r_reg.stdout)
    loc_reg_p = ROOT / "runs/protocol/registry.json"
    loc_reg = json.loads(loc_reg_p.read_text(encoding="utf-8"))
    loc_reg["datasets"]["HRF"] = srv_reg["datasets"]["HRF"]
    loc_reg_p.write_text(json.dumps(loc_reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Final integrity assertions
    led2 = EvaluationLedger(local_ledger_p)
    n_blind = sum(1 for l in local_ledger_p.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("role") == "blind" and json.loads(l).get("dataset") == "HRF")
    assert n_blind == 1 and led2.has_blind("HRF"), "Local ledger blind count assertion failed"
    reg2 = RoleRegistry.load(loc_reg_p)
    assert reg2.role("HRF") == "exploratory", "Local registry HRF role should now be exploratory"
    print(f"LOCAL AUTHORITATIVE PROTOCOL VERIFIED: HRF blind records={n_blind}, registry role={reg2.role('HRF')}", flush=True)

    # Copy overlay PNG into thesis figures_planb folder
    fig_dst_dir = ROOT.parent / "毕业论文/figures_planb"
    fig_dst_dir.mkdir(parents=True, exist_ok=True)
    src_png = dest / "HRF_blind_overlay_t05.png"
    (fig_dst_dir / "HRF_blind_overlay_t05.png").write_bytes(src_png.read_bytes())
    print("Copied blind overlay PNG to thesis figures_planb/HRF_blind_overlay_t05.png", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["upload-and-run", "collect"])
    args = ap.parse_args()
    if args.stage == "upload-and-run":
        stage_upload_and_run()
    else:
        stage_collect()


if __name__ == "__main__":
    main()
