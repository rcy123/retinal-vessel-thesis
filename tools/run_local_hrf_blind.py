"""Guarded local launcher for the one-shot HRF blind evaluation (PRE_REGISTRATION_HRF_BLIND.md V2).

Hard guards before launching hrf_blind_run.py in formal (non-smoke) mode:
  1. Local registry HRF role == 'blind' and ledger has_blind('HRF') == False.
  2. Git working tree clean (all code + pre-registration committed; runs/ is gitignored).
  3. Pre-registration file committed and unchanged since its last commit; pass that commit hash as --pr-commit.
  4. All 15 checkpoint files match their pre-registered sha256 hashes bit-for-bit.

After hrf_blind_run.py finishes, verify the blind ledger count == 1 and registry HRF == exploratory,
then build thesis report 11 from the saved JSON outputs.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)

    reg = json.loads((ROOT / "runs/protocol/registry.json").read_text(encoding="utf-8"))
    if reg["datasets"]["HRF"]["role"] != "blind":
        raise SystemExit(f"REFUSE: registry HRF role is {reg['datasets']['HRF']['role']}, expected blind")
    led_path = ROOT / "runs/protocol/evaluation_ledger.jsonl"
    led_lines = [l for l in led_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    blind_recs = [json.loads(l) for l in led_lines if json.loads(l).get("role") == "blind" and json.loads(l).get("dataset") == "HRF"]
    if blind_recs:
        raise SystemExit(f"REFUSE: ledger already has {len(blind_recs)} HRF blind records")

    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
    if dirty:
        raise SystemExit(f"REFUSE: git working tree not clean:\n{dirty}")

    pr_file = "PRE_REGISTRATION_HRF_BLIND.md"
    pr_commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", pr_file], cwd=ROOT, text=True).strip()
    diff_pr = subprocess.check_output(["git", "diff", pr_commit, "HEAD", "--", pr_file], cwd=ROOT, text=True).strip()
    diff_work = subprocess.check_output(["git", "diff", "HEAD", "--", pr_file], cwd=ROOT, text=True).strip()
    if diff_pr or diff_work:
        raise SystemExit("REFUSE: pre-registration file modified after its frozen commit")
    print(f"Pre-registration {pr_file} frozen at commit {pr_commit} (HEAD verified unchanged)", flush=True)

    man = json.loads((ROOT / "runs/hrf_blind_prereg_manifest.json").read_text(encoding="utf-8"))
    for rel, info in man["files"].items():
        actual = sha256_file(ROOT / rel)
        if actual != info["file_sha256"]:
            raise SystemExit(f"REFUSE: sha256 mismatch on {rel}")
    print(f"All {len(man['files'])} checkpoint sha256 hashes verified bit-for-bit.", flush=True)

    data_root = os.environ.get("UDGW_DATA_ROOT", "D:/undergraduate_files/paper/VesselSeg-Pytorch-master/dataset")
    out_dir = "runs/hrf_blind_final"
    if (ROOT / out_dir / "BLIND_BATCH_COMPLETE.json").exists():
        raise SystemExit(f"REFUSE: {out_dir}/BLIND_BATCH_COMPLETE.json already exists")

    cmd = [
        sys.executable, "tools/hrf_blind_run.py",
        "--mstar-dir", man["mstar_dir"],
        "--mstar-tag", man["mstar_tag"],
        "--l0-dir", man["l0_dir"],
        "--b1-dir", man["b1_dir"],
        "--target", "HRF",
        "--data-root", data_root,
        "--drive-data-root", data_root,
        "--fov-dir", "runs/p0_fov_audit/hrf_fov_masks",
        "--theta-target", "60.0",
        "--protocol-dir", "runs/protocol",
        "--out-dir", out_dir,
        "--device", "cuda",
        "--workers", "8",
        "--pr-commit", pr_commit,
    ]
    print("Launching formal one-shot HRF blind command:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"hrf_blind_run.py exited with non-zero rc={r.returncode}")

    comp_p = ROOT / out_dir / "BLIND_BATCH_COMPLETE.json"
    if not comp_p.exists():
        raise SystemExit("CRITICAL: hrf_blind_run exited rc=0 but BLIND_BATCH_COMPLETE.json missing")
    led_after = [json.loads(l) for l in led_path.read_text(encoding="utf-8").splitlines()
                 if l.strip() and json.loads(l).get("role") == "blind" and json.loads(l).get("dataset") == "HRF"]
    reg_after = json.loads((ROOT / "runs/protocol/registry.json").read_text(encoding="utf-8"))
    assert len(led_after) == 1, f"Expected exactly 1 HRF blind ledger record, found {len(led_after)}"
    assert reg_after["datasets"]["HRF"]["role"] == "exploratory", "registry HRF not marked exploratory"
    print("BLIND LEDGER & REGISTRY VERIFIED: 1 blind record, HRF now locked as exploratory/probed.", flush=True)

    subprocess.run([sys.executable, "tools/build_hrf_blind_report.py", "--in-dir", out_dir], cwd=ROOT, check=True)
    print("LOCAL HRF BLIND PIPELINE FULLY COMPLETE.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
