"""Safe full-chain rehearsal of the FORMAL (non-smoke) blind branch on non-blind data.

Why this exists:
  hrf_blind_run.py's formal branch writes evaluation_ledger.jsonl and registry.json only when
  `--smoke` is NOT passed. That branch has never been executed end-to-end on real model runs.
  Running it directly on HRF would be irreversible if a typo existed in lines 425-446.

How this script makes it 100% safe:
  - Uses ONLY CHASEDB1 (already exploratory, non-blind) first 4 images.
  - Creates a TEMPORARY protocol directory (tempfile.mkdtemp) containing a copy of the real
    registry.json and evaluation_ledger.jsonl, with CHASEDB1 set to role='blind', status='clean'
    INSIDE THE TEMP COPY ONLY.
  - Runs tools/hrf_blind_run.py WITHOUT --smoke pointing --protocol-dir and --out-dir to temp dirs.
  - Verifies temp ledger gained exactly 1 blind record and a SECOND invocation of hrf_blind_run.py
    is refused (non-zero exit / BlindReuseError / SystemExit).
  - Verifies the REAL runs/protocol/evaluation_ledger.jsonl and registry.json are byte-identical
    before and after (sha256 checked).
  - Cleans up all temporary files in `finally`. Never touches HRF.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    real_led = ROOT / "runs/protocol/evaluation_ledger.jsonl"
    real_reg = ROOT / "runs/protocol/registry.json"
    led_before, reg_before = sha(real_led), sha(real_reg)

    mstar_dir = sys.argv[1] if len(sys.argv) > 1 else "runs/m2_x12"
    mstar_tag = sys.argv[2] if len(sys.argv) > 2 else "M2(x12)"

    tmp = Path(tempfile.mkdtemp(prefix="hrf_formal_rehearsal_"))
    try:
        proto = tmp / "proto"
        proto.mkdir()
        reg = json.loads(real_reg.read_text(encoding="utf-8"))
        reg["datasets"]["CHASEDB1"] = {
            "role": "blind", "status": "clean", "recorded_at": None,
            "reason": "Temporary rehearsal role in isolated temp dir only.",
        }
        (proto / "registry.json").write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")
        shutil.copy2(real_led, proto / "evaluation_ledger.jsonl")

        out_dir = tmp / "out"
        data_root = os.environ.get("UDGW_DATA_ROOT", "D:/undergraduate_files/paper/VesselSeg-Pytorch-master/dataset")
        cmd = [
            sys.executable, "tools/hrf_blind_run.py",
            "--mstar-dir", mstar_dir, "--mstar-tag", mstar_tag,
            "--l0-dir", "runs/s2a_l0_maxpool", "--b1-dir", "runs/p2_scale_u03_16",
            "--target", "CHASEDB1",
            "--data-root", data_root, "--drive-data-root", data_root,
            "--theta-target", "30.0",
            "--protocol-dir", str(proto),
            "--out-dir", str(out_dir),
            "--device", "cuda", "--workers", "4",
            "--pr-commit", "TEMP_FORMAL_REHEARSAL",
        ]
        print("[REHEARSAL] Running formal non-smoke branch on 4 CHASE images with temp ledger...", flush=True)
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode != 0:
            raise SystemExit(f"Rehearsal formal run failed rc={r.returncode}")

        led_after = [json.loads(l) for l in (proto / "evaluation_ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        blind_after = [x for x in led_after if x.get("role") == "blind" and x.get("dataset") == "CHASEDB1"]
        reg_after = json.loads((proto / "registry.json").read_text(encoding="utf-8"))
        assert len(blind_after) == 1, f"Expected 1 temp blind record, got {len(blind_after)}"
        assert reg_after["datasets"]["CHASEDB1"]["role"] == "exploratory", "Temp registry not updated"
        assert (out_dir / "BLIND_BATCH_COMPLETE.json").exists(), "Missing BLIND_BATCH_COMPLETE.json"

        print("[REHEARSAL] Testing double-run refusal on temp target...", flush=True)
        r2 = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert r2.returncode != 0, "Second blind run was NOT refused (CRITICAL SAFETY FAILURE)!"

        assert sha(real_led) == led_before and sha(real_reg) == reg_before, "REAL protocol files were modified!"
        print("FORMAL NON-SMOKE REHEARSAL PASSED: wrote 1 temp blind record, double-run refused, real ledger untouched.")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
