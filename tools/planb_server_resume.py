"""Resume Plan B server pipeline from Stage B after probe-eval KeyError fix (zero retraining of completed folds).

Run on server via nohup after uploading patched planb_m2_probe_eval.py.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from planb_server_orchestrator import log, run_cmd, wait_all, gpu_snapshot, py  # noqa: E402


def fold_done(rd: Path, epochs: int = 12) -> bool:
    s = rd / "summary.json"
    if not s.exists():
        return False
    return json.loads(s.read_text(encoding="utf-8")).get("last_epoch") == epochs


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    import os
    os.chdir(str(root))
    os.environ["UDGW_DATA_ROOT"] = os.environ.get("UDGW_DATA_ROOT", "/hy-tmp/udgw-work/dataset")
    pb = root / "runs/planb"
    pb.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    try:
        # Archive prior failure marker instead of deleting silently
        fail_p = pb / "PLANB_STAGE_FAIL.json"
        if fail_p.exists():
            arch_dir = pb / "audit_failures"
            arch_dir.mkdir(exist_ok=True)
            idx_a = len(list(arch_dir.glob("STAGE_FAIL_attempt*.json"))) + 1
            dst = arch_dir / f"STAGE_FAIL_attempt{idx_a}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            shutil.move(str(fail_p), str(dst))
            log(f"Archived prior STAGE_FAIL marker to {dst.name}; resume from Stage B (m2_probe_eval 'ms'->'mspec' KeyError fixed)")

        # Verify completed training is intact before resuming
        assert fold_done(root / "runs/stare_src_p2/fold_0")
        for k in range(5):
            assert fold_done(root / f"runs/stare_src_p2/fold_{k}"), f"STARE fold {k} not complete"
        assert fold_done(root / "runs/m2_x12/fold_0"), "probe x12 fold 0 not complete"
        assert fold_done(root / "runs/m2_x123/fold_0"), "probe x123 fold 0 not complete"

        # Step 1: run probe selection (foreground in this orchestrator process via subprocess)
        pb_sel = run_cmd("m2_probe_select", [py(), "tools/planb_m2_probe_eval.py"], "m2_probe_select_resume.log")
        wait_all([pb_sel], "M2 probe selection (resume)", check_fail=True)
        wmeta = json.loads((pb / "m2_winner_meta.json").read_text(encoding="utf-8"))

        # Step 2: winner 5-fold training (fold 0 skipped by run_folds_parallel) in parallel with STARE cross-domain eval
        pb_win = run_cmd("m2_winner_fit", [py(), "tools/run_folds_parallel.py",
                         "--config-glob", "configs/m2/winner_fold*.json", "--parallel", "5",
                         "--device", "cuda", "--out-csv", wmeta["out_csv"],
                         "--out-npz", wmeta["out_npz"], "--wp-json", wmeta["wp_json"]], "m2_winner_fit.log")
        pb_stev = run_cmd("stare_src_eval", [py(), "tools/planb_stare_eval.py"], "stare_src_eval.log")
        wait_all([pb_win, pb_stev], "Stage B winner fit + STARE cross eval", check_fail=True)

        # Step 3: M2 full eval
        log("=== STAGE C (resume): M2 full 5-fold evaluation ===")
        pc = run_cmd("m2_full_eval", [py(), "tools/planb_m2_full_eval.py"], "m2_full_eval.log")
        wait_all([pc], "M2 full eval", check_fail=True)

        m2res = json.loads((pb / "m2_full/m2_full_results.json").read_text(encoding="utf-8"))
        stres = json.loads((pb / "stare_src/stare_src_results.json").read_text(encoding="utf-8"))
        summary = {
            "finished_at": datetime.datetime.now().isoformat(),
            "resume_stage_b_minutes": round((time.time() - t_all) / 60, 2),
            "winner_arch_tag": wmeta["winner_arch_tag"],
            "M2_VERDICT": m2res["M2_VERDICT"],
            "SOURCE_TRANSFER_VERDICT": stres["SOURCE_TRANSFER_VERDICT"],
        }
        (pb / "PLANB_TRAIN_M2_DONE.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"ALL PLAN B SERVER TRAINING & M2 EVAL DONE (resume): {summary}")
        return 0
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        log(f"RESUME FAILED: {e}\n{tb}")
        (pb / "PLANB_STAGE_FAIL.json").write_text(json.dumps({"error": str(e), "traceback": tb,
                                                             "time": datetime.datetime.now().isoformat(), "resumed": True}, indent=2), encoding="utf-8")
        return 1


if __name__ == "__main__":
    sys.exit(main())
