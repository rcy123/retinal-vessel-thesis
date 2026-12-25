"""Server-side orchestrator for Plan B Stage 1..3 (runs under nohup on the 3090 server).

Stages:
  A: STARE-source 5-fold training (parallel 5) + two M2 fold-0 probes (x12, x123) concurrently (7 GPU procs).
  B: (parallel) STARE-source cross-domain evaluation  |  M2 fold-0 probe eval -> selection -> winner 5-fold training (fold 0 skipped as complete).
  C: M2 full 5-fold evaluation and Step 4 upgrade verdict.
Writes progress lines and GPU snapshots to logs, and a final marker file runs/planb/PLANB_TRAIN_M2_DONE.json.
Never touches HRF.
"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
PLANB = RUNS / "planb"
LOG = PLANB / "orchestrator.log"
MON = PLANB / "gpu_monitor.log"


def log(msg: str) -> None:
    line = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def gpu_snapshot(tag: str) -> None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu",
             "--format=csv,noheader"], text=True, timeout=15,
        ).strip()
    except Exception as e:
        out = f"nvidia-smi error: {e}"
    n_procs = subprocess.run(["bash", "-c", "ps -eo args | grep -E 'fit\\(cfg|run_folds_parallel|planb_.*_eval' | grep -v grep | wc -l"],
                             capture_output=True, text=True).stdout.strip()
    with open(MON, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": datetime.datetime.now().isoformat(), "tag": tag, "gpu": out, "active_procs": n_procs}) + "\n")


def run_cmd(name: str, cmd: list[str], log_name: str, env_extra: dict | None = None) -> subprocess.Popen:
    lf = open(PLANB / log_name, "w", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("MKL_NUM_THREADS", "8")
    if env_extra:
        env.update(env_extra)
    log(f"START {name}: {' '.join(cmd[:6])} ... -> {log_name}")
    p = subprocess.Popen(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT, env=env)
    return _ProcWrap(name, p, lf, log_name)


class _ProcWrap:
    def __init__(self, name, proc, fh, log_name):
        self.name = name
        self.proc = proc
        self.fh = fh
        self.log_name = log_name
        self.t0 = time.time()

    def poll(self):
        return self.proc.poll()

    def close(self):
        try:
            self.fh.close()
        except Exception:
            pass


def wait_all(procs: list[_ProcWrap], label: str, check_fail: bool = True) -> dict[str, int]:
    pending = {p.name: p for p in procs}
    rcs = {}
    last_mon = 0.0
    while pending:
        now = time.time()
        if now - last_mon >= 45.0:
            gpu_snapshot(label)
            last_mon = now
        done_names = []
        for nm, wp in pending.items():
            rc = wp.poll()
            if rc is not None:
                wp.close()
                rcs[nm] = rc
                done_names.append(nm)
                log(f"DONE {nm} rc={rc} in {(time.time() - wp.t0)/60:.1f} min")
        for nm in done_names:
            del pending[nm]
        if pending:
            time.sleep(10.0)
    if check_fail:
        bad = {k: v for k, v in rcs.items() if v != 0}
        if bad:
            raise RuntimeError(f"Failed subprocesses in {label}: {bad}")
    return rcs


def py() -> str:
    return sys.executable


def main() -> int:
    PLANB.mkdir(parents=True, exist_ok=True)
    os.chdir(str(ROOT))
    os.environ["UDGW_DATA_ROOT"] = os.environ.get("UDGW_DATA_ROOT", "/hy-tmp/udgw-work/dataset")
    t_all = time.time()
    try:
        # Stage A: STARE-source 5-fold + 2 M2 fold-0 probes (7 concurrent trainings)
        log("=== STAGE A START: STARE-source 5-fold + M2 fold-0 probes (x12, x123) ===")
        pa_st = run_cmd("stare_src_fit", [py(), "tools/run_folds_parallel.py",
                        "--config-glob", "configs/planb/stare_src_p2_fold*.json", "--parallel", "5",
                        "--device", "cuda", "--out-csv", "runs/oof_stare_src_p2.csv",
                        "--out-npz", "runs/oof_probs_stare_src_p2.npz",
                        "--wp-json", "runs/oof_wp_stare_src_p2.json"], "stare_src_fit.log")
        time.sleep(10)
        pa_x12 = run_cmd("probe_x12_fit", [py(), "tools/run_folds_parallel.py",
                         "--config-glob", "configs/m2/probe_x12_fold0.json", "--parallel", "1",
                         "--device", "cuda", "--out-csv", "runs/oof_m2_x12_fold0_probe.csv",
                         "--out-npz", "runs/oof_probs_m2_x12_fold0_probe.npz"], "probe_x12_fit.log")
        time.sleep(10)
        pa_x123 = run_cmd("probe_x123_fit", [py(), "tools/run_folds_parallel.py",
                          "--config-glob", "configs/m2/probe_x123_fold0.json", "--parallel", "1",
                          "--device", "cuda", "--out-csv", "runs/oof_m2_x123_fold0_probe.csv",
                          "--out-npz", "runs/oof_probs_m2_x123_fold0_probe.npz"], "probe_x123_fit.log")
        # Wait for probes first so we can start winner 5-fold training as soon as they finish
        wait_all([pa_x12, pa_x123], "M2 fold-0 probes", check_fail=True)

        # Stage B: winner selection + winner 5-fold training; STARE-source continues in parallel if not done
        log("=== STAGE B: M2 probe selection & winner training; STARE-source finish/eval in parallel ===")
        pb_sel = run_cmd("m2_probe_select", [py(), "tools/planb_m2_probe_eval.py"], "m2_probe_select.log")
        wait_all([pb_sel], "M2 probe selection", check_fail=True)
        wmeta = json.loads((PLANB / "m2_winner_meta.json").read_text(encoding="utf-8"))

        pb_win = run_cmd("m2_winner_fit", [py(), "tools/run_folds_parallel.py",
                         "--config-glob", "configs/m2/winner_fold*.json", "--parallel", "5",
                         "--device", "cuda", "--out-csv", wmeta["out_csv"],
                         "--out-npz", wmeta["out_npz"], "--wp-json", wmeta["wp_json"]], "m2_winner_fit.log")

        pending_b = {pb_st.name: pb_st, pb_win.name: pb_win}
        rc_b = {}
        # Wait for STARE-source fit (if still running) and start STARE cross-domain eval once its fit finishes
        st_eval_started = False
        pending_procs = {p.name: p for p in (pb_st, pb_win)}
        last_mon = 0.0
        while pending_procs or (st_eval_started and "stare_src_eval" in pending_procs):
            now = time.time()
            if now - last_mon >= 45.0:
                gpu_snapshot("stageB")
                last_mon = now
            if not st_eval_started and pb_st.poll() is not None:
                rc_st = pb_st.poll()
                pb_st.close()
                pending_procs.pop(pb_st.name, None)
                rc_b[pb_st.name] = rc_st
                log(f"DONE {pb_st.name} rc={rc_st} in {(time.time() - pb_st.t0)/60:.1f} min")
                if rc_st != 0:
                    raise RuntimeError(f"STARE-source fit failed rc={rc_st}")
                pe = run_cmd("stare_src_eval", [py(), "tools/planb_stare_eval.py"], "stare_src_eval.log")
                pending_procs[pe.name] = pe
                st_eval_started = True
            # non-blocking check of others
            finished = [nm for nm, wp in list(pending_procs.items()) if nm != pb_st.name and wp.poll() is not None]
            for nm in finished:
                wp = pending_procs.pop(nm)
                rc = wp.poll()
                wp.close()
                rc_b[nm] = rc
                log(f"DONE {nm} rc={rc} in {(time.time() - wp.t0)/60:.1f} min")
            if pending_procs:
                time.sleep(10.0)
        # Safety: ensure STARE eval exists (if STARE fit finished during initial loop we handled above)
        if not st_eval_started:
            raise RuntimeError("Internal orchestrator logic error: STARE eval not started")

        bad_b = {k: v for k, v in rc_b.items() if v != 0}
        if bad_b:
            raise RuntimeError(f"Stage B subprocess failures: {bad_b}")

        # Stage C: M2 full evaluation
        log("=== STAGE C: M2 full 5-fold evaluation and Step 4 verdict ===")
        pc = run_cmd("m2_full_eval", [py(), "tools/planb_m2_full_eval.py"], "m2_full_eval.log")
        wait_all([pc], "M2 full eval", check_fail=True)

        m2res = json.loads((PLANB / "m2_full/m2_full_results.json").read_text(encoding="utf-8"))
        stres = json.loads((PLANB / "stare_src/stare_src_results.json").read_text(encoding="utf-8"))
        summary = {
            "finished_at": datetime.datetime.now().isoformat(),
            "total_minutes": round((time.time() - t_all) / 60, 2),
            "winner_arch_tag": wmeta["winner_arch_tag"],
            "M2_VERDICT": m2res["M2_VERDICT"],
            "SOURCE_TRANSFER_VERDICT": stres["SOURCE_TRANSFER_VERDICT"],
        }
        (PLANB / "PLANB_TRAIN_M2_DONE.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"ALL PLAN B SERVER TRAINING & M2 EVAL DONE: {summary}")
        return 0
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        log(f"ORCHESTRATOR FAILED: {e}\n{tb}")
        (PLANB / "PLANB_STAGE_FAIL.json").write_text(json.dumps({"error": str(e), "traceback": tb,
                                                               "time": datetime.datetime.now().isoformat()}, indent=2), encoding="utf-8")
        return 1


if __name__ == "__main__":
    sys.exit(main())
