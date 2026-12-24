"""Print concise key tables from unified Module B and final stage JSONs for report 08."""
import json
from pathlib import Path

mb = json.loads(Path("runs/module_b_unified.json").read_text(encoding="utf-8"))["results"]
fs = json.loads(Path("runs/final_stage_analysis.json").read_text(encoding="utf-8"))


def show(t):
    print(f"\n================ {t} (t = 0.5 fixed) ================")
    print(f"{'key':68s} | {'F1':.4s}   {'clD':5s} {'thin':5s} {'AUC':5s} | p_holm(F1) R1/R2/R2b")
    keys = [k for k in mb if k.split("|")[1] == t]
    # order cleanly
    def sort_key(k):
        parts = k.split("|")
        morder = {"L0": 0, "P2": 1, "M1": 2}[parts[0]]
        return (morder, parts[2], parts[3])
    for k in sorted(keys, key=sort_key):
        v = mb[k]
        u = v["macro_t05"]["uncal"]
        p1 = v["tests"]["f1:R1_vs_uncal"]["p_holm"]
        p2 = v["tests"]["f1:R2_vs_uncal"]["p_holm"]
        p2b = v["tests"]["f1:R2b_vs_uncal"]["p_holm"]
        c1 = v["tests"]["cl_dice:R1_vs_uncal"]["p_holm"]
        c2 = v["tests"]["cl_dice:R2_vs_uncal"]["p_holm"]
        print(f"{k:68s} | {u['f1']:.4f} {u['cl_dice']:.4f} {u['thin_recall']:.4f} {u['auc_roc']:.4f} | uncal")
        for r, pf, pc in (("R1", p1, c1), ("R2", p2, c2), ("R2b", p2b, v["tests"]["cl_dice:R2b_vs_uncal"]["p_holm"])):
            m = v["macro_t05"][r]
            print(f"{'':68s} | {m['f1']:.4f} {m['cl_dice']:.4f} {m['thin_recall']:.4f} {m['auc_roc']:.4f} | {r:3s} F1p={pf:.4g} clDp={pc:.4g}")


for t in ("STARE", "CHASEDB1"):
    show(t)
