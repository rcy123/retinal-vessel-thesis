"""Plan B M2 fold-0 probe evaluation and deterministic single-candidate selection.

Pre-registered in PRE_REGISTRATION_PLAN_B.md §4 Step 2.
Selects at most ONE candidate (P-A x123 or P-B x12) for full 5-fold training and writes configs/m2/winner_fold*.json.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from udgw.config import RunConfig  # noqa: E402
from udgw.data import PreprocessState, discover, load_fov, load_mask, load_rgb  # noqa: E402
from udgw.fov import resolve_fov  # noqa: E402
from udgw.infer import sliding_window_predict  # noqa: E402
from udgw.models import build_model  # noqa: E402
from udgw.train import load_checkpoint  # noqa: E402
from planb_supp_12 import infer_scaled, score_condition  # noqa: E402


def load_one(ckp: Path, device="cuda"):
    ck = load_checkpoint(ckp)
    cfg = RunConfig.from_dict(ck["config"])
    m = build_model(cfg.model.name, cfg.model.params).to(device)
    m.load_state_dict(ck["model_state"], strict=True)
    m.eval()
    st = PreprocessState.from_dict(ck["preprocess_state"])
    return ck, cfg, m, st


def score_subject_macro(rows: list[dict]) -> dict:
    subs = sorted({r["subject"] for r in rows})
    return {k: float(np.mean([np.mean([r[k] for r in rows if r["subject"] == s]) for s in subs]))
            for k in ("f1", "cl_dice", "thin_recall", "auc_roc")}


def main():
    out_root = Path("runs/planb/m2_probe")
    out_root.mkdir(parents=True, exist_ok=True)
    audit = json.loads(Path("runs/p0_fov_audit/summary.json").read_text(encoding="utf-8"))
    ppd_drive = float(audit["angular_scale"]["DRIVE"]["ppd_official_basis"])
    kpis = {t: float(audit["angular_scale"][t]["ppd_official_basis"]) / ppd_drive for t in ("STARE", "CHASEDB1")}

    candidates = [("x12", "P-B_x12", Path("runs/m2_x12/fold_0/best.pt"), Path("configs/m2/probe_x12_fold0.json")),
                  ("x123", "P-A_x123", Path("runs/m2_x123/fold_0/best.pt"), Path("configs/m2/probe_x123_fold0.json"))]
    ctx_paths = [("M1_fold0_ctx", Path("runs/m1_phys_x1/fold_0/best.pt")), ("B1_P2_fold0_ctx", Path("runs/p2_scale_u03_16/fold_0/best.pt"))]

    # Verify all fold-0 splits identical
    sp_ref = json.loads(Path("runs/m2_x12/fold_0/split.json").read_text(encoding="utf-8"))
    for p in (Path("runs/m2_x123/fold_0/split.json"), Path("runs/m1_phys_x1/fold_0/split.json"), Path("runs/p2_scale_u03_16/fold_0/split.json")):
        if p.exists():
            sp = json.loads(p.read_text(encoding="utf-8"))
            assert sp["hash"] == sp_ref["hash"], f"fold-0 split mismatch in {p}"

    root_data = Path(RunConfig.load("configs/m2/probe_x12_fold0.json").resolve_data_root())
    ch_index = discover(root_data, "CHASEDB1")
    ch_sids = sorted(ch_index.ids())
    ch_subjs = [ch_index.get(sid).subject for sid in ch_sids]
    ch_rgbs, ch_masks, ch_fovs = [], [], []
    for sid in ch_sids:
        smp = ch_index.get(sid)
        rgb = load_rgb(smp.image)
        ch_rgbs.append(rgb)
        ch_masks.append(load_mask(smp.mask))
        ch_fovs.append(resolve_fov(rgb, load_fov(smp.fov)))
    ch_masks, ch_fovs = np.stack(ch_masks), np.stack(ch_fovs)

    # DRIVE fold-0 val 4 images
    val_ids = list(sp_ref["val_ids"])
    dr_index = discover(root_data, "DRIVE")
    v_sids, v_subjs, v_rgbs, v_masks, v_fovs = [], [], [], [], []
    for sid in sorted(val_ids):
        smp = dr_index.get(sid)
        rgb = load_rgb(smp.image)
        v_sids.append(sid)
        v_subjs.append(smp.subject)
        v_rgbs.append(rgb)
        v_masks.append(load_mask(smp.mask))
        v_fovs.append(resolve_fov(rgb, load_fov(smp.fov)))
    v_masks, v_fovs = np.stack(v_masks), np.stack(v_fovs)

    pool = ThreadPoolExecutor(max_workers=16)
    doc = {"unit_chase": "subject", "fold0_val_ids": v_sids, "candidates": {}, "context": {}}

    all_models = [(tag, arch, path, cpath) for tag, arch, path, cpath in candidates] + [
        (tag, None, path, None) for tag, path in ctx_paths
    ]
    for tag, arch, ck_path, cfg_path in all_models:
        ck, cfg, m, st = load_one(ck_path, "cuda")
        # CHASE at k=1 and k=k_phys (for B1 no pbf -> k ignored)
        has_k = "k" in m.forward.__code__.co_varnames if hasattr(m.forward, "__code__") else True
        ch_res = {}
        for ktag, kv in (("k1", 1.0), ("kphys", kpis["CHASEDB1"])):
            kval = kv if (arch is not None) else None
            ens = infer_scaled([m], [st], cfg, ch_rgbs, 1.0, "cuda", k_values=[kval] * len(ch_rgbs) if kval is not None else None)
            # Use macro over image mean or subject? Use subject macro for selection; score_condition macro uses image mean,
            # so compute subject-level macro separately from rows via helper below.
            sc = score_condition(ens, ch_masks, ch_fovs, ch_sids, ch_subjs, pool, out_root / tag / f"CHASE_{ktag}")
            ch_res[ktag] = {"t05": sc["macro_t05"], "mspec": sc["macro_ms"], "mspec_t": sc["mspec_t"],
                            "subj_t05": score_subject_macro(sc["t05"]), "subj_ms": score_subject_macro(sc["mspec"])}
        # DRIVE fold-0 val
        ens_v = infer_scaled([m], [st], cfg, v_rgbs, 1.0, "cuda")
        scv = score_condition(ens_v, v_masks, v_fovs, v_sids, v_subjs, pool, out_root / tag / "DRIVE_val")
        entry = {"ckpt": str(ck_path), "arch": tag if arch is not None else tag, "label": tag, "n_params": sum(p.numel() for p in m.parameters() if p.requires_grad),
                 "CHASE_native": ch_res,
                 "DRIVE_fold0_val": {"t05": scv["macro_t05"], "mspec": scv["macro_ms"]}}
        if arch is not None:
            entry["selection_score_S_kphys_chase_subj_ms"] = 0.5 * (ch_res["kphys"]["subj_ms"]["f1"] + ch_res["kphys"]["subj_ms"]["cl_dice"])
            doc["candidates"][tag] = entry
            print(f"[M2 probe {tag}] S={entry['selection_score_S_kphys_chase_subj_ms']:.5f} "
                  f"CHASE kphys ms F1={ch_res['kphys']['subj_ms']['f1']:.4f} clD={ch_res['kphys']['subj_ms']['cl_dice']:.4f} "
                  f"vs k1 ms F1={ch_res['k1']['subj_ms']['f1']:.4f}", flush=True)
        else:
            doc["context"][tag] = entry
            print(f"[M2 ctx {tag}] CHASE ms F1={ch_res['k1']['subj_ms']['f1']:.4f} clD={ch_res['k1']['subj_ms']['cl_dice']:.4f}", flush=True)

    s_x12 = doc["candidates"]["x12"]["selection_score_S_kphys_chase_subj_ms"]
    s_x123 = doc["candidates"]["x123"]["selection_score_S_kphys_chase_subj_ms"]
    if abs(s_x123 - s_x12) < 1e-12:
        winner = "x12"  # tie-break rule: smaller parameter model
    else:
        winner = "x12" if s_x12 > s_x123 else "x123"
    doc["winner_arch_tag"] = winner
    doc["winner_run_name"] = f"m2_{winner}"

    # Generate full 5-fold configs (name = winner_run_name so fold 0 reuses completed probe run_dir & config hash)
    base_probe_cfg = json.loads(Path(f"configs/m2/probe_{winner}_fold0.json").read_text(encoding="utf-8"))
    assert base_probe_cfg["name"] == f"m2_{winner}"
    winner_cfgs = []
    for f in range(5):
        d = json.loads(json.dumps(base_probe_cfg))
        d["split"]["fold"] = int(f)
        out_p = Path(f"configs/m2/winner_fold{f}.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
        c = RunConfig.load(out_p)
        winner_cfgs.append({"fold": f, "config_hash": c.config_hash(), "run_dir": str(c.resolve_run_dir())})
    # Fold 0 hash must equal probe config hash
    probe_hash = RunConfig.load(f"configs/m2/probe_{winner}_fold0.json").config_hash()
    assert winner_cfgs[0]["config_hash"] == probe_hash, "fold 0 config hash differs from completed probe"
    doc["winner_configs"] = winner_cfgs

    (out_root / "m2_probe_selection.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    (Path("runs/planb/m2_winner_meta.json")).write_text(json.dumps({
        "winner_arch_tag": winner, "run_name": f"m2_{winner}",
        "out_csv": f"runs/oof_m2_{winner}.csv", "out_npz": f"runs/oof_probs_m2_{winner}.npz",
        "wp_json": f"runs/oof_wp_m2_{winner}.json",
    }, indent=2), encoding="utf-8")
    print(f"M2 PROBE SELECTION DONE: winner={winner}, S_x12={s_x12:.5f}, S_x123={s_x123:.5f}", flush=True)


if __name__ == "__main__":
    main()
