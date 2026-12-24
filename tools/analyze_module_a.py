"""Final stage analysis for P1 / P2 / cross-hardware L0 check / Module B / M1 (k-conditioned).

Reads only local files under runs/ (run after syncing server results back to local).
Generates runs/final_stage_analysis.json and runs/final_stage_summary.md programmatically
(no hand-typed result numbers, PROTOCOL.md section 12).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from udgw.metrics import evaluate_image  # noqa: E402
from udgw.stats import bootstrap_ci, holm_adjust, paired_test  # noqa: E402

KEYS = ("f1", "cl_dice", "auc_roc", "thin_recall", "sp", "se")


def load_rows(directory: Path, fname: str) -> dict[str, dict]:
    out = {}
    with open(directory / fname, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[r["image_id"]] = {"subject": r["subject"], **{k: float(r[k]) for k in KEYS}}
    return out


def unit_vec(rows: dict[str, dict], metric: str, unit: str) -> np.ndarray:
    if unit == "subject":
        subs = sorted({v["subject"] for v in rows.values()})
        return np.array([np.mean([v[metric] for v in rows.values() if v["subject"] == s]) for s in subs])
    return np.array([rows[i][metric] for i in sorted(rows)])


def ptest(a: np.ndarray, b: np.ndarray) -> dict:
    st = paired_test(a, b)
    lo, hi = bootstrap_ci(a - b, n_boot=5000, alpha=0.05, seed=0)
    return {"mean_diff": round(st["mean_diff"], 5), "ci95": [round(lo, 5), round(hi, 5)],
            "p": round(st["p_value"], 6), "r": round(st["effect_size"], 4),
            "n_pos": st["n_improved"], "n": st["n"]}


def macro(rows: dict[str, dict]) -> dict[str, float]:
    return {k: round(float(np.mean([v[k] for v in rows.values()])), 5) for k in KEYS}


def subject_means_macro(rows: dict[str, dict]) -> dict[str, float]:
    subs = sorted({v["subject"] for v in rows.values()})
    subj_rows = [{"v": {k: np.mean([x[k] for x in rows.values() if x["subject"] == s]) for k in KEYS}}
                 for s in subs]
    return {k: round(float(np.mean([r["v"][k] for r in subj_rows])), 5) for k in KEYS}


def logit(p):
    c = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(c / (1 - c))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def eval_module_b_on_m1(m1_dir: Path, run_root: Path, out_dir: Path) -> dict:
    """Apply pre-registered Module B rules R1/R2 (frozen in PRE_REGISTRATION_MODULE_B.md) to M1 outputs."""
    qs = [0.5, 0.95, 0.98]
    per_fold = {q: [] for q in qs}
    for f in range(5):
        z = np.load(run_root / f"fold_{f}" / "eval_val" / "probs_val.npz")
        for q in qs:
            per_fold[q].append(float(np.mean([np.quantile(p[fv.astype(bool)].astype(np.float64), q) for p, fv in zip(z["probs"], z["fovs"])])))
    ref = {q: float(np.mean(per_fold[q])) for q in qs}

    out = {}
    for cond_dir in sorted(m1_dir.iterdir()):
        if not cond_dir.is_dir():
            continue
        z = np.load(cond_dir / "probs_ens.npz")
        probs, masks, fovs = z["probs"].astype(np.float64), z["masks"], z["fovs"]
        sids, subjs = [str(x) for x in z["image_ids"]], [str(x) for x in z["subjects"]]
        res_rows = {r: [] for r in ("uncal", "R1", "R2")}
        for i in range(len(sids)):
            fov = fovs[i].astype(bool)
            vals = probs[i][fov]
            lq1_ref, lq1_t = float(logit(ref[0.5])), float(logit(np.quantile(vals, 0.5)))
            maps = {
                "uncal": probs[i],
                "R1": sigmoid(logit(probs[i]) + (lq1_ref - lq1_t)),
            }
            lq2_ref, lq2_t = float(logit(ref[0.95])), float(logit(np.quantile(vals, 0.95)))
            a = float(np.clip((lq2_ref - lq1_ref) / max(lq2_t - lq1_t, 0.05), 0.25, 4.0))
            b = lq1_ref - a * lq1_t
            maps["R2"] = sigmoid(a * logit(probs[i]) + b)
            for r, mp in maps.items():
                m = evaluate_image(mp, masks[i], fovs[i], 0.5)
                res_rows[r].append({"image_id": sids[i], "subject": subjs[i], **{k: m[k] for k in KEYS}})
        out[cond_dir.name] = {r: macro({x["image_id"]: x for x in res_rows[r]}) for r in res_rows}
        # subject-level macro for CHASE readability
        subs = sorted({r["subject"] for r in res_rows["uncal"]})
        if len(subs) < len(sids):
            for r in res_rows:
                d = {s: {k: np.mean([x[k] for x in res_rows[r] if x["subject"] == s]) for k in KEYS} for s in subs}
                out[cond_dir.name][r + "_subjmean"] = {k: round(float(np.mean([d[s][k] for s in subs])), 5) for k in KEYS}
    return out


def analyse_oof(oof_csv: Path, oof_npz: Path, ref_csv: Path, ref_npz: Path, label: str) -> dict:
    def load_oof(cpath, npath):
        d = {}
        with open(cpath, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                d[r["image_id"]] = {k: float(r[k]) for k in KEYS}
        z = np.load(npath)
        ids = [str(x) for x in z["image_ids"]]
        probs, masks, fovs = z["probs"].astype(np.float64), z["masks"], z["fovs"]
        # mspec at L0 OOF spec target 0.9728 computed per set
        from sys import path as _p
        _p.insert(0, str(Path(__file__).resolve().parent))
        from cross_scale_eval import threshold_for_spec_fast
        t_m = threshold_for_spec_fast(probs, masks, fovs, 0.9728)
        dm = {}
        for i, iid in enumerate(ids):
            m = evaluate_image(probs[i], masks[i], fovs[i], t_m)
            dm[iid] = {k: m[k] for k in KEYS}
        return d, dm, t_m

    c, cm, tm = load_oof(oof_csv, oof_npz)
    r, rm, trm = load_oof(ref_csv, ref_npz)
    out = {"label": label, "mspec_t": round(tm, 4), "ref_mspec_t": round(trm, 4),
           "macro_t05": macro(c), "ref_macro_t05": macro(r),
           "macro_mspec": macro(cm), "ref_macro_mspec": macro(rm), "paired": {}}
    for kind, dd, rr in (("t05", c, r), ("mspec", cm, rm)):
        ids = sorted(set(dd) & set(rr))
        for metric in ("f1", "cl_dice"):
            a = np.array([dd[i][metric] for i in ids])
            b = np.array([rr[i][metric] for i in ids])
            out["paired"][f"{kind}_{metric}"] = ptest(a, b)
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    doc: dict = {}
    lines: list[str] = ["# P2 / M1 自动统计汇总（脚本生成，数字直读 JSON/CSV）", ""]

    # 0. cross-hardware L0 consistency check
    l0_srv = Path("runs/l0_server_check/L0")
    if l0_srv.exists():
        chk = {}
        for t in ("STARE", "CHASEDB1"):
            tdir = l0_srv / t
            row = {}
            for sp in tdir.glob("s_*"):
                m = json.loads((sp / "metrics.json").read_text(encoding="utf-8"))
                s_local_dir = Path("runs/p1_scale/L0") / t / sp.name / "metrics.json"
                if s_local_dir.exists():
                    ml = json.loads(s_local_dir.read_text(encoding="utf-8"))
                    row[sp.name] = {
                        "s": m["s"],
                        "mspec_f1_3090": round(m["matched_spec"]["f1"], 5),
                        "mspec_f1_4060": round(ml["matched_spec"]["f1"], 5),
                        "diff": round(m["matched_spec"]["f1"] - ml["matched_spec"]["f1"], 5),
                    }
            chk[t] = row
        doc["cross_hardware_l0"] = chk
        lines.append("## 0. L0 跨硬件一致性核对（3090 torch 2.5.1 服务器 vs 4060 torch 2.9.1 本地，匹配 spec F1）")
        for t, row in chk.items():
            s = "; ".join(f"{k}: {v['mspec_f1_3090']:.4f} vs {v['mspec_f1_4060']:.4f} (Δ={v['diff']:+.5f})" for k, v in row.items())
            lines.append(f"- {t}：{s}")
        lines.append("")

    # 1. P2 OOF in-domain + ladder
    p2_x = Path("runs/p2_cross/P2")
    l0_x = Path("runs/p1_scale/L0")
    if Path("runs/oof_p2_scale_u03_16.csv").exists():
        doc["p2_oof"] = analyse_oof(Path("runs/oof_p2_scale_u03_16.csv"), Path("runs/oof_probs_p2_scale_u03_16.npz"),
                                    Path("runs/oof_l0_maxpool.csv"), Path("runs/oof_probs_l0_maxpool.npz"), "P2 vs L0")
        o = doc["p2_oof"]
        lines.append("## 1. P2（随机尺度增广 U(0.3,1.6)）域内 DRIVE OOF（n=20）非劣性")
        lines.append(f"- OOF@t0.5：P2 F1={o['macro_t05']['f1']:.4f} clD={o['macro_t05']['cl_dice']:.4f} vs L0 F1={o['ref_macro_t05']['f1']:.4f} clD={o['ref_macro_t05']['cl_dice']:.4f}")
        lines.append(f"- OOF@mspec(0.9728)：P2 F1={o['macro_mspec']['f1']:.4f} clD={o['macro_mspec']['cl_dice']:.4f} vs L0 F1={o['ref_macro_mspec']['f1']:.4f} clD={o['ref_macro_mspec']['cl_dice']:.4f}")
        for k, v in o["paired"].items():
            lines.append(f"  - {k}: Δ={v['mean_diff']:+.4f} (95%CI {v['ci95']})")
        lines.append("")

        audit = json.loads(Path("runs/p0_fov_audit/summary.json").read_text(encoding="utf-8"))
        lad = {}
        for t in ("STARE", "CHASEDB1"):
            info = audit["angular_scale"][t]
            sth = round(float(info["s_align_official_basis"]), 4)
            sfov = round(float(info["s_fov_diam_to_drive"]), 4)
            cells = {
                "B0_L0@s=1": (l0_x / t / "s_1.0000", None),
                "B0_L0@s_theta": (l0_x / t / f"s_{sth:.4f}", None),
                "B0_L0@s_fov": (l0_x / t / f"s_{sfov:.4f}", None),
                "B1_P2@s=1": (p2_x / t / "s_1.0000", None),
                "B2aug_P2@s_fov": (p2_x / t / f"s_{sfov:.4f}", None),
                "B3_P2@s_theta": (p2_x / t / f"s_{sth:.4f}", None),
            }
            unit = "subject" if t == "CHASEDB1" else "image"
            tdata = {}
            for kind, fn in (("t05", "per_image_t05.csv"), ("mspec", "per_image_mspec.csv")):
                rows_by_cell = {name: load_rows(p, fn) for name, (p, _) in cells.items() if (p / fn).exists()}
                summary = {name: (subject_means_macro(r) if unit == "subject" else macro(r)) for name, r in rows_by_cell.items()}
                tdata[f"macro_{kind}"] = summary
                # pre-registered G1 comparisons family: B1 vs B0, B3 vs B0, L0@s_theta vs B0, B3 vs B1, L0@s_theta vs B1, B2aug vs B1 (6 pairs)
                pairs = [("B1_P2@s=1", "B0_L0@s=1"), ("B3_P2@s_theta", "B0_L0@s=1"),
                         ("B0_L0@s_theta", "B0_L0@s=1"), ("B3_P2@s_theta", "B1_P2@s=1"),
                         ("B0_L0@s_theta", "B1_P2@s=1"), ("B2aug_P2@s_fov", "B1_P2@s=1")]
                ttests = {}
                for metric in ("f1", "cl_dice"):
                    ps, tmp = [], []
                    for ca, re_ in pairs:
                        st = ptest(unit_vec(rows_by_cell[ca], metric, unit), unit_vec(rows_by_cell[re_], metric, unit))
                        tmp.append((f"{ca} - {re_}", st))
                        ps.append(st["p"])
                    pa = holm_adjust(ps)
                    for (lab, st), p in zip(tmp, pa):
                        st["p_holm"] = round(float(p), 6)
                        ttests[f"{kind}__{lab}__{metric}"] = st
                tdata[f"tests_{kind}"] = ttests
            lad[t] = tdata
        doc["ladder"] = lad
        lines.append("## 2. 跨域归因阶梯（STARE n=20 图像；CHASE n=14 受试者均值）")
        for t, td in lad.items():
            lines.append(f"### {t}")
            lines.append("| 臂 | F1@0.5 | clD@0.5 | F1(mspec) | clD(mspec) | thin@0.5 | AUC |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for name, m05 in td["macro_t05"].items():
                mm = td["macro_mspec"][name]
                lines.append(f"| {name} | {m05['f1']:.4f} | {m05['cl_dice']:.4f} | {mm['f1']:.4f} | {mm['cl_dice']:.4f} | {m05['thin_recall']:.4f} | {m05['auc_roc']:.4f} |")
            lines.append("")
            lines.append("关键配对（Holm 校正，族大小 6，mspec 口径）：")
            for k, v in td["tests_mspec"].items():
                if k.startswith("mspec__") and (k.endswith("__f1") or k.endswith("__cl_dice")):
                    lines.append(f"- {k[8:]}: Δ={v['mean_diff']:+.4f} (CI {v['ci95']}), p_holm={v['p_holm']:.4g}, r={v['r']:+.2f}")
            lines.append("")

    # 2. M1 k-conditioned analysis
    m1_root = Path("runs/m1_k_eval/M1")
    if (m1_root / "CHASEDB1" / "M1-T2" / "metrics.json").exists():
        m1_doc = {}
        for t in ("STARE", "CHASEDB1"):
            unit = "subject" if t == "CHASEDB1" else "image"
            cdir = m1_root / t
            s_th = None
            cond_ids = ["M1-T1", "M1-T2", "M1-T3", "M1-T4a", "M1-T4b"]
            mrows = {}
            mmacro = {}
            for cid in cond_ids:
                d = cdir / cid
                mrows[(cid, "t05")] = load_rows(d, "per_image_t05.csv")
                mrows[(cid, "mspec")] = load_rows(d, "per_image_mspec.csv")
                mmacro[cid] = {
                    "t05": subject_means_macro(mrows[(cid, "t05")]) if unit == "subject" else macro(mrows[(cid, "t05")]),
                    "mspec": subject_means_macro(mrows[(cid, "mspec")]) if unit == "subject" else macro(mrows[(cid, "mspec")]),
                    "mspec_t": json.loads((d / "metrics.json").read_text(encoding="utf-8"))["mspec_t"],
                    "k_value": json.loads((d / "metrics.json").read_text(encoding="utf-8"))["k_value"],
                }
            tests = {}
            for kind in ("t05", "mspec"):
                for metric in ("f1", "cl_dice"):
                    trip = [
                        ("C-A: T2 vs T1(k=1)", "M1-T2", "M1-T1"),
                        ("C-B: T2 vs B1@s=1", "M1-T2", "B1@s=1"),
                        ("C-C: T2 vs T3(1/k)", "M1-T2", "M1-T3"),
                    ]
                    b1dir = p2_x / t / "s_1.0000"
                    b1rows = load_rows(b1dir, "per_image_t05.csv" if kind == "t05" else "per_image_mspec.csv")
                    ps, st_list = [], []
                    for lab, ca, re_ in trip:
                        r_ca = mrows[(ca, kind)]
                        r_re = mrows[(re_, kind)] if re_ != "B1@s=1" else b1rows
                        st = ptest(unit_vec(r_ca, metric, unit), unit_vec(r_re, metric, unit))
                        st_list.append((lab, st))
                        ps.append(st["p"])
                    padj = holm_adjust(ps)
                    for (lab, st), pa in zip(st_list, padj):
                        st["p_holm"] = round(float(pa), 6)
                        tests[f"{kind}__{lab}__{metric}"] = st
            # T4 residual ablation (supplementary, raw p reported without mixing into primary family)
            t4 = {}
            for kind in ("t05", "mspec"):
                b3dir = p2_x / t / f"s_{round(float(json.loads(Path('runs/p0_fov_audit/summary.json').read_text())['angular_scale'][t]['s_align_official_basis']), 4):.4f}"
                b3rows = load_rows(b3dir, "per_image_t05.csv" if kind == "t05" else "per_image_mspec.csv")
                for metric in ("f1", "cl_dice"):
                    t4[f"{kind}_T4a_vs_T4b_{metric}"] = ptest(unit_vec(mrows[("M1-T4a", kind)], metric, unit),
                                                               unit_vec(mrows[("M1-T4b", kind)], metric, unit))
                    t4[f"{kind}_T4a_vs_B3_{metric}"] = ptest(unit_vec(mrows[("M1-T4a", kind)], metric, unit),
                                                             unit_vec(b3rows, metric, unit))
            m1_doc[t] = {"unit": unit, "cells": mmacro, "tests": tests, "t4_resid_tests": t4}
        doc["m1"] = m1_doc
        if Path("runs/oof_m1_phys_x1.csv").exists():
            doc["m1_oof_vs_b1"] = analyse_oof(Path("runs/oof_m1_phys_x1.csv"), Path("runs/oof_probs_m1_phys_x1.npz"),
                                              Path("runs/oof_p2_scale_u03_16.csv"), Path("runs/oof_probs_p2_scale_u03_16.npz"), "M1 vs B1(P2)")

        # Module B applied on M1 conditions (fixed pre-registered rules)
        doc["module_b_on_m1"] = {t: eval_module_b_on_m1(m1_root / t, Path("runs/s2a_l0_maxpool"), Path("runs/module_b_m1") / t)
                                 for t in ("STARE", "CHASEDB1")}

        lines.append("## 3. 模块 A（M1：物理频率坐标条件化频带重标定，k 条件输入）")
        if "m1_oof_vs_b1" in doc:
            mo = doc["m1_oof_vs_b1"]
            lines.append(f"域内 DRIVE OOF：M1 vs B1(P2) F1 {mo['macro_t05']['f1']:.4f} vs {mo['ref_macro_t05']['f1']:.4f}；"
                         f"mspec F1 {mo['macro_mspec']['f1']:.4f} vs {mo['ref_macro_mspec']['f1']:.4f}。")
            lines.append("")
        for t, md in m1_doc.items():
            lines.append(f"### {t}（主检验单元：{'受试者 n=14' if md['unit']=='subject' else '图像 n=20'}）")
            lines.append("| 条件 | k 输入 | F1@0.5 | clD@0.5 | F1(mspec) | clD(mspec) | thin@0.5 | AUC |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for cid, c in md["cells"].items():
                a, b = c["t05"], c["mspec"]
                lines.append(f"| {cid} | {c['k_value']:.4f} | {a['f1']:.4f} | {a['cl_dice']:.4f} | {b['f1']:.4f} | {b['cl_dice']:.4f} | {a['thin_recall']:.4f} | {a['auc_roc']:.4f} |")
            lines.append("")
            for kind in ("mspec", "t05"):
                lines.append(f"{kind} 预注册 C-A/C-B/C-C（族大小 3 Holm）：")
                for metric in ("f1", "cl_dice"):
                    for prefix in ("C-A", "C-B", "C-C"):
                        k = [kk for kk in md["tests"] if kk.startswith(f"{kind}__{prefix}") and kk.endswith(f"__{metric}")][0]
                        v = md["tests"][k]
                        lines.append(f"- {k[len(kind)+2:-len('__'+metric)]} [{metric}]: Δ={v['mean_diff']:+.4f} (CI {v['ci95']}), p={v['p']:.4g}, p_holm={v['p_holm']:.4g}, r={v['r']:+.2f}")
            lines.append(f"T4a vs T4b（路线 I 残差 k 条件作用）：{md['t4_resid_tests']}")
            lines.append("")

    Path("runs/final_stage_analysis.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    Path("runs/final_stage_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("wrote runs/final_stage_analysis.json and runs/final_stage_summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
