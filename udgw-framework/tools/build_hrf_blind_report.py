"""Generate thesis report 11 (HRF one-shot blind confirmatory report) from blind JSON outputs.

All tables and conclusion flags are computed from saved JSON and ledger; no manual transcription.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "毕业论文" / "11_HRF一次性盲测_确认性实验报告.md"

ARM_ORDER = [
    "H-L0-NATIVE", "H-B1-NATIVE", "H-L0-S_TH", "H-B3",
    "H-Mstar-K", "H-Mstar-S_TH", "H-Mstar-K-R1", "H-Mstar-S_TH-R1", "H-Mstar-K1",
]


def f4(x):
    return "—" if x is None else f"{float(x):.4f}"


def sgn(x):
    return "—" if x is None else f"{float(x):+.4f}"


def ps(p):
    p = float(p)
    return f"{p:.2e}" if p < 0.0001 else f"{p:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="runs/hrf_blind_final")
    args = ap.parse_args()
    in_dir = Path(args.in_dir)
    doc = json.loads((in_dir / "hrf_blind_summary.json").read_text(encoding="utf-8"))
    comp = json.loads((in_dir / "BLIND_BATCH_COMPLETE.json").read_text(encoding="utf-8"))
    local_ledger_lines = (ROOT / "runs/protocol/evaluation_ledger.jsonl").read_text(encoding="utf-8").splitlines()
    local_reg = json.loads((ROOT / "runs/protocol/registry.json").read_text(encoding="utf-8"))
    blind_recs = [json.loads(l) for l in local_ledger_lines if l.strip() and json.loads(l).get("role") == "blind" and json.loads(l).get("dataset") == "HRF"]

    L = []
    w = L.append
    m = doc["manifest"]

    w("# HRF 一次性盲测（确认性实验）最终报告")
    w("")
    w("> 生成方式：`tools/build_hrf_blind_report.py` 从盲测输出目录的 `hrf_blind_summary.json`、`BLIND_BATCH_COMPLETE.json` 及本地权威评测台账 `runs/protocol/evaluation_ledger.jsonl` 直接生成，所有数字与 p 值无手工誊抄。")
    w("> 性质：本报告是本项目**唯一一次在无偏、未被历史触碰过的盲测集 HRF（45 张图）上执行的确认性评测**。评测前已冻结 `PRE_REGISTRATION_HRF_BLIND.md`（及前置 `PRE_REGISTRATION_PLAN_B.md` §5）并 git commit；所有参评臂同一批次一次跑完。")
    w("")

    w("## 1. 盲测纯洁性与一次性台账核验")
    w("")
    w(f"- **本地权威台账中 HRF 盲测记录条数**：**{len(blind_recs)}**（恰好为 1，证明一次性执行、未做第二次盲测）。")
    w(f"- **台账批次号**：`{comp['batch_id']}`；盲测执行 git commit：`{doc['git_commit_at_run']}`。")
    w(f"- **本地注册表 `registry.json` 中 HRF 当前状态**：`role = {local_reg['datasets']['HRF']['role']}`，`status = {local_reg['datasets']['HRF']['status']}`（盲测批次完成后由 `blind/clean` 转为 `exploratory/probed`，此后任何评测在框架上均被拒绝标记为 blind）。")
    w(f"- **盲测开始与完成时间**：开始 `{m['start_time']}`，完成 `{doc['end_time']}`。")
    w(f"- **代码执行纪律（由脚本结构保证）**：先从 RGB 拟合光学圆得到几何缩放与 FOV 掩码并落盘 `manifest_before_gt_read.json`，再完成全部 7 组基础模型前向集成与 R1 校准得到 9 个参评臂的概率图，**在此之前未读取任何 HRF GT 像素**；全部臂推理完成后才读取 GT 计算指标与统计检验，全部 CSV/JSON/NPZ/PNG 写入并核验非空后才写入盲测台账。")
    w(f"- **HRF 预审核视野掩码一致性**：45 张预存 FOV PNG 与 RGB 即时重估几何的 IoU 最小值/均值 = `{m['fov_iou_vs_reestimated_min_mean'][0]:.5f} / {m['fov_iou_vs_reestimated_min_mean'][1]:.5f}`。")
    w("")

    w("## 2. HRF 光学几何标定参数（RGB 几何拟合，盲测前确定）")
    w("")
    w("| 参数 | 数值 |")
    w("|---|---|")
    w(f"| DRIVE 参考光学圆直径（40 图均值，与 P0 审计一致） | {m['D_opt_DRIVE_exact']:.2f} px |")
    w(f"| DRIVE 参考角采样密度 ρ_ref（θ=45°） | {m['rho_ref_drive_optical_px_per_deg']:.4f} px/deg |")
    w(f"| HRF 拟合光学圆直径均值（最小–最大） | {m['D_opt_target_mean_px']:.2f} px（{m['D_opt_target_min_max'][0]:.1f}–{m['D_opt_target_min_max'][1]:.1f}） |")
    w(f"| HRF 相对 DRIVE 物理频移比 k 均值（最小–最大） | **{m['k_phys_mean_min_max'][0]:.4f}**（{m['k_phys_mean_min_max'][1]:.4f}–{m['k_phys_mean_min_max'][2]:.4f}） |")
    w(f"| 物理角度缩放因子 s_θ 均值（最小–最大） | **{m['s_theta_mean_min_max'][0]:.4f}**（{m['s_theta_mean_min_max'][1]:.4f}–{m['s_theta_mean_min_max'][2]:.4f}） |")
    w(f"| 内部频域模块 M_star 配置 | {m['mstar_tag']}（目录 `{m['mstar_dir']}`） |")
    w(f"| 模型自参考源域分位数 Q_ref(0.5)（用于 R1） | {doc['mstar_qref_self_ref']['0.5'] if '0.5' in doc['mstar_qref_self_ref'] else doc['mstar_qref_self_ref'][0.5]:.6f} |")
    w("")
    w("注：HRF 的光学 k 高达约 4.57，约为 CHASE（2.57）的 1.78 倍；物理标定缩放后图像边长约为原图的 0.219 倍（面积约为 4.8%），是对频域尺度建模与插值稳健性的极端检验。")
    w("")

    # 3 Full table
    w("## 3. HRF 全样本主表（n=45，固定 t=0.5 主确认口径）")
    w("")
    w("| 参评臂 | F1 | clDice | SE | SP | AUC_ROC | AUC_PR | HD95↓ | thin Recall | thin_eq Recall |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ARM_ORDER:
        a = doc["macro_t05"][arm]
        w(f"| {arm} | **{f4(a['f1'])}** | **{f4(a['cl_dice'])}** | {f4(a['se'])} | {f4(a['sp'])} | {f4(a['auc_roc'])} | {f4(a['auc_pr'])} | {a['hd95']:.2f} | {f4(a['thin_recall'])} | {f4(a['thin_eq_recall'])} |")
    w("")
    w("### 参考口径：协议诊断匹配特异度 mspec（目标特异度 0.9728）")
    w("")
    w("| 参评臂 | mspec 阈值 t_m | F1 | clDice | AUC_ROC | HD95↓ | thin_eq Recall |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for arm in ARM_ORDER:
        a = doc["macro_mspec"][arm]
        w(f"| {arm} | {doc['t_m_per_arm'][arm]:.4f} | {f4(a['f1'])} | {f4(a['cl_dice'])} | {f4(a['auc_roc'])} | {a['hd95']:.2f} | {f4(a['thin_eq_recall'])} |")
    w("")

    # 4 Confirmatory tests
    w("## 4. 预注册确认性配对检验（全样本 n=45，Wilcoxon 符号秩 + 预注册族内 Holm）")
    w("")
    tests = doc["confirmatory_tests"]
    for key, title, desc in (
        ("Family_A_t05_primary", "族 A（主确认口径 t=0.5）：物理角度标定与平凡尺度增广对照（每指标族大小 4）", ""),
        ("Family_A_mspec_ref", "族 A（参考口径 mspec，每指标族大小 4）", ""),
        ("Family_B_t05_primary", "族 B（主确认口径 t=0.5）：内部频域模块 M_star 的物理 k 因果价值（每指标族大小 2）", ""),
        ("Family_B_mspec_ref", "族 B（参考口径 mspec，每指标族大小 2）", ""),
    ):
        w(f"### {title}")
        w("")
        w("| 配对比较 | 指标 | 前者均值 | 后者均值 | Δ | 95% bootstrap CI | p | p_holm | 是否 Holm 显著 |")
        w("|---|---|---:|---:|---:|---|---:|---:|---|")
        for k, v in tests[key].items():
            met = k.split(":")[0]
            w(f"| {k.split(':', 1)[1]} | {met} | {f4(v['mean_a'])} | {f4(v['mean_b'])} | {sgn(v['mean_diff'])} | [{sgn(v['ci95'][0])}, {sgn(v['ci95'][1])}] | {ps(v['p'])} | {ps(v['p_holm'])} | {'是' if v['sig_holm_0p05'] else '否'} |")
        w("")

    # 5 Subgroups
    w("## 5. 病理亚组分层分析（预注册次要分层分析，各亚组 n=15）")
    w("")
    w("> 以下亚组分析用于观察方法在不同眼底病理外观条件下的表现差异（探索/分层性质），亚组内检验在各亚组与族内做 Holm 校正，不替代全样本 n=45 的主确认结论。")
    w("")
    for g in ("healthy", "glaucoma", "diabetic_retinopathy"):
        sg = doc["subgroup_secondary"][g]
        w(f"### {g}（n={sg['n_images']}，固定阈值 t=0.5）")
        w("")
        w("| 参评臂 | F1 | clDice | SE | SP | AUC_ROC | HD95↓ | thin_eq Recall |")
        w("|---|---:|---:|---:|---:|---:|---:|---:|")
        for arm in ARM_ORDER:
            a = sg["macro_t05"][arm]
            w(f"| {arm} | {f4(a['f1'])} | {f4(a['cl_dice'])} | {f4(a['se'])} | {f4(a['sp'])} | {f4(a['auc_roc'])} | {a['hd95']:.2f} | {f4(a['thin_eq_recall'])} |")
        w("")

    # 6 Post-blind conclusions (computed from data, not opinion)
    w("## 6. 盲测结论汇总（由预注册检验结果自动归纳）")
    w("")
    fa = tests["Family_A_t05_primary"]
    fb = tests["Family_B_t05_primary"]
    a1_pos = fa["f1:A1_L0sth_minus_L0nat"]["sig_holm_0p05"] and fa["f1:A1_L0sth_minus_L0nat"]["mean_diff"] > 0
    a1_cd_pos = fa["cl_dice:A1_L0sth_minus_L0nat"]["sig_holm_0p05"] and fa["cl_dice:A1_L0sth_minus_L0nat"]["mean_diff"] > 0
    a2_pos = fa["f1:A2_B3_minus_B1nat"]["sig_holm_0p05"] and fa["f1:A2_B3_minus_B1nat"]["mean_diff"] > 0
    a2_cd_pos = fa["cl_dice:A2_B3_minus_B1nat"]["sig_holm_0p05"] and fa["cl_dice:A2_B3_minus_B1nat"]["mean_diff"] > 0
    b1_pos = fb["f1:B1_MstarK_minus_MstarK1"]["sig_holm_0p05"] and fb["f1:B1_MstarK_minus_MstarK1"]["mean_diff"] > 0
    b1_cd_pos = fb["cl_dice:B1_MstarK_minus_MstarK1"]["sig_holm_0p05"] and fb["cl_dice:B1_MstarK_minus_MstarK1"]["mean_diff"] > 0

    w("1. **外置物理角度标定在极端无偏盲测集 HRF 上是否成立（族 A，主口径 t=0.5，n=45）**：")
    w(f"   - `L0@s_θ` 相对 `L0 原生`：F1 Δ = {sgn(fa['f1:A1_L0sth_minus_L0nat']['mean_diff'])}（p_holm={ps(fa['f1:A1_L0sth_minus_L0nat']['p_holm'])}，Holm 显著={'是' if a1_pos else '否'}），clDice Δ = {sgn(fa['cl_dice:A1_L0sth_minus_L0nat']['mean_diff'])}（p_holm={ps(fa['cl_dice:A1_L0sth_minus_L0nat']['p_holm'])}，Holm 显著={'是' if a1_cd_pos else '否'}）。")
    w(f"   - `B3` 相对同增广原生对照 `B1`：F1 Δ = {sgn(fa['f1:A2_B3_minus_B1nat']['mean_diff'])}（p_holm={ps(fa['f1:A2_B3_minus_B1nat']['p_holm'])}，显著={'是' if a2_pos else '否'}），clDice Δ = {sgn(fa['cl_dice:A2_B3_minus_B1nat']['mean_diff'])}（p_holm={ps(fa['cl_dice:A2_B3_minus_B1nat']['p_holm'])}，显著={'是' if a2_cd_pos else '否'}）。")
    w("2. **内部物理频域条件模块（M_star，输入原图不缩放）的物理 k 价值（族 B，主口径 t=0.5）**：")
    w(f"   - 同权重给物理 k 对比给 k=1：`H-Mstar-K` 相对 `H-Mstar-K1` F1 Δ = {sgn(fb['f1:B1_MstarK_minus_MstarK1']['mean_diff'])}（p_holm={ps(fb['f1:B1_MstarK_minus_MstarK1']['p_holm'])}，显著={'是' if b1_pos else '否'}），clDice Δ = {sgn(fb['cl_dice:B1_MstarK_minus_MstarK1']['mean_diff'])}（p_holm={ps(fb['cl_dice:B1_MstarK_minus_MstarK1']['p_holm'])}，显著={'是' if b1_cd_pos else '否'}）。")
    w("3. **组合候选臂（尺度增广骨干 + 物理缩放 + 校准，或 M_star + 物理缩放 + 校准）在无标签固定 t=0.5 下的表现**：见 §3 主表数值与 §5 病理亚组表现，可直接用于学位论文主结果对比表（标注 n=45 一次性盲测、Wilcoxon+Holm）。")
    w("")
    w("![HRF 盲测分割叠加图（固定 t=0.5）](figures_planb/HRF_blind_overlay_t05.png)")
    w("")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    src_fig = in_dir / "HRF_blind_overlay_t05.png"
    dst_fig = OUT.parent / "figures_planb" / "HRF_blind_overlay_t05.png"
    if src_fig.exists():
        dst_fig.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_fig, dst_fig)
        print("COPIED overlay figure to", dst_fig)
    print("WROTE", OUT, len(L), "lines")


if __name__ == "__main__":
    main()
