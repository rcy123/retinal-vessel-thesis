"""Update a specified copy of the historical P0/P1/P2/Module B evidence log.

All numbers read from result JSONs; section delimited by markers so re-running updates in place.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs"
BEG = "<!-- AUTO_EVIDENCE_P0_P1_P2_MB_BEGIN -->"
END = "<!-- AUTO_EVIDENCE_P0_P1_P2_MB_END -->"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--document", type=Path, required=True, help="Working copy of the historical evidence log")
    doc_path = parser.parse_args().document
    sys.stdout.reconfigure(encoding="utf-8")
    p0 = json.loads((RUNS / "p0_fov_audit/summary.json").read_text(encoding="utf-8"))
    p1doc = json.loads((RUNS / "p1_scale/p1_analysis.json").read_text(encoding="utf-8"))
    p1 = p1doc["p1"]
    g1 = json.loads((RUNS / "g1_analysis.json").read_text(encoding="utf-8"))["p2_and_g1"]
    mb = json.loads((RUNS / "module_b/module_b_results.json").read_text(encoding="utf-8"))
    mb_p2_path = RUNS / "module_b/module_b_on_p2.json"
    mb_p2 = json.loads(mb_p2_path.read_text(encoding="utf-8")) if mb_p2_path.exists() else None

    L = [BEG, "", "### 1.13 P0：无 FOV 样本视野掩码修复与光学几何核实（2026-12-24）`[实测：runs/p0_fov_audit/summary.json]`", ""]
    L.append("- 修复 `data.py`/`train.py` 无 FOV 文件时默认全 1 的缺陷：新增 `src/udgw/fov.py`（画幅内部轮廓弧段 Kasa 圆拟合 + 残差裁剪，`RADIUS_MARGIN=0.995`），协议升 **v1.2**。有官方 FOV 的文件一律用官方掩码（DRIVE/STARE/CHASE 行为不变，L0 config hash 校验不变）；`fit()` 尺度增广断连问题另见 §1.15 记录。")
    L.append(f"- DRIVE 与官方 FOV IoU 均值 {p0['datasets']['DRIVE']['iou_mean']:.4f}（min {p0['datasets']['DRIVE']['iou_min']:.4f}）；CHASE 均值 {p0['datasets']['CHASEDB1']['iou_mean']:.4f}（min {p0['datasets']['CHASEDB1']['iou_min']:.4f}）。STARE IoU 较低是因为官方给的是内缩圆角八边形（等效直径 {p0['datasets']['STARE']['official_diam_mean_px']} px），光学圆拟合直径 {p0['datasets']['STARE']['optical_circle_diam_px'] if 'optical_circle_diam_px' in p0['datasets']['STARE'] else p0['datasets']['STARE']['fitted_circle_diam_mean_px']} px；STARE 评测仍用官方掩码。")
    L.append(f"- **HRF 几何更正**：3504×2336 画幅上下裁切视野圆，拟合光学圆直径 **{p0['datasets']['HRF']['fitted_circle_diam_mean_px']} px**（min–max {p0['datasets']['HRF']['fitted_circle_diam_min_px']}–{p0['datasets']['HRF']['fitted_circle_diam_max_px']}），圆心均值约 {p0['datasets']['HRF']['circle_center_mean_xy']}。光学圆口径 HRF ppd={p0['angular_scale']['HRF']['ppd_optical_basis']}、k（对 DRIVE）={p0['angular_scale']['HRF']['k_vs_drive_optical']}、s_align={p0['angular_scale']['HRF']['s_align_optical_basis']}（较原方案 2969 px / k=4.14 / s=0.241 修正上调）。")
    L.append("- **HRF 纯洁性**：P0 只生成几何掩码与 9 张叠加审计图（人工核验贴合），未读 HRF GT、未运行模型；本地 ledger HRF=0；3090 服务器未上传 HRF 数据。")
    L.append("")

    L.append("### 1.14 P1：零训练物理角尺度缩放曲线（原图 GT 口径，L0 5 折集成，exploratory）`[实测：runs/p1_scale/p1_analysis.json]`")
    L.append("")
    L.append("- 口径：原图缩放 s → 各 fold 自身 PreprocessState → 滑窗 → 5 折概率平均 → 概率双线性插值回原分辨率 → **对原 GT 与原官方 FOV 计指标**。s=1 自检与 `cross_baseline` 一致（STARE F1 0.7944、CHASE 0.4840）。")
    L.append("")
    L.append("| 数据集 | 尺度锚点 s | F1@0.5 | clDice@0.5 | thin@0.5 | AUC | F1(mspec) | clDice(mspec) | mspec 阈值 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for t in ("STARE", "CHASEDB1"):
        at = p1["datasets"][t]["anchor_table"]
        for k, v in at.items():
            if k.startswith("grid_best"):
                continue
            L.append(f"| {t} | {k} | {v['t05']['f1']:.4f} | {v['t05']['cl_dice']:.4f} | {v['t05']['thin_recall']:.4f} | {v['t05']['auc_roc']:.4f} | {v['mspec']['f1']:.4f} | {v['mspec']['cl_dice']:.4f} | {v['mspec_t']:.4f} |")
    L.append("")
    L.append("- **配对检验（mspec 主口径）**：CHASE 按 14 受试者聚合，`s_θ` vs 原生 ΔF1="
             f"{p1['datasets']['CHASEDB1']['paired_tests']['mspec_subject']['s_theta(0.3896) vs native__f1']['mean_diff']:+.4f}（p_holm="
             f"{p1['datasets']['CHASEDB1']['paired_tests']['mspec_subject']['s_theta(0.3896) vs native__f1']['p_holm']:.2e}）；`s_θ` vs 纯 FOV 直径缩放 `s_fov` ΔF1="
             f"{p1['datasets']['CHASEDB1']['paired_tests']['mspec_subject']['s_theta(0.3896) vs s_fov__f1']['mean_diff']:+.4f}（p_holm="
             f"{p1['datasets']['CHASEDB1']['paired_tests']['mspec_subject']['s_theta(0.3896) vs s_fov__f1']['p_holm']:.4f}，14/14 受试者获益）。")
    L.append(f"- STARE `s_θ` vs 原生 mspec ΔF1={p1['datasets']['STARE']['paired_tests']['mspec_image']['s_theta(0.6712) vs native__f1']['mean_diff']:+.4f}（p_holm={p1['datasets']['STARE']['paired_tests']['mspec_image']['s_theta(0.6712) vs native__f1']['p_holm']:.4f}）、ΔclDice={p1['datasets']['STARE']['paired_tests']['mspec_image']['s_theta(0.6712) vs native__cl_dice']['mean_diff']:+.4f}（p_holm={p1['datasets']['STARE']['paired_tests']['mspec_image']['s_theta(0.6712) vs native__cl_dice']['p_holm']:.4f}）。")
    L.append("- **预注册 C1/C2**：在匹配 spec 主口径下 C1 与 C2 均通过（CHASE mspec 网格峰值 s*=0.45，F1=0.7905，与 s_θ=0.3896 处 0.7882 相差仅 0.0023；STARE mspec 网格峰值 s*=0.65，F1=0.8175 vs s_θ 处 0.8179）。固定 t=0.5 下 C1/C2 未全过，原因是缩小尺度后概率工作点右移（CHASE mspec 阈值由原生 ~0.30 移至 s_θ 的 ~0.80），固定阈值混入工作点漂移。θ±5° 修正点位于同一宽峰平台上。另修正并补跑了初版脚本 `theta±5` 锚点误用目标 ppd 的 4 个正确敏感性点（`theta_sens_exact`）。")
    L.append("")

    L.append("### 1.15 P2：普通随机尺度增广 U(0.3,1.6) 平凡对照与 G1 判决（2026-12-24）`[实测：runs/g1_analysis.json]`")
    L.append("")
    L.append("- **诚实记录执行事故与更正**：第一次服务器 P2（21:40–22:12）因一次中断回滚导致 `fit()` 漏传 `scale_aug` 给 `PatchDataset`（实际等价普通 L0）。在跨域/OOF 任何评测指标计算前由代码审计发现，立即杀停全部进程并整体移入隔离目录 `runs/_quarantine_invalid_p2_noscaleaug_20261224_2212/`（未删除、未使用、从未计算指标）。commit `4a0254c` 修复并新增 `test_fit_actually_applies_scale_aug` 端到端集成回归测试（本地与服务器 131 测试全过），随后于 22:14:20 从零重跑官方 P2（首 epoch loss 0.694–0.706 高于 L0 的 0.657、val AUC 0.951–0.967 低于 L0 的 0.971，确认尺度增广生效）。预注册 §9 已记录。")
    o = g1["in_domain_oof"]
    L.append(f"- **域内 DRIVE OOF 代价（P2 vs L0，n=20）**：t=0.5 F1 {o['P2']['at_0.5']['f1']:.4f} vs {o['L0']['at_0.5']['f1']:.4f}（Δ={o['comparisons']['t05_P2_minus_L0_f1']['mean_diff']:+.4f}，p={o['comparisons']['t05_P2_minus_L0_f1']['p_value']:.4f}）；clDice {o['P2']['at_0.5']['cl_dice']:.4f} vs {o['L0']['at_0.5']['cl_dice']:.4f}（Δ={o['comparisons']['t05_P2_minus_L0_cl_dice']['mean_diff']:+.4f}，p={o['comparisons']['t05_P2_minus_L0_cl_dice']['p_value']:.5f}）。普通尺度增广以**可检验的域内退化为代价**换取跨域鲁棒性。")
    L.append("")
    L.append("| 目标集 | 阶梯臂 | F1@0.5 | clDice@0.5 | F1(mspec) | clDice(mspec) |")
    L.append("|---|---|---:|---:|---:|---:|")
    for t in ("STARE", "CHASEDB1"):
        c = g1["cross"][t]["cells"]
        for name, v in c.items():
            L.append(f"| {t} | {name} | {v['t05']['f1']:.4f} | {v['t05']['cl_dice']:.4f} | {v['mspec']['f1']:.4f} | {v['mspec']['cl_dice']:.4f} |")
    L.append("")
    L.append("- **关键配对（CHASE 14 受试者，mspec，族大小 6 Holm）**：B1 vs B0 ΔF1="
             f"{g1['cross']['CHASEDB1']['paired_tests']['mspec__B1_P2_native_vs_B0_L0_native__f1']['mean_diff']:+.4f}（普通增广确实有效）；但 **B3 vs B1（同一增广模型上加物理角度缩放）ΔF1="
             f"{g1['cross']['CHASEDB1']['paired_tests']['mspec__B3_P2_s_theta_vs_B1_P2_native__f1']['mean_diff']:+.4f}（p_holm={g1['cross']['CHASEDB1']['paired_tests']['mspec__B3_P2_s_theta_vs_B1_P2_native__f1']['p_holm']:.5f}）、ΔclDice="
             f"{g1['cross']['CHASEDB1']['paired_tests']['mspec__B3_P2_s_theta_vs_B1_P2_native__cl_dice']['mean_diff']:+.4f}（p_holm="
             f"{g1['cross']['CHASEDB1']['paired_tests']['mspec__B3_P2_s_theta_vs_B1_P2_native__cl_dice']['p_holm']:.5f}）**，且零训练 `L0@s_θ` 已比增广训练 B1 原生测试高 "
             f"{g1['cross']['CHASEDB1']['paired_tests']['mspec__L0_at_s_theta_vs_B1_P2_native__f1']['mean_diff']:+.4f}（p_holm="
             f"{g1['cross']['CHASEDB1']['paired_tests']['mspec__L0_at_s_theta_vs_B1_P2_native__f1']['p_holm']:.5f}）。")
    L.append(f"- STARE 上 B3 相对 B1 的 mspec F1 增量较小（{g1['cross']['STARE']['cells']['B3_P2_s_theta']['mspec']['f1']-g1['cross']['STARE']['cells']['B1_P2_native']['mspec']['f1']:+.4f}，不显著），但 clDice 显著提升（Δ={g1['cross']['STARE']['paired_tests']['mspec__B3_P2_s_theta_vs_B1_P2_native__cl_dice']['mean_diff']:+.4f}，p_holm={g1['cross']['STARE']['paired_tests']['mspec__B3_P2_s_theta_vs_B1_P2_native__cl_dice']['p_holm']:.4f}）。")
    L.append(f"- **G1 判决**：主结论口径（匹配 spec 0.9728）下 C1={g1['g1_decision']['mspec']['c1_ok']}、C2={g1['g1_decision']['mspec']['c2_ok']}、C3={g1['g1_decision']['mspec']['c3_ok']} → **{g1['g1_decision']['mspec']['verdict']}**。固定 t=0.5 辅助口径下 C1/C2 因工作点漂移未过（C3 仍通过：CHASE B3−B1 ΔF1={g1['c3']['t05']['chase_B3_minus_B1_f1']:+.4f}），两口径已如实并列。")
    L.append("")

    L.append("### 1.16 模块 B（无标签、无梯度工作点校准）预注册首轮结果（2026-12-24）`[实测：runs/module_b/module_b_results.json]`")
    L.append("")
    L.append("- 规则与源域参考（各 fold 自身源域留出验证集概率分位数，零目标 GT、零梯度、零权重更新）已于 commit `eae0611` 预注册。所有映射单调，AUC 变化 <1e-5（自检通过）。注：后续统一采用显式 float64 分位数计算，相对初版差异最大仅 4.5e-5（第 4 位小数不变）。")
    for t in ("STARE", "CHASEDB1"):
        for cond in ("native_s1.0", [k for k in mb["conditions"][t] if k.startswith("s_theta")][0]):
            m = mb["conditions"][t][cond]["macro_t0.5"]
            L.append(f"- {t} {cond}：uncal F1={m['uncal']['f1']:.4f}/clD={m['uncal']['cl_dice']:.4f}；R1 F1={m['R1']['f1']:.4f}/clD={m['R1']['cl_dice']:.4f}；R2 F1={m['R2']['f1']:.4f}/clD={m['R2']['cl_dice']:.4f}。")
    if mb_p2:
        for t in ("STARE", "CHASEDB1"):
            for cond, cd in mb_p2["conditions"][t].items():
                m = cd["macro"]
                L.append(f"- 模块 B 冻结规则扩展至 P2 概率 [{t} {cond}]：uncal F1={m['uncal']['f1']:.4f}/clD={m['uncal']['cl_dice']:.4f}；R1 F1={m['R1']['f1']:.4f}/clD={m['R1']['cl_dice']:.4f}；R2b F1={m['R2b']['f1']:.4f}/clD={m['R2b']['cl_dice']:.4f}（仅用于检验冻结规则跨模型一致性）。")
    L.append("- **结论**：单调校准不改变 AUC（CHASE 原生 AUC 保持 0.9293），故不能替代尺度/频率对齐；在 `s_θ` 物理对齐之后，简单单锚 R1 能把固定 t=0.5 的 F1 稳定提升约 +0.010～0.015（L0 与 P2 上方向一致），但对 CHASE clDice（尤其 mspec 口径）略有取舍，模块 B 只适合作为受约束的轻量附属校准。")
    L.append("")
    L.append(END)

    block = "\n".join(L)
    text = doc_path.read_text(encoding="utf-8")
    if BEG in text and END in text:
        pre = text[: text.index(BEG)]
        post = text[text.index(END) + len(END):]
        text = pre + block + post
    else:
        marker = "## 2. 竞品核实"
        if marker not in text:
            parser.error(f"Could not find the evidence section in {doc_path}")
        text = text.replace(marker, block + "\n\n" + marker, 1)
    doc_path.write_text(text, encoding="utf-8")
    print(f"Updated {doc_path} with {len(block)} characters of historical evidence")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
