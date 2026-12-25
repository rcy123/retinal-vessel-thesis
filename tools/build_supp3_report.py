"""Generate thesis report 09 (Supplement 3 full metrics & figures) from supp3_metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "毕业论文" / "09_补充实验_完整指标与可视化.md"
FIG_REL = "figures_planb"


def f4(v):
    return "—" if v is None else f"{float(v):.4f}"


def sgn(v):
    return "—" if v is None else f"{float(v):+.4f}"


def ps(p):
    p = float(p)
    return f"{p:.2e}" if p < 0.0001 else f"{p:.4f}"


def main():
    d = json.loads((ROOT / "runs/planb/supp3_metrics/supp3_metrics.json").read_text(encoding="utf-8"))
    L = []
    w = L.append

    w("# 补充实验③：完整指标表与预测叠加/失败案例可视化")
    w("")
    w("> 生成方式：`tools/planb_metrics_figures.py`（离线计算）+ `tools/build_supp3_report.py`（从 JSON 直接生成全部表格数字）。")
    w("> 预注册：`udgw-framework/PRE_REGISTRATION_SUPP3_METRICS.md`（在指标计算与出图前冻结并 git commit）。")
    w("> 数据与边界：仅使用本地已保存的 DRIVE 5 折 OOF 概率与 STARE/CHASE 集成概率，纯 CPU 离线计算指标并渲染 PIL 图件。**未触碰 HRF，未训练或重新推理任何模型。**")
    w("> 数据集编号说明（审计备注）：DRIVE 本地目录 `training/` 中 20 张开发图文件 ID 为 `21`–`40`，`test/` 官方测试集 20 图 ID 为 `01`–`20`。本报告及全文所有“域内 DRIVE OOF”均指开发池（ID `21`–`40`）上的 5 折样本外预测，官方测试集（`01`–`20`）从未参与训练。")
    w("")

    w("## 1. 指标口径与自检说明")
    w("")
    w("- **固定阈值 t=0.5 与匹配特异度（mspec，目标特异度 0.9728）并列报告**：F1、clDice、SE（敏感度）、SP（特异度）、AUC_ROC、AUC_PR（梯形面积）、surface-based HD95（边界表面距离，越小越好）。")
    w("- **管径分层指标（同数据集内 GT 像素集合对所有臂固定）**：原生像素层 `thin`（≤3 px）、`mid`（3–6 px）、`thick`（>6 px）的 Dice 与 Recall；另报 **DRIVE 等效物理细血管召回 `thin_eq_recall`**（管径阈值 = `3.0 × k_tgt` 原生像素，即对应 DRIVE 上 ≤3 px 的物理宽度，用于跨相机物理意义解释）。")
    w(f"- **概率文件自检**：对全部 8 个跨域集成概率文件重新计算的 t=0.5 F1 与原 `metrics.json` 记录值的最大绝对偏差为 **{max(s['abs_diff'] for s in d['selfchecks_npz_vs_metrics_json']):.2e}**（远小于 0.001 阈值，差异仅来自 npz 中 float16 存储量化）。")
    w("- **多重比较控制**：补充指标检验（SE、SP、AUC_PR、HD95、thin_dice、thin_eq_recall 共 6 个指标 × 各数据集 3～4 个预注册比较对）在**每个数据集内做一次性全局 Holm 校正**（族大小 18 或 24，比主报告按指标分族更保守）。注意 **HD95 越小越好**，因此 HD95 的负差值才代表边界误差缩小。")
    w("")

    # Section 2 OOF
    w("## 2. 域内 DRIVE 5 折 OOF（开发池 n=20）完整指标")
    w("")
    for mode, mlabel in (("macro_t05", "固定阈值 t=0.5"), ("macro_mspec", "匹配特异度 0.9728")):
        w(f"### {mlabel}")
        w("")
        w("| 臂 | F1 | clDice | SE | SP | AUC_PR | HD95↓ | thin Dice | thin_eq Recall |")
        w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in ("L0", "B1-P2", "M1"):
            m = d["domain_oof"][mode][arm]
            w(f"| {arm} | {f4(m['f1'])} | {f4(m['cl_dice'])} | {f4(m['se'])} | {f4(m['sp'])} | {f4(m['auc_pr'])} | {m['hd95']:.2f} | {f4(m['thin_dice'])} | {f4(m['thin_eq_recall'])} |")
        w("")
    w("补充指标配对检验（mspec 口径，全局 Holm 族大小 " + str(d["domain_oof"]["tests_mspec_global_holm_family_size"]) + "）：")
    w("")
    w("| 比较 | 指标 | Δ (前者−后者) | 95% CI | 原始 p | 全局 p_holm |")
    w("|---|---|---:|---|---:|---:|")
    for k, v in d["domain_oof"]["tests_mspec"].items():
        clab, met = k.rsplit(":", 1)
        w(f"| {clab} | {met} | {sgn(v['mean_diff'])} | [{sgn(v['ci95'][0])}, {sgn(v['ci95'][1])}] | {ps(v['p'])} | {ps(v['p_holm_global_family'])} |")
    w("")
    w("**域内解读**：M1 相对无增广基线 L0 在 mspec 的 SE、SP、HD95、AUC_PR、thin_dice 上差异均无统计学意义（p_holm 均 ≥0.69，F1 主检验此前也已证非劣）；而相对同尺度增广无模块的 B1（P2），M1 显著改善了 SE（+0.0064，p_holm≈0.010）与 AUC_PR（+0.0037，p_holm<1e-4），但在 mspec 下 HD95 略高 0.96 px（p_holm≈0.026，方向上 B1 在该诊断工作点稍好），如实报告。B1 相对 L0 在 mspec 下 AUC_PR 显著下降（−0.0050，p_holm≈0.014），印证了普通尺度增广的域内代价。")
    w("")
    w(f"![域内 DRIVE OOF 分割叠加图]({FIG_REL}/OOF_DRIVE_overlay.png)")
    w("")

    # Section 3 Cross
    w("## 3. 跨域完整指标（探索性目标域 STARE / CHASEDB1，原图 GT 评测）")
    w("")
    for target in ("STARE", "CHASEDB1"):
        cd = d["cross_domain"][target]
        w(f"### {target}（统计单元：{'受试者 n=14' if cd['unit']=='subject' else '图像 n=20'}）")
        w("")
        for mode, mlabel in (("macro_t05", "固定阈值 t=0.5"), ("macro_mspec", "匹配特异度 0.9728")):
            w(f"**{mlabel}**")
            w("")
            w("| 臂 | F1 | clDice | SE | SP | AUC_ROC | AUC_PR | HD95↓ | thin Dice | thin_eq Recall |")
            w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for ak, av in cd["arms"].items():
                m = av[mode]
                w(f"| {ak} | {f4(m['f1'])} | {f4(m['cl_dice'])} | {f4(m['se'])} | {f4(m['sp'])} | {f4(m['auc_roc'])} | {f4(m['auc_pr'])} | {m['hd95']:.2f} | {f4(m['thin_dice'])} | {f4(m['thin_eq_recall'])} |")
            w("")
        w(f"补充指标配对检验（mspec，全局 Holm 族大小 {cd['tests_mspec_global_holm_family_size']}，显著性需以 p_holm<0.05 且注意 HD95 方向为准）：")
        w("")
        w("| 比较 | 指标 | Δ | p | 全局 p_holm |")
        w("|---|---|---:|---:|---:|")
        for k, v in cd["tests_mspec"].items():
            clab, met = k.rsplit(":", 1)
            w(f"| {clab} | {met} | {sgn(v['mean_diff'])} | {ps(v['p'])} | {ps(v['p_holm_global_family'])} |")
        w("")
        w(f"![{target} 叠加对比（含失败案例）]({FIG_REL}/{target}_overlay_5rows.png)")
        w("")
        w(f"![{target} 局部放大对比]({FIG_REL}/{target}_zoom_5rows.png)")
        w("")
        w(f"![{target} 管径分层 Dice]({FIG_REL}/{target}_caliber_dice.png)")
        w("")

    w("## 4. 选图与窗口可追溯记录（预注册规则执行明细）")
    w("")
    for target in ("STARE", "CHASEDB1"):
        w(f"**{target} 叠加图 5 行所选样本**：")
        for row in d["figures"][f"{target}_overlay"]["picks"]:
            w(f"- `{row['image_id']}`（{row['tag']}）：局部放大窗口左上角坐标 `xy=({row['zoom_xy'][0]}, {row['zoom_xy'][1]})`（窗口 128×128，放大 3 倍），B3−L0native 匹配 spec F1 差 {sgn(row['B3_minus_L0native_F1_ms'])}、clDice 差 {sgn(row['B3_minus_L0native_clD_ms'])}。")
        w("")
    oof_f = d["figures"]["OOF_DRIVE_overlay"]
    w(f"**域内 OOF 图固定样本**：`{', '.join(oof_f['selected_ids'])}`（按开发池 ID 字典序第 2、10、18 张，非按效果挑选）。")
    w("")
    w("图件色标统一说明：原图亮度降至 0.45 倍作底图；分割面板中 **TP（正确分割）为绿色半透明、FP（误检）为红橙色半透明、FN（漏检）为蓝色半透明**；第 1 列为原图叠加绿色 GT 轮廓。所有分割面板均用各列自己的匹配特异度阈值 `t_m`（右上角标注），用于消除阈值差异、直接观察空间分割与拓扑形态差异；固定 t=0.5 的效果见前文表格。")
    w("")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("WROTE", OUT, len(L), "lines")


if __name__ == "__main__":
    main()
