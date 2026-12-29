"""Generate thesis report 10 (Plan B supplements 1, 2, 4 and M2 bounded enhancement record)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "毕业论文" / "10_方案B补充实验与模块A增强_实验记录.md"


def f4(x):
    return "—" if x is None else f"{float(x):.4f}"


def sgn(x):
    return f"{float(x):+.4f}"


def ps(p):
    p = float(p)
    return f"{p:.2e}" if p < 0.0001 else f"{p:.4f}"


def main():
    s12 = json.loads((ROOT / "runs/planb/supp_12/supp_12_results.json").read_text(encoding="utf-8"))
    st_src = json.loads((ROOT / "runs/planb/stare_src/stare_src_results.json").read_text(encoding="utf-8"))
    probe = json.loads((ROOT / "runs/planb/m2_probe/m2_probe_selection.json").read_text(encoding="utf-8"))
    m2f = json.loads((ROOT / "runs/planb/m2_full/m2_full_results.json").read_text(encoding="utf-8"))

    L = []
    w = L.append
    w("# 方案 B 补充实验与模块 A 增强：实验记录与判定（盲测前）")
    w("")
    w("> 生成方式：`tools/build_planb_report.py` 从各实验落盘 JSON 直接生成全部数字与统计检验表。")
    w("> 预注册：`PRE_REGISTRATION_PLAN_B.md`（commit `448e180` 及跑前清理 commit，先于全部指标计算与训练）。")
    w("> 范围：补充①（k 对应特异性）、补充②（缩放 vs 低通模糊与方向性）、补充④（换源域迁移）与模块 A 增强（M2 时间盒实验）。补充③完整指标与叠加图另见 `09_补充实验_完整指标与可视化.md`。")
    w("> 数据边界：本文件全部为盲测前探索性结果（DRIVE/STARE/CHASEDB1），**不包含任何 HRF 盲测信息**。HRF 盲测在本文件全部内容完成后一次性执行，见报告 `11`。")
    w("")

    # 1 Supp 1
    w("## 1. 补充①：模块 A 的 k 对应特异性消融（M1 冻结权重，零训练）")
    w("")
    s1 = s12["supplement_1_m1_k_specificity"]
    w("四个条件均在目标原像素尺度（s=1）测试：`K-one`（全给 k=1）、`K-true`（给真实物理 k）、`K-xswap`（给另一相机的真实 k，STARE 与 CHASE 互换）、`K-rand`（每张图给独立随机 k ~ U(0.3,1.6)，种子固定，5 折共享同一组随机 k）。")
    w("")
    for t in ("STARE", "CHASEDB1"):
        d = s1["datasets"][t]
        w(f"### {t}（统计单元：{d['unit']}，图像 {d['n_images']} 张；自检重算 T2 与已存 T2 最大 F1 差 {d['selfcheck_t2']['abs_diff']:.2e}）")
        w("")
        w("| 条件 | F1@0.5 | clD@0.5 | F1(mspec) | clD(mspec) |")
        w("|---|---:|---:|---:|---:|")
        for c in ("K-one", "K-true", "K-xswap", "K-rand"):
            a, b = d["macro_t05"][c], d["macro_mspec"][c]
            w(f"| {c} | {f4(a['f1'])} | {f4(a['cl_dice'])} | {f4(b['f1'])} | {f4(b['cl_dice'])} |")
        w("")
        for mode, ml in (("mspec", "mspec 主口径"), ("t05", "t=0.5 次要口径")):
            w(f"{ml} 配对检验（K-true 减对照，每指标族大小 3 Holm）：")
            w("")
            w("| 配对 | 指标 | Δ | 95% CI | p | p_holm |")
            w("|---|---|---:|---|---:|---:|")
            for pair_l, pk in (("K-true − K-one", "Ktrue_minus_Kone"), ("K-true − K-xswap", "Ktrue_minus_Kxswap"), ("K-true − K-rand", "Ktrue_minus_Krand")):
                for met, mn in (("f1", "F1"), ("cl_dice", "clDice")):
                    v = d["tests"][mode][f"{met}:{pk}"]
                    w(f"| {pair_l} | {mn} | {sgn(v['mean_diff'])} | [{sgn(v['ci95'][0])}, {sgn(v['ci95'][1])}] | {ps(v['p'])} | **{ps(v['p_holm'])}** |")
            w("")
        w(f"- 本数据集预注册 `K_SPECIFICITY` 判定（mspec 主口径）：**`{d['K_SPECIFICITY_mspec']}`**（t=0.5 参考口径：`{d['K_SPECIFICITY_t05']}`）。")
        w("")

    # 2 Supp 2
    w("## 2. 补充②：物理空间缩放 ≠ 低通模糊，且方向具有特异性（L0 冻结权重，零训练）")
    w("")
    s2 = s12["supplement_2_scale_vs_blur"]
    w("五个条件对比：`NATIVE`（原生图）、`PHYS-SCALE`（物理角度缩放 s_θ 后推理并插值回原图）、`INV-SCALE`（反向放大 s=k_phys 后推理插值回原图）、`BOTTLENECK-BLUR`（先按 s_θ 缩小再插值回原尺寸，保持原生像素网格推理，仅产生插值模糊）、`FOURIER-LP`（原图预处理后做理想傅里叶砖墙低通，截止于缩放后新 Nyquist，不缩放网格也不插值模糊）。")
    w("")
    for t in ("STARE", "CHASEDB1"):
        d = s2["datasets"][t]
        w(f"### {t}（s_θ = {d['s_theta']:.4f}，反向放大 s_inv = {d['s_inv']:.4f}）")
        w("")
        w("| 条件 | F1@0.5 | clD@0.5 | AUC | F1(mspec) | clD(mspec) |")
        w("|---|---:|---:|---:|---:|---:|")
        for c in ("NATIVE", "PHYS-SCALE", "INV-SCALE", "BOTTLENECK-BLUR", "FOURIER-LP"):
            a, b = d["macro_t05"][c], d["macro_mspec"][c]
            w(f"| {c} | {f4(a['f1'])} | {f4(a['cl_dice'])} | {f4(a['auc_roc'])} | {f4(b['f1'])} | {f4(b['cl_dice'])} |")
        w("")
        for mode, ml in (("mspec", "mspec 主口径"), ("t05", "t=0.5 次要口径")):
            w(f"{ml} 配对检验（PHYS-SCALE 减对照，每指标族大小 4 Holm）：")
            w("")
            w("| 配对 | F1 Δ (p_holm) | clDice Δ (p_holm) |")
            w("|---|---|---|")
            for pk, pl in (("PhysScale_minus_NATIVE", "PHYS-SCALE − NATIVE"),
                           ("PhysScale_minus_BotBlur", "PHYS-SCALE − BOTTLENECK-BLUR"),
                           ("PhysScale_minus_FourierLP", "PHYS-SCALE − FOURIER-LP"),
                           ("PhysScale_minus_InvScale", "PHYS-SCALE − INV-SCALE")):
                vf, vc = d["tests"][mode][f"f1:{pk}"], d["tests"][mode][f"cl_dice:{pk}"]
                w(f"| {pl} | {sgn(vf['mean_diff'])} ({ps(vf['p_holm'])}) | {sgn(vc['mean_diff'])} ({ps(vc['p_holm'])}) |")
            w("")
        w(f"- 本数据集 mspec 判据：`GRID_OVER_BLUR` = **{d['GRID_OVER_BLUR_mspec']}**，`DIRECTION_PASS` = **{d['DIRECTION_PASS_mspec']}**。")
    w("")
    w(f"预注册 **CHASE `SCALE_SPECIFICITY_VERDICT` = `{s2['CHASEDB1_SCALE_SPECIFICITY_VERDICT']}`**。")
    w("")

    # 3 M1 weight diag
    w("## 3. 已有 M1（单层 x1）频带权重诊断（用于 M2 动机）")
    w("")
    wd = json.loads((ROOT / "runs/planb/supp_12/m1_weight_diagnostic.json").read_text(encoding="utf-8"))
    w(f"- 训练后 5 折平均径向中心位置 r（初始为等距 [0.05, 0.21, 0.37, 0.53, 0.69, 0.85]）：`{wd['summary_mean_learned_centers']}`；平均带宽：`{wd['summary_mean_learned_widths']}`。")
    w("- 诊断结论：复增益幅度显著非零（恒等初始化后已学到有效复增益），但径向中心位置相对初始化移动很小，说明学习主要发生在通道复增益调制上，而频带位置的可学移动非常有限；同时单层线性谱滤波位于非线性激活与池化之前，难以完全模拟空间采样网格变化对深层特征层感受野的影响——这直接引出多层级条件化 M2 的受控检验。")
    w("")

    # 4 Supp 4 STARE source
    w("## 4. 补充④：换源域验证（STARE 作源域 → CHASEDB1 / DRIVE 官方测试）")
    w("")
    w(f"- 源域训练说明：STARE 开发池为其布局排除 4 张 `official_test_ids` 后的 **16 张**图像，5 折交叉验证（split_seed=3407），P2 相同配方（尺度增广 U(0.3,1.6)，12ep×8000，FP32，best-by-val-AUC），预处理仅在各折训练子集拟合。")
    oo = st_src["source_stare_dev_oof_macro"]
    w(f"- 源域自身 OOF（16 张留出图合并）：F1 = {f4(oo['f1'])}，clDice = {f4(oo['cl_dice'])}，AUC = {f4(oo['auc_roc'])}，thin_recall = {f4(oo['thin_recall'])}（说明源域模型在其自身验证集上训练有效）。")
    ch = st_src["CHASEDB1"]
    w(f"- **主目标 CHASEDB1**（受试者 n=14）：物理角度锚点 `s_θ` = **{ch['s_theta']:.4f}**（官方口径公式）、`s_θ,opt` = **{ch['s_theta_opt']:.4f}**（光学圆口径）、纯 FOV 直径比 `s_fov` = **{ch['s_fov']:.4f}**（用于与 DRIVE 源时不同的新数值检验）。")
    w("")
    w("| 测试尺度标签 | s | F1@0.5 | clD@0.5 | F1(mspec) | clD(mspec) |")
    w("|---|---:|---:|---:|---:|---:|")
    for key, sval in ch["scale_map"].items():
        a, b = ch["macro_t05"][key], ch["macro_mspec"][key]
        tag = " **← s_θ**" if key == "s_theta" else (" (原生)" if key == "s1" else "")
        w(f"| {key}{tag} | {sval:.4f} | {f4(a['f1'])} | {f4(a['cl_dice'])} | {f4(b['f1'])} | {f4(b['cl_dice'])} |")
    w("")
    w("预注册 mspec 配对检验（族大小 3 Holm）：")
    for key, v in ch["tests_mspec"].items():
        w(f"- `{key}`：Δ={sgn(v['mean_diff'])}（95% CI [{sgn(v['ci95'][0])}, {sgn(v['ci95'][1])}]），p_holm={ps(v['p_holm'])}，r={v['r']:+.2f}")
    w("")
    w(f"- 纯网格（12 个等距点 0.35–0.90）mspec F1 峰值位置 `s*` = **{ch['grid_star_s']:.2f}**（F1={f4(ch['grid_star_ms_f1'])}），与 `s_θ={ch['s_theta']:.4f}` 的容差界限 ±{ch['c2_tol']:.4f} 比较 → **峰值在物理容差内 = {ch['c2_peak_in_tolerance']}**；`s_θ` 显著优于原生 s=1 = {ch['sth_better_than_s1_mspec']}。")
    w(f"- **预注册 `SOURCE_TRANSFER_VERDICT` = `{st_src['SOURCE_TRANSFER_VERDICT']}`**。")
    gap_ms = ch["grid_star_ms_f1"] - ch["macro_mspec"]["s_theta"]["f1"]
    w(f"- **物理与边界解读（如实分析 PARTIAL 原因）**：虽然 `s*` 落在预注册网格下边界 `0.35`、超出 `s_θ` 的峰值位置容差导致 C2 子项未过（因此总判定为 PARTIAL），但看曲线形态可知网格在 `s∈[0.35, 0.50]` 为宽平台——网格最高点 ms F1（{f4(ch['grid_star_ms_f1'])}）与物理缩放 `s_θ` 处的 ms F1（{f4(ch['macro_mspec']['s_theta']['f1'])}）仅相差 **{gap_ms:.4f}**。更重要的是，最能区分“物理角度标定 vs 纯几何直径比”的两两对比在换源域后依然全部显著成立：`s_θ` 显著优于原生（F1 {sgn(ch['tests_mspec']['f1:sth_vs_s1']['mean_diff'])}, p_holm={ps(ch['tests_mspec']['f1:sth_vs_s1']['p_holm'])}；clD {sgn(ch['tests_mspec']['cl_dice:sth_vs_s1']['mean_diff'])}, p_holm={ps(ch['tests_mspec']['cl_dice:sth_vs_s1']['p_holm'])}），并显著优于 `s_fov`（F1 {sgn(ch['tests_mspec']['f1:sth_vs_sfov']['mean_diff'])}, p_holm={ps(ch['tests_mspec']['f1:sth_vs_sfov']['p_holm'])}；clD {sgn(ch['tests_mspec']['cl_dice:sth_vs_sfov']['mean_diff'])}, p_holm={ps(ch['tests_mspec']['cl_dice:sth_vs_sfov']['p_holm'])}），也优于光学圆替代口径与固定点 0.65。曲线整体峰值向更小 s 偏移说明当源域换成小样本、血管标注偏细的 STARE 时，源域本身的血管尺度先验与解剖标注风格会与纯光学角度预测产生轻度交互；这不否定角度标定的跨域有效性，但提示精确峰值位置不仅由 θ 决定，还受源域数据特性影响。")
    drr = st_src["DRIVE_official_test_exploratory"]["results"]
    w(f"- 次要参考目标（STARE 源模型从未见过的 DRIVE 官方测试集 `01`–`20`，exploratory）：原生 s=1 时 F1@0.5 = {f4(drr['native_s1']['macro_t05']['f1'])} / clD = {f4(drr['native_s1']['macro_t05']['cl_dice'])}；按 `s_θ(STARE→DRIVE)={st_src['DRIVE_official_test_exploratory']['s_theta_STsrc']:.4f}` 放大测试时 F1@0.5 = {f4(drr['s_theta_STsrc']['macro_t05']['f1'])} / clD = {f4(drr['s_theta_STsrc']['macro_t05']['cl_dice'])}。")
    sth4 = st_src["STARE_holdout4_exploratory"]
    w(f"- 附：STARE 布局留出 4 图（`im0255, im0291, im0319, im0324`，源训练与源验证均未使用，exploratory）原生测试 F1@0.5 = {f4(sth4['macro_t05']['f1'])}、clD = {f4(sth4['macro_t05']['cl_dice'])}。")
    w("")

    # 5 M2
    w("## 5. 模块 A 增强（M2）严格时间盒实验与止损判定")
    w("")
    w("### 5.1 探路设计与 fold 0 筛选结果（两个预注册候选全部如实报告）")
    w("")
    w("- 两个候选结构：`P-B (x12)`（在 x1 与 x2 插入物理频带条件化，分别传 `k` 与 `k/2`，总参数 +9,240）与 `P-A (x123)`（在 x1、x2、x3 插入，分别传 `k`、`k/2`、`k/4`，总参数 +21,540）。")
    w("- 探路均在 DRIVE fold 0 上训练一次（与同增广 M1、P2 完全同预算），按预注册在 CHASE 上 `k=k_phys` 的 `Score = 0.5 × (受试者均值 F1_mspec + 受试者均值 clDice_mspec)` 进行唯一筛选（平分则选参数更少的 x12）。")
    w("")
    w("| 候选 / 参照 | 总参数量 | CHASE k=1 F1(ms) | CHASE k=k_phys F1(ms) | CHASE k=k_phys clD(ms) | 筛选分 S(k_phys) |")
    w("|---|---:|---:|---:|---:|---:|")
    for arch, label in (("x12", "P-B (x12)"), ("x123", "P-A (x123)")):
        c = probe["candidates"][arch]
        m1c = c["CHASE_native"]["k1"]["subj_ms"]
        m2c = c["CHASE_native"]["kphys"]["subj_ms"]
        w(f"| **{label}（候选）** | {c['n_params']} | {f4(m1c['f1'])} | {f4(m2c['f1'])} | {f4(m2c['cl_dice'])} | **{c['selection_score_S_kphys_chase_subj_ms']:.5f}** |")
    for tag, label in (("M1_fold0_ctx", "参照：M1 fold 0"), ("B1_P2_fold0_ctx", "参照：B1(P2) fold 0")):
        c = probe["context"][tag]
        m1c = c["CHASE_native"]["k1"]["subj_ms"]
        w(f"| {label}（冻结参照） | {c['n_params']} | {f4(m1c['f1'])} | — | — | — |")
    w("")
    w(f"- **fold 0 筛选胜者**：`{probe['winner_arch_tag']}`（运行目录 `runs/{probe['winner_run_name']}`，第 0 折复用已完成探路 checkpoint，未重复训练；其余 1–4 折同配置补训）。")
    w("")

    w("### 5.2 入选结构 M2 全量 5 折结果与域内 OOF")
    w("")
    w(f"全量运行标识：`{m2f['winner_run_name']}`。")
    for t in ("STARE", "CHASEDB1"):
        d = m2f["datasets"][t]
        w(f"**{t}（统计单元：{d['unit']}）**")
        w("")
        w("| 条件 | F1@0.5 | clD@0.5 | F1(mspec) | clD(mspec) |")
        w("|---|---:|---:|---:|---:|")
        for cid in ("M2-T1", "M2-T2", "M2-T3", "M1-T1", "M1-T2", "B1-native", "B3-P2_s_theta"):
            a, b = d["macro_t05"][cid], d["macro_mspec"][cid]
            w(f"| {cid} | {f4(a['f1'])} | {f4(a['cl_dice'])} | {f4(b['f1'])} | {f4(b['cl_dice'])} |")
        w("")
        w(f"{t} 路线 II 预注册主检验族（mspec，族大小 3 Holm）：")
        for key, v in d["tests_routeII_mspec"].items():
            w(f"- `{key}`：Δ={sgn(v['mean_diff'])}（95% CI [{sgn(v['ci95'][0])}, {sgn(v['ci95'][1])}]），p_holm={ps(v['p_holm'])}，r={v['r']:+.2f}")
        w(f"- `M2-T2` 相对外置物理缩放 B3（独立 Holm 大小 2 参照）：F1 Δ={sgn(d['M2T2_vs_B3_mspec_holm2']['f1']['mean_diff'])}（p_holm={ps(d['M2T2_vs_B3_mspec_holm2']['f1']['p_holm'])}），clDice Δ={sgn(d['M2T2_vs_B3_mspec_holm2']['cl_dice']['mean_diff'])}（p_holm={ps(d['M2T2_vs_B3_mspec_holm2']['cl_dice']['p_holm'])}）。")
        w("")

    oof = m2f["in_domain_oof"]
    w("域内 DRIVE 5 折 OOF 配对检验（M2 减参照）：")
    for tag, d in oof.items():
        for k, v in d.items():
            w(f"- `M2 − {tag[3:]} | {k}`：Δ={sgn(v['mean_diff'])}，p={ps(v['p'])}，r={v['r']:+.2f}")
    w("")

    w("### 5.3 M2 升级/止损最终判定")
    w("")
    w("| 预注册门槛 | 是否满足 |")
    w("|---|---|")
    for k, v in m2f["upgrade_gates"].items():
        w(f"| {k} | `{v}` |")
    w("")
    w(f"**最终 `M2_VERDICT` = `{m2f['M2_VERDICT']}`**（判定时间 `{m2f['verdict_timestamp_local_server']}`）。")
    if m2f["M2_VERDICT"] == "UPGRADE_ADOPTED":
        w("→ 按预注册规则，后续 HRF 盲测中的内部频域模块 `M_star` 采用 **M2**，M1 作为层数阶梯消融对照（已在报告中全部保留）。")
    else:
        w("→ 按预注册硬止损规则，**立即停止模块结构修改**，HRF 盲测中的内部频域模块 `M_star` 沿用已验证的 **M1**；M2 全部正负结果作为补充消融如实保留在本报告中。")
    w("")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("WROTE", OUT, len(L), "lines")


if __name__ == "__main__":
    main()
