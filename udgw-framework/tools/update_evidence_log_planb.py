"""Idempotently insert Plan B pre-blind verified facts into 01_证据与核实记录.md."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT.parent / "毕业论文" / "01_证据与核实记录.md"
BEGIN = "<!-- BEGIN PLAN_B_PREBLIND_FACTS -->"
END = "<!-- END PLAN_B_PREBLIND_FACTS -->"


def jload(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def f4(x):
    return f"{float(x):.4f}"


def sg(x):
    return f"{float(x):+.4f}"


def ps(p):
    p = float(p)
    return f"{p:.2e}" if p < 0.0001 else f"{p:.4f}"


def main():
    s12 = jload("runs/planb/supp_12/supp_12_results.json")
    st = jload("runs/planb/stare_src/stare_src_results.json")
    pr = jload("runs/planb/m2_probe/m2_probe_selection.json")
    m2 = jload("runs/planb/m2_full/m2_full_results.json")
    s3 = jload("runs/planb/supp3_metrics/supp3_metrics.json")

    L = [BEGIN, ""]
    L.append("### 1.19 方案 B 盲测前补充实验与 M2 模块增强（预注册 `PRE_REGISTRATION_PLAN_B.md` 与 `PRE_REGISTRATION_SUPP3_METRICS.md`）`[实测：runs/planb/；完整表见报告 09 与报告 10]`")
    L.append("")
    L.append("- **补充①：模块 A（M1）的 k 对应特异性（零训练，仅用 M1 冻结权重）**")
    for t in ("STARE", "CHASEDB1"):
        d = s12["supplement_1_m1_k_specificity"]["datasets"][t]
        L.append(f"  - {t}：mspec F1（ms clD）`K-one`={f4(d['macro_mspec']['K-one']['f1'])}（{f4(d['macro_mspec']['K-one']['cl_dice'])}）、`K-true`={f4(d['macro_mspec']['K-true']['f1'])}（{f4(d['macro_mspec']['K-true']['cl_dice'])}）、`K-xswap`（错相机 k）={f4(d['macro_mspec']['K-xswap']['f1'])}（{f4(d['macro_mspec']['K-xswap']['cl_dice'])}）、`K-rand`（随机 k）={f4(d['macro_mspec']['K-rand']['f1'])}（{f4(d['macro_mspec']['K-rand']['cl_dice'])}）。预注册判定 **`K_SPECIFICITY_mspec = {d['K_SPECIFICITY_mspec']}`**。")
    ch1 = s12["supplement_1_m1_k_specificity"]["datasets"]["CHASEDB1"]["tests"]["mspec"]
    L.append(f"  - CHASE 上 `K-true` 对比 `K-one`、`K-xswap`、`K-rand` 在 F1 与 clDice 共 6 项比较全部 p_holm=0.000366（14/14 受试者获益），物理 k 与具体相机对应关系在大频移目标上得到强因果支持；STARE 仅 clDice 优于 `K-xswap`（+0.0035, p_holm=0.00176），未同时优于随机 k（p_holm=0.179），故 STARE 为 FAIL（与 STARE 频移小、C-A 弱一致）。")
    L.append("- **补充②：物理角度缩放不是“低通模糊”，且方向不可逆（零训练，L0 5 折集成）**")
    for t in ("STARE", "CHASEDB1"):
        d = s12["supplement_2_scale_vs_blur"]["datasets"][t]
        ms = d["macro_mspec"]
        L.append(f"  - {t} mspec F1 / clD：原生 {f4(ms['NATIVE']['f1'])}/{f4(ms['NATIVE']['cl_dice'])} → **物理缩放 `s_θ` {f4(ms['PHYS-SCALE']['f1'])}/{f4(ms['PHYS-SCALE']['cl_dice'])}**；同网格瓶颈模糊仅 {f4(ms['BOTTLENECK-BLUR']['f1'])}/{f4(ms['BOTTLENECK-BLUR']['cl_dice'])}、理想傅里叶低通仅 {f4(ms['FOURIER-LP']['f1'])}/{f4(ms['FOURIER-LP']['cl_dice'])}、反向放大 `s_inv={d['s_inv']:.4f}` 暴跌至 {f4(ms['INV-SCALE']['f1'])}/{f4(ms['INV-SCALE']['cl_dice'])}。子判据 `GRID_OVER_BLUR={d['GRID_OVER_BLUR_mspec']}`、`DIRECTION_PASS={d['DIRECTION_PASS_mspec']}`（全部配对 p_holm ≤ 0.04）。")
    L.append(f"- 补充②预注册综合判定（CHASE）：**`CHASE_SCALE_SPECIFICITY_VERDICT = {s12['supplement_2_scale_vs_blur']['CHASEDB1_SCALE_SPECIFICITY_VERDICT']}`**。这正面排除了“缩小图像只是插值模糊去噪”的平凡解释：收益来自物理采样网格/卷积感受野尺度的对齐，而非图像内容平滑。")
    L.append("- **补充③：完整指标与叠加/放大/失败案例可视化（报告 `09`，图在 `figures_planb/`）**")
    ch_s3 = s3["cross_domain"]["CHASEDB1"]["arms"]
    L.append(f"  - 域内 OOF 上 M1 相对 L0 的 SE/SP/HD95/AUC_PR/thin_dice（mspec 全局 Holm 族大小 18）均无显著差异；物理等效细血管召回 `thin_eq_recall`（≤3 DRIVE 等效像素宽度）在 CHASE 原生 GT 上从 L0 原生的 **{f4(ch_s3['L0-native']['macro_t05']['thin_eq_recall'])}** 提升至 `M1-T2` 的 **{f4(ch_s3['M1-T2']['macro_t05']['thin_eq_recall'])}**、物理缩放的 **{f4(ch_s3['L0-s_theta']['macro_t05']['thin_eq_recall'])}** 与 M1@s_θ 的 **{f4(ch_s3['M1-T4a']['macro_t05']['thin_eq_recall'])}**（物理细血管恢复非常显著）。")
    L.append(f"  - DRIVE 编号审计备注：本地 DRIVE `training/` 开发池 ID 为 `21`–`40`，官方测试 `test/` ID 为 `01`–`20`；全部 OOF 均在开发池 `21`–`40` 上进行，未触碰官方测试集。")
    L.append(f"- **补充④：换源域验证（STARE 作源域训练，预注册判定 `{st['SOURCE_TRANSFER_VERDICT']}`）**")
    chst = st["CHASEDB1"]
    L.append(f"  - 源域用 STARE 开发池 16 图（排除其 4 张布局 official_test_ids）5 折训练 P2 配方；源域自身留出 OOF F1={f4(st['source_stare_dev_oof_macro']['f1'])}。目标 CHASE（受试者 n=14）上物理角度 `s_θ={chst['s_theta']:.4f}` 使 mspec F1 从原生 {f4(chst['macro_mspec']['s1']['f1'])} 升至 {f4(chst['macro_mspec']['s_theta']['f1'])}（Δ={sg(chst['tests_mspec']['f1:sth_vs_s1']['mean_diff'])}, p_holm={ps(chst['tests_mspec']['f1:sth_vs_s1']['p_holm'])}），并显著优于纯 FOV 直径缩放 `s_fov={chst['s_fov']:.4f}`（Δ={sg(chst['tests_mspec']['f1:sth_vs_sfov']['mean_diff'])}, p_holm={ps(chst['tests_mspec']['f1:sth_vs_sfov']['p_holm'])}）。")
    L.append(f"  - 总判 `PARTIAL_OR_FAIL` 仅因 12 点网格 mspec F1 峰值落在下边界 `s*={chst['grid_star_s']:.2f}` 超出 `s_θ` 容差（±{chst['c2_tol']:.4f}），而 `s*` 与 `s_θ` 处 F1 差仅 0.0118（宽平台）。结论：**“物理角度标定优于原生与纯几何 FOV 缩放”在换源域后仍高度成立，但精确最优缩放位置会受源域小样本/标注风格先验影响而产生一定偏移**。")
    L.append("- **模块 A 增强（M2）严格时间盒结果（fold 0 探路 → 单候选 5 折 → Step 4 门槛判定）**")
    L.append(f"  - fold 0 探路筛选分 S（CHASE `k=k_phys` 的受试者均值 `(F1_ms+clD_ms)/2`）：`x12` = {pr['candidates']['x12']['selection_score_S_kphys_chase_subj_ms']:.5f}，`x123` = {pr['candidates']['x123']['selection_score_S_kphys_chase_subj_ms']:.5f} → 入选 **`{pr['winner_arch_tag']}`**（第 0 折复用探路权重未重训，补训 1–4 折）。落选 `x123` 指标已全部如实报告（报告 10 §5.1）。")
    L.append("  - M2（x12 双层条件化）跨域路线 II（测试原图不缩放）核心 mspec 结果：")
    for t in ("STARE", "CHASEDB1"):
        d = m2["datasets"][t]
        tf = d["tests_routeII_mspec"]
        L.append(f"    - {t}：`M2-T2 (k=k_phys)` ms F1={f4(d['macro_mspec']['M2-T2']['f1'])}、ms clD={f4(d['macro_mspec']['M2-T2']['cl_dice'])}；C-A(T2−T1) F1 Δ={sg(tf['f1:M2-C-A: T2-T1']['mean_diff'])}（p_holm={ps(tf['f1:M2-C-A: T2-T1']['p_holm'])}）、clD Δ={sg(tf['cl_dice:M2-C-A: T2-T1']['mean_diff'])}（p_holm={ps(tf['cl_dice:M2-C-A: T2-T1']['p_holm'])}）；优于同增广 B1（C-B1 clD p_holm={ps(tf['cl_dice:M2-C-B1: T2-B1']['p_holm'])}）且显著优于单层 M1（`M2-C-M1` F1 p_holm={ps(tf['f1:M2-C-M1: T2-M1T2']['p_holm'])}）。")
    L.append(f"  - 域内 OOF：M2 mspec F1 相对 L0 差 {sg(m2['upgrade_gates']['oof_mspec_f1_diff_vs_L0'])}（p={ps(m2['in_domain_oof']['vs_L0']['mspec_f1']['p'])}，非劣界内）且优于 B1（{sg(m2['upgrade_gates']['oof_mspec_f1_diff_vs_B1'])}，p={ps(m2['in_domain_oof']['vs_B1']['mspec_f1']['p'])}）；如实记录 M2 mspec clD 相对 L0 低 {sg(m2['in_domain_oof']['vs_L0']['mspec_cl_dice']['mean_diff'])}（p={ps(m2['in_domain_oof']['vs_L0']['mspec_cl_dice']['p'])}）。")
    L.append(f"  - **预注册 `M2_VERDICT = {m2['M2_VERDICT']}`** → 按 §5 机械规则确定 HRF 盲测内部频域模块 **M_star = M2(x12)**。但需如实指出：在路线 II（完全不缩放测试图）下，M2 的 CHASE 绝对 ms F1（{f4(m2['datasets']['CHASEDB1']['macro_mspec']['M2-T2']['f1'])}）仍低于外置物理缩放 B3（{f4(m2['datasets']['CHASEDB1']['macro_mspec']['B3-P2_s_theta']['f1'])}）。")
    L.append("- **执行审计记录（方案 B 过程偏差，均已留痕，未影响预注册判据）**：")
    L.append("  1. 预注册④文字括号中把 DRIVE 官方测试 ID 号段误写为 `21`–`40`（实际开发池为 `21`–`40`、官方测试为 `01`–`20`）；脚本代码统一使用 `index.official_test_ids` 动态选取（即 `01`–`20`），执行完全正确。")
    L.append("  2. 补充②初版 `FOURIER-LP` 掩码用了全谱宽 `fftfreq` 与 `rfft2` 半谱不匹配，在首次计算 `FOURIER-LP` 指标前的数组广播阶段即报错退出（未算任何模糊对照指标）；改 `rfftfreq` 后重跑全部补充①②。")
    L.append("  3. 服务器探路筛选脚本 `planb_m2_probe_eval.py` 曾有两处字典键名笔误（`sc['ms']`→`sc['mspec']`；候选字典误用 `arch` 标签作键导致按 `tag` 读取 KeyError），均在 Stage B 训练前的**零训练评测阶段**失败退出，由监控脚本捕获并写入失败标记；已完成训练的 STARE 5 折与 M2 探路 fold 0 **未做任何重训**，修复键名并用本地模拟测试验证后从 Stage B 断点续跑完成，旧失败 JSON 已归档在服务器 `runs/planb/audit_failures/`。")
    L.append("")
    L.append(END)

    block = "\n".join(L) + "\n\n"
    txt = TARGET.read_text(encoding="utf-8")
    if BEGIN in txt and END in txt:
        pre = txt.split(BEGIN)[0]
        post = txt.split(END)[1].lstrip("\n")
        txt = pre + block + post
    else:
        anchor = "\n## 2. 竞品核实"
        assert anchor in txt
        txt = txt.replace(anchor, "\n" + block + "## 2. 竞品核实", 1)
    TARGET.write_text(txt, encoding="utf-8")
    print("Inserted PLAN_B_PREBLIND_FACTS into 01_证据与核实记录.md")


if __name__ == "__main__":
    main()
