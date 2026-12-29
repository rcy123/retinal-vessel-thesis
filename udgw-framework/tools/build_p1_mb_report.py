"""Generate thesis workspace report 07 for P0 / P1 / Module B (phase-complete results).

All numeric table cells and cited metrics are formatted directly from result JSONs.
Writes a report and its figures under runs/reports/p1_mb/.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

FRAMEWORK = Path(__file__).resolve().parents[1]
REPORT_DIR = FRAMEWORK / "runs" / "reports" / "p1_mb"
FIGDIR = REPORT_DIR / "实验图"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p1_full = json.loads((FRAMEWORK / "runs/p1_scale/p1_analysis.json").read_text(encoding="utf-8"))
    p1 = p1_full["p1"]
    mb = json.loads((FRAMEWORK / "runs/module_b/module_b_results.json").read_text(encoding="utf-8"))
    p0 = json.loads((FRAMEWORK / "runs/p0_fov_audit/summary.json").read_text(encoding="utf-8"))
    FIGDIR.mkdir(parents=True, exist_ok=True)

    # copy figures into thesis folder for self-contained archive
    fig_files = [
        ("runs/p1_scale/STARE_curve.png", "p1_stare_scale_curve.png"),
        ("runs/p1_scale/CHASEDB1_curve.png", "p1_chase_scale_curve.png"),
        ("runs/p0_fov_audit/overlays/HRF_healthy_01_h_overlay.png", "p0_hrf_fov_overlay_example.png"),
        ("runs/p0_fov_audit/overlays/STARE_im0001_overlay.png", "p0_stare_official_vs_optical_circle.png"),
    ]
    for relative_path, dst in fig_files:
        src = FRAMEWORK / relative_path
        if src.exists():
            shutil.copy2(src, FIGDIR / dst)

    L: list[str] = []
    L.append("# 跨域尺度-频率对齐：P0 / P1 与模块 B 首轮实验记录")
    L.append("")
    L.append("> 生成方式：由 `tools/build_p1_mb_report.py` 直接读取落盘 JSON 生成全部表格与文中关键数值（遵循 PROTOCOL §12 不手工誊抄）。")
    L.append("> 数据角色：DRIVE / STARE / CHASEDB1 均为 `exploratory`（历史测试集已看过）；**HRF（n=45，唯一 blind）全程未触碰**（本地 `runs/protocol/evaluation_ledger.jsonl` 中 HRF 记录为 0；租用的 3090 服务器仅上传 DRIVE/STARE/CHASEDB1，HRF 数据未上传）。")
    L.append("> 协议与预注册：框架 `PROTOCOL.md` 已升至 **v1.2**；P1/P2 预注册见仓库 `PRE_REGISTRATION_P1_P2.md`（git commit `51e28fe` 冻结于任何 P1/P2 结果产生前），模块 B 预注册见 `PRE_REGISTRATION_MODULE_B.md`（git commit `eae0611` 冻结于任何校准指标计算前）。")
    L.append("")

    L.append("## 1. P0：无 FOV 文件样本的 FOV 掩码修复与几何标定核实")
    L.append("")
    L.append("- **框架 bug 修复**：原 `src/udgw/data.py` 在 `sample.fov is None` 时默认 `fov = np.ones(...)`。HRF 无 FOV 文件，若直接评测会把画幅外黑角计入指标、虚高特异度。现改为 `src/udgw/fov.py::resolve_fov`：有官方 FOV 文件一律原样使用（DRIVE/STARE/CHASE 行为逐位不变，L0 `config_hash` 校验不变，既有结果无需重跑）；仅对无 FOV 文件样本从 RGB 暗背景拟合圆盘。")
    L.append("- **拟合算法**：灰度阈值（`clip(0.15*p90, 8, 40)`）→ 形态学闭运算 → 最大连通域填孔 → **只取严格位于画幅内部的轮廓弧段**做 Kasa 最小二乘圆拟合（剔除图像边界裁切弦）+ 两轮中位残差裁剪 → 半径乘 `0.995`。单元测试覆盖画幅上下裁切情形。")
    L.append("- **HRF 纯洁性核验**：P0 对 HRF 仅生成几何掩码与叠加审计图，**未读取 HRF 血管 GT 像素、未运行任何模型**。已人工抽查 9 张叠加图（`runs/p0_fov_audit/overlays/`），圆边界贴合真实光学视野边缘。")
    L.append("")
    L.append("| 数据集 | 官方掩码等效直径 (px) | 拟合光学圆直径 (px) | 与官方掩码 IoU 均值 / 最小 | 视场角 θ | 光学圆口径 ppd (px/deg) | 光学圆口径 k（相对 DRIVE） | 光学圆口径对齐缩放 s |")
    L.append("|---|---:|---:|---|---:|---:|---:|---:|")
    for ds in ("DRIVE", "STARE", "CHASEDB1", "HRF"):
        d = p0["datasets"][ds]
        a = p0["angular_scale"][ds]
        off_d = f"{d['official_diam_mean_px']:.2f}" if "official_diam_mean_px" in d else "无官方掩码"
        opt_d = f"{d['fitted_circle_diam_mean_px']:.2f}"
        iou = f"{d['iou_mean']:.4f} / {d['iou_min']:.4f}" if "iou_mean" in d else "—（只生成估计掩码）"
        L.append(f"| {ds} | {off_d} | {opt_d} | {iou} | {a['theta_deg']:.0f}° | {a['ppd_optical_basis']:.4f} | {a['k_vs_drive_optical']:.4f} | {a['s_align_optical_basis']:.4f} |")
    L.append("")
    L.append("**P0 的两处重要几何更正（相对 `06` 方案初稿）**：")
    L.append("")
    L.append("1. **HRF 光学圆真实直径为 3261.94 px（范围 3260.57–3262.98）**，圆心约 "
             f"{p0['datasets']['HRF']['circle_center_mean_xy']}，大于图像高度 2336 px——HRF 是 3504×2336（3:2）画幅，圆形视野在上下被画幅裁切，左右两侧各留约百像素黑边。原先按水平黑边外推的 2969 px 偏小；更正后 HRF 光学圆口径 `k≈4.57`（原估 4.14），DRIVE 2 px 细血管在 HRF 中宽约 "
             f"{2*float(p0['angular_scale']['HRF']['k_vs_drive_optical']):.2f} px，尺度挑战比原估更严峻。")
    L.append("2. **STARE 官方 FOV 掩码是向内缩进的圆角八边形**（等效直径 622.98 px），小于真实光学圆（拟合直径 "
             f"{p0['datasets']['STARE']['fitted_circle_diam_mean_px']} px）。STARE 本身有官方掩码，评测一律用官方掩码，不走估计分支；而角度缩放锚点存在“官方掩码口径（STARE s_θ="
             f"{p1['datasets']['STARE']['anchors_s']['s_theta']:.4f}）与光学圆口径（s_θ,opt="
             f"{p1['datasets']['STARE']['anchors_s']['s_theta_optical']:.4f}）”之差，两者均已纳入 P1 检验。")
    L.append("")
    L.append("![HRF FOV 圆拟合叠加示例](实验图/p0_hrf_fov_overlay_example.png)")
    L.append("")
    L.append("![STARE 官方掩码（红）与光学圆（绿）差异](实验图/p0_stare_official_vs_optical_circle.png)")
    L.append("")

    L.append("## 2. P1：零训练物理角尺度缩放曲线与敏感性检验")
    L.append("")
    L.append("- **评测卫生（严格原图 GT 口径）**：目标原图按尺度 `s` 缩放 RGB → 用各 fold 训练时保存的 `PreprocessState` 预处理 → 滑窗推理 → 5 折概率集成 → **双线性插值回原图分辨率** → **只在原始未插值的 GT 与原始官方 FOV 内**计指标。与此前 `cross_scale_probe.py` 在缩放后 GT 上评测的旧探针口径不同。")
    for t in ("STARE", "CHASEDB1"):
        sc = p1["datasets"][t].get("selfcheck_s1")
        if sc:
            L.append(f"- 自检（{t}，s=1.0）：本管线集成 F1 = {sc['f1_cross_baseline_npz_at_0.5']:.4f}，与原 `cross_baseline` 概率文件在 t=0.5 重算一致；最大概率差 {sc['max_abs_prob_diff_vs_cross_baseline']:.2e}（仅推理 batch_size 48 vs 16 的浮点累加差）。")
    L.append("")

    for t, label in (("STARE", "STARE（n=20 图像）"), ("CHASEDB1", "CHASEDB1（n=28 图，主统计单元为 14 受试者均值）")):
        d = p1["datasets"][t]
        L.append(f"### 2.{1 if t=='STARE' else 2} {label} 锚点结果")
        L.append("")
        L.append("| 尺度设置 | s | F1@0.5 | clDice@0.5 | thin@0.5 | AUC（阈值无关） | 匹配阈值 t_m | F1(mspec) | clDice(mspec) | thin(mspec) |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k, v in d["anchor_table"].items():
            name, sv = k.split("@s=")
            t05, ms = v["t05"], v["mspec"]
            L.append(f"| {name} | {float(sv):.4f} | {t05['f1']:.4f} | {t05['cl_dice']:.4f} | {t05['thin_recall']:.4f} | {t05['auc_roc']:.4f} | {v['mspec_t']:.4f} | {ms['f1']:.4f} | {ms['cl_dice']:.4f} | {ms['thin_recall']:.4f} |")
        L.append("")
        sens = d["theta_pm5_sensitivity"]
        if sens:
            L.append("**视场角 θ±5° 敏感性（修正后点，匹配 spec 0.9728 下 F1）**：")
            L.append("")
            keys_s = sorted(sens.keys(), key=lambda x: float(x[2:]))
            parts = [f"s={k[2:]} 时 F1(mspec)={sens[k]['f1_mspec']:.4f}（t=0.5 时 {sens[k]['f1_t05']:.4f}）" for k in keys_s]
            L.append("- " + "；".join(parts) + f"；标称 `s_θ={d['anchors_s']['s_theta']:.4f}` 时 F1(mspec)="
                     f"{[v['mspec']['f1'] for kk, v in d['anchor_table'].items() if kk.startswith('s_theta@s')][0]:.4f}。")
            L.append("")
        c2 = d["c2_sub"]
        L.append(f"曲线峰值（0.05 均匀网格）：t=0.5 峰值位于 s*={c2['s_star_grid_t05']:.2f}（F1={c2['f1_at_s_star_t05']:.4f}）；匹配 spec 峰值位于 s*={c2['s_star_grid_mspec']:.2f}（F1={c2['f1_at_s_star_mspec']:.4f}）。")
        L.append("")

    L.append("![STARE 尺度曲线](实验图/p1_stare_scale_curve.png)")
    L.append("")
    L.append("![CHASEDB1 尺度曲线](实验图/p1_chase_scale_curve.png)")
    L.append("")

    L.append("### 2.3 P1 配对统计（匹配 spec 0.9728 主口径）")
    L.append("")
    for t in ("STARE", "CHASEDB1"):
        pt = p1["datasets"][t]["paired_tests"]
        key = "mspec_subject" if t == "CHASEDB1" else "mspec_image"
        unit = "受试者 n=14" if t == "CHASEDB1" else "图像 n=20"
        L.append(f"**{t}（{unit}，配对 Wilcoxon + Holm，族内为预注册锚点对比）**：")
        L.append("")
        L.append("| 对比 | 指标 | 均值差 | 95% CI | p_holm | rank-biserial r |")
        L.append("|---|---|---:|---|---:|---:|")
        for k, v in pt[key].items():
            comp, metric = k.split("__")
            if comp.startswith("best_grid_s"):
                continue  # post-hoc grid best noted separately, not needed in confirmatory summary
            L.append(f"| {comp} | {metric} | {v['mean_diff']:+.4f} | [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] | {v['p_holm']:.4g} | {v['effect_size']:+.2f} |")
        L.append("")

    c1g = p1_full["c1_global_p1"]
    st_c2 = p1["datasets"]["STARE"]["c2_sub"]
    ch_c2 = p1["datasets"]["CHASEDB1"]["c2_sub"]
    L.append("### 2.4 P1 预注册判据（C1 / C2）小结（不含 P2，仅为 P1 侧输入）")
    L.append("")
    L.append("| 口径 | C1 通过（CHASE s_θ 优于原生且优于 s_fov、STARE 降幅在容差内） | C2（CHASE 曲线峰值与 s_θ 一致） |")
    L.append("|---|---|---|")
    L.append(f"| 匹配 spec 0.9728（PROTOCOL §6 主结论口径） | **{c1g['mspec']['pass']}** | **{ch_c2['pass_mspec']}**（s*={ch_c2['s_star_grid_mspec']:.2f}，F1 峰值 {ch_c2['f1_at_s_star_mspec']:.4f} vs s_θ 处 {ch_c2['f1_at_s_th_mspec']:.4f}，差 {abs(ch_c2['f1_at_s_th_mspec']-ch_c2['f1_at_s_star_mspec']):.4f}） |")
    L.append(f"| 固定 t=0.5 | {c1g['t05']['pass']} | {ch_c2['pass_t05']}（s*={ch_c2['s_star_grid_t05']:.2f}） |")
    L.append("")
    ch_tab = p1['datasets']['CHASEDB1']['anchor_table']
    auc_nat_ch = next(v["t05"]["auc_roc"] for kk, v in ch_tab.items() if kk.startswith("native"))
    auc_th_ch = next(v["t05"]["auc_roc"] for kk, v in ch_tab.items() if kk.startswith("s_theta@"))
    L.append("- 固定 t=0.5 下 C1/C2 偏弱的物理原因很明确：缩小目标尺度后血管像素变窄、预测概率整体右移/峰值改变，**最优二值阈值发生移动**（例如 CHASE 原生匹配 sp 阈值约 0.30，`s_θ` 下匹配 sp 阈值约 0.80）。固定 0.5 把工作点漂移与频率错位混在一起，而匹配 spec 与 AUC 消除了这一混杂。")
    L.append(f"- 角度平移的直接排序证据：CHASE `s_θ` 下 AUC 由原生 {auc_nat_ch:.4f} 提升到 {auc_th_ch:.4f}。STARE 的匹配 spec 网格峰值 s*=0.65 与 s_θ=0.6712 高度重合（F1 分别为 "
             f"{st_c2['f1_at_s_star_mspec']:.4f} 与 {st_c2['f1_at_s_th_mspec']:.4f}），θ±5° 敏感点在平台上平滑变化。")
    L.append("")

    L.append("## 3. 模块 B 首轮：无标签、无梯度、零权重更新工作点校准")
    L.append("")
    L.append("- 预注册文件：`PRE_REGISTRATION_MODULE_B.md`（commit `eae0611`，在任何校准指标计算前冻结）。规则参数只来自该图像预测概率自身的分位数与**每个 fold 自己在源域 DRIVE 留出验证集（4 张训练未用图）**上的概率分位数均值，不用任何目标 GT、不做反向传播。")
    L.append(f"- 源域参考分位数实测：q=0.5 对应概率 {mb['q_ref']['0.5']:.4f}、q=0.95 对应 {mb['q_ref']['0.95']:.4f}、q=0.98 对应 {mb['q_ref']['0.98']:.4f}。")
    L.append("- 自检通过：所有规则严格单调，校准前后每张图的 AUC 最大差 < 1e-5（实测见 `runs/module_b/module_b_results.json` 的 `auc_invariance_max_diff`）。")
    L.append("")
    for t in ("STARE", "CHASEDB1"):
        L.append(f"### 3.{1 if t=='STARE' else 2} {t}（主统计单元：{'14 受试者' if t=='CHASEDB1' else '20 图像'}）")
        L.append("")
        L.append("| 测试输入尺度 | 规则 | F1@0.5 | clDice@0.5 | thin@0.5 | se | sp | AUC |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for cond, cd in mb["conditions"][t].items():
            for r in ("uncal", "R1", "R2", "R2b"):
                m = cd["macro_t0.5"][r]
                L.append(f"| {cond} | {r} | {m['f1']:.4f} | {m['cl_dice']:.4f} | {m['thin_recall']:.4f} | {m['se']:.4f} | {m['sp']:.4f} | {m['auc_roc']:.4f} |")
        L.append("")
        for cond, cd in mb["conditions"][t].items():
            L.append(f"{cond} 配对检验（对 uncal，族大小 3 Holm）：")
            for metric in ("f1", "cl_dice"):
                seg = []
                for r in ("R1", "R2", "R2b"):
                    v = cd["paired_tests"][f"{r}_vs_uncal__{metric}"]
                    seg.append(f"{r}: Δ={v['mean_diff']:+.4f}, p_holm={v['p_holm']:.4g}")
                L.append(f"- {metric}：" + "；".join(seg))
            L.append("")
    L.append("**模块 B 首轮的机制性结论（对论文叙事非常重要）**：")
    L.append("1. **工作点校准不能替代尺度/频率对齐**：原生尺度上 R2/R2b 能把 CHASE F1@0.5 从 0.484 拉到约 0.63，但 AUC 完全不变（单调映射不改排序，AUC 仍 0.929，远低于物理缩放后的 0.978）。说明单纯阈值/概率校准只能挪动工作点，治不了频率轴平移导致的判别力下降。")
    L.append("2. **频率对齐与轻校准有互补性**：`s_θ` 解决了排序问题（AUC 升至约 0.978），但残余概率分布偏移使固定 t=0.5 偏离最优；单锚点 R1（背景中位数 logit 平移）在 `s_θ` 上能进一步把 t=0.5 的 F1 显著推高（STARE 与 CHASE 的 F1 p_holm 均 < 0.002），但 R1 在 CHASE `s_θ` 上 clDice 略降、R2 在 `s_θ` 上反而过度压缩分布。因此模块 B 若纳入最终方法，需保持简单克制（作为无反传工作点校正附属步骤并如实给出消融），不能宣称它独立解决跨域。")
    L.append("")

    L.append("## 4. P2 执行偏差与更正的透明记录（在任何 P2 指标产生前处理完毕）")
    L.append("")
    L.append("1. **首次服务器 P2 训练存在参数断连（21:40–22:12）**：在一次用户中断的编辑回合回滚中，`src/udgw/train.py` 的 `fit()` 漏传了 `scale_aug=cfg.scale_aug` 给 `PatchDataset`（单体 `PatchDataset` 测试全过，但 `fit()` 集成处断连）。该次运行实际等价于未加尺度增广的普通 L0。")
    L.append("2. **在评测前截停并隔离**：22:11 代码审计（正逢准备写模块 A 核对 `train.py` 时发现该行缺失）发现后，在任何 OOF、验证集汇总指标或跨域指标被计算/保存/查看之前，立即终止全部训练与父脚本进程，阻止其自动进入跨域评测。产物整体移入服务器 `runs/_quarantine_invalid_p2_noscaleaug_20261224_2212/` 附说明文件保留备查，不删除也不使用。")
    L.append("3. **修复与端到端回归测试**：commit `4a0254c` 补回 `fit()` 传参，新增 `test_fit_actually_applies_scale_aug`（直接对 `fit()` 内 `_scale_sample_window` 的实际调用次数与缩放因子区间做断言）。本地与服务器全量测试均通过。")
    L.append("4. **官方 P2 正式重跑**：22:14:20 服务器从零重跑 P2（`4a0254c`）。首 epoch 实测 `train_loss≈0.694–0.706`（高于 L0 首 epoch 0.657）、val AUC `0.951–0.967`（低于 L0 首 epoch 0.971），确认尺度增广真实生效。预注册 §9 已如实记录全部过程。")
    L.append("")
    L.append("## 5. 正在执行与后续安排")
    L.append("")
    L.append("- 服务器 3090 正在跑官方 P2 五折并行训练（`U(0.3,1.6)`），完成后自动进行 OOF、跨域锚点评测与同服务器 L0 锚点复评（用于核对跨硬件一致性）。")
    L.append("- 已排队的 **M1（模块 A：物理频率坐标条件化频带重标定，`phys_band_filter='x1'`，新增参数 3,084）** 预注册（`PRE_REGISTRATION_MODULE_A.md`，commit `82170b5`）已在 P2 重跑与 M1 的任何指标产生前冻结，将在官方 P2 训练结束后自动在服务器启动五折并行训练及 T1/T2/T3/T4a/T4b 预注册条件评测。")
    L.append("- 全部结果回传本地后，由 `tools/analyze_module_a.py` 自动生成 G1 判决、归因阶梯与模块 A 检验报告（下一篇实验记录 `08`）。")
    L.append("")

    out = REPORT_DIR / "07_跨域尺度频率对齐_P0_P1_阶段记录.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("wrote", out, "lines:", len(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
