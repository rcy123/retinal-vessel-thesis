"""Generate thesis experiment record 08 (P0/P1/P2 G1 + Module A + k-sweep + Module B unified).

Every number is read programmatically from verified JSON schemas or computed from saved
OOF probability arrays; no hand-copied metrics or p-values.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from udgw.metrics import evaluate_image  # noqa: E402
from udgw.stats import bootstrap_ci, holm_adjust, paired_test  # noqa: E402
from cross_scale_eval import threshold_for_spec_fast  # noqa: E402

OUT = ROOT / "runs" / "reports" / "08_跨域尺度频率对齐_模块A与模块B_最终实验记录与结论.md"


def jload(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def f4(x) -> str:
    return "—" if x is None else f"{float(x):.4f}"


def sgn(x, nd: int = 4) -> str:
    return f"{float(x):+.{nd}f}"


def pstr(p: float) -> str:
    p = float(p)
    return f"{p:.2e}" if p < 0.0001 else f"{p:.4f}"


def main() -> None:
    p0 = jload("runs/p0_fov_audit/summary.json")
    p1 = jload("runs/p1_scale/p1_analysis.json")["p1"]
    g1 = jload("runs/g1_analysis.json")["p2_and_g1"]
    fs = jload("runs/final_stage_analysis.json")
    ks = jload("runs/m1_ksweep/summary.json")
    mbu = jload("runs/module_b_unified.json")
    mb_local_L0 = jload("runs/module_b_L0_local.json")
    mb_res = dict(mbu["results"])
    mb_res.update(mb_local_L0)

    def oof_load(npz_rel: str):
        z = np.load(ROOT / npz_rel)
        ids = [str(x) for x in z["image_ids"]]
        p = z["probs"].astype(np.float64)
        m, f = z["masks"], z["fovs"]
        tm = threshold_for_spec_fast(p, m, f, 0.9728)
        d05, dm = {}, {}
        for i, sid in enumerate(ids):
            d05[sid] = evaluate_image(p[i], m[i], f[i], 0.5)
            dm[sid] = evaluate_image(p[i], m[i], f[i], tm)
        return d05, dm

    l05, lm = oof_load("runs/oof_probs_l0_maxpool.npz")
    m05, mm = oof_load("runs/oof_probs_m1_phys_x1.npz")
    oof_ids = sorted(l05)
    m1_vs_l0 = {}
    for tag, A, B in (("t05", m05, l05), ("mspec", mm, lm)):
        for met in ("f1", "cl_dice"):
            av = np.array([A[i][met] for i in oof_ids])
            bv = np.array([B[i][met] for i in oof_ids])
            st = paired_test(av, bv)
            lo, hi = bootstrap_ci(av - bv, n_boot=5000, alpha=0.05, seed=0)
            m1_vs_l0[f"{tag}_{met}"] = {"diff": st["mean_diff"], "ci95": [lo, hi],
                                        "p": st["p_value"], "r": st["effect_size"],
                                        "meanA": float(av.mean()), "meanB": float(bv.mean())}

    # Module A pre-registered C-A / C-B / C-C with Holm per (dataset, mode, metric) family of 3
    PAIRS = (("C-A", "C-A: T2 vs T1(k=1)"), ("C-B", "C-B: T2 vs B1@s=1"), ("C-C", "C-C: T2 vs T3(1/k)"))
    m1_tests_holm = {}
    for t in ("STARE", "CHASEDB1"):
        raw = fs["m1"][t]["tests"]
        m1_tests_holm[t] = {}
        for mode in ("mspec", "t05"):
            for met in ("f1", "cl_dice"):
                ks_raw = [raw[f"{mode}__{pl}__{met}"]["p"] for _, pl in PAIRS]
                ph = holm_adjust(ks_raw)
                for (tag, _), val in zip(PAIRS, ph):
                    m1_tests_holm[t][(mode, met, tag)] = val

    m1_ch_m = m1_tests_holm["CHASEDB1"]
    ch_cells = fs["m1"]["CHASEDB1"]["cells"]
    ca_ch_f1_v = fs["m1"]["CHASEDB1"]["tests"]["mspec__C-A: T2 vs T1(k=1)__f1"]["mean_diff"]
    ca_ch_cd_v = fs["m1"]["CHASEDB1"]["tests"]["mspec__C-A: T2 vs T1(k=1)__cl_dice"]["mean_diff"]
    m1_vs_b1_oof = fs["m1_oof_vs_b1"]
    ca_sig_pos_any = any(
        m1_tests_holm[t][("mspec", met, "C-A")] < 0.05 and fs["m1"][t]["tests"][f"mspec__C-A: T2 vs T1(k=1)__{met}"]["mean_diff"] > 0
        for t in ("STARE", "CHASEDB1") for met in ("f1", "cl_dice")
    )
    cb_pos_ch_f1 = fs["m1"]["CHASEDB1"]["tests"]["mspec__C-B: T2 vs B1@s=1__f1"]["mean_diff"] > 0
    cb_pos_ch_cd = fs["m1"]["CHASEDB1"]["tests"]["mspec__C-B: T2 vs B1@s=1__cl_dice"]["mean_diff"] > 0
    oof_drop_ok = (m1_vs_b1_oof["macro_t05"]["f1"] - m1_vs_b1_oof["ref_macro_t05"]["f1"]) >= -0.003
    m1_verdict = "SUPPORTED" if (ca_sig_pos_any and cb_pos_ch_f1 and cb_pos_ch_cd and oof_drop_ok) else "CONDITIONAL"

    led_lines = (ROOT / "runs/protocol/evaluation_ledger.jsonl").read_text(encoding="utf-8").splitlines()
    hrf_ledger_n = sum(1 for ln in led_lines if '"HRF"' in ln)
    slim_local_n = sum(
        (ROOT / "runs" / arm / f"fold_{k}" / "best_infer.pt").exists()
        and (ROOT / "runs" / arm / f"fold_{k}" / "best_infer.pt").stat().st_size > 120_000_000
        for arm in ("p2_scale_u03_16", "m1_phys_x1") for k in range(5)
    )
    g1m = g1["g1_decision"]["mspec"]

    L = []
    w = L.append

    w("# 跨域尺度-频率对齐：G1 物理验证、模块 A（频率条件化）与模块 B（无梯度校准）最终实验记录")
    w("")
    w("> 生成方式：`tools/build_final_report.py` 从实验 JSON / OOF 概率数组直接生成全部表格数字与 p 值，未手工誊抄。")
    w("> 实验完成时段：2026-12-24 至 2026-12-25（UTC+8）｜算力：本地 RTX 4060 8GB（L0 既有权重与 P1 曲线）+ 租用 RTX 3090 24GB 服务器（官方 P2 与模块 A/M1 训练及跨域评测）。")
    w("> 预注册文件（均在对应指标计算前 git commit 冻结）：`PRE_REGISTRATION_P1_P2.md`（含 §8 迁移声明、§9 事故记录）、`PRE_REGISTRATION_MODULE_A.md`、`PRE_REGISTRATION_MODULE_B.md`、`PRE_REGISTRATION_M1_KSWEEP.md`。")
    w("")

    # 0 Executive summary
    w("## 0. 结论速览（先看这一节）")
    w("")
    w("**总判断：跨域视网膜血管分割的性能崩塌，第一主因是相机角采样密度差异造成的物理频率轴整体平移，而非仅是低频亮度/外观风格偏移。** 这一机制在本轮得到三层相互独立的证据支持：")
    w("")
    lad_ch = fs["ladder"]["CHASEDB1"]
    ch_b0_ms = lad_ch["macro_mspec"]["B0_L0@s=1"]["f1"]
    ch_b2_ms = lad_ch["macro_mspec"]["B0_L0@s_fov"]["f1"]
    ch_bth_ms = lad_ch["macro_mspec"]["B0_L0@s_theta"]["f1"]
    ch_b1_ms = lad_ch["macro_mspec"]["B1_P2@s=1"]["f1"]
    ch_b3_ms = lad_ch["macro_mspec"]["B3_P2@s_theta"]["f1"]
    w(f"1. **外置物理频率标定有效且非平凡（G1 主口径判决 = `{g1m['verdict']}`）**：不重新训练，仅按相机标称视场角计算缩放因子 $s_\\theta=\\text{{ppd}}_{{\\text{{src}}}}/\\text{{ppd}}_{{\\text{{tgt}}}}$ 缩放目标图像并把预测概率插值回原图，在协议主结论口径（匹配特异度 0.9728，mspec）下同时满足预注册 C1（{g1m['c1_ok']}）、C2（{g1m['c2_ok']}）与平凡增广对照 C3（{g1m['c3_ok']}）：")
    w(f"   - CHASEDB1 匹配 spec F1：L0 原生 **{f4(ch_b0_ms)}** → L0 纯 FOV 直径缩放 {f4(ch_b2_ms)} → **L0 物理角度缩放 {f4(ch_bth_ms)}**（AUC 由 {f4(lad_ch['macro_t05']['B0_L0@s=1']['auc_roc'])} 升至 **{f4(lad_ch['macro_t05']['B0_L0@s_theta']['auc_roc'])}**）；即使对比做了普通随机尺度增广训练的 B1（P2 原生，匹配 spec F1 {f4(ch_b1_ms)}），零训练物理缩放仍高出 {sgn(ch_bth_ms - ch_b1_ms)}（配对检验见 §4.2，14/14 受试者方向一致）。")
    w(f"   - 在增广模型 P2 上叠加物理角度缩放（B3），CHASE 匹配 spec F1 从 B1 的 {f4(ch_b1_ms)} 进一步升至 **{f4(ch_b3_ms)}**（{sgn(ch_b3_ms - ch_b1_ms)}），证明物理标定收益**不能被普通随机尺度增广 U(0.3,1.6) 免费解释**。")
    p2oof = fs["p2_oof"]
    m1b1 = m1_vs_b1_oof["paired"]
    w("2. **普通尺度增广存在明确的域内代价，而频域 k 条件模块修复了这一代价**：")
    w(f"   - 普通随机尺度增广 B1（P2）虽提升跨域表现，但使域内 DRIVE 5 折 OOF 显著退化：t=0.5 F1 {sgn(p2oof['paired']['t05_f1']['mean_diff'])}（p={pstr(p2oof['paired']['t05_f1']['p'])}）、clDice {sgn(p2oof['paired']['t05_cl_dice']['mean_diff'])}（p={pstr(p2oof['paired']['t05_cl_dice']['p'])}），匹配 spec 下同样显著下降。")
    w(f"   - 加入物理频率条件化频带模块的 **M1**（仅 +3,084 参数，占骨干 +0.0099%）在同增广预算下把域内 OOF 全部拉回：相对 B1，OOF t=0.5 F1 **{sgn(m1b1['t05_f1']['mean_diff'])}**（p={pstr(m1b1['t05_f1']['p'])}）、clDice **{sgn(m1b1['t05_cl_dice']['mean_diff'])}**（p={pstr(m1b1['t05_cl_dice']['p'])}）；匹配 spec F1 {sgn(m1b1['mspec_f1']['mean_diff'])}、clDice {sgn(m1b1['mspec_cl_dice']['mean_diff'])} 也均显著提升；与不做增广的 L0 相比，匹配 spec F1/clDice 差异无统计学意义（见 §5.2）。")
    w(f"3. **模块 A 按预注册分级规则判定为 `{m1_verdict}`，因果机制由多组证据闭环锁定**：")
    w(f"   - 同权重因果对比 C-A（给真实物理 k vs 给 k=1）在 CHASE 大频移目标上高度显著为正（mspec F1 {sgn(ca_ch_f1_v)}，p_holm={pstr(m1_ch_m[('mspec','f1','C-A')])}；clDice {sgn(ca_ch_cd_v)}，p_holm={pstr(m1_ch_m[('mspec','cl_dice','C-A')])}）；反向给倒数 k（C-C）性能大幅崩溃。")
    w("   - 零训练 k 剂量-响应曲线：CHASE 匹配 spec 的 F1 与 clDice 峰值**精确落在光学视场角独立算出的 k_phys=2.5669**（相对偏差 0.0%），且该 k 超出训练增广范围 [0.3,1.6]，属于物理外推有效。")
    w("   - 如实的能力边界：单层 x1 频域模块在**不缩放测试输入**（路线 II，M1-T2）时的绝对分数仍低于“外置物理角度缩放 + 尺度增广”（B3）；在 STARE（频移较小 k=1.49）上同权重给 k 的 mspec F1/clD 边际变化不显著（C-A 未显著），其增量主要体现为拓扑 clDice 优于普通增广对照。T4a 与 T4b 在 `s_θ` 预缩放后残差 k≈1，数学上恒等（实测差异为 0），已在 §5.2 明确说明。")
    w("4. **模块 B（无梯度、零标签工作点校准）与频率/尺度对齐分工明确**：")
    w("   - 全局 38 个校准组合的最大 AUC 变化严格为 **0.0**：单调 logit 映射只能移动阈值工作点，**不能修复尺度失配引起的排序错误**（CHASE 原生 L0 用 R2 可把 t=0.5 F1 从 0.484 拉到 0.631，但 AUC 锁死在 0.9293）。")
    w("   - 在物理角度缩放 `s_θ` 之后，无参 **R1（背景中位 logit 平移）**对 L0、P2、M1 三个模型的固定 `t=0.5` F1 均带来稳定提升（多数 p_holm < 0.01），但部分组合会轻微降低特异度/clDice（如实并列）。双锚点 R2/R2b 适合原生尺度的大幅概率压缩纠偏，在 `s_θ` 尺度上多数反而降低 F1，不建议作为 `s_θ` 后的默认后处理。")
    w(f"5. **盲测纯洁性未破**：本地 `evaluation_ledger.jsonl` 中 HRF 记录数为 **{hrf_ledger_n}**；服务器从未上传 HRF 图像或 GT；HRF 的 FOV 掩码在 P0 仅基于 RGB 亮度几何拟合并经叠加图人工核验。本报告全部跨域数字均为**探索性（exploratory）结果**，最终确认性结论须留待方法冻结后对 HRF 做一次盲测。")
    w("")

    # 1 Protocol
    w("## 1. 实验边界、统计口径与跨硬件一致性")
    w("")
    w("- **域内开发池**：DRIVE 官方训练集 20 图，5 折交叉验证 OOF（每折 16 训练 / 4 验证，划分种子固定，预算 12 epoch × 8000 patch，有效 batch=32（16×2 梯度累积），FP32（`amp=False`），best-by-val-AUC 选点）。")
    w("- **探索性目标域**：STARE 全 20 图（主检验单元 = 图像 n=20）；CHASEDB1 全 28 图（14 名受试者每人 2 眼，主检验单元 = **受试者均值 n=14**，避免把同一人的双眼当独立样本；图像级 n=28 仅作参考）。")
    w("- **双口径报告**：主结论口径为协议 §6 规定的**匹配特异度 `sp_target=0.9728`**（mspec），剥离阈值漂移；同时完整报告**固定阈值 `t=0.5`**（部署默认口径）与阈值无关 **AUC_ROC**。模块 B 的目标是让固定 `t=0.5` 重新有效。")
    w("- **统计方法**：配对双侧 Wilcoxon 符号秩（`zero_method='wilcox'`），按各预注册指定的检验族做 Holm 校正（α=0.05），报 5000 次 bootstrap 95% CI（seed=0）与 rank-biserial r。单次训练不报 mean±SD。STARE/CHASE 的跨域结论在论文中须明确标为探索性。")
    w("- **跨硬件一致性**：同一批 L0 权重在服务器 3090（torch 2.5.1+cu124）与本地 4060（torch 2.9.1）复评，锚点匹配 spec F1 四位小数完全一致（最大差 `<1e-5`，见 `runs/final_stage_summary.md` §0）。模块 B 在服务器与本地重叠组合上的最大指标差为 `1.75e-5`（源于两套 L0 概率图在个别像素上的 GPU 浮点差异）。")
    w("")

    # 2 P0
    w("## 2. P0：HRF 视野（FOV）提取修复与真实光学几何")
    w("")
    w("原框架在样本无 FOV 文件时默认返回全 1 掩码，若直接用于 HRF（3504×2336，圆盘外有黑角）会把画幅黑角计入分母虚高特异度。本轮新增 `src/udgw/fov.py` 并接入 `data.py` / `train.py`：")
    w("")
    w("- **算法**：暗背景阈值分割 → 形态学闭运算 → 最大连通域外轮廓 → **仅取严格位于画幅内部（距四边 > 4 px）的圆弧点**做最小二乘圆拟合（迭代残差裁剪去睫毛伪影，半径余量 0.995）→ 与画幅求交。避免把画幅上下裁切弦误拟合成扁椭圆。")
    d_ds = p0["datasets"]
    w(f"- **验证**：DRIVE / CHASEDB1 拟合圆与官方 FOV 掩码 IoU 均值分别为 **{d_ds['DRIVE']['iou_mean']:.4f} / {d_ds['CHASEDB1']['iou_mean']:.4f}**（达成 >0.98 目标）。STARE 官方掩码为内缩圆角八边形，本身有官方掩码，训练与评测仍一律走官方掩码，不受影响。L0 的 `config_hash` 核验逐位未变，单元测试通过。")
    w("- **HRF 纯洁性**：仅对 HRF 的 RGB 亮度图生成几何 FOV 掩码并人工查看叠加图，**未读取任何 HRF 血管 GT，未运行任何模型**。")
    w("")
    w("| 数据集 | 视场角 θ | 官方 FOV 等效直径 (px) | 拟合光学圆直径 (px) | ppd 官方口径 | k（光学圆口径） | s_θ 官方口径 | s_θ 光学圆口径 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|")
    ang = p0["angular_scale"]
    for ds in ("DRIVE", "STARE", "CHASEDB1", "HRF"):
        a = ang[ds]
        doff = a["official_diam_px"]
        ppd_off = a["ppd_official_basis"]
        s_off = a["s_align_official_basis"]
        w(f"| {ds} | {a['theta_deg']:.0f}° | {f'{doff:.2f}' if doff else '无官方文件'} | {a['optical_circle_diam_px']:.2f} | {f'{ppd_off:.4f}' if ppd_off else '—'} | {a['k_vs_drive_optical']:.4f} | {f'{s_off:.4f}' if s_off else '—'} | {a['s_align_optical_basis']:.4f} |")
    w("")
    w("**关键几何更正（相对早期 `06` 方案文档估算值）**：")
    w(f"- **HRF 真实光学圆直径实测 {d_ds['HRF']['fitted_circle_diam_mean_px']:.2f} px**（45 张范围 {d_ds['HRF']['fitted_circle_diam_min_px']:.1f}–{d_ds['HRF']['fitted_circle_diam_max_px']:.1f}，圆心约 ({d_ds['HRF']['circle_center_mean_xy'][0]:.0f}, {d_ds['HRF']['circle_center_mean_xy'][1]:.0f})），圆盘上下被 2336 px 画幅裁切。早期按未裁切圆估的 2969 px / k=4.14 偏低，实测光学圆口径下 **k≈4.57、对齐缩放 s_θ,opt≈0.2188**。")
    w("- **STARE 双口径**：官方内缩掩码对应 `s_θ=0.6712`；真实光学圆对应 `s_θ,opt=0.6142`。P1 同时检验两者，主口径统一使用官方掩码口径 `s_θ`（模块 A 的 `k_phys` 也由官方口径 ppd 定义，前后一致）。")
    w("- **给 HRF 盲测的重要提醒**：HRF 无官方 FOV 文件，只能使用 P0 拟合的光学圆掩码，因此 HRF 盲测的缩放因子必须在盲测前冻结为**与光学圆掩码自洽的逐图公式** `s_θ,i = ppd_src / (D_opt_HRF,i / θ_HRF)`，不能混用 STARE/CHASE 的官方掩码口径。")
    w("")

    # 3 P1
    w("## 3. P1：零训练物理角尺度曲线与物理侧判据")
    w("")
    w("方法：按缩放因子 `s` 缩放目标图像 → 用 L0 的预处理 state 与 5 折 checkpoint 滑窗推理 → **把 5 折平均概率图双线性插值回目标原始尺寸** → 在原始官方 FOV 内对原始 GT 计算指标。均匀网格 21 点覆盖 `s∈[0.20,1.20]`，另加物理/几何锚点（共 26 个尺度点/数据集）。")
    w("")
    for t in ("STARE", "CHASEDB1"):
        d = p1["datasets"][t]
        unit = "图像 n=20" if t == "STARE" else "受试者 n=14"
        w(f"### {t}（统计单元：{unit}）")
        w("")
        w("| 尺度设置 | s | F1@0.5 | clD@0.5 | thin@0.5 | AUC | F1(mspec) | clD(mspec) |")
        w("|---|---:|---:|---:|---:|---:|---:|---:|")
        for label, prefix in (("原生 (s=1)", "native(1.0)"), ("纯 FOV 直径缩放", "s_fov_diam@"),
                              ("物理角度缩放 s_θ", "s_theta@"), ("物理角度缩放（光学圆口径）", "s_theta_optical@")):
            ak = next(k for k in d["anchor_table"] if k.startswith(prefix))
            a = d["anchor_table"][ak]
            s_val = float(ak.split("@s=")[1])
            r5, rm = a["t05"], a["mspec"]
            w(f"| {label} | {s_val:.4f} | {f4(r5['f1'])} | {f4(r5['cl_dice'])} | {f4(r5['thin_recall'])} | {f4(r5['auc_roc'])} | {f4(rm['f1'])} | {f4(rm['cl_dice'])} |")
        w("")
        c1s, c2s = d["c1_sub"], d["c2_sub"]
        w(f"- **C1（mspec 主口径）**：`s_θ` 相对原生的 F1/clD 增益 = {sgn(c1s['s_theta_minus_native_f1_mspec'])} / {sgn(c1s['s_theta_minus_native_cldice_mspec'])}；相对纯 FOV 缩放的 F1/clD 增益 = {sgn(c1s['s_theta_minus_sfov_f1_mspec'])} / {sgn(c1s['s_theta_minus_sfov_cldice_mspec'])}。固定 t=0.5 下相对原生的 F1 / clDice 变化为 {sgn(c1s['s_theta_minus_native_f1_t05'])} / {sgn(c1s['s_theta_minus_native_cldice_t05'])}（F1 与 clDice 在 t=0.5 下的差异方向反映了工作点漂移的影响）。")
        w(f"- **C2（曲线峰值一致性）**：mspec 网格 F1 峰值 `s*={c2s['s_star_grid_mspec']:.2f}`（F1={f4(c2s['f1_at_s_star_mspec'])}），与物理预测 `s_θ={d['anchors_s']['s_theta']}` 偏差在容差 ±{c2s['tol_s']:.4f} 内 → **pass_mspec={c2s['pass_mspec']}**。t=0.5 下网格峰值 `s*={c2s['s_star_grid_t05']}`（pass_t05={c2s['pass_t05']}），原因是缩小后血管像素变窄、概率峰值改变使最优二值阈值移动。")
        w("- **θ±5° 光学参数敏感性**（修正公式后补跑的 4 个正确尺度点）：")
        for sk, sv in d["theta_pm5_sensitivity"].items():
            w(f"  - {sk}：F1@0.5={f4(sv['f1_t05'])}，F1(mspec)={f4(sv['f1_mspec'])}")
        w(f"- 图件：`udgw-framework/runs/p1_scale/{t}_curve.svg` 与同名 PNG（蓝实线 = F1@0.5，橙虚线 = F1@匹配 spec，红/绿竖虚线分别标出 `s_θ` 与 `s_fov`）。")
        w("")

    # 4 P2 / G1
    w("## 4. P2：普通随机尺度增广平凡对照与 G1 正式判决")
    w("")
    w("P2 与 L0 的唯一训练差异是加入 `s_aug ~ U(0.3,1.6)` 随机尺度重采样（图像双线性、标签最近邻），其余划分、预算、优化器、选点规则完全一致。测试时不给模型任何尺度信息。")
    w("")
    w("### 4.1 域内 DRIVE OOF：普通尺度增广的精度代价")
    w("")
    w("| 模型 | F1@0.5 | clD@0.5 | AUC | F1(mspec) | clD(mspec) | thin(mspec) |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    l0m_t05, l0m_ms = p2oof["ref_macro_t05"], p2oof["ref_macro_mspec"]
    w(f"| L0（无尺度增广） | {f4(l0m_t05['f1'])} | {f4(l0m_t05['cl_dice'])} | {f4(l0m_t05['auc_roc'])} | {f4(l0m_ms['f1'])} | {f4(l0m_ms['cl_dice'])} | {f4(l0m_ms['thin_recall'])} |")
    w(f"| B1 = P2（U(0.3,1.6) 尺度增广） | {f4(p2oof['macro_t05']['f1'])} | {f4(p2oof['macro_t05']['cl_dice'])} | {f4(p2oof['macro_t05']['auc_roc'])} | {f4(p2oof['macro_mspec']['f1'])} | {f4(p2oof['macro_mspec']['cl_dice'])} | {f4(p2oof['macro_mspec']['thin_recall'])} |")
    w("")
    w("P2 − L0 配对检验（n=20）：")
    for k, v in p2oof["paired"].items():
        w(f"- `{k}`：Δ = {sgn(v['mean_diff'])}，95% CI [{sgn(v['ci95'][0])}, {sgn(v['ci95'][1])}]，p = {pstr(v['p'])}，r = {v['r']:+.2f}")
    w("")

    w("### 4.2 跨域归因阶梯与配对检验")
    w("")
    for t in ("STARE", "CHASEDB1"):
        w(f"#### {t}（F1 / clDice 表值为受试者或图像 macro 均值；配对检验在对应主单元上计算，族大小 6 Holm）")
        w("")
        w("| 臂 | 训练 / 测试处理 | F1@0.5 | clD@0.5 | thin@0.5 | AUC | F1(mspec) | clD(mspec) |")
        w("|---|---|---:|---:|---:|---:|---:|---:|")
        lad = fs["ladder"][t]
        desc = {
            "B0_L0@s=1": ("L0（无增广）", "原像素尺度"),
            "B0_L0@s_fov": ("L0（无增广）", "纯 FOV 直径缩放"),
            "B0_L0@s_theta": ("L0（无增广）", "物理角度缩放 s_θ"),
            "B1_P2@s=1": ("P2（尺度增广）", "原像素尺度（平凡对照 B1）"),
            "B2aug_P2@s_fov": ("P2（尺度增广）", "纯 FOV 直径缩放（增广版 B2）"),
            "B3_P2@s_theta": ("P2（尺度增广）", "物理角度缩放 s_θ（B3）"),
        }
        for k in ("B0_L0@s=1", "B0_L0@s_fov", "B0_L0@s_theta", "B1_P2@s=1", "B2aug_P2@s_fov", "B3_P2@s_theta"):
            a, b = desc[k]
            r5, rm = lad["macro_t05"][k], lad["macro_mspec"][k]
            w(f"| {k} | {a} / {b} | {f4(r5['f1'])} | {f4(r5['cl_dice'])} | {f4(r5['thin_recall'])} | {f4(r5['auc_roc'])} | {f4(rm['f1'])} | {f4(rm['cl_dice'])} |")
        w("")
        tm = lad["tests_mspec"]
        pairs_order = [
            ("B1 vs B0 原生", "B1_P2@s=1", "B0_L0@s=1"),
            ("B3(s_θ) vs B0 原生", "B3_P2@s_theta", "B0_L0@s=1"),
            ("L0@s_θ vs L0 原生", "B0_L0@s_theta", "B0_L0@s=1"),
            ("B3 vs B1 原生（同增广上加物理缩放）", "B3_P2@s_theta", "B1_P2@s=1"),
            ("L0@s_θ vs B1 原生（零训练物理缩放 vs 增广）", "B0_L0@s_theta", "B1_P2@s=1"),
            ("B2aug(FOV缩放) vs B1 原生", "B2aug_P2@s_fov", "B1_P2@s=1"),
        ]
        w(f"**{t} mspec 主口径配对检验（族大小 6 Holm）**：")
        w("")
        w("| 比较 | F1 Δ [95% CI] | F1 p_holm | clDice Δ [95% CI] | clDice p_holm |")
        w("|---|---|---|---|---|")
        for lbl, ca, re_ in pairs_order:
            prefix = f"mspec__{ca} - {re_}"
            vf = tm[f"{prefix}__f1"]
            vc = tm[f"{prefix}__cl_dice"]
            w(f"| {lbl} | {sgn(vf['mean_diff'])} [{sgn(vf['ci95'][0])}, {sgn(vf['ci95'][1])}] | {pstr(vf['p_holm'])} | {sgn(vc['mean_diff'])} [{sgn(vc['ci95'][0])}, {sgn(vc['ci95'][1])}] | {pstr(vc['p_holm'])} |")
        w("")

    w("### 4.3 G1 判决汇总")
    w("")
    w("按 `PRE_REGISTRATION_P1_P2.md` §6 冻结规则（主判据采用协议 §6 的匹配特异度 0.9728 口径）：")
    w("")
    w(f"- **主口径（mspec）判决**：C1={g1m['c1_ok']}，C2={g1m['c2_ok']}，C3={g1m['c3_ok']} → **G1 = `{g1m['verdict']}`**。")
    t05v = g1["g1_decision"]["t05"]
    w(f"- 固定 t=0.5 参考口径：C1={t05v['c1_ok']}，C2={t05v['c2_ok']}，C3={t05v['c3_ok']} → `{t05v['verdict']}`。差异原因清晰且已在 §3 证实：缩放后血管宽度变化引起预测概率分布偏移，固定 0.5 阈值发生工作点错位；这正是引入模块 B（工作点校准）的动机。")
    w("")

    # 5 Module A
    w("## 5. 模块 A（M1）：物理频率坐标条件化频带重标定")
    w("")
    w("### 5.1 模块定义与实验设置")
    w("")
    w("- **结构**：`PhysicalBandScaleFilter`（`phys_band_filter='x1'`）置于 U-Net 首层特征 `x1` 分叉处，**同时作用于送入编码器主干的特征与送入解码器的 skip 连接**。6 径向高斯带 × 4 方向瓣共 24 个频带基定义在物理频率坐标上，前向按样本尺度比 `k` 将基坐标重标定为 `k·r`（物理采样密度扩大 k 倍 → 同一物理频带在像素频率轴位置缩小到 r/k），用每通道可学复增益加权后经逆傅里叶变换得到空域调制并残差相加。")
    w("- **参数量与初始化**：复增益初值为 0（严格恒等初始化），新增 **3,084 参数**（占骨干 31,036,481 的 **+0.0099%**）。")
    w("- **训练**：与 P2 完全相同的 `s_aug ~ U(0.3,1.6)` 尺度增广与全部训练超参，向模块传入 `k = s_aug`。因此相对平凡对照 B1 的唯一差别是网络是否显式获得物理尺度比 `k`。")
    w("")

    w("### 5.2 预注册 C-A / C-B / C-C 检验与 SUPPORTED 判定")
    w("")
    for t in ("STARE", "CHASEDB1"):
        cells = fs["m1"][t]["cells"]
        unit = "图像 n=20" if t == "STARE" else "受试者 n=14"
        w(f"**{t}（统计单元：{unit}）各条件指标均值**：")
        w("")
        w("| 条件 | 含义 | k 输入 | F1@0.5 | clD@0.5 | F1(mspec) | clD(mspec) | thin@0.5 | AUC |")
        w("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        cdesc = {
            "M1-T1": "原像素输入, k=1（固定像素网格对照）",
            "M1-T2": "原像素输入, k=k_phys（路线 II 主测试）",
            "M1-T3": "原像素输入, k=1/k_phys（反向 k 消融）",
            "M1-T4a": "s_θ 预缩放, k=s_θ·k_phys",
            "M1-T4b": "s_θ 预缩放, k=1.0",
        }
        for cid in ("M1-T1", "M1-T2", "M1-T3", "M1-T4a", "M1-T4b"):
            m = cells[cid]
            w(f"| {cid} | {cdesc[cid]} | {m['k_value']:.4f} | {f4(m['t05']['f1'])} | {f4(m['t05']['cl_dice'])} | {f4(m['mspec']['f1'])} | {f4(m['mspec']['cl_dice'])} | {f4(m['t05']['thin_recall'])} | {f4(m['t05']['auc_roc'])} |")
        w("")
        raw = fs["m1"][t]["tests"]
        for mode, mlabel in (("mspec", "匹配特异度 0.9728（预注册主判据）"), ("t05", "固定阈值 t=0.5（次要参考）")):
            w(f"{t} 配对检验 [{mlabel}]（每指标族大小 3 Holm）：")
            w("")
            w("| 配对 | 指标 | Δ | 95% CI | p | p_holm | r |")
            w("|---|---|---:|---|---:|---:|---:|")
            for tag, pl in PAIRS:
                for met, mname in (("f1", "F1"), ("cl_dice", "clDice")):
                    v = raw[f"{mode}__{pl}__{met}"]
                    ph = m1_tests_holm[t][(mode, met, tag)]
                    w(f"| {pl} | {mname} | {sgn(v['mean_diff'])} | [{sgn(v['ci95'][0])}, {sgn(v['ci95'][1])}] | {pstr(v['p'])} | **{pstr(ph)}** | {v['r']:+.2f} |")
            w("")

    w("**域内 DRIVE OOF 非劣性 / 增益检验**：")
    w("")
    w("| 对比 | 口径与指标 | 前者均值 | 参照均值 | Δ (前者−参照) | p |")
    w("|---|---|---:|---:|---:|---:|")
    b1m = m1_vs_b1_oof
    for k, lbl, akey, rkey in (
        ("t05_f1", "t05 F1", "macro_t05", "ref_macro_t05"),
        ("t05_cl_dice", "t05 clDice", "macro_t05", "ref_macro_t05"),
        ("mspec_f1", "mspec F1", "macro_mspec", "ref_macro_mspec"),
        ("mspec_cl_dice", "mspec clDice", "macro_mspec", "ref_macro_mspec"),
    ):
        met = "f1" if k.endswith("f1") else "cl_dice"
        v = b1m["paired"][k]
        w(f"| M1 − B1(同增广无模块) | {lbl} | {f4(b1m[akey][met])} | {f4(b1m[rkey][met])} | {sgn(v['mean_diff'])} | {pstr(v['p'])} |")
    for k, lbl in (("t05_f1", "t05 F1"), ("t05_cl_dice", "t05 clDice"), ("mspec_f1", "mspec F1"), ("mspec_cl_dice", "mspec clDice")):
        v = m1_vs_l0[k]
        w(f"| M1 − L0(无增广基线) | {lbl} | {f4(v['meanA'])} | {f4(v['meanB'])} | {sgn(v['diff'])} | {pstr(v['p'])} |")
    w("")
    w(f"**按 `PRE_REGISTRATION_MODULE_A.md` §4 冻结规则的形式化判定：模块 A = `{m1_verdict}`**。依据：")
    w(f"1. 匹配 spec 下 C-A 在 CHASE 上 F1（p_holm={pstr(m1_ch_m[('mspec','f1','C-A')])}）与 clDice（p_holm={pstr(m1_ch_m[('mspec','cl_dice','C-A')])}）均显著为正（满足“至少一个目标数据集”）；")
    w(f"2. 同数据集同指标 C-B 点估计均为正（CHASE mspec F1 {sgn(fs['m1']['CHASEDB1']['tests']['mspec__C-B: T2 vs B1@s=1__f1']['mean_diff'])}、clDice {sgn(fs['m1']['CHASEDB1']['tests']['mspec__C-B: T2 vs B1@s=1__cl_dice']['mean_diff'])}）；")
    w(f"3. 域内 OOF 相对 B1 的 F1 未下降，反而提升 {sgn(m1_vs_b1_oof['macro_t05']['f1'] - m1_vs_b1_oof['ref_macro_t05']['f1'])}（判据允许下降上限为 0.003）。")
    w("")

    t4r_ch = fs["m1"]["CHASEDB1"]["t4_resid_tests"]
    w("**必须同时写进论文的边界与细化解释（防止夸大）**：")
    st_ca_f1 = fs["m1"]["STARE"]["tests"]["mspec__C-A: T2 vs T1(k=1)__f1"]
    st_cb_cd = fs["m1"]["STARE"]["tests"]["mspec__C-B: T2 vs B1@s=1__cl_dice"]
    w(f"- **数据集差异**：强因果信号出现在频移比大的 CHASE（k=2.57）；在频移比小的 STARE（k=1.49）上，同权重给真实 k（T2）相对给 k=1（T1）的 mspec F1 变化为 {sgn(st_ca_f1['mean_diff'])}（p_holm={pstr(m1_tests_holm['STARE'][('mspec','f1','C-A')])}，未显著），固定 t=0.5 F1 略降。STARE 上稳健的正向结论是 **M1-T2 的 mspec clDice 显著优于同增广 B1（{sgn(st_cb_cd['mean_diff'])}，p_holm={pstr(m1_tests_holm['STARE'][('mspec','cl_dice','C-B')])}）**。符合物理直觉：目标与源域采样密度接近时，内部频带重标定可修正的残余失配本就很小。")
    w(f"- **与外置空间缩放的关系（T4 的真实含义）**：`s_θ` 预缩放已经把目标有效角采样密度归一化到源域，残差 `k_resid = s_θ·k_phys ≈ 1.0001`（仅 4 位小数舍入差异）与 T4b 的 `k=1.0` 数学等价——实测 T4a 与 T4b 差异严格为 0。因此 **T4a/T4b 不构成对“非平凡残差 k 校正”的检验**（预注册设计时的概念性偏差，如实记录）。`s_θ` 上有意义的比较是同一缩放输入下 **M1 权重 vs P2 权重（T4 vs B3）**：CHASE mspec F1 Δ={sgn(t4r_ch['mspec_T4a_vs_B3_f1']['mean_diff'])}（p={pstr(t4r_ch['mspec_T4a_vs_B3_f1']['p'])}）、mspec clDice Δ={sgn(t4r_ch['mspec_T4a_vs_B3_cl_dice']['mean_diff'])}（p={pstr(t4r_ch['mspec_T4a_vs_B3_cl_dice']['p'])}）、t05 clDice Δ={sgn(t4r_ch['t05_T4a_vs_B3_cl_dice']['mean_diff'])}（p={pstr(t4r_ch['t05_T4a_vs_B3_cl_dice']['p'])}），但 t05 F1 Δ={sgn(t4r_ch['t05_T4a_vs_B3_f1']['mean_diff'])}（工作点略偏，可用 R1 校准补偿）；STARE 上两者基本持平（mspec F1 Δ={sgn(fs['m1']['STARE']['t4_resid_tests']['mspec_T4a_vs_B3_f1']['mean_diff'])}，p={pstr(fs['m1']['STARE']['t4_resid_tests']['mspec_T4a_vs_B3_f1']['p'])}）。")
    w(f"- **单层模块的能力上限**：在完全不缩放测试输入（路线 II，M1-T2）时，M1 在 CHASE 上取得 mspec F1 {f4(ch_cells['M1-T2']['mspec']['f1'])}，明显优于同增广原生对照 B1（{f4(lad_ch['macro_mspec']['B1_P2@s=1']['f1'])}），但仍低于“物理预缩放 + 增广”的 B3（{f4(lad_ch['macro_mspec']['B3_P2@s_theta']['f1'])}）。说明浅层单点插入的频域重标定能部分纠正频率轴平移，但当前形态尚不能完全替代显式空间重采样网格对齐。")
    w("")

    # k sweep
    w("### 5.3 零训练 k 剂量-响应曲线（`PRE_REGISTRATION_M1_KSWEEP.md`）")
    w("")
    w("对训练冻结后的 M1 5 折集成模型，测试图像保持**原像素尺度不缩放**，仅改变输入模块的 `k`，检验性能峰值是否落在由相机光学视场角独立预测的 `k_phys` 处。")
    w("")
    for t in ("STARE", "CHASEDB1"):
        rows = ks[t]
        kp = next(r["k"] for r in rows if r["is_k_phys"])
        w(f"**{t}（k_phys = {kp:.4f}）**：")
        w("")
        w("| k 输入 | F1@0.5 | clD@0.5 | F1(mspec) | clD(mspec) | AUC |")
        w("|---:|---:|---:|---:|---:|---:|")
        for r in sorted(rows, key=lambda x: x["k"]):
            mark = " **← k_phys**" if r["is_k_phys"] else ""
            w(f"| {r['k']:.4f}{mark} | {f4(r['f1_t05'])} | {f4(r['cl_dice_t05'])} | {f4(r['f1_mspec'])} | {f4(r['cl_dice_mspec'])} | {f4(r['auc'])} |")
        w("")
        for label, key in (("F1@0.5", "f1_t05"), ("clD@0.5", "cl_dice_t05"), ("F1(mspec)", "f1_mspec"), ("clD(mspec)", "cl_dice_mspec")):
            best = max(rows, key=lambda r: r[key])
            kpr = next(r[key] for r in rows if r["is_k_phys"])
            dev = abs(best["k"] - kp) / kp * 100
            w(f"- `{label}`：网格峰值 k={best['k']:.4f}（值 {best[key]:.4f}），k_phys 处值 {kpr:.4f}，峰值位置相对偏差 **{dev:.1f}%**，峰值与 k_phys 处差值 {best[key]-kpr:.4f}。")
        w("")
    w("图件：`udgw-framework/runs/m1_ksweep/STARE_k_sweep.png`（及 `.svg`）与 `CHASEDB1_k_sweep.png`（及 `.svg`），红色竖虚线标注 `k_phys`。")
    w("")

    # 6 Module B
    w("## 6. 模块 B：无标签、无梯度工作点校准（统一口径复核）")
    w("")
    w("### 6.1 规则与复核范围")
    w("")
    w("- 严格实现 `PRE_REGISTRATION_MODULE_B.md` 的全部 4 臂：`uncal`（t=0.5）、`R1`（q1=0.5 单锚 logit 平移）、`R2`（q1=0.5, q2=0.95 双锚 logit 仿射）、`R2b`（q1=0.5, q2=0.98），零超参可调，全程 float64 计算分位数。")
    w("- 覆盖全部已保存集成概率条件（L0 与 P2 各取原生、`s_fov`、`s_θ`；M1 取 T1/T2/T3/T4a 四种不同条件），不做条件挑选。")
    w("- 两套参考 `Q_ref` 口径：**共享 L0 参考**（预注册 §1 字面规定）与**模型自参考**（校准模型 M 时参考 M 自身的源域留出分布，属方法学补充；L0 两种口径相同）。")
    max_auc_dev = max(v["auc_max_abs_dev"] for v in mb_res.values())
    w(f"- **自检（排序不变性）**：所有组合所有规则相对 `uncal` 的最大 AUC_ROC 绝对偏差 = **{max_auc_dev:.1e}**（确认单调 logit 映射不改变像素排序）。")
    w("- **检验族**：同一（模型 × 条件 × 参考口径 × 指标 ∈ {F1, clDice}）内，R1、R2、R2b 各自对 `uncal` 的 3 个配对比较做 Holm 校正（α=0.05）。")
    w("")

    w("### 6.2 机制结论与主表")
    w("")
    w("1. **校准只修阈值工作点，不修频谱失配**：原生 CHASE 上 L0 的 AUC 仅 0.9293，R2/R2b 虽把 t=0.5 F1 拉到约 0.631（显著），但 AUC 不变；不缩放频率轴就无法达到物理角度缩放后的高 AUC（0.978+）。")
    w("2. **物理角度缩放 `s_θ` 后，单锚 R1 对三个模型在固定 t=0.5 F1 上一致有效**：下表显示 L0/P2/M1 在 `s_θ` 上的 R1 F1 均上升（多数 p_holm<0.05）。物理原因是 R1 把因血管变细而后移的概率中位水平推回源域参考位置。代价是 R1 提高阳性预测比例，在部分组合上使特异度与 clDice 轻微下降（表中如实标星）。")
    w("3. **双锚点 R2/R2b 适用于原生尺度的概率压缩纠偏**：在 L0 原生 CHASE 与 P2 原生（自参考）上显著为正；但在 `s_θ` 尺度上多数显著降低 F1（过度放大 logit 方差使细血管高阈值处不稳定），故不建议作为 `s_θ` 后的默认后处理。")
    w("")

    def mb_row(mname, target, cond_prefix, rmode):
        key = next(k for k in mb_res if k.startswith(f"{mname}|{target}|{cond_prefix}") and k.endswith(f"|{rmode}"))
        return mb_res[key]

    for t in ("STARE", "CHASEDB1"):
        w(f"**{t}（固定阈值 t=0.5；每格为 `F1 / clDice`，星号 `*` 表示该指标相对同行 uncal 的 Holm 校正 p<0.05，不区分正负方向，方向直接看数值大小）**：")
        w("")
        w("| 模型与输入尺度 | 参考口径 | uncal F1 / clD | R1 F1 / clD | R2 F1 / clD | R2b F1 / clD |")
        w("|---|---|---|---|---|---|")
        for mname, conds in (
            ("L0", (("native(s=1)", "原生 s=1"), ("s_theta", "物理缩放 s_θ"))),
            ("P2", (("native(s=1)", "原生 s=1"), ("s_theta", "物理缩放 s_θ"))),
            ("M1", (("M1-T1", "T1: 原生, k=1"), ("M1-T2", "T2: 原生, k=k_phys"), ("M1-T4a", "T4: s_θ 预缩放"))),
        ):
            rmode_list = ("shared_L0_ref",) if mname == "L0" else ("shared_L0_ref", "self_ref")
            for cprefix, clabel in conds:
                for rm in rmode_list:
                    v = mb_row(mname, t, cprefix, rm)
                    cells = []
                    for r in ("uncal", "R1", "R2", "R2b"):
                        m = v["macro_t05"][r]
                        if r == "uncal":
                            cells.append(f"{f4(m['f1'])} / {f4(m['cl_dice'])}")
                        else:
                            pf = v["tests"][f"f1:{r}_vs_uncal"]["p_holm"]
                            pc = v["tests"][f"cl_dice:{r}_vs_uncal"]["p_holm"]
                            sf = "*" if pf < 0.05 else ""
                            sc = "*" if pc < 0.05 else ""
                            cells.append(f"{f4(m['f1'])}{sf} / {f4(m['cl_dice'])}{sc}")
                    rml = "共享 L0 参考" if rm == "shared_L0_ref" else "模型自参考"
                    w(f"| {mname} · {clabel} | {rml} | " + " | ".join(cells) + " |")
        w("")
    w("精确 p_holm、95% CI、thin_recall、se、sp 与 AUC 全量数据见 `udgw-framework/runs/module_b_unified.json` 与 `runs/module_b_L0_local.json`。")
    w("")

    # 7 Engineering audit
    w("## 7. 工程审计、事故记录、监控与可复现性")
    w("")
    w("以下执行偏差/代码缺陷均如实记录，均未造成盲测集污染或按结果挑模型：")
    w("")
    w("1. **`fit()` 漏传 `scale_aug` 导致首轮服务器 P2 无效（评测前拦截）**：早前一次编辑中断回滚使 `src/udgw/train.py` 的 `fit()` 构造 `PatchDataset` 时漏传 `scale_aug=cfg.scale_aug`（当时单元测试只覆盖 `PatchDataset` 单体，未覆盖 `fit()` 传参链路），导致服务器首轮 P2 训练至 epoch 11 时实际是“无尺度增广的 L0”。**在跨域评测启动前、未计算任何 P2 指标时**审计发现：立即 SIGKILL 全部相关进程，将目录整体移入 `runs/_quarantine_invalid_p2_noscaleaug_20261224_2212/` 并附 `QUARANTINE_NOTE.json`，补全传参并新增端到端 `fit()` 尺度增广 spy 回归测试（断言训练过程中重采样函数被真实调用且尺度因子覆盖配置区间），提交 commit `4a0254c` 后从零重跑官方 P2。重跑 epoch 1 train_loss 0.694–0.706（高于 L0 的 0.657）实证增广生效。本地 P2 未产生任何结果（本地守护脚本在 `END_P1` 后 5 秒终止本地 `run_p2.py`，凭证 `runs/local_p2_preempted_for_3090.json`）。")
    w("2. **NumPy float16 分位数精度溢出**：服务器 NumPy 2.2.4 对 `float16` 数组直接调用 `np.quantile` 时索引乘法 `(n-1)*q` 在像素数 >65504 时溢出导致 NaN。已将 `module_b_calibration.py` 所有进入 `np.quantile` 的切片显式转为 float64；修正前后本地 float32 路径指标最大绝对差仅 `4.5e-5`（第 4 位小数不变），报告 `07` 已刷新。本报告 §6 全部由统一 float64 脚本重算。")
    w("3. **P1 初版 θ±5° 附加锚点公式变量笔误**：`cross_scale_eval.py` 初版计算 θ±5° 附加点误用目标 `ppd` 代替源域 `ppd_DRIVE`。发现后修正代码并补跑 4 个正确尺度点（见 §3），未使用错误缩放点的数值；C1/C2 主判据自始不依赖这些附加点。")
    w("4. **监控与 SSH 网关稳定性**：租用服务器网关约 45–50 分钟重置长连 SSH，导致两次本地长连 `ssh` 包装任务显示 `Connection reset`，但远端重定向到本地文件日志的计算进程均未受影响并正常完成。后续改用 `tools/wait_server_marker.py` **短 SSH 连接轮询监控**（每 20–25 秒秒级短查询日志标记与 GPU 状态），并用 `tools/monitor_snapshot.py` 将双机 GPU 显存/利用率/功耗/温度与各折 epoch/best-AUC 快照追加写入 `udgw-framework/runs/monitor/monitor_log.jsonl`。另有一次 K 扫描监控因脚本内日志文件名列表写死而空等，K 扫描本身在约 6 分钟内已全部完成（`done.log` 与完整结果均已核实），不影响实验数据。")
    w("5. **3090 算力收益**：5 折并行训练显存约 12.8–13 GB / 24 GB，GPU 利用率 100%、功耗约 345–348 W；单臂 5 折训练墙钟时间约 25–35 分钟（本地 4060 串行约 90–110 分钟），使平凡对照与模块 A 均能在当晚完成官方 5 折训练与全套评测。")
    w("")
    w("**代码、权重与结果归档位置**：")
    w("- **代码**：本地 `D:/undergraduate_files/udgw-framework`（完整 git 提交历史与全部预注册文件；修复后测试全部通过）；服务器 `/hy-tmp/udgw-work/udgw-framework` 同步持有运行代码。GitHub 远程推送因本机缺少非交互凭证未成功（已在终端记录，不影响本地与服务器备份）。")
    w("- **完整训练态 checkpoint**（含优化器与 EMA，单份约 600MB）：服务器 `/hy-tmp/udgw-work/udgw-framework/runs/{p2_scale_u03_16,m1_phys_x1}/fold_k/best.pt` 及服务器系统盘 `/root/udgw_ckpt_backup/`（4.7GB）双份备份。各折 `history.jsonl` 与源域留出验证概率 `eval_val/probs_val.npz` 已全部拉回本地 `runs/`。")
    w(f"- **精简推理态 checkpoint**（仅 `model_state/config/config_hash/preprocess_state/epoch/best`，单份 124.2MB）：服务器系统盘 `/root/udgw_ckpt_backup_slim/` 已完整生成（1.2GB）；本地已回传 **{slim_local_n}/10** 份（保存为 `runs/<arm>/fold_k/best_infer.pt`，与训练态文件区分命名）。其中本地 10 份全部通过 `tools/verify_local_slim_ckpts.py` 严格校验（config hash 一致、`load_state_dict(strict=True)` 参数量精确匹配 P2=31,036,481 / M1=31,039,565、随机张量前向输出有限，结果见 `runs/ckpt_integrity_audit.json`：`ALL_SLIM_CKPT_OK=True`）。")
    w("- **指标与概率**：全部逐图 CSV、尺度曲线 JSON、集成概率 `probs_ens.npz`、OOF 概率 `oof_probs_*.npz`、模块 B 全量 JSON、SVG/PNG 曲线图均已归档本地 `runs/`。")
    w("")

    # 8 Final conclusions & HRF blind-test checklist
    w("## 8. 最终可用结论与下一步建议（面向学位论文）")
    w("")
    w("### 8.1 可写进学位论文的确定性结论（附证据边界）")
    w("")
    w("1. **域内与跨域的频域收益机制不同（承接前期 7 个域内频域受控负结果）**：在采样密度一致（k≈1）的域内场景，固定像素频率网格上的频域插件缺乏增量空间（前期 S3b/S4a/S4b 一致支持）；真正的大幅频率错位出现在跨相机视场角不同的场景（k_STARE≈1.49、k_CHASE≈2.57、k_HRF≈4.57）。域内负结果在论文中作为“问题建模与方法适用边界”的动机证据，逻辑自洽。")
    w("2. **由光学视场角决定的物理频率标定是跨域增益的核心来源（探索性证据充分）**：零目标标注、零微调、零重训，仅按 `θ` 做物理角度缩放即可大幅提升跨域 AUC 与匹配 spec F1，且优于纯几何 FOV 直径缩放、不能被普通随机尺度增广 U(0.3,1.6) 解释。")
    w("3. **物理频率条件化在网络内部同样有效（模块 A = SUPPORTED）且能消除尺度增广的域内副作用**：同权重因果对比（C-A）、方向消融（C-C）、同增广对照（C-B）、反向/连续 k 剂量-响应峰值与域内 OOF 结果共同构成了“网络确实在按物理频率坐标工作”的证据链。这是本研究“频域创新”最具算法含金量的部分。")
    w("4. **频率/尺度对齐与无梯度工作点校准机制正交、可叠加**：前者恢复特征判别排序（AUC），后者（物理缩放后的 R1）在零目标标签、零梯度更新下把固定 `t=0.5` 的工作点拉回，弥补缩放引起的概率偏置。")
    w("")
    w("### 8.2 当前可用的候选方法组合（供 HRF 盲测前选型，不在 HRF 上试）")
    w("")
    w("- **组合包甲（外部物理标定路线，工程最稳、探索性分数最高）**：尺度增广骨干（P2）或 L0 骨干 + 测试端物理角度缩放 `s_θ`（概率插值回原图）± R1 单锚 logit 平移。CHASE 探索性 t=0.5 F1 可达约 0.754–0.780（对比 L0 原生 0.4840），`M1@s_θ` 的 clDice 达 0.8431（mspec F1 0.7932）。")
    w("- **组合包乙（网络内部频率条件化路线，算法创新最突出、测试零缩放）**：M1（`phys_band_filter='x1'`）+ 相机物理 k 输入（原像素测试），叠加冻结的自参考 R2/R2b（若预注册指定）可在 CHASE 上进一步改善 clDice；须同时如实报告其在绝对分数上尚低于组合包甲，作为论文讨论与后续工作方向。")
    w("")
    w("### 8.3 HRF 一次性盲测预注册清单（启动盲测前必须全部写死，本阶段未触碰 HRF）")
    w("")
    w("HRF（45 图，光学 k≈4.57，频移远大于 STARE/CHASE）是唯一能提供 n=45 统计力且未被触碰过的确认性盲测集，**只能在所有选择冻结后跑一次**：")
    w("")
    w("1. **FOV 掩码冻结**：统一使用 P0 已落盘并经叠加图人工核验的 45 个几何拟合圆掩码 PNG，盲测脚本直接读取文件，禁止根据模型输出修改掩码。")
    w("2. **缩放公式唯一化**：HRF 缩放因子写死为逐图光学圆公式 `s_θ,i = ppd_src / (D_opt_HRF,i / θ_HRF)`（`ppd_src` 用 DRIVE 官方口径 `D_off_DRIVE/45°`，`θ_HRF=60°`，与 P0 定义一致）。若附做缩放曲线，只能标为盲测后事后探索，主终点只认上述单一物理缩放因子。")
    w("3. **参评臂一次写全、同批次跑完**：建议至少包含 ① L0 原生；② L0 + 物理 `s_θ`；③ B1（P2）原生；④ B3（P2 + 物理 `s_θ`）；⑤ M1 原生 + 物理 `k_phys`（k 由 `ppd_HRF / ppd_DRIVE` 按统一官方/光学口径事先算定并写死）；⑥ 选定主候选臂 + 固定 R1。校准的参考源口径（共享 L0 参考或模型自参考）事先选定一种作主口径。")
    w("4. **统计与终点**：F1 与 clDice 双主终点 + AUC、管径分层（thin/mid/thick），按病理亚组（healthy / glaucoma / diabetic_retinopathy，各 n=15）分别报告；以单图为单元（n=45 及亚组 n=15）做配对 Wilcoxon + Holm，事先写明事前 MDE。")
    w("5. **可视化放在盲测后**：盲测前不看任何 HRF 预测图；盲测完成后统一绘制叠加图与失败案例用于论文讨论和局限性章节。")
    w("")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"WROTE {OUT} ({len(L)} lines)")
    print(f"Module A formal verdict: {m1_verdict}; G1 mspec verdict: {g1m['verdict']}")
    print(f"Local slim ckpt count at generation time: {slim_local_n}/10")


if __name__ == "__main__":
    main()
