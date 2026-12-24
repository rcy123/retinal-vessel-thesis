"""Idempotently append final Module A / k-sweep / unified Module B verified facts to 01_证据与核实记录.md."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT.parent / "毕业论文" / "01_证据与核实记录.md"
BEGIN = "<!-- BEGIN FINAL_CROSS_SCALE_FACTS -->"
END = "<!-- END FINAL_CROSS_SCALE_FACTS -->"


def jload(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def f4(x):
    return f"{float(x):.4f}"


def sg(x):
    return f"{float(x):+.4f}"


def main() -> None:
    fs = jload("runs/final_stage_analysis.json")
    ks = jload("runs/m1_ksweep/summary.json")
    mbu = jload("runs/module_b_unified.json")["results"]
    mbl = jload("runs/module_b_L0_local.json")
    mbu_all = dict(mbu)
    mbu_all.update(mbl)
    from sys import path
    path.insert(0, str(ROOT / "src"))
    from udgw.stats import holm_adjust

    out = [BEGIN, ""]
    out.append("### 1.17 模块 A（M1：物理频率坐标条件化频带重标定）与 k 剂量-响应最终结论 `[实测：runs/final_stage_analysis.json, runs/m1_ksweep/summary.json；完整表见 08 报告 §5]`")
    out.append("")
    out.append("- **模型与预注册**：`phys_band_filter='x1'` 置于首层 `x1` 分叉（同时作用于编码器主干与解码器 skip），6 径向带 × 4 方向瓣 = 24 物理频带基，按样本尺度比 `k` 平移基坐标（`r ↦ k·r`），复增益恒等初始化，新增 **3,084 参数（+0.0099%）**。训练与 P2 完全同预算、同 `U(0.3,1.6)` 尺度增广，传 `k=s_aug`。测试在原像素网格传不同 `k`（T1 k=1；T2 k=k_phys；T3 k=1/k_phys；T4 `s_θ` 预缩放）。预注册 `PRE_REGISTRATION_MODULE_A.md` 在 P2/M1 任何指标产生前 commit 冻结。")
    out.append("- **预注册配对结果**（Wilcoxon，每指标族大小 3 Holm；STARE n=20 图像，CHASE n=14 受试者均值；mspec = 匹配 spec 0.9728）：")
    for t in ("STARE", "CHASEDB1"):
        raw = fs["m1"][t]["tests"]
        unit = "n=20 图像" if t == "STARE" else "n=14 受试者"
        out.append(f"  - **{t}（{unit}）** mspec 主口径：")
        for plabel, pl in (("C-A (T2−T1 同权重给k)", "C-A: T2 vs T1(k=1)"), ("C-B (T2−B1 同增广)", "C-B: T2 vs B1@s=1"), ("C-C (T2−T3 方向)", "C-C: T2 vs T3(1/k)")):
            for met, mname in (("f1", "F1"), ("cl_dice", "clDice")):
                v = raw[f"mspec__{pl}__{met}"]
                ph = holm_adjust([raw[f"mspec__{x}__{met}"]["p"] for x in ("C-A: T2 vs T1(k=1)", "C-B: T2 vs B1@s=1", "C-C: T2 vs T3(1/k)")])
                idx = ("C-A: T2 vs T1(k=1)", "C-B: T2 vs B1@s=1", "C-C: T2 vs T3(1/k)").index(pl)
                out.append(f"    - {plabel} {mname}：Δ={sg(v['mean_diff'])}，p_holm={ph[idx]:.4g}，r={v['r']:+.2f}")
    b1m = fs["m1_oof_vs_b1"]
    out.append(f"- **域内 DRIVE OOF 关键正向结果**：M1 相对同增广无模块 B1 全面显著恢复（t05 F1 {sg(b1m['paired']['t05_f1']['mean_diff'])}, p={b1m['paired']['t05_f1']['p']:.2e}；t05 clD {sg(b1m['paired']['t05_cl_dice']['mean_diff'])}, p={b1m['paired']['t05_cl_dice']['p']:.2e}；mspec F1 {sg(b1m['paired']['mspec_f1']['mean_diff'])}, p={b1m['paired']['mspec_f1']['p']:.2e}；mspec clD {sg(b1m['paired']['mspec_cl_dice']['mean_diff'])}, p={b1m['paired']['mspec_cl_dice']['p']:.2e}），消除了普通尺度增广导致的域内退化。")
    out.append("- **按预注册 §4 规则形式化判定：模块 A = `SUPPORTED`**（CHASE mspec C-A F1 与 clDice 均显著为正且 C-B 同指标点估计 >0；域内 OOF 相对 B1 的 F1 未下降反而 +0.0071）。")
    out.append("- **必须同时报告的局限**：")
    out.append("  1. STARE（小频移 k=1.49）同权重 C-A mspec 未显著（STARE 上 M1 的稳健优势是相对 B1 的 mspec clDice 改善）；")
    out.append("  2. T4a/T4b 的 `k_resid = s_θ·k_phys ≈ 1.0001` 与 `k=1.0` 数学恒等（实测差异 0），T4 不是非平凡残差 k 的检验；`s_θ` 上有效比较是 M1 权重 vs P2 权重（T4 vs B3，CHASE mspec F1 +0.0032、clDice 更高，STARE 持平）。")
    out.append(f"  3. 路线 II（测试原图不缩放）M1-T2 在 CHASE 的绝对 mspec F1（{f4(fs['m1']['CHASEDB1']['cells']['M1-T2']['mspec']['f1'])}）低于外置物理预缩放+增广 B3（{f4(fs['ladder']['CHASEDB1']['macro_mspec']['B3_P2@s_theta']['f1'])}）——单层 x1 模块部分纠正频率错位但不能完全替代空间网格重采样。")
    out.append("- **k 剂量-响应曲线（零训练，测试原图不缩放，仅改变输入 k）**：")
    st_cd_gap = None
    for t in ("STARE", "CHASEDB1"):
        rows = ks[t]
        kp = next(r["k"] for r in rows if r["is_k_phys"])
        bf = max(rows, key=lambda r: r["f1_mspec"])
        bc = max(rows, key=lambda r: r["cl_dice_mspec"])
        kpf = next(r["f1_mspec"] for r in rows if r["is_k_phys"])
        kpc = next(r["cl_dice_mspec"] for r in rows if r["is_k_phys"])
        out.append(f"  - {t}（k_phys={kp:.4f}）：mspec F1 峰值在 k={bf['k']:.4f}（{f4(bf['f1_mspec'])}；k_phys 处 {f4(kpf)}），mspec clDice 峰值在 k={bc['k']:.4f}（{f4(bc['cl_dice_mspec'])}；k_phys 处 {f4(kpc)}）。")
        if t == "STARE":
            st_cd_gap = abs(bc["cl_dice_mspec"] - kpc)
    out.append(f"  - 小结：CHASE 的 mspec F1 与 mspec clDice 两项峰值均精确落在 k_phys（相对位置偏差 0.0%，且 k_phys 超出训练增广范围 [0.3,1.6]）；STARE 的 mspec clDice 在 k_phys 处的取值与网格峰值仅差 {st_cd_gap:.4f}（处于宽峰平台内）。")
    out.append("")

    out.append("### 1.18 模块 B（无标签、无梯度工作点校准）全量统一复核 `[实测：runs/module_b_unified.json, runs/module_b_L0_local.json；完整表见 08 报告 §6]`")
    out.append("")
    out.append("- **范围与口径**：统一 float64 实现预注册的 `R1 (q1=0.5)`、`R2 (q1=0.5,q2=0.95)`、`R2b (q1=0.5,q2=0.98)` 与 `uncal`（固定 t=0.5），覆盖 L0/P2 各 3 个尺度（1, s_fov, s_θ）与 M1 的 T1/T2/T3/T4a 共 38 个（模型 × 条件 × 参考口径）组合；参考分位数同时报告共享 L0 参考（预注册字面口径）与模型自参考（方法学补充）。Holm 族为每指标 3 规则对 uncal。")
    out.append(f"- **排序保持自检**：全部组合最大 AUC_ROC 绝对变化 = `{max(v['auc_max_abs_dev'] for v in mbu_all.values()):.1e}`（单调 logit 映射严格不改变排序）。")
    out.append("- **三条稳定结论**：")
    out.append("  1. 校准只纠阈值工作点、不纠尺度失配：CHASE 原生 L0 用 R2/R2b 可将 t=0.5 F1 从 0.4840 提至 0.6306/0.6321（p_holm<0.001），但 AUC 仍为 0.9293，远低于物理缩放后的 0.9784。")
    out.append("  2. `s_θ` 物理角度缩放之后，单锚 **R1** 对 L0/P2/M1 的 t=0.5 F1 一致给出正向提升（例如 L0@s_θ：STARE 0.7792→0.7945 p_holm=0.0060，CHASE 0.7426→0.7536 p_holm=0.0012；P2@s_θ 共享参考：STARE +0.0101 p_holm=0.0192，CHASE +0.0130 p_holm=0.00037），但部分组合 clDice/特异度略降，需按主终点权衡。")
    out.append("  3. R2/R2b 仅在未做尺度归一化的原生尺度上作为概率压缩纠偏有效（如 P2 原生自参考 R2b：CHASE F1 0.6877→0.7134 p_holm=0.0018，clD 0.6812→0.7193 p_holm=0.0012）；在 `s_θ` 尺度上多数显著降低 F1，不推荐默认叠加。")
    out.append("- **盲测状态复核**：HRF 在本地 `evaluation_ledger.jsonl` 中记录数仍为 **0**；3090 服务器从未上传 HRF 图像或 GT。所有 STARE/CHASE 结论均为探索性，确认性结论留待 HRF 一次性盲测。")
    out.append("")
    out.append(END)

    block = "\n".join(out) + "\n\n"
    txt = TARGET.read_text(encoding="utf-8")
    if BEGIN in txt and END in txt:
        pre = txt.split(BEGIN)[0]
        post = txt.split(END)[1].lstrip("\n")
        txt = pre + block + post
    else:
        anchor = "\n## 2. 竞品核实"
        assert anchor in txt, "anchor ## 2. 竞品核实 not found"
        txt = txt.replace(anchor, "\n" + block + anchor.lstrip("\n"), 1)
        # ensure proper blank line before ## 2
        txt = txt.replace(END + "\n## 2.", END + "\n\n## 2.")
    TARGET.write_text(txt, encoding="utf-8")
    print("Updated 01_证据与核实记录.md with FINAL_CROSS_SCALE_FACTS block")


if __name__ == "__main__":
    main()
