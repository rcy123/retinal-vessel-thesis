"""Generate PRE_REGISTRATION_HRF_BLIND.md from frozen Plan B verdicts and frozen checkpoint hashes.

Run AFTER all Plan B experiments have completed and BEFORE uploading HRF to server or running HRF inference.
Reads HRF RGB ONLY for optical circle diameters (same as P0 geometry audit); NEVER reads HRF GT.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from udgw.data import discover, load_rgb  # noqa: E402
from udgw.fov import fit_circle_interior  # noqa: E402

SSH = ["C:/Windows/System32/OpenSSH/ssh.exe", "-F", "D:/undergraduate_files/udgw_deploy/ssh_config",
       "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "udgw3090"]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")


def remote_sha256(rel_paths: list[str]) -> dict[str, str]:
    code = (
        "import sys,json,hashlib,base64\n"
        "paths=json.loads(base64.b64decode(sys.argv[1]).decode('utf-8'))\n"
        "out={}\n"
        "for p in paths:\n"
        "    h=hashlib.sha256()\n"
        "    with open('/hy-tmp/udgw-work/udgw-framework/'+p,'rb') as f:\n"
        "        for ch in iter(lambda: f.read(1048576), b''): h.update(ch)\n"
        "    out[p]=h.hexdigest()\n"
        "print(json.dumps(out))\n"
    )
    b64_args = base64.b64encode(json.dumps(rel_paths).encode("utf-8")).decode("ascii")
    b64_code = base64.b64encode(code.encode("utf-8")).decode("ascii")
    cmd = f"echo {b64_code} | base64 -d | /hy-tmp/udgw-work/venv/bin/python - {b64_args}"
    r = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=120, env=ENV)
    if r.returncode != 0:
        raise RuntimeError(f"remote sha256 failed: {r.stderr}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    m2f = json.loads((ROOT / "runs/planb/m2_full/m2_full_results.json").read_text(encoding="utf-8"))
    wmeta = json.loads((ROOT / "runs/planb/m2_winner_meta.json").read_text(encoding="utf-8"))
    verdict = m2f["M2_VERDICT"]
    if verdict == "UPGRADE_ADOPTED":
        mstar_tag = f"M2({wmeta['winner_arch_tag']})"
        mstar_dir = f"runs/{wmeta['run_name']}"
    else:
        mstar_tag = "M1(phys_band_filter=x1)"
        mstar_dir = "runs/m1_phys_x1"

    rel_ckpts = []
    for sub in ("runs/s2a_l0_maxpool", "runs/p2_scale_u03_16", mstar_dir):
        for k in range(5):
            rel_ckpts.append(f"{sub}/fold_{k}/best.pt")
    shas = remote_sha256(rel_ckpts)

    # Geometry from HRF RGB only (no GT read; same as P0)
    data_root = Path(os.environ.get("UDGW_DATA_ROOT", "D:/undergraduate_files/paper/VesselSeg-Pytorch-master/dataset"))
    dr_idx = discover(data_root, "DRIVE")
    d_opt_drive = float(np.mean([2.0 * fit_circle_interior(load_rgb(dr_idx.get(sid).image))[2] for sid in dr_idx.ids()]))
    rho_ref = d_opt_drive / 45.0

    hr_index = discover(data_root, "HRF")
    hr_ids = sorted(hr_index.ids())
    d_opt_hr = [2.0 * fit_circle_interior(load_rgb(hr_index.get(sid).image))[2] for sid in hr_ids]
    k_list = [(d / 60.0) / rho_ref for d in d_opt_hr]
    s_list = [1.0 / k for k in k_list]
    k_eq_const = float(np.mean(k_list))
    fov_dir_local = ROOT / "runs/p0_fov_audit/hrf_fov_masks"
    n_fov_pngs = len(list(fov_dir_local.glob("*_fov.png")))
    assert n_fov_pngs == 45, f"expected 45 audited FOV PNGs, got {n_fov_pngs}"

    lines = []
    w = lines.append
    w("# HRF 一次性盲测预注册（确认性实验最终冻结文件）")
    w("")
    w(f"> 冻结时间：2026-12-25（在 HRF 上传到服务器、以及任何 HRF 模型推理/指标计算之前生成并 git commit）。")
    w(f"> 上游预注册：`PRE_REGISTRATION_PLAN_B.md` §5 预先写死的参评臂产生规则与口径规则。本文件按该机械规则生成并填入唯一确定的 `M_star` 与精确权重哈希。")
    w(f"> 方案 B 结果锚点：M2 判定 `M2_VERDICT = {verdict}`（入选探路结构 `{wmeta['winner_arch_tag']}`）→ 按规则机械确定 **M_star = {mstar_tag}**。")
    w("")

    w("## 1. 参评模型目录与精确权重指纹（服务器 sha256）")
    w("")
    w(f"- **M_star = `{mstar_tag}`**，模型权重目录（服务器相对仓库根目录）：`{mstar_dir}`")
    w("- **L0 骨干**：`runs/s2a_l0_maxpool`；**B1 (P2) 骨干**：`runs/p2_scale_u03_16`。")
    w("- 全部参评 5 折 checkpoint sha256（HRF 上传前由启动器在服务器实测逐位断言一致后才允许上传 HRF 并启动盲测）：")
    w("")
    for p in rel_ckpts:
        w(f"- `{p}`: `{shas[p]}`")
    w("")

    w("## 2. FOV 掩码与几何缩放口径（仅依赖 RGB 与 P0 已审计 PNG，不依赖任何 GT 或模型输出）")
    w("")
    w("- **FOV 掩码文件**：统一读取 P0 已生成并经人工叠加图核验的 45 个掩码 PNG（本地 `runs/p0_fov_audit/hrf_fov_masks/<subset>_<stem>_fov.png`），上传至服务器隔离目录后原样加载；加载时校验其与即时 RGB 几何重估掩码的 IoU > 0.99（实测最小 IoU 将写入盲测 manifest）。")
    w(f"- **参考角采样密度 ρ_ref**：DRIVE 全部 40 张图经 `fit_circle_interior` 光学圆拟合直径均值 `D_opt_DRIVE = {d_opt_drive:.6f} px`（θ_DRIVE=45°）→ `ρ_ref = {rho_ref:.8f} px/deg`（与 `hrf_blind_run.py` 内计算逐位一致的公式）。")
    w("- **HRF 每张图 i**：`D_opt,i = 2 × r_fit,i`（对第 i 张 RGB 图运行同一 `fit_circle_interior` 得到的光学圆直径，r_fit 与 P0 审计使用同一函数与半径余量参数）；`ρ_HRF,i = D_opt,i / 60.0`（HRF 标称视场角 θ=60°）。")
    w("- **逐图物理量**：`k_HRF,i = ρ_HRF,i / ρ_ref`，`s_θ,i = ρ_ref / ρ_HRF,i = 1 / k_HRF,i`（全程使用未四舍五入的 float64 数值参与缩放与推理）。")
    w(f"- **RGB 几何预算的范围**（仅为光学圆拟合结果，与 GT 和模型无关）：HRF 光学圆直径均值 `{float(np.mean(d_opt_hr)):.4f} px`（范围 `{min(d_opt_hr):.2f}`–`{max(d_opt_hr):.2f}`），`k_HRF` 均值 `{float(np.mean(k_list)):.5f}`（范围 `{min(k_list):.4f}`–`{max(k_list):.4f}`），`s_θ` 均值 `{float(np.mean(s_list)):.5f}`（范围 `{min(s_list):.5f}`–`{max(s_list):.5f}`）。")
    w(f"- **thin_eq 物理等效细血管层固定阈值**：为保证 45 张图在 GT 上对应的像素子集对所有臂完全一致，统一取固定常数 `k_eq = mean_i(k_HRF,i) = {k_eq_const:.8f}`，即 `thin_eq` 管径上限 = `3.0 × k_eq`（原生像素），`mid_eq` 上限 = `6.0 × k_eq`。")
    w("")

    w("## 3. 固定参评的 9 个臂（同一批次一次性全部跑完，不删减、不补跑）")
    w("")
    w("1. `H-L0-NATIVE`：L0 5 折集成，HRF 原像素尺度推理（k 不使用）。")
    w("2. `H-B1-NATIVE`：P2（尺度增广 U(0.3,1.6)）5 折集成，HRF 原像素尺度推理。")
    w("3. `H-L0-S_TH`：L0 5 折集成，每张图按自身 `s_θ,i` 缩放 RGB 后推理，概率双线性插值回原尺寸后做 5 折平均。")
    w("4. `H-B3`：P2 5 折集成，按 `s_θ,i` 缩放 RGB 后推理并回插值平均（外置物理缩放 + 增广骨干参照）。")
    w(f"5. `H-Mstar-K`：M_star（{mstar_tag}）5 折集成，HRF 原像素尺度推理，向模块输入逐图 `k_HRF,i`（内部物理频域条件化路线）。")
    w("6. `H-Mstar-S_TH`：M_star 5 折集成，按 `s_θ,i` 缩放 RGB 后推理并回插值平均，模块输入残差 `k = s_θ,i × k_HRF,i`（≈1.0）。")
    w(f"7. `H-Mstar-K-R1`：`H-Mstar-K` 的集成概率图经冻结的 **R1（q1=0.5 单锚 logit 平移）** 校准；参考分位数 `Q_ref(0.5)` 取自 **M_star 自身 5 折源域留出验证概率（self_ref）**（目录 `{mstar_dir}/fold_k/eval_val/probs_val.npz`），计算方式与 `module_b_calibration.load_source_ref_quantiles` 完全一致。")
    w("8. `H-Mstar-S_TH-R1`：`H-Mstar-S_TH` 的集成概率图经同一冻结 R1（同一 `M_star` self_ref 的 `Q_ref(0.5)`）校准。")
    w("9. `H-Mstar-K1`：M_star 5 折集成，HRF 原像素尺度推理，给 `k = 1.0`（`H-Mstar-K` 的同权重 k 消融对照）。")
    w("")
    w("- **推理滑窗参数**：与各模型训练 config 的 `infer.patch_size=128`、`stride=64`、`batch_size=48`、`amp=False` 一致（FP32）。")
    w("- **概率保存与度量网格**：全部指标在原 HRF 图像尺寸 `(W, H)` 与上述 FOV 掩码内、对原始 GT 计算。")
    w("")

    w("## 4. 指标、统计检验与亚组（写死，盲测后不改）")
    w("")
    w("- **主确认口径**：固定阈值 **`t=0.5`**（无监督部署口径），双主终点 **`F1` 与 `clDice`**；同时报告阈值无关 `AUC_ROC`、`AUC_PR`，及 SE、SP、surface-based HD95（越小越好）、原生管径层 recall/Dice 与 `thin_eq` recall/Dice。")
    w("- **参考口径**：协议诊断匹配特异度 `mspec`（`target_sp=0.9728`）的 F1/clDice 等，作为参考并列报告。")
    w("- **统计方法**：以单张图像为配对单元（全样本 **n=45**）；双侧 Wilcoxon 符号秩（`zero_method='wilcox'`），5000 次 bootstrap 95% CI（seed=0），rank-biserial r；单次盲测不报 mean±SD，不写无统计支撑的“显著”。")
    w("- **主确认性检验族（每族按 F1、clDice 分开各自 Holm 校正，α=0.05；t=0.5 主确认，mspec 参考同法列出）**：")
    w("  - **族 A（每指标族大小 4）**：")
    w("    1. `H-L0-S_TH − H-L0-NATIVE`；")
    w("    2. `H-B3 − H-B1-NATIVE`；")
    w("    3. `H-L0-S_TH − H-B1-NATIVE`；")
    w("    4. `H-B3 − H-L0-S_TH`。")
    w("  - **族 B（每指标族大小 2）**：")
    w("    1. `H-Mstar-K − H-Mstar-K1`；")
    w("    2. `H-Mstar-K − H-B1-NATIVE`。")
    w("- **事前 MDE 与效应报告**：引用协议既有事前最小可检测效应参考（配对 OOF 估计的 clDice MDE≈0.0048 量级作参照说明），主报告逐对比对给出点估计 Δ 与 95% bootstrap CI（不做事后 MDE）。")
    w("- **病理亚组分层（预注册次要分析）**：healthy / glaucoma / diabetic_retinopathy 各 **n=15**。报告各臂 macro 指标与族 A、族 B 在亚组内的配对 Wilcoxon（亚组内 Holm 校正），明确标注为分层次要分析，不替代 n=45 主确认结论。")
    w("")

    w("## 5. 台账原子写入与一次性保护机制")
    w("")
    w("- 盲测前断言服务器盲测专用协议目录（从本地权威 `runs/protocol/` 复制）中 `registry.json` 的 HRF `role == 'blind'` 且 `evaluation_ledger.jsonl` 中 `has_blind('HRF') == False`；否则立即拒绝运行。")
    w("- **代码结构强制“推理先于 GT”**：所有缩放几何与 9 个臂的概率图全部在内存中计算完成后，才首次读取 HRF GT 文件计算指标。")
    w("- 全部 CSV、汇总 JSON、概率 NPZ 与盲测后叠加图 PNG 写盘并通过非空文件核验后，才向台账 **追加唯一一条 `role='blind', dataset='HRF'` 批次记录**，并把 `registry.json` 中 HRF 改为 `role='exploratory', status='probed'`。")
    w("- 返回本地后把同一条台账记录与更新后的 `registry.json` 合并回本地权威 `runs/protocol/`，确保本地台账中 HRF blind 记录数为 **1**，任何二次盲测都会被框架拒绝。")
    w("")

    w("## 6. 盲测后叠加图生成规则（盲测完成后执行，纯展示用，不改动任何结果）")
    w("")
    w("- 比较臂：主组合臂 `H-Mstar-S_TH-R1` 相对裸基线 `H-L0-NATIVE`（固定阈值 **t=0.5**）。")
    w("- 行选取规则（与补充③一致）：按 `F1(组合臂) − F1(L0 基线)` 升序取最接近 25%、50%、75% 分位索引的 3 张图，再按 `clDice(组合臂) − clDice(L0 基线)` 升序取最差的第 1、2 张（失败/退化案例）。")
    w("- 列固定 6 列：原图+GT 轮廓、`H-L0-NATIVE`、`H-B1-NATIVE`、`H-L0-S_TH`、`H-Mstar-K`、`H-Mstar-S_TH-R1`（全部二值化于 t=0.5）。")
    w("- 盲测完成后允许：整理表格、生成上述预注册叠加图、撰写讨论与局限性分析；**不允许**再修改网络结构、重训权重、更改 s_θ/k 公式、更改校准规则或补跑其它阈值/臂来替换主结论。")
    w("")

    out_p = ROOT / "PRE_REGISTRATION_HRF_BLIND.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    meta_out = {
        "mstar_tag": mstar_tag, "mstar_dir": mstar_dir, "m2_verdict": verdict,
        "ckpt_sha256": shas, "prereg_path": str(out_p),
    }
    (ROOT / "runs/planb/hrf_prereg_meta.json").write_text(json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {out_p}")
    print(f"M_star = {mstar_tag}, dir = {mstar_dir}")


if __name__ == "__main__":
    main()
