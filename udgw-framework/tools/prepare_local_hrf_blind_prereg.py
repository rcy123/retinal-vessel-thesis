"""Generate HRF blind pre-registration V2 after local M2 retraining (NO HRF GT or model inference touched).

Why V2 is methodologically clean and necessary:
- V1 (commit c2dfdc2) froze on 2026-12-25 and its blind run started on the rented 3090 server at 13:37.
- At 14:01 the server instance became network-unreachable DURING the pre-GT forward inference stage.
  Server blind ledger was 0 at last contact; local authoritative blind ledger remains 0 to this moment;
  NO HRF metric was ever computed or viewed and HRF GT was never read for scoring. HRF blind status is intact.
- The server stayed unreachable for >3 days (presumed stopped/released). M2's 5 fold weight files existed only on it.
- Therefore M_star = M2(x12) is retrained locally on 4060 from the EXACT SAME 5 config files whose config_hash
  values match runs/planb/m2_probe/m2_probe_selection.json bit-for-bit (asserted here again).
- Architecture (M2 x12), all 9 arms, geometry formulas, R1 rule, metric families, Holm sizes and subgroup rules
  are 100% UNCHANGED from V1. Only checkpoint file paths/sha256, training hardware provenance, and local direct
  ledger write path are updated.

This script touches ONLY: checkpoint files, DRIVE-domain OOF CSVs (non-blind), RGB geometry summary JSON from P0,
and the pre-registration markdown / manifest JSON. It NEVER touches HRF images or HRF GT.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from udgw.config import RunConfig  # noqa: E402
from udgw.stats import paired_test  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def model_state_info(ckpt_path: Path) -> tuple[str, str, dict]:
    import torch
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_hash = ck.get("config_hash")
    ms = ck["model_state"]
    h = hashlib.sha256()
    for k in sorted(ms.keys()):
        t = ms[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(np.asarray(t.numpy()).tobytes())
    return cfg_hash, h.hexdigest(), (ck.get("best") or {})


def read_oof_f1_cld(csv_path: Path) -> dict[str, tuple[float, float]]:
    out = {}
    with open(csv_path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[str(r["image_id"])] = (float(r["f1"]), float(r["cl_dice"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-md", default="PRE_REGISTRATION_HRF_BLIND.md")
    ap.add_argument("--out-manifest", default="runs/hrf_blind_prereg_manifest.json")
    args = ap.parse_args()

    # 1. Verify winner configs still match server original config hashes bit-for-bit
    sel = json.loads((ROOT / "runs/planb/m2_probe/m2_probe_selection.json").read_text(encoding="utf-8"))
    for f in range(5):
        c = RunConfig.load(ROOT / f"configs/m2/winner_fold{f}.json")
        assert c.config_hash() == sel["winner_configs"][f]["config_hash"], f"config hash mismatch fold {f}"

    # 2. Verify retrained M2 checkpoints and source-val probs exist; compare OOF with server original M2
    m2_files = []
    for f in range(5):
        bp = ROOT / f"runs/m2_x12/fold_{f}/best.pt"
        vp = ROOT / f"runs/m2_x12/fold_{f}/eval_val/probs_val.npz"
        assert bp.exists(), f"missing retrained M2 weight {bp}"
        assert vp.exists(), f"missing retrained M2 val probs {vp}"
        m2_files.append(bp)

    oof_orig = read_oof_f1_cld(ROOT / "runs/oof_m2_x12.csv")
    oof_retr = read_oof_f1_cld(ROOT / "runs/oof_m2_x12_local_retrain.csv")
    assert set(oof_orig) == set(oof_retr) and len(oof_orig) == 20
    ids = sorted(oof_orig)
    st_f1 = paired_test(np.array([oof_retr[i][0] for i in ids]), np.array([oof_orig[i][0] for i in ids]))
    st_cd = paired_test(np.array([oof_retr[i][1] for i in ids]), np.array([oof_orig[i][1] for i in ids]))
    oof_cmp = {
        "orig_server_m2_oof_f1_t05": float(np.mean([oof_orig[i][0] for i in ids])),
        "retrain_local_m2_oof_f1_t05": float(np.mean([oof_retr[i][0] for i in ids])),
        "orig_server_m2_oof_cld_t05": float(np.mean([oof_orig[i][1] for i in ids])),
        "retrain_local_m2_oof_cld_t05": float(np.mean([oof_retr[i][1] for i in ids])),
        "paired_f1_diff": float(st_f1["mean_diff"]), "paired_f1_p": float(st_f1["p_value"]),
        "paired_cld_diff": float(st_cd["mean_diff"]), "paired_cld_p": float(st_cd["p_value"]),
    }

    # 3. Collect exact local files loaded by hrf_blind_run.py (load_fold_models prefers best.pt then best_infer.pt)
    def resolve_ckpt(rel_dir: str, f: int) -> Path:
        p1 = ROOT / rel_dir / f"fold_{f}" / "best.pt"
        p2 = ROOT / rel_dir / f"fold_{f}" / "best_infer.pt"
        if p1.exists():
            return p1
        assert p2.exists(), f"neither {p1} nor {p2} exists"
        return p2

    groups = {
        "L0": ("runs/s2a_l0_maxpool", [resolve_ckpt("runs/s2a_l0_maxpool", f) for f in range(5)]),
        "B1(P2)": ("runs/p2_scale_u03_16", [resolve_ckpt("runs/p2_scale_u03_16", f) for f in range(5)]),
        "Mstar": ("runs/m2_x12", m2_files),
    }
    manifest_files = {}
    lines_sha = []
    for gname, (d, paths) in groups.items():
        lines_sha.append(f"\n**{gname}**（目录 `{d}`）：")
        for p in paths:
            rel = p.relative_to(ROOT).as_posix()
            fsha = sha256_file(p)
            csha, tsha, best = model_state_info(p)
            manifest_files[rel] = {"file_sha256": fsha, "model_state_sha256": tsha, "config_hash": csha}
            lines_sha.append(f"- `{rel}`: sha256 `{fsha}`，config_hash `{csha[:16]}...`，model_state sha256 `{tsha[:16]}...`")

    p0 = json.loads((ROOT / "runs/p0_fov_audit/summary.json").read_text(encoding="utf-8"))
    d_opt_drive = 535.381905
    rho_ref = d_opt_drive / 45.0
    d_hrf_mean = p0["datasets"]["HRF"]["fitted_circle_diam_mean_px"]
    d_hrf_min = p0["datasets"]["HRF"]["fitted_circle_diam_min_px"]
    d_hrf_max = p0["datasets"]["HRF"]["fitted_circle_diam_max_px"]

    md = f"""# HRF 一次性盲测预注册（确认性实验最终冻结文件，版本 V2）

> **V2 冻结日期**：2026-12-28（在本地重训 M2 权重就绪后、在**任何 HRF 模型推理或 HRF GT 读取打分**之前生成并 git commit）。
> 上游预注册：`PRE_REGISTRATION_PLAN_B.md` §5 预先写死的参评臂产生规则与口径规则；方案 B 结果锚点 `M2_VERDICT = UPGRADE_ADOPTED`（`x12`）→ 机械确定 **M_star = M2(x12)**（该架构选择于 2026-12-25 完成，绝不因 HRF 改变）。

## 0. 为什么存在 V2（与 V1 的关系及盲测纯洁性审计声明）

1. **V1 的执行与中断事实**：V1 于 2026-12-25 提交冻结（commit `c2dfdc2`）。当日 13:37 在租用的 3090 服务器启动盲测批次；**约 14:01 服务器实例发生网络层失联**（TCP 60776 拒绝连接、Ping 超时，且持续至 12-28 仍未恢复）。最后确认的监控状态（失联前）显示：盲测脚本处于**第 5 组基础前向推理阶段（`P_MS_K1`），尚未读取任何 HRF GT 文件**，服务器盲测台账 `blind` 记录数为 **0**。
2. **HRF 盲测集纯洁性完好（已实测核验）**：本地权威台账 `runs/protocol/evaluation_ledger.jsonl` 中 `role='blind'` 记录数至今为 **0**；`runs/protocol/registry.json` 中 HRF 保持 `role='blind', status='clean'`；**从未有任何 HRF 指标被计算或查看，HRF GT 从未被读取用于打分**。因此 V1 的中断**没有消耗 HRF 的盲测身份**，不构成“看过盲测结果后改方法”。
3. **为何必须重训 M2 并更新权重哈希**：V1 选定的 `M_star = M2(x12)` 的 5 折权重仅保存在该失联服务器上，本地当时未回传权重副本（其指标与 OOF CSV 已完整归档，不受影响）。在服务器持续不可达且无新外部服务器的情况下，按方案 B 既定授权改由**本地 RTX 4060** 完成重训与盲测。
4. **M2 重训的等价性与范围**：
   - 重训配置 `configs/m2/winner_fold0..4.json` 由 V1 同一配方生成，脚本已断言其 **5 个 `config_hash` 与服务器当时训练记录 `runs/planb/m2_probe/m2_probe_selection.json` 中的哈希逐位完全一致**；训练 seed、预算（12ep×8000）、增广范围 U(0.3,1.6)、超参与模型结构均未改动。
   - 因跨 GPU 型号（3090 → 4060）及 cuDNN 非确定性，重训后权重数值与原服务器权重存在正常数值差异，故文件 sha256 更新；**L0 与 P2(B1) 权重完全沿用原权重未重训**（本地 P2 为仅去除优化器状态的推理态副本 `best_infer.pt`，其 `model_state` 与原 `best.pt` 完全一致）。
   - 新旧两版 M2 在域内 DRIVE OOF（n=20，非盲测）上的对照审计：F1(t=0.5) 原服务器 = `{oof_cmp['orig_server_m2_oof_f1_t05']:.4f}` vs 本地重训 = `{oof_cmp['retrain_local_m2_oof_f1_t05']:.4f}`（配对 Δ = `{oof_cmp['paired_f1_diff']:+.4f}`，Wilcoxon p = `{oof_cmp['paired_f1_p']:.3g}`）；clDice(t=0.5) 原服务器 = `{oof_cmp['orig_server_m2_oof_cld_t05']:.4f}` vs 本地重训 = `{oof_cmp['retrain_local_m2_oof_cld_t05']:.4f}`（Δ = `{oof_cmp['paired_cld_diff']:+.4f}`，p = `{oof_cmp['paired_cld_p']:.3g}`）。
5. **相对 V1 的变更边界（仅限以下三项，其余与 V1 一字不差）**：
   - ① `M_star` 5 折权重的本地文件路径与 sha256 更新为本地重训文件（L0/P2 记录本地实际加载文件 sha256）；
   - ② 盲测执行与数据位置改为**纯本地**（HRF 图像与 GT **全程不离开本机**）；
   - ③ 台账与注册表直接原子写入本地权威 `runs/protocol/`（省去服务器副本合并环节）。
   - **9 个参评臂清单与顺序、逐图 s_θ 与 k 公式、FOV 掩码、R1 校准规则与自参考口径、滑窗超参、主/参考口径、检验族构成与 Holm 族大小、病理亚组定义与盲测后叠加图选图规则全部与 V1 完全相同。** V1 原文可通过 `git show c2dfdc2:PRE_REGISTRATION_HRF_BLIND.md` 查验。

## 1. 参评模型目录与精确权重指纹（本地实测 sha256）

- **M_star = `M2(x12)`**（`phys_band_filter='x12'`）：`runs/m2_x12`（本地重训，5 折）
- **L0 骨干**：`runs/s2a_l0_maxpool`（原权重）；**B1 (P2) 骨干**：`runs/p2_scale_u03_16`（原权重的推理态副本）。
- 启动器 `tools/run_local_hrf_blind.py` 将在启动盲测前逐文件断言下表 sha256 完全一致，且校验 git 工作区干净、预注册 commit 已冻结：

{chr(10).join(lines_sha)}

## 2. FOV 掩码与几何缩放口径（仅依赖 RGB 与 P0 已审计 PNG，不依赖任何 GT 或模型输出）

- **FOV 掩码文件**：统一读取 P0 已生成并经人工叠加图核验的 45 个掩码 PNG（本地 `runs/p0_fov_audit/hrf_fov_masks/<subset>_<stem>_fov.png`），直接本地原样加载；加载时校验其与即时 RGB 几何重估掩码的 IoU > 0.99（实测最小 IoU 写入盲测 manifest）。
- **参考角采样密度 ρ_ref**：DRIVE 全部 40 张图经 `fit_circle_interior` 光学圆拟合直径均值 `D_opt_DRIVE = 535.381905 px`（θ_DRIVE=45°）→ `ρ_ref = 11.89737568 px/deg`（与 `hrf_blind_run.py` 内计算逐位一致的公式）。
- **HRF 每张图 i**：`D_opt,i = 2 × r_fit,i`（对第 i 张 RGB 图运行同一 `fit_circle_interior` 得到的光学圆直径）；`ρ_HRF,i = D_opt,i / 60.0`（HRF 标称视场角 θ=60°）。
- **逐图物理量**：`k_HRF,i = ρ_HRF,i / ρ_ref`，`s_θ,i = ρ_ref / ρ_HRF,i = 1 / k_HRF,i`（全程使用未四舍五入的 float64 数值参与缩放与推理）。
- **RGB 几何预算的范围**（与 GT 和模型无关）：HRF 光学圆直径均值 `{d_hrf_mean:.2f} px`（范围 `{d_hrf_min:.2f}`–`{d_hrf_max:.2f}`），`k_HRF` 均值约 `4.57`，`s_θ` 均值约 `0.2188`（精确 float64 由运行时从 RGB 即时拟合计算并写入 manifest）。
- **thin_eq 物理等效细血管层固定阈值**：统一取固定常数 `k_eq = mean_i(k_HRF,i)`（约 4.5695，精确值运行时计算），`thin_eq` 管径上限 = `3.0 × k_eq`（原生像素），对所有参评臂一致。

## 3. 固定参评的 9 个臂（同一批次一次性全部跑完，不删减、不补跑）

1. `H-L0-NATIVE`：L0 5 折集成，HRF 原像素尺度推理（k 不使用）。
2. `H-B1-NATIVE`：P2（尺度增广 U(0.3,1.6)）5 折集成，HRF 原像素尺度推理。
3. `H-L0-S_TH`：L0 5 折集成，每张图按自身 `s_θ,i` 缩放 RGB 后推理，概率双线性插值回原尺寸后做 5 折平均。
4. `H-B3`：P2 5 折集成，按 `s_θ,i` 缩放 RGB 后推理并回插值平均（外置物理缩放 + 增广骨干参照）。
5. `H-Mstar-K`：M_star（M2(x12)）5 折集成，HRF 原像素尺度推理，向模块输入逐图 `k_HRF,i`（内部物理频域条件化路线）。
6. `H-Mstar-S_TH`：M_star 5 折集成，按 `s_θ,i` 缩放 RGB 后推理并回插值平均，模块输入残差 `k = s_θ,i × k_HRF,i`（≈1.0）。
7. `H-Mstar-K-R1`：`H-Mstar-K` 的集成概率图经冻结的 **R1（q1=0.5 单锚 logit 平移）** 校准；参考分位数 `Q_ref(0.5)` 取自 **M_star 自身 5 折源域留出验证概率（self_ref）**（目录 `runs/m2_x12/fold_k/eval_val/probs_val.npz`），计算方式与 `module_b_calibration.load_source_ref_quantiles` 完全一致。
8. `H-Mstar-S_TH-R1`：`H-Mstar-S_TH` 的集成概率图经同一冻结 R1（同一 `M_star` self_ref 的 `Q_ref(0.5)`）校准。
9. `H-Mstar-K1`：M_star 5 折集成，HRF 原像素尺度推理，给 `k = 1.0`（`H-Mstar-K` 的同权重 k 消融对照）。

- **推理滑窗参数**：与各模型 config 的 `infer.patch_size=128`、`stride=64`、执行脚本 `batch_size=48`、`amp=False` 一致（FP32）。
- **概率保存与度量网格**：全部指标在原 HRF 图像尺寸 `(W, H)` 与上述 FOV 掩码内、对原始 GT 计算。

## 4. 指标、统计检验与亚组（写死，盲测后不改）

- **主确认口径**：固定阈值 **`t=0.5`**（无监督部署口径），双主终点 **`F1` 与 `clDice`**；同时报告阈值无关 `AUC_ROC`、`AUC_PR`，及 SE、SP、surface-based HD95（越小越好）、原生管径层 recall/Dice 与 `thin_eq` recall/Dice。
- **参考口径**：协议诊断匹配特异度 `mspec`（`target_sp=0.9728`）的 F1/clDice 等，作为参考并列报告。
- **统计方法**：以单张图像为配对单元（全样本 **n=45**）；双侧 Wilcoxon 符号秩（`zero_method='wilcox'`），5000 次 bootstrap 95% CI（seed=0），rank-biserial r；单次盲测不报 mean±SD，不写无统计支撑的“显著”。
- **主确认性检验族（每族按 F1、clDice 分开各自 Holm 校正，α=0.05；t=0.5 主确认，mspec 参考同法列出）**：
  - **族 A（每指标族大小 4）**：
    1. `H-L0-S_TH − H-L0-NATIVE`；
    2. `H-B3 − H-B1-NATIVE`；
    3. `H-L0-S_TH − H-B1-NATIVE`；
    4. `H-B3 − H-L0-S_TH`。
  - **族 B（每指标族大小 2）**：
    1. `H-Mstar-K − H-Mstar-K1`；
    2. `H-Mstar-K − H-B1-NATIVE`。
- **事前 MDE 与效应报告**：引用协议既有事前最小可检测效应参考（配对 OOF 估计的 clDice MDE≈0.0048 量级作参照说明），主报告逐对比对给出点估计 Δ 与 95% bootstrap CI（不做事后 MDE）。
- **病理亚组分层（预注册次要分析）**：healthy / glaucoma / diabetic_retinopathy 各 **n=15**。报告各臂 macro 指标与族 A、族 B 在亚组内的配对 Wilcoxon（亚组内 Holm 校正），明确标注为分层次要分析，不替代 n=45 主确认结论。

## 5. 台账原子写入与一次性保护机制（本地直接写入）

- 盲测前断言本地权威目录 `runs/protocol/` 中 `registry.json` 的 HRF `role == 'blind'` 且 `evaluation_ledger.jsonl` 中 `has_blind('HRF') == False`；否则立即拒绝运行。
- **代码结构强制“推理先于 GT”**：所有缩放几何与 9 个臂的概率图全部在内存中计算完成后，才首次读取 HRF GT 文件计算指标。
- 全部 CSV、汇总 JSON、概率 NPZ 与盲测后叠加图 PNG 写盘并通过非空文件核验后，才直接向本地权威台账 `runs/protocol/evaluation_ledger.jsonl` **追加唯一一条 `role='blind', dataset='HRF'` 批次记录**，并把本地 `runs/protocol/registry.json` 中 HRF 改为 `role='exploratory', status='probed'`。任何二次盲测均会被框架双重拒绝。

## 6. 盲测后叠加图生成规则（盲测完成后执行，纯展示用，不改动任何结果）

- 比较臂：组合臂 `H-Mstar-S_TH-R1` 相对裸基线 `H-L0-NATIVE`（固定阈值 **t=0.5**）。
- 行选取规则（与补充③一致）：按 `F1(组合臂) − F1(L0 基线)` 升序取最接近 25%、50%、75% 分位索引的 3 张图，再按 `clDice(组合臂) − clDice(L0 基线)` 升序取最差的第 1、2 张（失败/退化案例）。
- 列固定 6 列：原图+GT 轮廓、`H-L0-NATIVE`、`H-B1-NATIVE`、`H-L0-S_TH`、`H-Mstar-K`、`H-Mstar-S_TH-R1`（全部二值化于 t=0.5）。
- 盲测完成后允许：整理表格、生成上述预注册叠加图、撰写讨论与局限性分析；**不允许**再修改网络结构、重训权重、更改 s_θ/k 公式、更改校准规则或补跑其它阈值/臂来替换主结论。
"""
    out_md = ROOT / args.out_md
    out_md.write_text(md, encoding="utf-8")
    out_man = ROOT / args.out_manifest
    out_man.parent.mkdir(parents=True, exist_ok=True)
    out_man.write_text(json.dumps({
        "version": "V2",
        "v1_superseded_commit": "c2dfdc2",
        "mstar_dir": "runs/m2_x12",
        "mstar_tag": "M2(x12)",
        "l0_dir": "runs/s2a_l0_maxpool",
        "b1_dir": "runs/p2_scale_u03_16",
        "oof_retrain_vs_orig": oof_cmp,
        "files": manifest_files,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("WROTE", out_md, "and", out_man, "n_ckpts=", len(manifest_files))
    print("OOF retrain vs orig:", oof_cmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
