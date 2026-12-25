# HRF 一次性盲测预注册（确认性实验最终冻结文件）

> 冻结时间：2026-12-25（在 HRF 上传到服务器、以及任何 HRF 模型推理/指标计算之前生成并 git commit）。
> 上游预注册：`PRE_REGISTRATION_PLAN_B.md` §5 预先写死的参评臂产生规则与口径规则。本文件按该机械规则生成并填入唯一确定的 `M_star` 与精确权重哈希。
> 方案 B 结果锚点：M2 判定 `M2_VERDICT = UPGRADE_ADOPTED`（入选探路结构 `x12`）→ 按规则机械确定 **M_star = M2(x12)**。

## 1. 参评模型目录与精确权重指纹（服务器 sha256）

- **M_star = `M2(x12)`**，模型权重目录（服务器相对仓库根目录）：`runs/m2_x12`
- **L0 骨干**：`runs/s2a_l0_maxpool`；**B1 (P2) 骨干**：`runs/p2_scale_u03_16`。
- 全部参评 5 折 checkpoint sha256（HRF 上传前由启动器在服务器实测逐位断言一致后才允许上传 HRF 并启动盲测）：

- `runs/s2a_l0_maxpool/fold_0/best.pt`: `848281fa405ff15791208d50d4d75d89cdfc3993f973d98c4b04294b8490b2eb`
- `runs/s2a_l0_maxpool/fold_1/best.pt`: `5a51863e73e49e80a1001f680419e20ea6b6a98faf18a7475d5d3493e0366b71`
- `runs/s2a_l0_maxpool/fold_2/best.pt`: `08a7f790e4caa5601fc1c3961e611222aaf23cc6b3ef0368a4c16ab9ca2915d2`
- `runs/s2a_l0_maxpool/fold_3/best.pt`: `d664910f5eb3bc7e9cc30bacf19164e8def4dc0d3d6dcdbc321d2d6db07e5285`
- `runs/s2a_l0_maxpool/fold_4/best.pt`: `7ac4b1ea6e5573966acf960ff231a54c4a9951fc04f1a88ca573b5234a27a76a`
- `runs/p2_scale_u03_16/fold_0/best.pt`: `d22b68c44930f7a5eef609aeacf3c7d941d27ecc977270e912d5514fd2cf2304`
- `runs/p2_scale_u03_16/fold_1/best.pt`: `654330902f3407d4fe819057f56c35172d97ace297b08fc788b69ee19c28ba05`
- `runs/p2_scale_u03_16/fold_2/best.pt`: `1f122a9538958390fce3bb189d39ff7a8ec0d7bca48c73f854b1f5c15f131f7c`
- `runs/p2_scale_u03_16/fold_3/best.pt`: `656e2f6634bfa66ccdaa59400ccbcef296deb0838948fb51b6d9fbe9f6d700ae`
- `runs/p2_scale_u03_16/fold_4/best.pt`: `5a094f312d05ca6998b2818a8c3e7e748f25ca2717b9ea1680288c4019eabb3c`
- `runs/m2_x12/fold_0/best.pt`: `fc63bbe1c321e7bfe20efb7696c79478af0a53f61974323dcdf4527836a85d40`
- `runs/m2_x12/fold_1/best.pt`: `7589cace9f534ac6dcf276e589d41b0bdbabc90fbbaa1a39e9e737e13b24422d`
- `runs/m2_x12/fold_2/best.pt`: `01e95e375db2e307e879c3033540dc4fa2f36a28ae414e9959a8064a894ebeff`
- `runs/m2_x12/fold_3/best.pt`: `a57e19bc46aebc09a716a210aadc641eddf00702c1ce9ec734dd3dcdf52f9316`
- `runs/m2_x12/fold_4/best.pt`: `096b3f79a42ef8f528aaa7a1d28825319914173b252c88b7402179a2a23e56bf`

## 2. FOV 掩码与几何缩放口径（仅依赖 RGB 与 P0 已审计 PNG，不依赖任何 GT 或模型输出）

- **FOV 掩码文件**：统一读取 P0 已生成并经人工叠加图核验的 45 个掩码 PNG（本地 `runs/p0_fov_audit/hrf_fov_masks/<subset>_<stem>_fov.png`），上传至服务器隔离目录后原样加载；加载时校验其与即时 RGB 几何重估掩码的 IoU > 0.99（实测最小 IoU 将写入盲测 manifest）。
- **参考角采样密度 ρ_ref**：DRIVE 全部 40 张图经 `fit_circle_interior` 光学圆拟合直径均值 `D_opt_DRIVE = 535.381905 px`（θ_DRIVE=45°）→ `ρ_ref = 11.89737568 px/deg`（与 `hrf_blind_run.py` 内计算逐位一致的公式）。
- **HRF 每张图 i**：`D_opt,i = 2 × r_fit,i`（对第 i 张 RGB 图运行同一 `fit_circle_interior` 得到的光学圆直径，r_fit 与 P0 审计使用同一函数与半径余量参数）；`ρ_HRF,i = D_opt,i / 60.0`（HRF 标称视场角 θ=60°）。
- **逐图物理量**：`k_HRF,i = ρ_HRF,i / ρ_ref`，`s_θ,i = ρ_ref / ρ_HRF,i = 1 / k_HRF,i`（全程使用未四舍五入的 float64 数值参与缩放与推理）。
- **RGB 几何预算的范围**（仅为光学圆拟合结果，与 GT 和模型无关）：HRF 光学圆直径均值 `3261.9377 px`（范围 `3260.57`–`3262.98`），`k_HRF` 均值 `4.56955`（范围 `4.5676`–`4.5710`），`s_θ` 均值 `0.21884`（范围 `0.21877`–`0.21893`）。
- **thin_eq 物理等效细血管层固定阈值**：为保证 45 张图在 GT 上对应的像素子集对所有臂完全一致，统一取固定常数 `k_eq = mean_i(k_HRF,i) = 4.56954791`，即 `thin_eq` 管径上限 = `3.0 × k_eq`（原生像素），`mid_eq` 上限 = `6.0 × k_eq`。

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

- **推理滑窗参数**：与各模型训练 config 的 `infer.patch_size=128`、`stride=64`、`batch_size=48`、`amp=False` 一致（FP32）。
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

## 5. 台账原子写入与一次性保护机制

- 盲测前断言服务器盲测专用协议目录（从本地权威 `runs/protocol/` 复制）中 `registry.json` 的 HRF `role == 'blind'` 且 `evaluation_ledger.jsonl` 中 `has_blind('HRF') == False`；否则立即拒绝运行。
- **代码结构强制“推理先于 GT”**：所有缩放几何与 9 个臂的概率图全部在内存中计算完成后，才首次读取 HRF GT 文件计算指标。
- 全部 CSV、汇总 JSON、概率 NPZ 与盲测后叠加图 PNG 写盘并通过非空文件核验后，才向台账 **追加唯一一条 `role='blind', dataset='HRF'` 批次记录**，并把 `registry.json` 中 HRF 改为 `role='exploratory', status='probed'`。
- 返回本地后把同一条台账记录与更新后的 `registry.json` 合并回本地权威 `runs/protocol/`，确保本地台账中 HRF blind 记录数为 **1**，任何二次盲测都会被框架拒绝。

## 6. 盲测后叠加图生成规则（盲测完成后执行，纯展示用，不改动任何结果）

- 比较臂：主组合臂 `H-Mstar-S_TH-R1` 相对裸基线 `H-L0-NATIVE`（固定阈值 **t=0.5**）。
- 行选取规则（与补充③一致）：按 `F1(组合臂) − F1(L0 基线)` 升序取最接近 25%、50%、75% 分位索引的 3 张图，再按 `clDice(组合臂) − clDice(L0 基线)` 升序取最差的第 1、2 张（失败/退化案例）。
- 列固定 6 列：原图+GT 轮廓、`H-L0-NATIVE`、`H-B1-NATIVE`、`H-L0-S_TH`、`H-Mstar-K`、`H-Mstar-S_TH-R1`（全部二值化于 t=0.5）。
- 盲测完成后允许：整理表格、生成上述预注册叠加图、撰写讨论与局限性分析；**不允许**再修改网络结构、重训权重、更改 s_θ/k 公式、更改校准规则或补跑其它阈值/臂来替换主结论。

