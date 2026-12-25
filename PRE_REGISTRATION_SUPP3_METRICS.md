# 补充③（完整指标表与预测叠加/失败案例图）预注册

> 冻结时间：2026-12-25（在离线计算补充③的完整指标与绘制任何图像前写定并 git commit）。
> 范围：仅使用本地已经落盘的 DRIVE OOF 概率（L0、P2、M1）与 STARE/CHASE 集成概率（L0、P2、M1 各条件 `probs_ens.npz`）以及补充①②生成的概率文件。**不触碰 HRF，不重新训练任何模型，不重新跑 GPU 推理。**

## 1. 指标清单与口径

- 复用 `src/udgw/metrics.py::evaluate_image`（口径与协议 v1.2 完全一致）：
  - 像素/排序指标：`f1`、`se`、`sp`、`auc_roc`、`auc_pr`；
  - 拓扑与边界：`cl_dice`、surface-based `hd95`（边界表面距离，非旧版全体前景像素 p95）；
  - 原图像素管径层：`thin_recall/thin_dice`（≤3 原生 px）、`mid_recall/mid_dice`（(3,6] px）、`thick_recall/thick_dice`（>6 px）。
- 两套阈值口径并列报告：固定 `t=0.5` 与匹配特异度 `sp_target=0.9728`（`threshold_for_spec_fast`）。
- **DRIVE 等效物理管径层**（补充物理跨相机可比性，补充报告 `thin_eq_recall`、`thin_eq_dice`）：调用 `evaluate_image(..., thin_max=3.0 * k_eq, mid_max=6.0 * k_eq)`，其中 `k_eq` 为被评测 GT 像素网格相对 DRIVE 的角采样密度比——对原图 GT（STARE/CHASE/DRIVE OOF）取 `k_eq = ppd_target_official / ppd_DRIVE_official`（DRIVE OOF 为 1.0；STARE≈1.49；CHASE≈2.5669，各目标固定常数，故同一目标内 GT 子集对所有方法固定）。并报告 `thin_eq_gt_pixels`（该层 GT 像素均值）以说明物理意义。
- **自检**：对每个载入的 `probs_ens.npz` / OOF 数组，计算出的 `t=0.5` F1 与同目录已存 `metrics.json`（若有 `at_0.5.f1`）差值绝对值必须 < 0.001，否则报错中止。

## 2. 统计检验族（预注册固定，避免挑指标）

- 统计单元：STARE 图像（n=20）、CHASE 受试者均值（n=14）、DRIVE OOF 图像（n=20）。
- 补充指标集合固定为 6 个：`se`、`sp`、`auc_pr`、`hd95`、`thin_dice`、`thin_eq_recall`（F1 与 clDice 已在主报告检验，本表完整列出但不并入额外挑显著族）。
- 对每个数据集在 `mspec` 主口径下检验下列预注册比较对（在 `supp_metrics` 族内对全部比较对 × 6 个补充指标统一做一次全局 Holm 校正，α=0.05，同时给出未校正 p 供参考——采用保守的全族 Holm 防止多重比较质疑）：
  - 跨域：`L0 s_θ − L0 native`、`B3(P2 s_θ) − B1(P2 native)`、`M1-T2 − M1-T1`、`M1-T2 − B1(P2 native)`，共 4 对；
  - 域内 DRIVE OOF：`P2(B1) − L0`、`M1 − L0`、`M1 − B1`，共 3 对。

## 3. 可视化样本与窗口选择规则（纯算法，不看图挑选，全部列共用同一窗口）

- **跨域分割叠加对比图（STARE、CHASEDB1 各 1 张）**：
  - 列（固定 6 列）：`[原图+GT轮廓]`、`L0 native (t_m)`、`B1=P2 native (t_m)`、`L0 s_θ (t_m)`、`B3=P2 s_θ (t_m)`、`M1-T2 (t_m)`，二值化统一使用**该列自己的 mspec 阈值 `t_m`**（图内右上角标注 t_m 与该图 F1）。
  - 叠加色标（固定）：TP=绿色半透明 `(0,210,90,α)`，FP（误检）=红橙色 `(240,60,30,α)`，FN（漏检）=蓝色 `(40,130,255,α)`；底图为原 RGB 亮度调暗至 0.45 倍以便叠加色清晰。
  - **行选择（固定 5 行）**：
    1. 按 `dF1_i = F1(B3, t_m) − F1(L0 native, t_m)` 升序排序全部目标图，取最接近 25% 分位索引 `round(0.25*(n-1))` 的图（代表获益偏小样本）；
    2. 同排序取最接近 50% 中位数索引 `round(0.50*(n-1))` 的图（典型中位样本）；
    3. 同排序取最接近 75% 分位索引 `round(0.75*(n-1))` 的图（代表获益偏大样本）；
    4. 按 `dClD_i = clDice(B3, t_m) − clDice(L0 native, t_m)` 升序排列，取**第 1 个**（最差退化案例 1，单列标注 failure case）；
    5. 同排序取**第 2 个**（最差退化案例 2，单列标注 failure case）。
  - **局部放大图**：对上述 5 行各自另出一张放大对比图（6 列共用同一放大窗口，放大 3 倍）。窗口选取：在官方 FOV 内以步长 16 px 滑动 `128×128` 窗口（靠近边缘时平移到贴边合法坐标），最大化 **`GT 物理细血管像素（原生 caliber ≤ 3.0*k_tgt）且未被 L0 native（t_m）检出` 的像素数**（即基线漏检细血管最集中的位置）；若全为 0 则取 FOV 中心。
- **域内 DRIVE OOF 对比图（1 张）**：
  - 列固定 4 列：`原图+GT`、`L0 OOF (t=0.5)`、`B1(P2) OOF (t=0.5)`、`M1 OOF (t=0.5)`；色标同上。
  - 样本选择不看效果：直接按 `image_id` 字典序取第 2、10、18 张（固定位置）。
- **管径分层 Dice 条形图**：STARE 与 CHASE 各 1 张 SVG + PNG，对比上述跨域 5 个方法臂（`L0 native`、`B1`、`L0 s_θ`、`B3`、`M1-T2`）在 `t=0.5` 下的 `thin_dice`、`mid_dice`、`thick_dice`（同层固定 GT 像素集合，标注定义）。
- 所有图输出到 `毕业论文/figures_planb/`（同时保存 PNG 与生成元数据 JSON 记录每张图选中的 `image_id`、排序分数、阈值 `t_m` 与裁剪坐标），并生成一份由脚本直读 JSON 生成的汇总 Markdown 表 `09_补充实验_完整指标与可视化.md`（跨域补充指标完整表、域内补充指标完整表、图件索引与解读；补充①②④与 M2 的最终汇总报告待各自完成后另写 `10`）。
