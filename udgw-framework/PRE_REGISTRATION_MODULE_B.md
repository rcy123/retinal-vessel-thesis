# 模块 B（无标签、无梯度、零权重更新工作点校准）预注册

> 冻结时间：2026-12-24 22:07（UTC+8）｜在任何模块 B 校准后的目标域指标计算之前写定并 git commit。
> 性质：本阶段先在探索性目标域（STARE 全 20 图、CHASEDB1 全 28 图 / 14 受试者）检验模块 B 候选规则。
> 所有规则均为固定分位点锚点的确定性映射，**不使用任何目标域 GT、不做反向传播、不更新模型权重**；因此同一目标图像的校准函数只依赖该图像预测概率自身与源域参考分布。

## 1. 源域参考分布（防泄漏）

- 对 L0 每个 fold $f\in\{0..4\}$，读取其 `runs/s2a_l0_maxpool/fold_{f}/eval_val/probs_val.npz`（该 fold 训练时未参与梯度更新的 4 张 DRIVE 留出验证图），取每张图**官方 FOV 掩码内**的概率值。
- 给定分位点 $q$，源域参考值定义为 $Q_{\text{ref}}(q) = \frac{1}{5}\sum_{f=0}^{4}\operatorname{mean}_{\text{4 val imgs}}\operatorname{quantile}_{q}(p_{f,i}[\text{FOV}_i])$（逐图分位数后取均值，再对 5 折取均值）。
- 目标域被校准对象为**当前评测口径的集成概率图 $P_{\text{ens}}$**（5 折平均后回插值到原生分辨率的概率图，已存于 `probs_ens.npz`），其分位点为 $Q_{\text{tgt}}(q) = \operatorname{quantile}_{q}(P_{\text{ens}}[\text{FOV}_{\text{tgt}}])$（在目标原图官方 FOV 内计算）。随后对整图 $P_{\text{ens}}$ 逐像素施加同一单调映射 $g(\cdot)$，最后仍只用原图 GT 与原图官方 FOV 评测。

## 2. 预注册的候选映射（全部报告，不择优隐藏）

记 $\ell(p) = \ln\!\frac{\operatorname{clip}(p,10^{-4},1-10^{-4})}{1-\operatorname{clip}(p,10^{-4},1-10^{-4})}$，$\sigma$ 为 sigmoid。

- **B-uncal（未校准对照）**：$g(p)=p$，固定阈值 `t = 0.5`。这是模块 B 必须超越的直接基线。
- **R1（背景分位单锚 logit 平移）**：$q_1=0.5$（FOV 中位像素，血管像素占比约 5–15%，故中位为纯背景）。$\Delta = \ell(Q_{\text{ref}}(0.5)) - \ell(Q_{\text{tgt}}(0.5))$，$g(p) = \sigma(\ell(p) + \Delta)$。无超参可调。
- **R2（双锚点 logit 仿射：背景中位 + 高分位血管峰）**：$q_1=0.5, q_2=0.95$。$a = \operatorname{clip}\!\left(\frac{\ell(Q_{\text{ref}}(q_2)) - \ell(Q_{\text{ref}}(q_1))}{\max(\ell(Q_{\text{tgt}}(q_2)) - \ell(Q_{\text{tgt}}(q_1)),\,0.05)},\,0.25,\,4.0\right)$，$b = \ell(Q_{\text{ref}}(q_1)) - a\,\ell(Q_{\text{tgt}}(q_1))$，$g(p) = \sigma(a\,\ell(p) + b)$。无超参可调。
- **R2 敏感性变体（如实并列报告）**：R2b 用 $q_2 = 0.98$（其余与 R2 完全一致）。
- **诊断上界（非部署方法，仅作参照列出，不与上述规则竞争排名）**：oracle 匹配特异度（target sp=0.9728）阈值口径。

## 3. 测试组合（固定清单）

在两种输入测试尺度上检验：
1. 原生目标像素尺度（L0 `s = 1.0` 的集成概率，`runs/cross_baseline` 或 `runs/p1_scale` `s_1.0000` —— 使用 `runs/p1_scale` `s_1.0000` 保证同一概率管线口径一致）；
2. 物理角度缩放尺度（L0 `s = s_θ`：STARE `0.6712`、CHASE `0.3896` 的 `probs_ens.npz`）。

以及模块 B 与物理角度归一化的组合（第 2 项 + R1 / R2）正是检验“频率轴平移与概率工作点漂移能否被两个独立机制分别纠正”的核心证据。

## 4. 指标、统计单元与检验

- 统一阈值 `t = 0.5`（模块 B 的目标就是**让固定阈值 0.5 重新变得有效**），报 `F1`、`cl_dice`、`thin_recall`、`sp`、`se`；同时报阈值无关 `auc_roc` 与 `auc_pr` 验证校准不破坏排序质量（单调变换严格保持 AUC 不变，作为数值自检项：`abs(AUC_cal − AUC_uncal) < 1e-5` 必须成立）。
- 统计单元：STARE 图像（n=20）；CHASEDB1 主检验受试者均值（n=14），图像级 n=28 次要报告。
- 配对双侧 Wilcoxon（`zero_method="wilcox"`），**比较族 = 同一数据集同一指标（F1、cl_dice）下的 3 个规则对 B-uncal 的配对比较（R1、R2、R2b）做 Holm 校正**；另报 5000 次 bootstrap 95% CI（seed=0）与 rank-biserial。α=0.05。
- 单次确定性映射，无种子重复，不报 mean±SD。
