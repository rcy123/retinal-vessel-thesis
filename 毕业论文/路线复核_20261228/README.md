# 跨域分割探索实验复现

2026-12-28，全部代码仅对 DRIVE 开发池、STARE 和 CHASEDB1 工作。输出中的样本编号是公开数据集文件编号。压缩包省略原始图像、标注、权重和大型概率数组，复算需要本地项目和原有 runs 目录。原项目版本 f8bd68d，本轮没有修改其源代码、台账或预注册文件。

## 运行

在 Windows PowerShell 中进入本文件所在目录。默认使用项目根目录的 `udgw-framework` 和 `data`，数据目录应直接包含 CHASEDB1、STARE 和 DRIVE 子目录。可以用 `UDGW_ROOT`、`UDGW_DATA_ROOT` 分别指定其他框架和数据目录。旧版分散目录的现有数据路径仍可作为后备。

整套流程会在实验目录写入或更新同名结果，请保留首轮数据并在独立工作副本中复算。`cache` 内同名的 `.npy` 和 `.json` 均存在时会复用预测。更换权重时请使用新的实验目录。

~~~powershell
$env:PYTHONUTF8='1'
$env:ROUTE_CPU='4'
$py=Join-Path (Resolve-Path '..\..\udgw-framework') '.venv\Scripts\python.exe'
foreach($step in 'predict','evaluate','boundary','controls_predict','controls','ranking','generic','area','fusion','audit'){
    & $py -B -u "$step.py"
    if($LASTEXITCODE -ne 0){throw "$step failed"}
}
~~~

需要项目中 s2a_l0_maxpool、p2_scale_u03_16、m1_phys_x1、m2_x12 的本地运行记录，原有 P1、P2、M1 目标域概率，planb/m2_full/m2_full_results.json 内仅用于取得两域光学 k 的字段及 DRIVE 的 OOF 文件。前向由原仓库 planb_supp_12.infer_scaled 执行。输入图像等比例缩放，按每折预处理，128 像素滑窗、步长 64、batch 48、FP32。五折概率回到原图平均后按历史缓存格式统一存为 float16。评估时还原为 float32，处理分位数用 float64。所有方法复用同一批真实标注和 FOV。复算允许小量设备差异。附带的缓存元数据可核对模型配置、尺度、用时。

## 文件

- plan.md 是本轮首轮设计，extension.md 和 controls.md 记录看到首轮结果后追加的探索。generic.py 的固定尺度、水平翻转及自身面积对照、area.py 的归因试验均为事后追加。未冻结独立确认性检验。
- main 为第一标注者主分析。每个实验组按 fixed 或 matched 分开。matched 的 t 通过目标标注匹配宏平均特异度 0.9728，仅供诊断。main_paired.csv 给出第一轮各域每项主指标各八个双侧 Wilcoxon 的 Holm 校正。其他 paired 文件仅含描述性区间。比较均为 arm 减 ref，正负方向需按指标理解。
- boundary 对应边界与阈值处理，readers.csv 对应同一张图的两份标注。controls 收录两个观察者的双尺度、频率和 R1 等追加结果。generic 包含固定尺度、翻转和不依赖另一模型的面积对照。rank 的 AUC 为未二值化分数，其他指标一律按 P2mix 的逐图预测阳性像素数，不能混读成固定阈值结果。drive_oof 取原记录，验证两视图在尺度均为 1 且无额外后处理时退化为相同预测。
- 各组 macro 为图像宏平均，image 为逐图数据，paired 为配对统计。CHASE 每人两眼等权，按人推断。reader=1 与 reader=2 是相同图像的替代参考，不能合并成两倍样本。paired_effects.svg 以百分点呈现主分析中四组比较。audit.json 收录版本、数据完整性检查和文件指纹。运行日志提供进度和用时，最终数字以 CSV 为准。

## 方法代码

L0 是无随机尺度增广 U-Net。P2 是带尺度增广的 U-Net。M1 与 M2 分别是单层与双层条件化网络。M2 权重来自本地重训。full 为全物理缩放 s，mid 为 √s，one 为中间倍率的 M2 输入 k'=1。mix 将 full 和 mid 原图概率等权平均，M2 的 mid 按实际残差 k'=k√s 计算，mixOne 则将其改为 1。R1 使用本模型 DRIVE 各折验证图 FOV 内概率中位数的均值作为参考，逐幅调整 logit。无 R1 时一律保留未校准概率。

fov、wide、const、cap 均保留 full，第二视图分别取纯 FOV 直径比、原图、min(1,1.25s)、min(1,1.5s)。cap 在本组两域复用等价缓存。freq 取 full 的低频和 mid 的高频相加，Gaussian σ=k 原图像素。freqEqual 按 mix 的逐图阳性数选概率最高的像素。budget 与 mixOneBudget 使用 P2mix 的逐图阳性数，额外依赖 P2。fixed 后缀表示固定 0.5、0.75 两种输入倍率的平均，geomNative 为纯 FOV 直径比和原图平均，flip 为物理缩放水平翻转并翻回的概率与原视图平均。selfArea 取本模型中间尺度 k'=1 时预测的像素数，将两尺度平均图按得分取等量像素，fullByMid 对单尺度排名做同一处理。midOnly 仅用中间尺度，M2 此处使用 k'=1。

边界组中 base、T75、Tk 是 0.5、0.75、k/(1+k) 三个阈值。Guard 并回 base 骨架，Area 为使用对照掩膜阳性面积的概率排序。Smooth 为两次盒式滤波，Guided 为绿色通道引导的局部线性滤波。Sharp 为原概率加局部高频，Lift 以负局部斜率将绿色通道高频注入概率。LiftT 再用 Tk，LiftGuard 与 SharpGuard 还并回骨架。所有公式及对照详见 boundary.py。

thin_dice 为标注管径 ≤3 原图像素的分层 Dice，eq_dice 用 ≤3k 的近似角尺度等效层，均在对应标注层的两像素膨胀区内计预测。skel_recall 为标注骨架被预测覆盖的比例，skel_precision 为预测骨架位于标注内的比例。area_ratio 是预测面积/标注面积，fp_near_share 是假阳性中落入标注经十字结构元膨胀两次的范围所占比例。相同面积推断在 FOV 内按概率从高到低选择，边界并列按 NumPy argpartition 的顺序处理。

## 面积控制与无标注实现

area 表中 mean 为物理与中间尺度的均值，M2 的第二视图使用 k'=1。self 用中间尺度在 0.5 处的阳性像素数截取均值图。pool 把同域所有图集中排序，只使总面积相同，依赖整批无标注目标图。t60 将均值图以 0.6 二值化。mid 和 full 只用各自视图。single 用中间尺度估计面积，但只用 full 排序。M2kOwn 给中间尺度残差 k 并使用其自身预测面积，M2kSame 使用残差 k 做双视图排序，但以 k'=1 的中间尺度估计面积，额外需要一次推理。所有 self 版本均仅用本模型两次前向。

fusion.py 中的 dual_mask(full, mid, fov, rule="mean") 和 rule="self" 可直接作为单图推理后处理，两个输入都是回插到原图的五折平均概率，不读取标注。运行脚本时在既有缓存上核对 192 个判定结果。相同倍率不重复推理。模型指纹可从 cache 的 20 份元数据和运行目录追溯。
