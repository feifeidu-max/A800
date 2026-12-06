# 调研报告58：创新性与涨点突破路线

生成时间：2026-05-22  
目标：解决当前 RCCS 论文面临的两个核心问题：创新性不足、涨点不够。  
调研方式：使用 `arxiv-search` 技能检索，并精读少量高质量论文 PDF；同时复盘本项目历史实验，避免重复已经失败的路线。

## 0. 总判断

当前 RCCS 的主要问题不是“概念完全错”，而是方法层级还停留在监督路由：

```text
RCCS 当前解决的是：候选进 hard / partial / ignore 哪个训练通道。
但真正限制涨点的是：候选本身是否足够可靠。
```

所以如果继续围绕 `partial weight`、`soft-retain weight`、`singleton gate` 小范围搜索，大概率只能得到 0.1 到 0.5 个 HM 点的摆动，而且很容易在 ScanNet++ 上反向。要让论文更有创新性、涨点更有希望，方法需要从：

```text
Risk-Controlled Candidate Supervision
```

升级为：

```text
Evidence-Calibrated Risk-Controlled Candidate Supervision
```

更简单的论文名可以写成：

```text
Evidence-Calibrated Candidate Supervision, ECCS
```

核心区别是：

```text
旧 RCCS：候选已经来了，决定怎么用。
新 ECCS：先估计候选可信度，再决定怎么用。
```

这会让论文的贡献从“一个风险门控模块”升级为“候选证据质量建模框架”，创新性会明显强一层。

## 1. 精读论文一：GFS-VL

论文：Generalized Few-shot 3D Point Cloud Segmentation with Vision-Language Model  
来源：https://arxiv.org/abs/2503.16282

### 1.1 我读到的关键机制

GFS-VL 的核心不是简单把 3D VLM 输出塞进训练，而是一个质量优先流程：

```text
3D VLM raw pseudo-label
-> support prototype selection
-> adaptive infilling
-> novel-base mix
-> hard CE fine-tuning
```

原文把 3D VLM 定义为 `dense but noisy`，把 few-shot support 定义为 `precise yet sparse`。因此 GFS-VL 的本质是“用稀疏精确信号过滤稠密噪声信号”。

原文消融也支持这个判断：

```text
raw pseudo-label baseline: HM 33.28
+ pseudo-label selection: HM 38.35
+ adaptive infilling: HM 39.39
+ novel-base mix: HM 43.22
```

最大的收益来自伪标签质量提升，而不是 loss 端的小修小补。

### 1.2 对我们当前问题的启发

RCCS 现在做的是“不要让危险候选进入 hard CE”，这是对 GFS-VL 的合理修正。但它没有真正提升候选质量，所以涨点受限。

更强的改法应当是：

```text
先把候选可信度估准，再做风险路由。
```

这也是为什么继续调 soft-retain 权重意义有限：soft-retain 能改变监督强度，但不能判断候选到底是不是对的。

## 2. 精读论文二：RegionPLC

论文：RegionPLC: Regional Point-Language Contrastive Learning for Open-World 3D Scene Understanding  
来源：https://openaccess.thecvf.com/content/CVPR2024/html/Yang_RegionPLC_Regional_Point-Language_Contrastive_Learning_for_Open-World_3D_Scene_Understanding_CVPR_2024_paper.html

### 2.1 我读到的关键机制

RegionPLC 的核心是 region-level 3D-language association，而不是孤立点级判断。它先构造区域级 3D-language pairs，再用 region-aware point-discriminative contrastive loss 训练 3D 表征。

它特别强调两个问题：

```text
多源语言监督会互补，也会冲突。
高重叠区域中的冲突语言描述会混淆模型。
```

为此 RegionPLC 提出 SFusion，用低重叠、互补区域来融合多源语言监督，避免高度重叠区域里的重复和冲突信号压垮训练。

### 2.2 对我们当前问题的启发

这正好对应我们的 ScanNet++ 问题：

```text
candidate_size_on_ignore 大；
partial_to_hard 更高；
base_reject 更高；
同一个点或局部区域有多个 novel candidate；
错误候选不是随机噪声，而是局部冲突噪声。
```

因此，候选质量不能只看点级 `confidence/margin`。必须引入区域一致性：

```text
一个点的 novel candidate 是否可信，不只取决于它自己的相似度；
还取决于它所在局部区域是否也支持这个候选。
```

但历史实验已经说明在线 region 路线又慢又不稳。因此不能重复旧的 v3G/v3H，而应改成“离线或缓存式 region evidence”，避免训练期昂贵计算。

## 3. 精读论文三：OpenMask3D

论文：OpenMask3D: Open-Vocabulary 3D Instance Segmentation  
来源：https://proceedings.neurips.cc/paper_files/paper/2023/hash/d77b5482e38339a8068791d939126be2-Abstract-Conference.html

### 3.1 我读到的关键机制

OpenMask3D 的关键思路是：

```text
不要直接给每个点做 open-vocabulary 判断；
先预测 class-agnostic 3D mask；
再为每个 mask 聚合多视角 CLIP 特征；
最后用 mask-level feature 与 text query 匹配。
```

它的创新点在于把开放词表语义附着在 mask/instance 上。论文明确指出，点级 open-vocabulary feature 难以区分实例，mask-level 表示对 long-tail object 更有优势。

### 3.2 对我们当前问题的启发

我们的任务是 semantic segmentation，不是 instance segmentation，所以不能直接搬 OpenMask3D。完整接入 OpenMask3D 还需要 RGB-D、多视角、SAM/CLIP 特征和 instance mask proposal，工程量对当前阶段太大。

但它给了一个很强的论文方向：

```text
open-vocabulary novel evidence 最好不要只停留在 point-level。
如果没有完整 instance mask，也应当至少引入 object-like region / component。
```

对我们最现实的迁移方式是：

```text
不做完整 OpenMask3D；
只做轻量 object-like component consensus。
```

例如：对 baseline ignore 区域里的 candidate top1 进行连通组件聚合，计算每个组件的 candidate majority、region entropy、base conflict ratio，再把这些作为候选可信度的一部分。

## 4. 精读论文四：OpenScene

论文：OpenScene: 3D Scene Understanding with Open Vocabularies  
来源：https://openaccess.thecvf.com/content/CVPR2023/html/Peng_OpenScene_3D_Scene_Understanding_With_Open_Vocabularies_CVPR_2023_paper.html

### 4.1 我读到的关键机制

OpenScene 的核心是把 2D open-vocabulary feature back-project 到 3D，再训练 3D 网络蒸馏这些 dense features。它说明 3D open-vocabulary 能力的强来源往往不是 3D 点云本身，而是多视角 2D foundation model 的语义能力。

它的流程可以抽象为：

```text
2D dense open-vocabulary features
-> multi-view fusion to 3D points
-> 3D feature distillation
-> text-query similarity inference
```

### 4.2 对我们当前问题的启发

如果只追求最强上限，OpenScene/OpenMask3D 这类 2D-to-3D 语义缓存会非常有价值。但对当前两张 A800 和已有代码来说，它不是第一优先级。

原因：

```text
完整 2D feature lifting 工程变量太多；
训练前处理、存储、投影、相机参数都会引入新风险；
短期内很难判断涨点来自方法，还是来自额外 foundation model。
```

因此，OpenScene 更适合作为第二阶段“上限路线”，而不是马上替换当前主线。

短期可以借它的思想，而不是借它的工程：

```text
用已有 3D VLM / teacher / support prototype 形成多源证据；
先把多源证据质量建模做好；
等 ECCS 有收益后，再考虑接入 2D cache。
```

## 5. 精读论文五：SoftMatch

论文：SoftMatch: Addressing the Quantity-Quality Trade-off in Semi-supervised Learning  
来源：https://openreview.net/forum?id=ymt1zQXBDiF

### 5.1 我读到的关键机制

SoftMatch 讨论的是伪标签中的 quantity-quality trade-off：

```text
高阈值：质量高，但丢掉大量正确伪标签。
低阈值：数量多，但错误伪标签进入训练。
```

它不是用固定 hard threshold，而是用样本置信度分布构造 soft weighting。核心思想是：

```text
不要把伪标签二值化为用/不用；
根据置信度分布连续地给训练权重。
```

### 5.2 对我们当前问题的启发

RCCS 当前的 hard / partial / ignore 路由还是偏离散。v3U/v3AO 已经证明低权重 soft-retain 有价值，但固定权重不够稳。

因此 ECCS 应引入连续候选权重：

```text
candidate 不再只有 retain/block；
每个 candidate 都有 evidence-calibrated weight。
```

权重可以来自：

```text
候选置信度；
top1-top2 margin；
teacher agreement；
region consensus；
base conflict strength；
class-level history。
```

这比继续手工扫 `0.35 / 0.20 / 0.10` 更像一个论文方法。

## 6. 精读论文六：FreeMatch

论文：FreeMatch: Self-adaptive Thresholding for Semi-supervised Learning  
来源：https://openreview.net/forum?id=PDrUPTXJI_A

### 6.1 我读到的关键机制

FreeMatch 的核心是 self-adaptive threshold。它认为固定阈值或人工增长阈值不能反映模型学习状态，因此用 EMA 统计自动形成 global threshold 和 class-specific threshold。

它的关键点是：

```text
不同类别学习难度不同；
不同训练阶段需要不同阈值；
阈值应由模型当前学习状态自适应产生。
```

### 6.2 对我们当前问题的启发

我们现在最危险的做法之一，就是为 ScanNet200/ScanNet++ 或不同 split 手工调阈值。这样很容易被质疑为数据集特异性优化。

FreeMatch 给了更好的包装和实现方向：

```text
不是人工调每个数据集；
而是用每类候选历史统计自动产生 candidate threshold。
```

对 ECCS，可以维护每个 novel 类的 EMA：

```text
class_conf_ema[c]
class_margin_ema[c]
class_selected_ratio_ema[c]
class_base_conflict_ema[c]
```

然后动态调整该类候选进入 partial/hard 的门槛。这样既能处理 ScanNet++ 候选更重的问题，也能避免写成“针对 ScanNet++ 单独调参”。

## 7. 历史实验复盘：哪些路不应再走

结合原因分析 22、26、42、56、57，当前有几个结论很硬。

第一，不要继续扫单点 confidence / margin：

```text
M03/M04 first 高点被 repeat 否定；
说明点级阈值附近有偶然高点，但不稳定。
```

第二，不要继续做在线 region gate：

```text
v3G/v3H 训练慢，ScanNet++ 没过线；
在线 region 的诊断价值大于训练收益。
```

第三，不要把 static agreement 变成 hard gate：

```text
v3S 在 ScanNet200 强，但 ScanNet++ 崩；
说明 static-empty 在 ScanNet++ 可能包含有效 novel evidence。
```

第四，不要继续只调 soft-retain 固定权重：

```text
v3U/v3AO 说明 soft evidence 有价值；
但固定权重无法解决触发质量错误。
```

第五，不要马上接完整 OpenScene/OpenMask3D pipeline：

```text
工程变量太多；
不利于两张 A800 快速验证；
可以作为后续上限路线，不应作为下一步主线。
```

## 8. 新主方法：Evidence-Calibrated RCCS

推荐把下一版方法命名为：

```text
Evidence-Calibrated Risk-Controlled Candidate Supervision, E-RCCS
```

或者更短：

```text
Evidence-Calibrated Candidate Supervision, ECCS
```

### 8.1 方法一句话

ECCS 不再把 RCPL 候选直接送进 RCCS 路由，而是先估计每个 candidate 的证据质量，再用这个质量决定候选集合、监督权重和训练通道。

### 8.2 证据质量分数

对点 \(i\) 和 novel class \(c\)，定义候选证据分数：

\[
q_{i,c}
=
\alpha_s s_{i,c}
+\alpha_m m_{i,c}
+\alpha_t a_{i,c}
+\alpha_r r_{i,c}
-\alpha_b b_{i,c}
-\alpha_h h_c .
\]

各项含义：

```text
s_{i,c}: support/VLM prototype similarity
m_{i,c}: top1-top2 margin
a_{i,c}: teacher agreement
r_{i,c}: region or component consensus
b_{i,c}: base-conflict strength
h_c: class over-selection penalty
```

这比现在的 RCCS 强，因为它不只是问“有没有 base conflict”，而是把 candidate 的多源证据合成一个可信度。

### 8.3 自适应候选阈值

借鉴 FreeMatch，每个 novel 类维护 EMA 阈值：

\[
\tau_c(t)
=
\tau_g(t)\cdot
\frac{\mathrm{EMAConf}_c(t)}
{\max_{c'} \mathrm{EMAConf}_{c'}(t)+\epsilon}.
\]

其中：

```text
\tau_g(t): 全局候选质量 EMA
\mathrm{EMAConf}_c(t): 类别 c 的候选置信 EMA
```

直觉：

```text
容易学、候选质量高的类，可以要求更高阈值；
难学、候选稀缺的类，不要被固定阈值完全饿死。
```

### 8.4 连续候选权重

借鉴 SoftMatch，不再用固定 partial weight。候选权重为：

\[
w_{i,c}=\sigma\left(\frac{q_{i,c}-\tau_c(t)}{T}\right).
\]

训练时 partial-label loss 改为加权形式：

\[
\mathcal{L}_{partial}(i)
=
-\log
\sum_{c\in S_i}
\bar{w}_{i,c}p_\theta(c\mid x_i),
\]

其中：

\[
\bar{w}_{i,c}
=
\frac{w_{i,c}}{\sum_{c'\in S_i}w_{i,c'}+\epsilon}.
\]

这样，候选集合不是“硬选几个类”，而是一个带证据强弱的候选分布。

### 8.5 Base-preserving distillation

为了直接解决 ScanNet++ 上 Base/allAcc 容易掉的问题，引入轻量 base teacher distillation：

\[
\mathcal{L}_{baseKD}
=
T^2\mathrm{KL}
\left(
\mathrm{softmax}(z^{old}_{b}/T)
\;\|\;
\mathrm{softmax}(z^{new}_{b}/T)
\right).
\]

只在以下点上启用：

```text
baseline teacher 对 base 类高置信；
或 region 内 base majority 高；
或 RCCS 判定为 base-conflicting singleton。
```

它的作用是：

```text
允许 novel 学习，但不要让 novel candidate 破坏稳定 base boundary。
```

这比单纯 block 更柔和，也更像正式方法。

### 8.6 Region evidence 的低成本实现

历史在线 region 太慢，因此新路线不要做在线 kNN / superpoint 复杂计算。第一版建议：

```text
用 baseline ignore 区域上的 candidate top1 连通块或 voxel component 作为 pseudo-region；
每个 batch 内只做轻量 hash / connected component；
或者提前离线缓存 region_id。
```

region 统计只需要四个数：

```text
region_majority_class
region_majority_ratio
region_candidate_entropy
region_base_conflict_ratio
```

这能把 OpenMask3D/RegionPLC 的 “region/mask-level evidence” 思想迁移过来，但不引入完整外部 pipeline。

## 9. 论文创新性如何包装

当前 RCCS 的创新性写法是：

```text
We route candidate supervision into hard, partial, and ignore channels.
```

升级后可以写成：

```text
We propose an evidence-calibrated candidate supervision framework that estimates candidate reliability from semantic, spatial, temporal, and base-preservation evidence before routing it into the training objective.
```

这就不是简单调参了，而是四层贡献：

```text
1. Candidate reliability modeling：候选可信度显式建模。
2. Adaptive class-wise calibration：类别自适应阈值，避免数据集特异性调参。
3. Region-consensus evidence：把 open-vocabulary novel evidence 从点级提升到局部区域级。
4. Base-preserving candidate learning：用 base KD 保护原有决策边界。
```

更重要的是，这些模块都来自 GFS-VL 全链路中的真实痛点：

```text
VLM dense pseudo-label noisy；
support prototype sparse；
candidate partial pool 不稳定；
ScanNet++ base/novel 边界容易被扰动；
soft-retain 有用但固定权重不稳定。
```

## 10. 哪些模块最可能涨点

按“涨点概率 / 实现成本 / 论文创新性”综合排序：

| 优先级 | 模块 | 涨点概率 | 实现成本 | 创新性 | 判断 |
|---|---|---:|---:|---:|---|
| P0 | base-preserving KD + RCCS guard | 高 | 低中 | 中 | 最可能先把 ScanNet++ Base/HM 拉回来 |
| P0 | class-adaptive candidate threshold | 高 | 中 | 高 | 能摆脱数据集手调阈值嫌疑 |
| P1 | continuous evidence-calibrated partial weight | 中高 | 中 | 高 | 比固定 soft-retain weight 更像方法 |
| P1 | prototype EMA / candidate EMA | 中 | 中 | 中 | 解决 repeat 不稳定，可能减少方差 |
| P2 | offline region/component consensus | 中高 | 中高 | 高 | 最能提升创新性，但要避免旧 region 慢坑 |
| P3 | full OpenScene/OpenMask3D external cache | 潜在高 | 很高 | 高 | 不适合下一步立刻做主线 |

最建议先做的组合是：

```text
ECCS-lite = RCCS guard + class-adaptive threshold + continuous candidate weight + base KD
```

这是最可能在两张 A800 下快速见涨点的版本。

## 11. 两张 A800 下的实验收敛计划

### 11.1 第一阶段：不大改工程，先跑 ECCS-lite

目标：

```text
证明证据校准比固定 RCCS 路由更强。
```

实验矩阵：

| GPU | 数据集 | 方法 | split | 目的 |
|---|---|---|---|---|
| A800-6 | ScanNet200 | v3J guard | regis1 | 当前主线参考 |
| A800-7 | ScanNet++ | v3J guard | regis1 | 当前主线参考 |
| A800-6 | ScanNet200 | ECCS-lite | regis1 | 看是否不伤 200 |
| A800-7 | ScanNet++ | ECCS-lite | regis1 | 看是否修复 ++ Base/HM |

ECCS-lite 包含：

```text
class-adaptive threshold；
continuous partial weight；
base-conflict singleton 不 hard；
base teacher KD；
不加 region。
```

通过标准：

```text
ScanNet200 HM 不低于 v3J；
ScanNet++ HM 高于 v3J 或 paper；
ScanNet++ Base 不再出现明显下滑；
训练统计中 candidate_size 不暴涨，base_reject 后 Novel 不 collapse。
```

### 11.2 第二阶段：加入 prototype EMA

目标：

```text
降低 repeat 方差，解决 online candidate 轨迹漂移。
```

实验矩阵：

| GPU | 数据集 | 方法 | split |
|---|---|---|---|
| A800-6 | ScanNet200 | ECCS-lite + prototype EMA | regis1/regis3 |
| A800-7 | ScanNet++ | ECCS-lite + prototype EMA | regis1/regis3 |

判断：

```text
如果 regis3 不掉，说明 EMA 可能真正提高稳定性；
如果只 regis1 好，regis3 掉，说明还只是偶然高点。
```

### 11.3 第三阶段：offline region/component consensus

目标：

```text
把 RegionPLC/OpenMask3D 的 region/mask-level 证据思想引入，但不走旧在线 region 慢路线。
```

第一版只做 logging：

```text
记录 region_majority_ratio；
记录 region_candidate_entropy；
记录 region_base_conflict_ratio；
按这些指标分桶看 Val 变化和训练统计。
```

如果 logging 显示高 region consensus 桶更可靠，再训练：

| GPU | 数据集 | 方法 | split |
|---|---|---|---|
| A800-6 | ScanNet200 | ECCS + region consensus | regis1 |
| A800-7 | ScanNet++ | ECCS + region consensus | regis1 |

### 11.4 第四阶段：扩到 full5

只有满足以下条件才扩 full5：

```text
至少两个 split 正向；
ScanNet++ 不出现 Base/allAcc 大跌；
HM 均值预计能超过 paper 至少 0.5pp；
训练时间没有回到旧 region 18h 级别。
```

扩展顺序：

```text
P0: ScanNet++ regis1/3/5
P1: ScanNet200 regis1/3/5
P2: 两数据集 full5
```

## 12. 预期涨点空间

保守估计：

```text
ECCS-lite 如果有效，ScanNet++ HM 有希望从 0.3178/0.3193 提到 0.323 到 0.330。
ScanNet200 可能维持 0.440 到 0.446，不一定大涨。
```

中等乐观估计：

```text
如果 class-adaptive threshold + base KD 同时生效，ScanNet++ Base 能回到 0.60 左右，Novel 不低于 0.217，HM 可到 0.322 到 0.335。
```

更大涨点需要 region/component consensus：

```text
如果 region consensus 能稳定过滤 ScanNet++ 错误候选，Novel 可能上 0.225+，HM 可能到 0.335+。
```

但不应一开始承诺大涨，因为当前系统最难的是 ScanNet++ split variance。

## 13. 最终建议

下一步不要继续把论文主线写成 RCCS v3J/v3U 的小改版。建议转向：

```text
Evidence-Calibrated Candidate Supervision
```

论文主张从：

```text
我们阻止危险候选进入 hard loss
```

升级为：

```text
我们显式估计候选证据质量，并基于证据质量自适应地构造候选集合、候选权重和监督通道。
```

最值得马上实现的版本：

```text
ECCS-lite:
1. 保留 RCCS guard；
2. 加 class-adaptive threshold；
3. 加 continuous candidate weight；
4. 加 base-preserving KD；
5. 暂时不加 region。
```

如果 ECCS-lite 在 ScanNet++ 上能修复 Base/HM，论文创新性和涨点都会比现在更稳。如果它只小涨或不涨，再上 offline region/component consensus，而不是回去扫 soft-retain 权重。

## 14. 参考来源

- GFS-VL：https://arxiv.org/abs/2503.16282
- RegionPLC：https://openaccess.thecvf.com/content/CVPR2024/html/Yang_RegionPLC_Regional_Point-Language_Contrastive_Learning_for_Open-World_3D_Scene_Understanding_CVPR_2024_paper.html
- OpenMask3D：https://proceedings.neurips.cc/paper_files/paper/2023/hash/d77b5482e38339a8068791d939126be2-Abstract-Conference.html
- OpenScene：https://openaccess.thecvf.com/content/CVPR2023/html/Peng_OpenScene_3D_Scene_Understanding_With_Open_Vocabularies_CVPR_2023_paper.html
- SoftMatch：https://openreview.net/forum?id=ymt1zQXBDiF
- FreeMatch：https://openreview.net/forum?id=PDrUPTXJI_A
