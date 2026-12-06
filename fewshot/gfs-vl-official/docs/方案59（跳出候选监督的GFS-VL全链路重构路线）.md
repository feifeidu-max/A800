# 方案59：跳出候选监督的 GFS-VL 全链路重构路线

生成时间：2026-05-23  
当前动作：已停止 `v3ar2_eccs_staged_until_full5_20260522` 当前实验，不再推进 RCCS/ECCS 方向。  
新目标：回到 GFS-VL 原文全链路，寻找候选监督之外、更上游、更有创新性且更可能涨点的优化入口。

---

## 0. 当前判断

这一阶段需要明确切换研究重心：

```text
不再继续优化 RCCS / ECCS / candidate routing / partial retain / singleton guard。
这些方法本质都还在回答同一个问题：
伪标签或候选标签来了以后，应该怎样进入训练损失。
```

但近期实验已经说明，这个环节的收益正在接近上限：

1. 候选监督路由能控制风险，但不能从根本上提升 VLM 候选本身的语义质量。
2. 固定阈值、软保留、region gate、candidate fusion 都容易在 ScanNet200 与 ScanNet++ 之间出现反向。
3. 当前最明显的瓶颈不是“怎么使用伪标签”，而是 GFS-VL 的最终 3D segmentor 是否真正吸收了 VLM 的语义结构。

因此下一阶段应该从 GFS-VL 的更上游链路重新开始：

```text
GFS-VL 原文链路：

Base segmentor pretraining
-> add novel classifier head
-> 3D VLM raw prediction
-> support-prototype pseudo-label selection
-> adaptive infilling
-> novel-base mix
-> hard-label fine-tuning
-> base+novel joint inference
```

过去我们主要死磕的是：

```text
pseudo-label selection / adaptive infilling 之后，
标签如何进入 hard / partial / ignore loss。
```

现在应该转向：

```text
novel classifier head 如何注册，
base/novel logits 如何对齐，
文本类别语义如何进入最终 segmentor，
VLM 表征如何蒸馏到 3D backbone，
support patch 如何更有效地改变 feature space。
```

---

## 1. 停止当前实验

已精准停止当前 tag：

```text
v3ar2_eccs_staged_until_full5_20260522
```

停止前状态：

```text
Stage2 v3V candidate_fusion 已完成。
Stage3 region_prior_ultralight 正在训练。
```

已确认：

```text
pgrep -af "[v]3ar2_eccs_staged_until_full5_20260522"
```

无残留进程。后续不再基于该实验自动推进。

---

## 2. 为什么必须跳出 RCCS/ECCS

### 2.1 近期实验暴露的问题

Stage2 v3V candidate fusion 的已完成结果：

| 数据集 | split | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|---:|
| ScanNet200 | regis1 | 0.3917 | 0.6793 | 0.3151 | 0.4305 |
| ScanNet200 | regis3 | 0.3936 | 0.6895 | 0.3147 | 0.4321 |
| ScanNet++ | regis1 | 0.3322 | 0.5592 | 0.1809 | 0.2734 |
| ScanNet++ | regis3 | 0.3781 | 0.6172 | 0.2187 | 0.3230 |

对比早前 ECCS-lite / v3J / v3U 稳定点：

1. ScanNet200 没有稳定超过强基线。
2. ScanNet++ 的 split 方差仍然很大。
3. 对候选集合做 fusion、gate、soft retain，只是在“候选已经来了以后”改变监督形式，不能保证候选语义本身更好。

这说明当前主战场选错了。继续在这个环节微调，很可能只能得到小幅波动，且论文上容易被看成大规模调参。

### 2.2 GFS-VL 真正没有充分利用的东西

GFS-VL 说自己利用了 3D VLM，但它主要把 VLM 用作：

```text
生成伪标签的 teacher。
```

最终训练的 segmentor 仍然是：

```text
PTv3 backbone + base linear head + novel linear head
```

代码里 `RegisTrainSegmentor` 的结构非常直接：

```python
self.seg_head = nn.Linear(backbone_out_channels, num_base_classes)
self.novel_seg_head = nn.Linear(backbone_out_channels, num_novel_classes, bias=False)
seg_logits = torch.cat([base_seg_logits, novel_seg_logits], dim=1)
```

这意味着一个关键问题：

```text
GFS-VL 用 VLM 产生监督信号，
但最终 novel classifier head 并没有天然继承 VLM 的文本语义结构。
```

novel head 在少量 support 与 noisy pseudo labels 下被拉起来，base head 则来自充分预训练。二者在初始化来源、训练强度、logit 尺度、语义几何上都不一致。

这比“伪标签怎么路由”更底层。

---

## 3. 精读五篇论文后的新启发

这里不再把五篇论文用于论证 RCCS/ECCS，而是重新映射到 GFS-VL 的其他链路。

### 3.1 GFS-VL 原文

GFS-VL 的主要贡献是：

```text
dense but noisy 3D VLM pseudo labels
+ precise but sparse few-shot support
+ pseudo-label selection
+ adaptive infilling
+ novel-base mix
```

原文消融显示：

| 模块 | Base | Novel | All | HM |
|---|---:|---:|---:|---:|
| raw pseudo-label | 65.50 | 22.30 | 31.40 | 33.28 |
| + PS | 69.26 | 26.51 | 35.51 | 38.35 |
| + PS + AI | 66.25 | 28.03 | 36.07 | 39.39 |
| + PS + AI + NB-Mix | 67.42 | 31.81 | 39.30 | 43.22 |

这个表说明原文最大的收益来自：

1. 伪标签质量提升。
2. 支持集样本被混入训练场景。

但原文没有深入处理：

1. novel head 初始化问题。
2. base head 与 novel head 的 logit 尺度问题。
3. 文本 prompt 与类别别名问题。
4. VLM feature 到 segmentor feature 的表示蒸馏问题。

这些就是下一步要跳进去的空白。

### 3.2 RegionPLC 的启发

RegionPLC 的核心不是“点级伪标签”，而是：

```text
region-level 3D-language association
+ region-aware point-discriminative contrastive learning
```

它的启发是：

```text
语言监督不应该只变成一个 hard label。
语言监督也可以塑造 3D feature space 和 classifier geometry。
```

因此我们不应该继续只问：

```text
这个点应该不应该被标成某个 novel label？
```

而应该问：

```text
最终 segmentor 的 feature space 是否已经把 novel class 放到了正确语义方向？
novel classifier weight 是否和 support / text / VLM prototype 对齐？
```

### 3.3 OpenMask3D 的启发

OpenMask3D 的关键思想是：

```text
open-vocabulary 语义最好附着在 object/mask 级别，
而不是只依赖单点特征。
```

我们不适合直接接入完整 OpenMask3D，因为它需要 RGB-D、多视角、mask proposal 和 CLIP feature aggregation，工程变量太大。

但它给出一个很重要的方向：

```text
novel support 不应该只作为稀疏点标签进入 CE。
它也应该作为 object-like prototype 或 classifier anchor 进入模型。
```

所以我们可以不用做完整实例分割，而是做轻量化迁移：

```text
对 support mask / NB-Mix patch 做 feature pooling，
得到 object-level support anchor，
用于初始化和约束 novel classifier head。
```

### 3.4 OpenScene 的启发

OpenScene 的核心是：

```text
把 2D open-vocabulary feature lifting 到 3D，
再训练 3D 网络蒸馏这些 dense features。
```

完整 OpenScene pipeline 对当前项目太重，但它指出一个关键事实：

```text
open-vocabulary 能力不应该只在训练标签层面存在，
而应该进入 3D 表征层。
```

当前 GFS-VL 中，RegionPLC 只是 teacher，用完产生标签后，最终 PTv3 的 feature space 未必和 VLM/text space 对齐。

因此下一步可以先做轻量版：

```text
不用重新做 2D lifting。
直接利用已经加载的 3D VLM feature ret_dict["all_feats"]，
对 PTv3 feature 加一个投影头，
做 class-anchor 或 region-anchor feature alignment。
```

这比继续调 pseudo-label loss 更像“表示学习层面的改进”。

### 3.5 SoftMatch 与 FreeMatch 的启发

SoftMatch / FreeMatch 不应再被理解成“继续调候选权重”。它们更重要的启发是：

```text
模型状态应该参与训练信号的校准。
固定阈值和固定尺度都是危险的。
```

映射到 GFS-VL，不是继续做 candidate retain，而是：

```text
base/novel logit scale 需要校准；
novel class 的学习难度需要 class-wise temperature / bias；
训练早期和后期的 novel head 更新强度应该不同。
```

也就是说，SoftMatch/FreeMatch 可以迁移到：

```text
classifier calibration
head update scheduling
class-wise logit bias
```

而不是继续迁移到 pseudo-label threshold。

---

## 4. 新主方案：Language-Prototype Head Registration

推荐下一阶段主方案命名为：

```text
Language-Prototype Head Registration, LPHR
```

中文名：

```text
语言-原型注册分类头
```

一句话：

```text
LPHR 不再把 VLM 只当伪标签生成器，
而是把文本语义、VLM 支持原型、PTv3 支持原型共同注册到最终 segmentor 的 novel classifier head，
并对 base/novel logits 做显式校准。
```

核心变化：

```text
原 GFS-VL：
random novel head -> noisy pseudo labels 拉动 novel head

LPHR：
semantic registered novel head -> pseudo labels 只做细化监督
```

这是一条新主线，不属于 RCCS/ECCS，因为它不关心候选标签怎样路由，而是改变最终分类器如何被构造。

---

## 5. LPHR 的算法设计

### 5.1 现有 GFS-VL 的问题形式化

当前模型：

\[
F_i = \Phi_\theta(X)_i \in \mathbb{R}^{D}
\]

\[
z_i^b = W_b F_i + b_b
\]

\[
z_i^n = W_n F_i
\]

\[
z_i = [z_i^b, z_i^n]
\]

其中：

1. \(W_b, b_b\) 来自 base pretraining。
2. \(W_n\) 是 novel head，通常随机初始化或弱初始化。
3. \(W_b\) 和 \(W_n\) 不一定在同一语义尺度上。
4. VLM/text prototype 只参与 pseudo-label calibration，没有直接约束 \(W_n\)。

这会导致：

```text
novel 类虽然被伪标签监督，
但它的分类方向未必一开始就在正确的语义方向上；
base head 强、novel head 弱，最终 logits 拼接时容易 base-biased；
如果 novel pseudo-label 有噪声，随机 novel head 会被早期错误梯度带偏。
```

### 5.2 支持集 PTv3 原型

对每个 novel class \(c\)，用当前 base-pretrained PTv3 backbone 提取 support mask 内特征：

\[
p_c^{seg} =
\frac{1}{|\Omega_c|}
\sum_{i\in\Omega_c}\Phi_\theta(X^{sup})_i
\]

归一化：

\[
\bar p_c^{seg} =
\frac{p_c^{seg}}{\|p_c^{seg}\|}
\]

这一步得到的是最终 segmentor feature space 中的 novel prototype。

它和 GFS-VL 原文的 VLM prototype 不同：

```text
GFS-VL support prototype 在 VLM feature space。
LPHR support prototype 在最终 PTv3 segmentor feature space。
```

### 5.3 VLM 支持原型

GFS-VL 已经计算：

\[
p_c^{vlm} =
\frac{1}{|\Omega_c|}
\sum_{i\in\Omega_c}\Theta_v(X^{sup})_i
\]

这保留 VLM 的开放词表语义。

### 5.4 文本类别原型

对每个类别名构造多模板文本：

```text
"a {class} in a 3D indoor scene"
"a point cloud region of {class}"
"an indoor object: {class}"
"the geometry and appearance of {class}"
```

用 RegionPLC/OpenScene 兼容的 text encoder 得到：

\[
t_c = \frac{1}{M}\sum_{m=1}^{M}E_{text}(\text{prompt}_m(c))
\]

如果当前代码暂时不方便直接取 text embedding，可以先做弱版本：

```text
复用 GFS-VL build_zero_shot_model 中已经生成的 text_embed。
```

### 5.5 从语义原型到 classifier weight

最简单版本：

\[
W_{n,c}^{init}
=
s_b \cdot \bar p_c^{seg}
\]

其中 \(s_b\) 是 base head 权重平均范数：

\[
s_b = \frac{1}{|\mathcal{C}^b|}
\sum_{k\in\mathcal{C}^b}\|W_{b,k}\|
\]

这一步可以立刻缓解：

```text
novel head 随机初始化。
base/novel weight norm 不一致。
novel 类早期梯度方向混乱。
```

更强版本是学习一个 base-to-head 映射。

先从 base training data 中抽取 base 类 PTv3 原型：

\[
p_k^{seg,b}
\]

用 ridge regression 学一个线性变换 \(A\)：

\[
\min_A
\sum_{k\in\mathcal{C}^b}
\left\|
\frac{W_{b,k}}{\|W_{b,k}\|}
-
A\bar p_k^{seg,b}
\right\|_2^2
+ \lambda \|A\|_F^2
\]

然后：

\[
W_{n,c}^{init}
=
s_b \cdot
\frac{A\bar p_c^{seg}}{\|A\bar p_c^{seg}\|}
\]

这相当于学习：

```text
在这个 segmentor 里，一个类别 prototype 应该怎样变成 classifier weight。
```

这是比随机 novel head 更自然的 few-shot 注册方式。

### 5.6 融合 VLM/text 语义

如果只用 \(p_c^{seg}\)，仍然只依赖少量 support。为了引入 VLM/text 语义，可以加一个轻量投影：

\[
q_c = B[p_c^{vlm}; t_c]
\]

\[
a_c = \mathrm{Norm}(\alpha \bar p_c^{seg} + (1-\alpha)\bar q_c)
\]

最终：

\[
W_{n,c}^{init} = s_b \cdot a_c
\]

第一版不建议一开始就学习复杂 \(B\)。可先做：

1. 只用 PTv3 support prototype 初始化。
2. 再加入 VLM prototype，通过一个小 MLP 或线性层投影到 64 维。
3. 最后再做 text prompt ensemble。

### 5.7 Head anchor regularization

训练时不要让 novel head 被噪声伪标签完全带跑。对 novel head 加 anchor regularization：

\[
\mathcal{L}_{anchor}
=
\sum_{c\in\mathcal{C}^n}
\left(
1 -
\cos(W_{n,c}, W_{n,c}^{init})
\right)
\]

总损失：

\[
\mathcal{L}
=
\mathcal{L}_{GFS\text{-}VL}
+ \lambda_{anchor}\mathcal{L}_{anchor}
\]

这个损失不是候选监督，它约束的是 classifier geometry。

### 5.8 Base/novel logit calibration

最终 logits 不能直接拼接，应该显式校准：

\[
\tilde z_i^b = z_i^b / T_b
\]

\[
\tilde z_i^n = z_i^n / T_n + \beta_n
\]

\[
\tilde z_i = [\tilde z_i^b, \tilde z_i^n]
\]

其中 \(T_b,T_n,\beta_n\) 可以有三个版本：

1. 固定版本：用训练初期 logit norm 统计设定。
2. 可学习版本：只学习 \(T_n,\beta_n\)，backbone/head 正常训练。
3. class-wise 版本：每个 novel class 一个 \(\beta_c\)，用支持集和 NB-Mix patch 的类别先验初始化。

这条线来自 SoftMatch/FreeMatch 的更高层启发：

```text
不要假设所有类、所有阶段、所有 logit 来源都有同一置信尺度。
```

---

## 6. 为什么这个方案更有创新性

### 6.1 它不是调伪标签阈值

RCCS/ECCS 的变化发生在：

```text
pseudo label -> training target
```

LPHR 的变化发生在：

```text
support / text / VLM semantics -> classifier geometry
```

这是完全不同的环节。

### 6.2 它把 VLM 从 teacher 提升为 head registrar

GFS-VL 中 VLM 是：

```text
伪标签 teacher。
```

LPHR 中 VLM 是：

```text
novel classifier 注册器的一部分。
```

也就是说，VLM 不只是告诉模型“哪里像 novel”，还帮助模型决定“novel 类在最终 feature space 里应该朝哪个方向分类”。

### 6.3 它能解释 1-shot / 5-shot / 10-shot 差异

如果 1-shot 差，原来的解释很尴尬，因为伪标签监督链路本身没有足够理论支撑。

LPHR 可以更自然地解释：

```text
shot 越多，support prototype 越稳定，
classifier registration 越准确，
head anchor 越可靠，
所以方法在 5-shot / 10-shot 更能发挥。
```

这比“我们的方法适合 shot 多”更具体，因为机制落在：

```text
prototype estimation variance -> head initialization quality -> logit calibration stability
```

### 6.4 它能服务论文包装

论文故事可以重写为：

```text
GFS-VL 证明了 3D VLM 可以为 GFS-PCS 提供 dense novel evidence。
但原方法主要把这种 evidence 写成 pseudo labels。
我们指出，广义 few-shot 3D segmentation 的另一处关键瓶颈是 classifier registration：
base head 来自充分监督预训练，novel head 来自少量样本和噪声伪标签，
二者在语义几何和 logit 尺度上并不对齐。

因此我们提出 LPHR：
用 support prototypes、VLM prototypes 和 text semantics 注册 novel head，
再用 base/novel logit calibration 解决拼接推理时的尺度偏置。
```

这比“我们改了伪标签损失”更像方法论文。

---

## 7. 可落地实验路线

### Stage A：诊断，不训练

目的：证明当前 GFS-VL 的真实瓶颈在 head 和 logit calibration。

需要统计：

1. base head weight norm 分布。
2. random/loaded novel head weight norm 分布。
3. base logits 与 novel logits 的均值、方差、最大值。
4. 每个 novel class support prototype 与训练后 \(W_n\) 的 cosine。
5. per-class IoU 与 head norm / logit bias 的相关性。

预期发现：

```text
novel head 的权重范数、logit 分布、support prototype 对齐程度不稳定；
低尾 split 的 novel 类更可能出现 head direction 偏移或 logit scale 偏低。
```

这一步成本很低，可以直接用已有 checkpoint 做。

### Stage B：prototype-init novel head

实现最小版本：

1. 在 `RegisTrainSegmentor` 或 Trainer 中添加 novel head 初始化函数。
2. 在每个 regis 训练前，用 registration loader 抽取 PTv3 backbone support features。
3. masked average 得到 \(p_c^{seg}\)。
4. 设置：

```text
novel_seg_head.weight[c] = normalize(p_c_seg) * mean_norm(base_head.weight)
```

不改变 GFS-VL pseudo-label calibration，不加入 RCCS/ECCS。

第一组实验：

```text
ScanNet200 regis1
ScanNet++ regis1
```

如果有效，再跑：

```text
ScanNet200 regis3
ScanNet++ regis3
```

判断标准：

1. Novel mIoU 是否上升。
2. HM 是否上升。
3. Base 是否不明显下降。
4. split 方差是否降低。

### Stage C：anchor regularization

在 Stage B 基础上加：

```text
L_anchor = 1 - cos(W_n, W_init)
```

建议扫很少的权重：

```text
lambda_anchor = 0.01, 0.05, 0.10
```

不要大规模调参，只看是否有一致趋势。

### Stage D：base/novel logit calibration

加入：

```text
z = [z_base / T_base, z_novel / T_novel + beta_novel]
```

第一版建议：

```text
T_base = 1
T_novel 可学习，初始化 1
beta_novel 可学习，初始化 0 或根据 support/NB-Mix 类先验设为轻微负值
```

这一步可作为一个 `CalibratedRegisTrainSegmentor`，避免污染原始模型。

实验组合：

```text
B: prototype-init
B+C: prototype-init + anchor
B+D: prototype-init + calibration
B+C+D: full LPHR-lite
```

### Stage E：语义增强版，不急于实现

如果 B-D 有正收益，再做：

1. multi-prompt text embedding ensemble。
2. VLM prototype 到 PTv3 feature space 的轻量 projection。
3. region/object pooled anchor，不做点级 region gate。

这一步才引入 RegionPLC/OpenMask3D/OpenScene 的更深思想。

---

## 8. 预期收益和风险

### 8.1 最可能带来涨点的原因

LPHR 直接解决：

```text
novel head 随机初始化
base/novel logit 尺度不一致
few-shot prototype 没有进入 classifier geometry
VLM 语义只用作 pseudo label 而没有进入 final head
```

这些问题比候选监督更靠近最终预测，因此有更大可能带来稳定涨点。

### 8.2 风险

主要风险：

1. PTv3 support prototype 在 1-shot 下噪声大。
2. base head weight 与 feature prototype 未必天然同构。
3. logit calibration 可能牺牲 base。
4. 如果 support mask 太小，prototype-init 可能不稳定。

应对：

1. 先 5-shot 做。
2. 同时测试 10-shot，如果 10-shot 明显更好，论文故事会很自然。
3. 不把 calibration 做成数据集特异调参，而是写成统计初始化或可学习模块。
4. anchor regularization 权重要小，防止 novel head 被过度锁死。

---

## 9. 与原文 GFS-VL 的关系

原文已经做得很强的部分：

1. 用 3D VLM 获取 dense novel evidence。
2. 用 support prototype 过滤 raw pseudo-label。
3. 用 adaptive infilling 补全漏掉的 novel 区域。
4. 用 NB-Mix 把 novel support 放入 base 场景上下文。

我们不否定这些，而是指出：

```text
这些模块解决的是 novel evidence 从哪里来。
LPHR 解决的是 novel evidence 如何变成最终分类器中的可判别方向。
```

论文定位可以写成：

```text
GFS-VL opens the door to VLM-assisted generalized few-shot 3D segmentation.
LPHR revisits the final registration step and shows that novel classes should be registered not only as pseudo labels, but also as classifier geometry.
```

---

## 10. 下一个最小实验方案

先不要铺太大，只做最能证明方向的四个实验。

### 实验 1：Head 诊断

数据：

```text
已有 GFS-VL / v3J / v3U / ECCS-lite checkpoint
ScanNet200 regis1/regis3
ScanNet++ regis1/regis3
```

输出：

```text
head norm
base/novel logit scale
support prototype vs head cosine
per-class IoU correlation
```

目标：

```text
证明 head registration 是真实问题。
```

### 实验 2：prototype-init only

不改 loss，不改 pseudo-label，不改 RCCS。

```text
ScanNet200 regis1
ScanNet++ regis1
```

目标：

```text
看 novel mIoU 和 HM 是否立即改善。
```

### 实验 3：prototype-init + anchor

```text
lambda_anchor = 0.05
```

目标：

```text
看是否稳定 novel head，尤其是 ScanNet++。
```

### 实验 4：prototype-init + calibration

```text
T_novel + beta_novel
```

目标：

```text
看 base/novel trade-off 是否更好。
```

如果这四个实验中任意一个明显优于当前 GFS-VL 强基线，再扩展到 full5。

---

## 11. 推荐优先级

最高优先级：

```text
LPHR-lite = support prototype initialized novel head + base/novel logit calibration
```

原因：

1. 工程量小。
2. 和现有代码结构高度匹配。
3. 不依赖额外数据。
4. 不再属于 RCCS/ECCS。
5. 论文贡献更清晰。

暂缓：

```text
完整 2D feature lifting
完整 OpenMask3D-style mask proposal
大规模 prompt search
新的 region online gate
```

这些方向不是不好，而是变量太多，当前不适合作为下一步主线。

---

## 12. 论文故事雏形

可以把新论文故事改成：

```text
Generalized few-shot 3D segmentation requires not only discovering novel evidence, but registering novel classes into a base-trained classifier.
```

中文理解：

```text
广义 few-shot 3D 分割不只是要找到新类在哪里，
还要把新类真正注册进一个已经学过 base 类的分类器里。
```

原文 GFS-VL 解决了：

```text
如何用 3D VLM 和 support samples 扩展 novel supervision。
```

我们的新方案解决：

```text
如何把 support / language / VLM semantics 变成最终 segmentor 的 novel classifier geometry，
并校准 base 与 novel 的联合推理尺度。
```

这条故事比 RCCS/ECCS 更干净，也更容易体现开创性。

---

## 13. 最终建议

下一步不要继续挂 RCCS/ECCS 系列实验。

建议顺序：

1. 先做 head/logit 诊断，确认瓶颈。
2. 实现 `LPHR-lite`。
3. 只跑 `ScanNet200 regis1` 和 `ScanNet++ regis1` 做方向验证。
4. 如果其中一个数据集有明显收益，再跑 regis3 看方差。
5. 如果 regis1/regis3 都有收益，再扩 full5。
6. 如果 5-shot 有收益但 1-shot 不稳，就自然转向 10-shot 故事：shot 增加降低 prototype registration variance。

这一套路线的核心不是继续改伪标签，而是重新定义 GFS-VL 的 novel registration：

```text
from pseudo-label registration
to classifier-geometry registration
```

