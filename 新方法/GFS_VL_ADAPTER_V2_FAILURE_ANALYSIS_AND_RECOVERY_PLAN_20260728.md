# GFS-VL Novel-Class Adapter v2 失效分析与恢复方案

日期：2026-07-28  
对象：ScanNet200，5-shot，regis1，当前仓库协议为 12 Base + 45 Novel  
仓库：`/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp`  
分析性质：结果审计、机理诊断与下一版实验设计；本报告没有重新训练 baseline

## 0. 执行摘要

当前 Adapter v2 的下降是真实且系统性的，不是一次普通 seed 波动。相对当前锁定的 GFS-VL baseline，最终 PTv3 的 `mIoU-N` 下降约 3.4 个百分点，`mIoU-A` 下降约 2.9 个百分点，`HM` 下降约 3.5 个百分点；它也低于仓库中另外两次同协议 full-20 baseline 复跑。

更重要的是，现有结果并没有否定“PTv3 几何知识可以帮助 VLM”这一科学假设，因为当前实现尚未对这个假设完成干净的因果检验。它实际检验的是另一个系统：在同一组 Novel support 正样本上训练和评估一个能够读取原始 45 维 Novel logits 的低秩残差头，再把其输出大范围写回混合场景。这个系统存在四个决定性错位：

1. **优化和诊断只条件于 Novel GT 点，遗漏了 Base/其他区域被改成 Novel 的假阳性成本。** support 上所谓的 pseudo-label quality 提升，实质是训练内 Novel 条件准确率和 Novel 覆盖率提高，不是全场景 precision 或 IoU 提高。
2. **所谓 full Base+Novel CE 并没有 Base 监督。** 所有训练 target 都是 Novel 类；Base logits 只作为分母和负类出现，可靠 Base GT 从未作为正锚点约束 Base→Novel 翻转。
3. **低秩不等于小残差。** `rank=8` 约束了参数自由度，却没有约束输出幅度。残差从 epoch 1 的 `0.0042` 增长到 epoch 25 的 `10.5255`，最终在真实 NB-Mix 批次中翻转约三分之一的点。这已经不是 trust-region 意义上的校准。
4. **gate 和残差路径没有强迫模型利用“互补几何证据”。** gate 在 PTv3/VLM 一致时打开，恰好压制了 VLM 错而 PTv3 可能正确的互补情形；残差头又直接读取原始 45 维 Novel logits，因此可以退化成 teacher confusion remapping，而不是跨模态几何 Adapter。

最终类别结果呈现两种同时存在的故障：一部分类别 recall 上升但 precision 大幅下降，说明 Novel mask 过度扩张；另一部分类别 recall 直接崩溃，说明 rank-8 的 45 类共享修正产生 class erasure 或错误路由。PS 是 class-mask 级的全留/全删操作，无法修复 mask 内部的逐点假阳性；AI 还可能继续传播被保留的错误 seed。因此，不能寄希望于原 PS/AI 自动兜底一个已经失控的 Adapter。

建议停止在当前 v2 结构上继续调学习率、epoch 或 PS 阈值。先完成不训练 PTv3 的 D0 因果审计，再实现一个有 Base anchors、硬残差上限、flip budget、cross-fitting 和全点指标的 v2.1。更推荐的 v3 应把自由的 `267 -> 8 -> 45` 头拆成“有界 Novelness 标量 + prototype-tied、Novel 内零和重排”，使 PTv3 只能在可解释、可审计的路径上修改 VLM。

## 1. 结果审计

### 1.1 最终 PTv3 指标

当前实验台账中的 baseline 与 Adapter v2 对比如下。仓库中可直接定位的 route32 baseline 日志给出 `67.60/31.25/38.91/42.74`，与台账值仅有约 0.1 个百分点差异，不影响判断。

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM | 相对台账 baseline |
|---|---:|---:|---:|---:|---:|
| 已有 GFS-VL baseline（锁定台账） | 67.49 | 31.26 | 38.89 | 42.73 | - |
| GFS-VL baseline（route32 日志复核） | 67.60 | 31.25 | 38.91 | 42.74 | 基本一致 |
| GFS-VL + Adapter v2 | 66.65 | 27.85 | 36.02 | 39.28 | B -0.84，N -3.41，A -2.87，HM -3.45 |

仓库里另外两次同协议 full-20 baseline 复跑为：

| baseline 复跑 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| `formal_regis1_20260628` | 66.48 | 31.56 | 38.91 | 42.80 |
| `fresh_regis1_review_20260707` | 68.14 | 30.94 | 38.78 | 42.56 |

Adapter v2 的 `mIoU-N=27.85` 和 `HM=39.28` 同样低于这两次复跑。现有五个 baseline support seeds 的记录给出 `mIoU-N=30.91+/-1.18`、`HM=42.42+/-1.21`；v2 分别约低 `2.60` 和 `2.59` 个标准差，并低于五个 seed 的每一个结果。因此，seed 波动不是主解释。

当前协议中：

```text
mIoU-A = (12 * mIoU-B + 45 * mIoU-N) / 57
```

Novel 类占全部评估类的 78.9%，所以 `mIoU-N` 的 3.4 点下降会直接主导 `mIoU-A`。HM 又由较低的 Novel 端控制。也就是说，A/HM 的下降不是第三个独立故障，而是 Novel 端系统性损伤的数学后果。

### 1.2 Adapter 自身诊断

正式 v2 diagnostics 给出：

| 指标 | 数值 | 正确解释 |
|---|---:|---|
| Adapter 参数量 | 8,129 | 参数少，但不代表输出小 |
| rank / shared dim | 8 / 64 | 两分支投影的有效秩最多为 8 |
| 同类 prototype cosine | 0.8208 | 在训练 support 上的同类均值 |
| 最大异类 cosine 均值 | 0.7182 | 类间仍然相当拥挤 |
| 对齐 margin | 0.1026 | 训练内正负间隔较小，非 held-out 证据 |
| Raw VLM Novel conditional accuracy | 0.5201 | 只在 Novel GT 点上统计 |
| Adapter Novel conditional accuracy | 0.6354 | 同一训练 support 上统计 |
| Raw / Adapter Novel coverage | 0.6299 / 0.8634 | 只问 Novel GT 点是否被预测为任一 Novel |
| Adapter 后 support Novel 点改变率 | 30.57% | 不是轻微修正 |
| raw delta 平均绝对值 | 10.3175 | gate 和 scale 之前的残差幅度 |
| residual scale | 0.6118 | 可学习 scale 已继续增大 |
| support gate 均值 | 0.1725 | 均值掩盖了高 gate 点上的大修正 |

日志还显示，真实 NB-Mix 每个 epoch 首批样本有约 `28.4%-40.3%` 的全部点改变类别，均值约 `33.9%`。这比 support 上的 Novel 点改变率更关键，因为最终 PTv3 实际学习的是 NB-Mix 上生成的标签。

结论是：**Adapter 确实成功优化了它被要求优化的训练内目标，但该目标和最终需要的高精度、全场景 pseudo-label 目标并不等价。** prototype 对齐变好与最终分割变差可以同时成立，二者没有逻辑矛盾。

## 2. 当前实现实际做了什么

当前插入位置本身是正确的：冻结 PTv3 和冻结 VLM 前向后，Adapter 只改写 `seg_scores/seg_preds`，随后继承原始 PS/AI；PS/AI 仍使用原 VLM `all_feats` 和原 support prototype。问题不在插入点，而在 Adapter 的训练分布、信息路径和风险约束。

### 2.1 参数构成

当前特征维度为 PTv3 64、VLM 512、shared 64、Novel 类数 45。8,129 个参数可精确分解为：

| 模块 | 参数量 |
|---|---:|
| PTv3 `64 -> 8 -> 64` | 1,024 |
| VLM `512 -> 8 -> 64` | 4,608 |
| residual `267 -> 8` | 2,136 |
| residual `8 -> 45` | 360 |
| learnable scale | 1 |
| 合计 | 8,129 |

残差输入为：

```text
[PTv3 shared 64,
 VLM shared 64,
 geometry scores 45,
 semantic scores 45,
 original Novel logits 45,
 decision statistics 4] = 267 dims
```

然后通过：

```text
delta = W_up(45 x 8) * W_down(8 x 267) * features
adapted_novel_logits = original_novel_logits
                       + gate * residual_scale * delta
```

这个实现形式上是低秩残差，但其 45 维输出仍是一个可学习的 Novel 分类/混淆映射。尤其因为输入已经包含原始 45 维 logits，模型不需要使用 PTv3 就可以学习 VLM 类别间的 remapping。

### 2.2 训练数据和目标

support cache 仅收集 `num_base <= label < num_total` 的 Novel GT 点。每个类别 5 个 scene record，共 225 records；Base 点没有进入 records。训练 target 再统一加 `num_base`，所以 full CE 的每个正标签仍然都是 Novel。

因此当前所谓 Base+Novel CE 的实际语义是：

```text
在 Novel 正样本上，让正确 Novel logit 压过其他 Novel 和所有 Base logits。
```

它不是：

```text
同时在可靠 Base 与 Novel anchors 上学习完整 Base/Novel 决策边界。
```

`base_margin_loss` 也只在 Novel 正样本上要求 `true_novel > max_base`。整个 Adapter 训练中没有任何相反方向的梯度去保护真实 Base 点。

## 3. 结果现象揭示了两种不同故障

以可直接定位的 route32 baseline 和 v2 最终日志比较，45 个 Novel 类中 16 个 IoU 提高、28 个下降、1 个不变。下降不是少数极端类造成的单点异常。

### 3.1 故障 A：mask 扩张，recall 上升但 precision 崩溃

测试日志中的 `accuracy` 对每类等价于 recall。根据 IoU 和 recall 可反推：

```text
precision = 1 / (1 / IoU + 1 - 1 / recall)
```

下表中的 precision 是据最终 PTv3 的 per-class IoU/recall 反推，说明的是下游错误形态，不应冒充 pre-PS pseudo-label 的直接测量。

| Novel 类 | IoU baseline -> v2 | Recall baseline -> v2 | Precision baseline -> v2 | 解释 |
|---|---:|---:|---:|---|
| coffee table | 62.20 -> 35.92 | 73.68 -> 84.45 | 80.0 -> 38.5 | 找到更多 GT，但引入了大量 FP |
| plant | 50.23 -> 30.86 | 89.07 -> 92.62 | 53.5 -> 31.6 | recall 已接近饱和，扩张几乎全是代价 |
| armchair | 60.33 -> 47.97 | 78.93 -> 79.54 | 71.9 -> 54.7 | recall 基本不变，precision 明显下降 |
| stool | 23.64 -> 13.59 | 39.43 -> 55.52 | 37.1 -> 15.3 | 典型过度扩张 |
| microwave | 24.01 -> 15.20 | 38.20 -> 47.59 | 39.3 -> 18.3 | recall 增益不足以抵消 FP |
| whiteboard | 48.77 -> 40.82 | 64.96 -> 75.27 | 66.2 -> 47.1 | mask 边界/类定义被放宽 |
| keyboard | 3.86 -> 1.06 | 4.14 -> 15.78 | 36.3 -> 1.1 | 极端假阳性扩张 |

这些类别与“只在 Novel GT 上优化”的偏置完全一致：该目标奖励 Novel 点被拉回 Novel，却不惩罚场景中数量更大的非该类点被拉进来。

### 3.2 故障 B：class erasure 或 Novel 类间错误路由

另一些类不是 precision-only 问题，而是 recall 本身被抹掉：

| Novel 类 | IoU baseline -> v2 | Recall baseline -> v2 |
|---|---:|---:|
| computer tower | 25.54 -> 0.00 | 65.36 -> 0.00 |
| office chair | 23.03 -> 17.18 | 83.80 -> 35.07 |
| toilet | 65.84 -> 51.03 | 90.88 -> 60.44 |
| paper towel dispenser | 32.67 -> 10.23 | 34.87 -> 10.36 |
| file cabinet | 17.29 -> 7.80 | 38.01 -> 18.90 |

这说明不能用“Adapter 只是把 Novel logits 整体抬得太高”解释全部现象。当前系统还发生了 45 个 Novel 类之间的共享低秩耦合：少数修正方向被频繁类或易类主导，另一些类别被映射到竞争类或 Base 类。

同时也存在 pillow、shoe、shower wall 等改善类，说明系统中可能有可利用的几何信号，但信号被错误的风险控制和类别耦合淹没。科学上应先测量这部分信号的条件互补性，而不是据总体负结果直接否定 PTv3。

## 4. 根因排序

| 根因 | 置信度 | 是否有直接证据 | 作用层级 |
|---|---|---|---|
| Novel-only 指标遗漏全场景 FP | 极高 | 有，代码与指标定义 | 评估/早停 |
| 训练没有 Base anchors | 极高 | 有，support cache 与 target 代码 | 监督目标 |
| 残差无硬界且大范围翻转 | 极高 | 有，delta/flip 日志 | 干预幅度 |
| support 训练内评估与 NB-Mix 域错配 | 极高 | 有，loader 与部署路径 | 泛化 |
| `semantic_loss` 对 Adapter 零梯度 | 极高 | 有，计算图可直接判定 | 实现缺陷 |
| agreement gate 抑制互补纠错 | 高 | 有结构证据；净影响待 ablation | gate 语义 |
| 原始 logits shortcut 使模型绕开 PTv3 | 中高 | 有结构风险；需 shuffle 因果测试 | 方法有效性 |
| rank-8 对 45 类产生 class coupling | 中高 | 有结果模式；需 confusion 验证 | 类间路由 |
| PTv3 final feature 缺乏 Novel 语义互补性 | 中 | 类别模式支持；需 layer-wise oracle | 表征选择 |
| PS/AI 对新 mask 分布失配并传播错误 | 中高 | 有机制证据；需真实 stage 指标 | 下游放大 |
| PTv3/VLM 点索引存在隐性错位 | 未决风险 | 当前只验证长度，未验证身份 | 特征对应 |

### 4.1 指标幻觉：当前 diagnostics 不是 pseudo-label IoU

`novel_adapter_trainer_v2.py:584-651` 先定义：

```text
valid = points whose GT is Novel
```

然后只在 `valid` 上统计 exact correct 和 predicted-as-any-Novel。它完全看不到：

- Base -> Novel 假阳性；
- 其他 Novel 类 -> 当前 Novel 类的 FP；
- changed points 中 `right -> wrong` 与 `wrong -> right` 的净差；
- 每类 precision、IoU 和预测体积；
- Adapter 改写前后的全场景 confusion。

所以 `0.5201 -> 0.6354` 只能表述为“在用于训练的 Novel support GT 点上，micro conditional exact accuracy 上升”，不能表述为“pseudo-label quality 上升”。`coverage 0.6299 -> 0.8634` 更不是全点覆盖率，而是 Novel GT 点被预测成任意 Novel 的比例。

这构成一个危险闭环：训练只奖励 Novel 正样本，诊断也只观察 Novel 正样本，于是同一种偏置同时改善 loss 和 dashboard，却在未被观察的 Base/背景区域累积 FP。

### 4.2 没有 Base 正监督，Base/Novel 边界只能单向移动

证据位置：

- `novel_adapter_trainer_v2.py:92-140`：只缓存 Novel GT 点；
- `novel_adapter_trainer_v2.py:338-363`：所有 target 都是 `target + num_base`；
- `novel_adapter_trainer_v2.py:374-388`：Base 只作为 Novel 正样本的竞争负类。

没有把所有 `-1` 当背景负样本是正确的，但这不等于应该放弃可靠 Base GT。NB-Mix 中原场景 Base GT 与 pasted Novel GT 都是可用的强监督；`-1` 区域应保持 ignore 或只做 teacher-preserving KL，而不应进入 hard CE。

### 4.3 低秩被误当成 trust region

`rank=8` 只说明线性映射矩阵的秩不超过 8。对任意输入 `x`，`W_up W_down x` 的范数仍可任意增大。零初始化 `W_up` 只保证 step 0 与 VLM 完全一致，不保证训练后仍接近 VLM。

日志中的演化是：

```text
epoch 1:  delta=0.0042,  scale=0.5001
epoch 10: delta=3.9124,  scale=0.5459
epoch 20: delta=9.0731,  scale=0.5932
epoch 25: delta=10.5255, scale=0.6118
```

同时 full CE 仅从 `4.3434` 降到 `3.7449`，而 alignment 从 `2.5521` 降到 `0.4788`。模型主要证明了它能强行拟合 projection/alignment 和 support 决策，并没有证明这种大残差能泛化。即使使用 support gate 均值粗略估算，典型有效修正也已达到约 1 logit；高 gate 点可远大于此，足以翻转大量类别。

### 4.4 gate 的方向与“纠错”目标相反

`novel_class_adapter_v2.py:196-235` 用 PTv3 geometry distribution 与 VLM semantic distribution 的 overlap/agreement 打开 gate。其行为是：

- 两者一致时 gate 较大，但此时几何证据通常是冗余确认；
- VLM 错而 PTv3 给出不同候选时，两者不一致，gate 反而缩小；
- 两者高置信冲突时，没有显式的 abstain/风险判定。

这更像“共识强化器”而不是“互补纠错器”。一个正确的纠错 gate 应回答：**VLM 当前是否处于可纠错的不确定区间，以及 PTv3 在此类条件下是否有经过 held-out 验证的净正确率。** agreement 本身既不是必要条件，也不是充分条件。

### 4.5 residual shortcut 破坏了跨模态因果归因

`novel_class_adapter_v2.py:277-312` 把原始 45 维 Novel logits 直接送入 `267 -> 8 -> 45` 残差头。于是有三种可能：

1. 真正使用 PTv3/VLM prototype 匹配进行几何纠错；
2. 主要学习 VLM 自身的固定混淆矩阵；
3. 混合使用，但 PTv3 只贡献很小。

当前报告没有 branch intervention，因此无法区分。只要 PTv3 feature shuffle 后输出几乎不变，就不能声称当前增益或退化来自跨模态几何对齐。

### 4.6 support 泄漏与部署域错配

Adapter 在全部 225 support records 上训练，prototype 由同一批点构建，diagnostics 又在同一个 support loader 上运行。最终部署却是在 NB-Mix 混合场景的所有点上，包括大量 Base、ignore 和上下文边界区域。

这同时产生三种 optimistic bias：

- prototype 见过评估点；
- Adapter 见过评估点；
- 评估只保留这些点中的 Novel GT 子集。

5-shot 场景必须使用 leave-one-scene-out 或 5-fold cross-fitting 才能回答泛化问题。最终可以在结构和超参数锁定后用全部 5 shots 重训部署 Adapter，但所有方法选择和早停必须来自 cross-fitted held-out 预测。

### 4.7 强制全局 prototype 对齐可能消灭了真正需要的互补性

Base-pretrained PTv3 最终层不是“纯几何特征”。它被 Base 分类目标塑形，会主动把细粒度 Novel 对象靠向对应 Base 父类，例如 `coffee table -> table`、`office chair/armchair -> chair`、`paper towel dispenser -> cabinet/object`。

因此，科学问题不应被简化为“让所有 PTv3 Novel prototype 与 VLM prototype 尽量相同”。如果 PTv3 与 VLM 的差异恰好承载几何互补性，过强 alignment 反而会把有用差异抹掉。当前训练内 diagonal cosine 虽达到 0.8208，但最相似异类均值也有 0.7182，margin 只有 0.1026；这不足以证明 held-out 类别可分，更不足以证明对最终决策有帮助。

正确问题是：在 VLM 错误的点上，哪一层 PTv3 特征能提供净正的纠错概率；在 VLM 正确的点上，它又会造成多少伤害。这个条件互补性必须先于 alignment loss 设计。

### 4.8 rank-8 的 45 类输出共享导致 class erasure

当前 `W_up` 把 8 个潜在方向映射到 45 类，所以全部类别修正位于同一个 8 维输出子空间。不同 Novel 类不是独立校准，而是被迫共享少数竞争方向。在 support 点数、难度和 teacher confusion 不均衡时，容易出现：

- 易类/大类占据主要方向；
- 相似类得到同号修正而一起扩张；
- 某些类在所有方向上均被竞争类压制，形成 class erasure。

这不意味着应直接把 rank 从 8 调大。更高 rank 会增加记忆 support 的能力，却仍不解决 Base anchors、风险边界和 shortcut。应先把 45 类自由输出改成 prototype-tied score，再讨论容量。

### 4.9 PS/AI 不是安全网，且现有 AI diagnostics 不等价于真实 AI

原 PS 对每个预测类别的整个 mask 求 VLM feature prototype，再按 support similarity 全留或全删。它无法删除一个已通过阈值的 mask 内部 FP。当 Adapter 把某类 mask 扩大后，错误点只要没有把均值 prototype 拉过阈值，就会整体保留。

AI 又用 PS 后保留的 mask 构建当前场景 prototype。若 seed 已被污染，AI 会继续传播错误。Adapter 改写 mask 的同时也改变了 PS/AI 的输入分布；原 `ps_thresh=0.6` 是为 raw VLM 的错误分布校准的，不保证对 adapted mask 仍最优。

此外，`novel_adapter_trainer.py:271-294` 的 `_diagnostic_ai` 对所有 `pred == -1` 点填充，而真实 `train.py:690-783` 只对 `cur_label == -1` 的背景区域填充，并根据该区域预测构建 prototype。因此 diagnostics 中 AI 的 `accuracy/coverage` 不是生产路径的严格复现，不能作为 stage survival 证据。

### 4.10 两个实现级问题

**零梯度 semantic loss。** `semantic_scores` 在 `novel_class_adapter_v2.py:261-265` 中完全由冻结的 raw VLM features 和冻结的 VLM prototypes 计算。`novel_adapter_trainer_v2.py:399-403` 对它做 CE，但该 loss 不依赖任何 Adapter 参数，梯度恒为零。日志中的 semantic loss 变化只是 batch 组成变化。应删除，或改为基于 trainable projected VLM features 的 loss。

**对应检查只验证数量，不验证身份。** `_check_correspondence` 只检查 input/PTv3/VLM 点数相等，以及 `v2p_map.numel()==N`。相同长度不能证明索引一致。当前没有证据表明已经发生大规模错位，训练 support 的改善也使“完全随机错位”不太可能，但它仍是必须关闭的高风险项。

## 5. 哪些直觉解释不成立

### 5.1 “只是随机 seed 不好”

不成立。v2 低于多个 baseline 复跑和五 seed 范围，类别退化又呈现有结构的 mask expansion/class erasure，而不是无规律噪声。

### 5.2 “rank=8 太小，增加容量即可”

证据方向相反。当前模型已经能把 delta 增长到 10 以上并翻转三分之一点，问题不是改不动，而是改得过多且不可控。增加 rank 可能使 support 记忆更严重。

### 5.3 “alpha 太小，PTv3 信号没有注入进去”

不成立。scale 达 0.6118，raw delta 约 10.3，大量 argmax 已改变。当前首先需要上限，而不是进一步增大 alpha。

### 5.4 “只要调 PS/AI 阈值就能恢复”

不成立。最终类别结果已显示 mask 内 FP 和 class erasure。PS 的 mask-level all-or-none 逻辑无法修复点级污染；调阈值最多改变保留/删除比例，不能建立缺失的 Base 监督和跨模态因果路径。

### 5.5 “prototype alignment 已成功，所以方法主体正确”

不成立。该指标在用于训练 prototype 的相同 support 上测量，而且最大异类相似度也很高。representation fit 不是 decision utility；更强的对齐甚至可能消灭互补信息。

### 5.6 “论文与仓库类别数不一致造成结果下降”

当前仓库协议是 12 Base + 45 Novel，论文表述对应的划分并不完全相同。它会加重 rank-8 对 45 类的耦合，但 baseline 和 v2 使用同一协议，因此不是二者差异的直接原因。

## 6. 应重新定义的科学问题

原假设“将 PTv3 几何接入 VLM 语义空间”过于宽泛。真正可检验的假设应是：

> 在 VLM 处于错误或不确定状态的点上，Base-pretrained PTv3 的某层特征是否提供了对 Novel 类或空间区域的条件互补信息；并且能否在不伤害 VLM 已正确点、不扩大 Base→Novel FP 的条件下，用有界残差利用该信息。

核心量不是平均 alignment cosine，而是：

```text
benefit = # (VLM wrong -> Adapter right)
harm    = # (VLM right -> Adapter wrong)
net     = benefit - lambda_fp * Base_to_Novel_FP - harm
```

还应按 PTv3 layer、Novel 类、VLM confidence bucket 和 Base/Novel boundary 分层。只有 `net > 0` 的区域才应允许 Adapter 干预。

PTv3 的合理角色应按证据强弱排序：

1. **可靠 Base veto：** Base head 高置信时抑制明显 Base→Novel 翻转；
2. **空间 affinity / boundary：** 用几何邻域约束 mask 传播和边界；
3. **Novel 类内 reranking：** 仅在 layer-wise complementarity oracle 证明有效的类别和置信区间使用；
4. **全局 Novel 语义分类器：** 当前证据不支持，不应让 Adapter 自由承担。

## 7. D0：先用现有 checkpoint 完成因果审计

D0 不训练 Adapter、不训练 PTv3，也不重跑 baseline。复用现有 frozen feature/cache 和 v2 checkpoint，回答当前实现到底在做什么。

### 7.1 修正 pseudo-label 指标

在有完整 GT 的 validation 场景上，对 Raw VLM、Adapter、PS、真实 AI 四个阶段统一输出：

- 57 类 confusion matrix；
- 每类 TP/FP/FN、precision、recall、IoU；
- macro/micro Novel IoU；
- Base→Novel FP rate、Novel→Base FN rate、Novel→Novel confusion；
- 每类预测点数、GT 点数及 prediction/GT volume ratio；
- ignore 只作为 ignore，不默认当背景负类；
- changed-point transition：`right->wrong`、`wrong->right`、`wrong->different-wrong`；
- Base/Novel/ignore 三组之间的转移矩阵；
- 按 gate、VLM entropy、Base-vs-Novel margin 分桶的净收益。

在 NB-Mix 训练分布上，只对可靠 Base GT 和 pasted Novel GT 计算有监督指标；`-1` 不进入 FP/FN 分母，但应报告其预测分布和 teacher drift。

### 7.2 branch intervention

对同一个 checkpoint 做以下无训练干预：

| 编号 | 干预 | 回答的问题 |
|---|---|---|
| B0 | 正常 Adapter | 当前输出 |
| B1 | PTv3 features 在场景内 shuffle | 是否依赖点级几何 |
| B2 | PTv3 features 跨场景 shuffle | 是否只利用全局统计 |
| B3 | PTv3 branch 置为类/全局均值 | 去掉几何变化后的效果 |
| B4 | VLM shared feature branch 置零 | 是否依赖 VLM feature 对齐 |
| B5 | original-logit residual input 置零 | 是否主要做 teacher remapping |
| B6 | Novel prototype 标签随机置换 | class evidence 是否真正 prototype-tied |
| B7 | gate 固定为 1 / 0 / 当前值 | gate 的净贡献与伤害 |

若 B1/B2 后 pseudo-label 和最终 adapted argmax 基本不变，当前模型不能被称为跨模态几何 Adapter。若 B5 使输出剧烈变化而 B1 几乎不变，说明 shortcut 是主路径。

### 7.3 layer-wise complementarity oracle

从 PTv3 encoder/decoder 的多个层提取特征，使用 cross-fitted Novel prototypes 或轻量 kNN，仅作为 oracle 诊断。对每层报告：

```text
P(PTv3 proposal correct | VLM wrong)
P(PTv3 proposal wrong   | VLM correct)
both-correct / VLM-only / PTv3-only / both-wrong
```

按类列出可纠错上限。如果 final layer 不通过而中间几何层通过，应换层；如果所有层的 `PTv3-only` 都很低，则停止 Novel 语义对齐路线，转向空间 affinity/boundary。

### 7.4 严格验证点对应

应给输入点附加稳定 `origin_index`，分别追踪 PTv3 输出顺序与 VLM `v2p_map`，而不是只比较长度。至少检查：

- 每个 batch/scene 的 origin index 一一对应率；
- voxel→point 展开后映射是否合法，是否有重复/遗漏；
- 对应点坐标距离的 median、P99、max；
- batch offset 边界是否一致；
- 随机抽样可视化/数值 spot check；
- 对输入做共同 permutation 后再 inverse，点级输出是否回到同一身份。

## 8. v2.1：最小结构修复

v2.1 的目标不是追求最高指标，而是恢复一个可信、低风险的干预闭环。

### 8.1 训练样本

Adapter 在真实 NB-Mix 分布上训练或校准，监督只来自：

- 原场景可靠 Base GT；
- pasted Novel GT；
- `-1` 区域不做 hard CE，只允许 teacher-preserving consistency/KL。

采样应按 `class -> scene -> points` 三层平衡，不能只保证每类 record 数相同。prototype 应先对每个 scene/instance 内点均值归一化，再对 scene 均值等权平均：

```text
p_c = normalize(mean_scene(normalize(mean_points(f_c,scene))))
```

这样避免大场景或点数多的对象支配 prototype。

### 8.2 5-shot cross-fitting

对每个 Novel 类的 5 个 support scenes 做五折：4 scenes 构建 prototype/训练 Adapter，剩余 1 scene 只做验证，轮换五次。所有早停、gate threshold、correction cap 和方法选择只看 held-out aggregate。

结构锁定后，最终部署 Adapter 可以使用全部 5 shots 重训一次；但不能再用这 5 shots 的训练内指标作为有效性证据。

### 8.3 把“低秩”升级为真正的有界残差

对当前 v2 最小改动为：

```text
raw_delta_ic = residual_head(features)
bounded_delta_ic = epsilon * tanh(raw_delta_ic)
adapted_z_ic = original_z_ic + gate_i * bounded_delta_ic
```

第一轮固定：

```text
epsilon = 0.35 logit
flip_budget = 7.5% of all reliable-anchor points
hard maximum flip rate = 10%
```

`epsilon` 是实际写回 logits 的硬上限，不再乘一个可增长到 1 的自由 scale。若 raw top1 margin 大于修正上限，Adapter 自然不能翻转该点。只有 D0 表明 raw margin 尺度与 0.35 明显不匹配时，才根据 held-out margin 分位数做一次预注册式调整，不进行大网格搜索。

### 8.4 加入 Base anchors 和 do-no-harm

建议损失为：

```text
L = L_base_anchor
  + L_novel_anchor
  + lambda_kl     * L_teacher_preserve
  + lambda_keep   * L_do_no_harm
  + lambda_align  * L_crossfit_alignment
  + lambda_budget * L_flip_budget
```

其中：

```text
L_base_anchor = softplus(max_novel(z') - z'[y_base] + margin_base)
L_novel_anchor = full 57-class CE or calibrated Novel/Base+Novel margin
L_teacher_preserve = KL(p_adapt || p_raw) on unlabeled/high-confidence points
L_do_no_harm = margin loss preventing high-confidence raw top1 from being flipped
L_flip_budget = penalty when soft/actual flip fraction exceeds rho
```

`L_teacher_preserve` 不把 `-1` 当 GT，而是把 frozen VLM 作为局部 trust anchor。Base anchors 必须与 Novel anchors scene-balanced，避免 Base 点数量压倒 few-shot Novel。

### 8.5 改 gate，而不是简单反转 agreement

gate 应区分三个状态：

| 状态 | 行为 |
|---|---|
| VLM 高置信，PTv3 一致 | 保持 teacher；无需翻转 |
| VLM 近边界/高熵，PTv3 held-out reliability 高且强烈支持候选 | 允许有界纠错 |
| VLM 与 PTv3 高置信冲突 | abstain，除非该类 cross-fit 证据明确支持 PTv3 |

可写为：

```text
gate_i = uncertainty_vlm_i
         * reliability_ptv3(class, layer, confidence_bin)
         * boundary_window_i
```

agreement 可以作为描述变量，但不应是打开纠错 gate 的必要条件。高置信 agreement 最多用于小幅校准 confidence，不应消耗 flip budget。

### 8.6 删除无效 loss，并采用 held-out 早停

- 删除当前冻结 raw `semantic_loss`；若保留语义约束，应基于 `project_vlm()` 后的 trainable feature。
- alignment weight 降为辅助项，不能让其主导训练；当前 alignment 大降而 full CE 改善有限是明确警报。
- 早停依据改为 held-out macro Novel IoU、Base→Novel FP、`wrong->right - right->wrong`，而不是 support training loss 或 diagonal cosine。
- 在 v2.1 pre-PS 指标过门前，PS/AI 代码和阈值保持不动，以隔离 Adapter 自身贡献。

## 9. v3：推荐的可解释结构

如果 D0 证明 PTv3 确有条件互补性，推荐放弃自由的 `267 -> 8 -> 45` 分类头，保留 rank-8 双分支投影，但让类别残差严格绑定 prototype evidence。

### 9.1 低秩跨模态投影

```text
h_i = normalize(U_g V_g f_ptv3_i)          # rank=8
q_c = normalize(U_v V_v p_vlm_c)           # rank=8
s_ic = h_i dot q_c / temperature
```

`p_vlm_c` 仍由 few-shot Novel GT 在原 VLM feature 空间中构建。PS/AI 仍使用原 VLM features/prototypes，不迁移到 PTv3 空间。

### 9.2 把残差拆成 Novelness 与 Novel 内重排

```text
delta_ic = g_bn_i * b_i
           + g_nn_i * (r_ic - mean_c(r_ic))

b_i  = epsilon_bn * tanh(h_bn(raw BN margin,
                              PTv3 Base-head confidence,
                              max geometry evidence))

r_ic = epsilon_nn * tanh(beta_i * s_ic)
```

含义是：

- `b_i` 对全部 Novel 类加同一个有界标量，只校准 Base-vs-Novel；它必须同时由 Base 和 Novel anchors 监督；
- `r_ic - mean_c(r_ic)` 在 45 个 Novel 类上总和为零，只重排类内相对次序，不无约束增加 Novel 总质量；
- `r_ic` 直接来自 PTv3 点特征与 VLM Novel prototype 的匹配，不再由自由 45 维 up-projection 生成；
- 原始 45 维 logits 只用于 uncertainty/margin/gate，不进入一个可以学习 confusion remapping 的类别输出头；
- `epsilon_bn` 和 `epsilon_nn` 是实际 logit 硬上限。

这个分解能分别定位 Base→Novel FP 与 Novel→Novel confusion，也更符合“VLM 主判断、PTv3 小幅几何修正”的论文叙事。

### 9.3 仍需保留的因果检查

即便 v3 提升结果，也必须满足：

- PTv3 shuffle 显著消除增益；
- prototype permutation 显著破坏正确类别增益；
- 去掉 Base anchors 后 Base→Novel FP 明显上升；
- 去掉 hard bound 后 flip 和 harm 明显上升。

否则不能把最终增益归因于所声称的跨模态几何机制。

## 10. 如果 PTv3 semantic complementarity 不通过

这是必须接受的可能结果。Base-pretrained PTv3 可能擅长几何边界，却不擅长 45 个细粒度 Novel 类的语义区分。若所有 PTv3 层都满足：

```text
P(PTv3 correct | VLM wrong) 很低，且
P(PTv3 wrong | VLM correct) 不可忽略
```

则不应继续强制 PTv3 prototype 对齐 VLM semantic prototype。更合理的方向是：

1. 用 PTv3 中间层构建局部 kNN affinity 或 superpoint/region boundary；
2. 类别名称和类别 identity 完全由 VLM 决定；
3. 几何分支只做同一区域的一致性、边界收缩和 mask 去毛刺；
4. 不允许几何分支自由选择 45 个 Novel 类；
5. PS/AI 仍在原 VLM feature 空间运行。

这不是对原假设的退让，而是把 PTv3 的作用放回其可验证的能力边界。对 Base-pretrained 3D backbone 而言，“知道哪些点属于同一个物体/表面”通常比“知道该物体是哪一个细粒度 Novel 名称”更可信。

## 11. 最小实验矩阵

| 阶段 | 内容 | 是否训练 Adapter | 是否训练最终 PTv3 | 进入下一阶段的条件 |
|---|---|---:|---:|---|
| D0 | 全点指标、changed transition、branch shuffle、layer oracle、对应验证 | 否 | 否 | 确认有 PTv3 条件互补性，并定位 shortcut/FP 来源 |
| D1 | v2.1：Base anchors + hard bound + corrected gate/metrics | 是，smoke | 否 | held-out pre-PS macro IoU 为正，FP 与 flip 过门 |
| D2 | 5-fold cross-fitting + 真实 NB-Mix anchors | 是 | 否 | 五折平均 pre-/post-PS/AI 均为净正 |
| D3 | 锁定配置，regis1 full-20 | 是 | 是 | 恢复并超过 baseline，B 不明显下降 |
| D4 | 同配置跑 5 support seeds | 是 | 是 | 报告均值、标准差/置信区间，不再调参 |

禁止先做 D3/D4 再回头解释 pseudo-label。当前 Adapter 拟合只需很短时间，真正昂贵的是错误 pseudo-label 上的 20-epoch PTv3；所以所有风险门槛都应放在最终学生训练之前。

## 12. 建议的 go/no-go 标准

以下阈值应在运行前写入配置或实验 manifest，避免看到结果后移动标准。

### 12.1 Adapter/pre-PS

- held-out Novel macro-IoU 至少比 Raw VLM 提高 `+0.5 pp`；
- Base→Novel FP rate 增幅不超过 `+0.2 pp`，宽松上限不得超过 `+0.5 pp`；
- changed points 中 `wrong->right > right->wrong`，建议净比值至少 `1.5:1`；
- 全点 argmax flip rate 目标 `<=7.5%`，硬上限 `10%`；
- 不能只提高 recall/coverage；macro precision 和 IoU 必须同步非负；
- 不允许出现类似 computer tower 的整类清零，任何类 recall 下降超过 20 pp 都必须解释或 veto。

### 12.2 PS/AI 后

- PS 与真实 AI 后仍保留至少 70% 的 pre-PS 净 IoU 增益；
- AI 不得显著增加 Base→Novel FP；
- stage diagnostics 必须调用与训练完全相同的 PS/AI helper，不能保留近似 `_diagnostic_ai`。

### 12.3 最终 PTv3

- 首个 regis1 至少恢复 baseline；建议进入多 seed 的门槛为 `mIoU-N` 和 `HM` 均 `>= baseline +0.5 pp`；
- `mIoU-B` 下降不超过 `0.5 pp`；
- 五 seed 后报告均值、标准差和 paired difference；
- PTv3 shuffle 必须消除相当部分增益，建议至少 50%，否则不作“跨模态几何对齐有效”的机制 claim。

### 12.4 No-go/pivot

满足任一项即停止当前 semantic Adapter 路线：

- 所有 PTv3 层的 complementarity oracle 都是净负；
- corrected held-out 指标仅 recall/coverage 增长，precision/IoU 持续下降；
- Base anchors 和 hard bound 后仍无法控制 Base→Novel FP；
- PTv3 shuffle 不影响输出；
- 增益只能通过放宽 flip budget 到 20% 以上获得。

## 13. 代码修改地图

| 文件 | 当前关键位置 | 问题 | 建议修改 |
|---|---|---|---|
| `pointcept/models/novel_class_adapter_v2.py` | 77-89 | `267 -> 8 -> 45` 自由残差头 | v2.1 加 `tanh` 硬界；v3 改为 Novelness + prototype-tied zero-sum reranking |
| 同上 | 163-194 | 原始 45D Novel logits 进入残差特征 | 只保留 uncertainty/margin 供 gate 使用，不进入类别输出 shortcut |
| 同上 | 196-235 | agreement 打开 gate | 改为 VLM uncertainty × PTv3 held-out reliability × boundary window |
| 同上 | 256-312 | 无实际 correction cap | 对写回 logits 的最终 delta 做硬上限并记录 effective delta |
| `pointcept/engines/novel_adapter_trainer_v2.py` | 92-140 | cache 只有 Novel 点 | 增加可靠 Base anchors；NB-Mix scene-balanced sampling |
| 同上 | 113-115, 203 | point-weighted prototype | 改为 scene-balanced prototype |
| 同上 | 338-388 | target 全是 Novel | Base/Novel 双向 margin/CE，`-1` 保持 ignore |
| 同上 | 399-403 | semantic loss 零梯度 | 删除或改为 projected VLM feature loss |
| 同上 | 584-651 | 只在 Novel GT 上统计 accuracy/coverage | 全点 confusion、IoU、precision、FP、changed transition |
| `pointcept/engines/novel_adapter_trainer.py` | 66-95 | 只验证点数/v2p 长度 | origin-index 和 coordinate identity 验证 |
| 同上 | 271-294 | 近似 AI diagnostics | 删除近似实现，复用生产 AI helper |
| 同上 | 379-405 | 插入点 | 保持；增加 effective delta、flip/gate bucket 日志 |
| `pointcept/engines/train.py` | 650-678 | 原始 PS | 第一轮保持逻辑；抽取共享 helper 供严格 stage diagnostics |
| 同上 | 690-783 | 原始 AI | 保持 VLM feature/prototype 空间；抽取共享 helper |
| `configs/scannet200/novel_class_adapter_v2_k5_regis1.py` | Adapter 配置 | 缺 cap、budget、cross-fit/anchor 参数 | 增加预注册参数并写入结果 manifest |
| 建议新增 `tools/analyze_novel_adapter_causality.py` | 新文件 | 缺 branch audit | 一次性生成 B0-B7、stage confusion 和 layer oracle 报告 |

## 14. 证据与路径

### 14.1 Adapter v2

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/
  exp/scannet200/codex_novel_adapter_v2_k5_regis1_gpu4_20260724/
    train.log
    novel_class_adapter_v2_last.pth
    novel_class_adapter_v2_support_diagnostics.json
    novel_class_adapter_v2_support_manifest.json
    model/regis1_model_last.pth
```

正式 v2 日志结果：

```text
Val result: mIoU/Base/Novel/HM = 0.3602/0.6665/0.2785/0.3928
```

### 14.2 可直接复核的 baseline

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
  scannet200_k5_baseline_original_regis1_route32_k5_gfsvl_baseline_full5_gpu45_20260602_run1_bs12/train.log

  scannet200_k5_baseline_original_k5_regis1_libra3d_gwptv3_formal_regis1_20260628_run1_k5_scannet200_regis1_ref_full20_ep20_bs12_attempt01_bs12_chunk32768/train.log

  scannet200_k5_baseline_original_k5_regis1_fresh_regis1_review_20260707_k5_scannet200_regis1_ref_full20_ep20_bs12_attempt01_bs12_chunk32768/train.log
```

route32 baseline 日志结果：

```text
Val result: mIoU/Base/Novel/HM = 0.3891/0.6760/0.3125/0.4274
```

### 14.3 源码与论文

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/
  pointcept/models/novel_class_adapter_v2.py
  pointcept/engines/novel_adapter_trainer_v2.py
  pointcept/engines/novel_adapter_trainer.py
  pointcept/engines/train.py

D:\AI\A800\GFS-VL.pdf
```

## 15. Claim-evidence map 与假设边界

| 结论 | 证据状态 |
|---|---|
| v2 最终结果显著低于 baseline | 已证实：多个正式日志 |
| support diagnostics 漏掉全场景 FP | 已证实：指标代码定义 |
| 当前训练没有 Base positive anchors | 已证实：cache/target 代码 |
| 当前残差不再是小修正 | 已证实：delta、scale、flip 日志 |
| semantic loss 对 Adapter 无梯度 | 已证实：计算图 |
| gate 强化 agreement 而非互补纠错 | 已证实：结构语义；净效果待 ablation |
| 当前 residual 主要绕过 PTv3 | 尚未证实：必须做 PTv3 shuffle/branch zeroing |
| PTv3 final layer 不适合 Novel semantic alignment | 尚未完全证实：类别模式支持，需 layer oracle |
| PS/AI 放大了多少 Adapter 错误 | 尚未量化：当前 diagnostics 非严格生产路径 |
| PTv3/VLM 存在索引错位 | 没有正证据：只是当前检查不足，需关闭风险 |

## 16. 最终科研判断

**当前 v2 不值得继续做常规超参数搜索，也不应作为该方法无效的最终结论。** 它的负结果主要说明：一个只见 Novel 正样本、能直接读取 teacher logits、没有硬幅度边界、又用训练内 recall-like 指标选择的 Adapter，会系统性扩大 Novel 自由度，而不是约束它。这恰好违背了原方法动机。

**研究方向仍值得继续，但必须附带明确条件。** 首先用 D0 证明 PTv3 在 VLM 错误条件下确有净互补信息，并证明正常输出依赖 PTv3 点级特征；随后只实现有 Base anchors、cross-fitting、hard correction cap 和全点 precision/IoU 审计的 v2.1。若这些条件下 pre-PS 与 post-AI 均有净增益，再投入 full-20 PTv3。

若 complementarity oracle 不通过，最有价值的结论不是继续把 PTv3 投影到语义 prototype，而是把方法转为 **VLM 决定类别、PTv3 只约束空间 affinity 和边界**。这一路线更符合 Base-pretrained PTv3 的知识性质，也更容易建立可验证的因果证据。

一句话概括：**本次失败的本质不是“几何知识没有价值”，而是当前系统把低秩当成了安全约束、把 Novel 条件 recall 当成了 pseudo-label 质量、把表示对齐当成了决策改进。下一版必须把这三件事严格分开。**
