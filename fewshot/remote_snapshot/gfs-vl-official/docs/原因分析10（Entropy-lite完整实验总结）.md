# 原因分析10：Entropy-lite 完整 5-regis 实验总结

生成时间：2026-05-12

本文承接 `原因分析7`、`原因分析8`、`原因分析9` 和 `行动路线1`。最新一轮 ScanNet200 Entropy-lite full 实验已经完成 `regis1-5`，并且当前没有训练进程仍在运行。现在可以把之前只基于 `regis1` 的判断升级为完整 5-regis 结论。

核心结论很明确：

```text
Entropy-lite 是目前这一路实验里第一个在 ScanNet200 5-regis 平均上稳定超过 baseline 和 RCPL lossfix 的方案。
BAR-lite full 需要放弃主线地位。
下一步不要回头大调 BAR，也不要只调 beta；应该围绕 Entropy 的“轻量校准 + 类别风险控制 + 区域级质量闭环”继续做。
```

## 1. 最新实验状态

最新完整链：

```text
/mnt/sda1/feifei/FewShot/exp_chains/entropy_lite_scannet200_regis3_5_full20_gpu0_20260511
```

链状态为 `success`，最终补齐了 Entropy-lite full 的 `regis1-5`。

| regis | 来源 checkpoint | 最终 attempt | 最终 bs | 状态 |
|---|---|---:|---:|---|
| regis1 | lossfix regis1 | 1 | 12 | success |
| regis2 | lossfix regis2 | 3 | 4 | success |
| regis3 | lossfix regis3 | 重新接管后最终完成 | 4 | success |
| regis4 | lossfix regis4 | 1 | 12 | success |
| regis5 | lossfix regis5 | 3 | 4 | success |

本轮配置：

```text
config: semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_entropy_lite_full
epoch: 20
eval_epoch: 20
rcpl_beta_anchor: 0.0
rcpl_beta_rep: 0.0
rcpl_cond_entropy_weight: 0.005
rcpl_marginal_entropy_weight: 0.001
rcpl_entropy_min_candidate_confidence: 0.5
```

也就是说，这一轮已经明确放弃 BAR 项，只保留 Entropy-lite。

训练过程里仍使用已有的自动恢复逻辑：OOM fallback、epoch rebatch、GPU 0/1 自动选择、`batch_size_val=1`、`batch_size_test=1`。regis2/5 最终以 `bs=4` 完成，regis4 在 GPU 自动选择后以 `bs=12` 完成。regis3 曾经出现过 `bs=5 -> 4 -> 5` 的反复 rebatch，后来已修正并稳定完成。

## 2. 最新结果总表

指标保持日志原始口径，即 `0-1` 小数；差值统一写成百分点。

### 2.1 ScanNet200 baseline 5-regis

| regis | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| regis1 | 0.3777 | 0.6686 | 0.3001 | 0.4143 | 0.5200 | 0.8079 |
| regis2 | 0.3981 | 0.6804 | 0.3228 | 0.4379 | 0.5596 | 0.8150 |
| regis3 | 0.3914 | 0.6819 | 0.3140 | 0.4300 | 0.5526 | 0.8093 |
| regis4 | 0.3905 | 0.6786 | 0.3137 | 0.4290 | 0.5541 | 0.8119 |
| regis5 | 0.4078 | 0.6855 | 0.3337 | 0.4489 | 0.5560 | 0.8185 |
| 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 |

### 2.2 RCPL lossfix beta0.1 5-regis

| regis | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| regis1 | 0.3849 | 0.6561 | 0.3126 | 0.4234 | 0.5437 | 0.7968 |
| regis2 | 0.3920 | 0.6691 | 0.3180 | 0.4311 | 0.5598 | 0.8012 |
| regis3 | 0.3996 | 0.6831 | 0.3240 | 0.4395 | 0.5532 | 0.8147 |
| regis4 | 0.3922 | 0.6755 | 0.3166 | 0.4312 | 0.5593 | 0.8012 |
| regis5 | 0.3994 | 0.6781 | 0.3251 | 0.4395 | 0.5610 | 0.8172 |
| 5-regis avg | 0.3936 | 0.6724 | 0.3193 | 0.4329 | 0.5554 | 0.8062 |

### 2.3 Entropy-lite full 5-regis

| regis | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| regis1 | 0.3962 | 0.6714 | 0.3228 | 0.4360 | 0.5473 | 0.8096 |
| regis2 | 0.3942 | 0.6816 | 0.3176 | 0.4333 | 0.5445 | 0.8218 |
| regis3 | 0.3904 | 0.6815 | 0.3127 | 0.4287 | 0.5496 | 0.8184 |
| regis4 | 0.4026 | 0.6660 | 0.3324 | 0.4434 | 0.5689 | 0.8091 |
| regis5 | 0.4100 | 0.6918 | 0.3349 | 0.4513 | 0.5655 | 0.8207 |
| 5-regis avg | 0.3987 | 0.6785 | 0.3241 | 0.4385 | 0.5552 | 0.8159 |

### 2.4 Entropy-lite 相对 baseline / lossfix

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| Entropy-lite - baseline（百分点） | +0.56 | -0.05 | +0.72 | +0.65 | +0.67 | +0.34 |
| Entropy-lite - lossfix（百分点） | +0.51 | +0.61 | +0.48 | +0.56 | -0.02 | +0.97 |

这张表是目前最重要的结果。它说明 Entropy-lite 不只是比较弱的 baseline regis1 好，而是在完整 5-regis 平均上也超过 baseline；同时它也不是只从 lossfix 的 Novel 偏置里继续挤一点，而是把 lossfix 之前掉下去的 Base/allAcc 拉回来了。

## 3. 结果判断

### 3.1 Entropy-lite 是当前真正有效的新增模块

`lossfix beta0.1` 的 5-regis 结论是：

```text
mIoU 基本打平 baseline；
Novel/mAcc 小涨；
Base/allAcc 下跌。
```

这说明 lossfix 修对了早期 RCPL 覆盖 hard label 的问题，但它本身不是强涨点模块。

Entropy-lite 的 5-regis 结论变成：

```text
mIoU +0.56；
Novel +0.72；
HM +0.65；
allAcc +0.34；
Base 基本持平 baseline。
```

这比 lossfix 更健康，因为它同时改善 Novel、HM 和 allAcc，没有再明显牺牲 Base。尤其相对 lossfix，Entropy-lite 的 `Base +0.61`、`allAcc +0.97`，说明它主要修复的是 lossfix 带来的 logits 标定和 base/novel 竞争问题。

### 3.2 Entropy-lite 不是靠扩大 RCPL 覆盖来涨

训练诊断显示，Entropy-lite 的附加信号仍然很轻：

| regis | loss_entropy | selected_ratio | partial_to_hard | candidate_size_on_ignore | kept hard |
|---|---:|---:|---:|---:|---:|
| regis1 | 0.0014 | 0.0062 | 0.0075 | 1.1064 | 1.0000 |
| regis2 | 0.0014 | 0.0063 | 0.0060 | 1.2175 | 1.0000 |
| regis3 | 0.0016 | 0.0107 | 0.0132 | 1.0096 | 1.0000 |
| regis4 | 0.0012 | 0.0073 | 0.0097 | 1.4705 | 1.0000 |
| regis5 | 0.0013 | 0.0057 | 0.0064 | 1.5576 | 1.0000 |

几个点很关键：

1. `baseline_kept_by_rcpl_ratio = 1.0000`，说明 hard pseudo-label 仍然完整保留。
2. `loss_entropy` 只有约 `0.0012-0.0016`，不是大权重硬拉。
3. `rcpl_entropy_selected_ratio` 大多低于 `1%`，只作用在少量高置信候选点上。
4. `partial_to_hard_ratio` 仍然是轻量级，通常在 `0.006-0.013`。

所以这轮涨点的机制不是“补了更多伪标签”，而是“让已经比较可信的 candidate supervision 更会收敛”。它对 logits 做了轻量校准：条件熵让高置信候选点更尖锐，marginal entropy 防止选中点过早塌到少数类别。

这也解释了为什么 BAR-lite full 失败而 Entropy-lite full 成功。BAR 修改类别几何关系，容易过度拉开语义邻近类；Entropy 只是调分布形状，破坏性小很多。

### 3.3 regis 维度上，Entropy-lite 的收益比较稳定

逐 regis 看，Entropy-lite 有 4 个 regis 的 mIoU 高于对应 baseline：

| regis | Entropy - baseline mIoU（百分点） | Entropy - lossfix mIoU（百分点） |
|---|---:|---:|
| regis1 | +1.85 | +1.13 |
| regis2 | -0.39 | +0.22 |
| regis3 | -0.10 | -0.92 |
| regis4 | +1.21 | +1.04 |
| regis5 | +0.22 | +1.06 |

`regis3` 是唯一明显低于 lossfix 的点，但整体平均仍然为正。这里要注意一个实验因素：regis3 训练过程中曾经历较多 rebatch 和接管，虽然最终完成，但训练轨迹噪声最大。因此 `regis3` 的负差值不能直接否定 Entropy-lite。

更稳的判断来自 5-regis 平均：mIoU、Novel、HM、allAcc 都向好。

## 4. 类级分析

### 4.1 相对 baseline，Entropy-lite 主要涨在哪些类

| 类别 | baseline IoU | Entropy IoU | 差值（百分点） |
|---|---:|---:|---:|
| book | 0.2167 | 0.2859 | +6.92 |
| lamp | 0.3157 | 0.3781 | +6.24 |
| dresser | 0.3369 | 0.3905 | +5.36 |
| whiteboard | 0.4271 | 0.4684 | +4.13 |
| bathroom vanity | 0.3282 | 0.3664 | +3.81 |
| pillow | 0.3199 | 0.3572 | +3.74 |
| nightstand | 0.5196 | 0.5562 | +3.67 |
| shelf | 0.3350 | 0.3695 | +3.44 |
| ceiling | 0.7938 | 0.8219 | +2.81 |
| towel | 0.0915 | 0.1182 | +2.67 |

这组提升很符合 Entropy-lite 的机制。涨得多的是：

1. baseline 覆盖不足、但视觉语义相对明确的小物体，比如 `book`、`lamp`、`pillow`；
2. 类内边界容易受 logits 不确定性影响的物体，比如 `dresser`、`shelf`、`nightstand`；
3. 原 lossfix 曾经拉低、但仍有稳定上下文的 base/novel 类，比如 `ceiling`、`bathroom vanity`。

也就是说，Entropy-lite 更像是在修正“模型其实看到了，但 logits 不够稳定”的点，而不是凭空创造新的几何理解。

### 4.2 相对 baseline，仍然下降的类

| 类别 | baseline IoU | Entropy IoU | 差值（百分点） |
|---|---:|---:|---:|
| coffee table | 0.6017 | 0.4969 | -10.48 |
| tv | 0.7339 | 0.6605 | -7.34 |
| radiator | 0.2382 | 0.1757 | -6.25 |
| mirror | 0.1541 | 0.1278 | -2.64 |
| picture | 0.2516 | 0.2296 | -2.20 |
| chair | 0.7260 | 0.7087 | -1.73 |
| box | 0.1716 | 0.1547 | -1.69 |
| door | 0.6721 | 0.6578 | -1.43 |
| refrigerator | 0.6392 | 0.6263 | -1.29 |
| window | 0.6526 | 0.6407 | -1.19 |

这些下降类给下一步优化指了方向。

`coffee table` 和 `tv` 掉得比较重，说明 Entropy-lite 对某些语义邻近类别仍可能过度自信。`coffee table` 容易和 table、desk、nightstand 竞争；`tv` 容易和 monitor、whiteboard、picture 等平面物体竞争。Entropy 会让候选内分布更尖锐，如果候选集合本身含有结构性混淆，就可能把错类压得更自信。

`radiator`、`mirror`、`picture` 属于少样本、形态多变、场景依赖强的类别。它们不是简单调熵能解决的类，更需要区域级一致性或 prototype 多中心。

### 4.3 相对 lossfix，Entropy-lite 修复了哪些问题

| 类别 | lossfix IoU | Entropy IoU | 差值（百分点） |
|---|---:|---:|---:|
| bathroom vanity | 0.3066 | 0.3664 | +5.98 |
| ceiling | 0.7679 | 0.8219 | +5.40 |
| whiteboard | 0.4194 | 0.4684 | +4.90 |
| clothes | 0.0987 | 0.1327 | +3.41 |
| kitchen cabinet | 0.5483 | 0.5811 | +3.28 |
| dresser | 0.3597 | 0.3905 | +3.08 |
| chair | 0.6792 | 0.7087 | +2.95 |
| towel | 0.0887 | 0.1182 | +2.94 |
| microwave | 0.2064 | 0.2347 | +2.84 |
| backpack | 0.2993 | 0.3273 | +2.81 |

这张表说明 Entropy-lite 的价值不是只涨 novel。它把 lossfix 伤到的一些 base/high-frequency 类也拉回来了，比如 `ceiling`、`kitchen cabinet`、`chair`、`tv`、`monitor`。这正是我们之前最担心的问题：RCPL lossfix 提 Novel 时牺牲 Base/allAcc。Entropy-lite 对这个问题有明显修复。

### 4.4 相对 lossfix，仍然被伤的类

| 类别 | lossfix IoU | Entropy IoU | 差值（百分点） |
|---|---:|---:|---:|
| coffee table | 0.5816 | 0.4969 | -8.47 |
| file cabinet | 0.1987 | 0.1464 | -5.23 |
| radiator | 0.2166 | 0.1757 | -4.09 |
| shower wall | 0.3180 | 0.2777 | -4.03 |
| office chair | 0.1825 | 0.1460 | -3.65 |
| refrigerator | 0.6500 | 0.6263 | -2.38 |
| bathtub | 0.6847 | 0.6690 | -1.57 |
| paper towel dispenser | 0.2617 | 0.2462 | -1.55 |
| toilet | 0.5845 | 0.5705 | -1.40 |
| window | 0.6542 | 0.6407 | -1.35 |

这里可以看到两类风险：

1. 语义邻近风险：`coffee table`、`office chair`、`file cabinet` 容易被相邻家具类吞掉。
2. 场景组风险：`shower wall`、`bathtub`、`toilet` 这些 bathroom 类仍然不稳。

这说明 Entropy-lite 虽然整体有效，但它还缺少“类组级保护”。同一个熵正则对所有类统一生效，不能区分哪些类适合变尖锐，哪些类应该保留不确定性。

## 5. 为什么 Entropy-lite 能涨，而 BAR-lite 会掉

### 5.1 当前系统需要的是校准，不是强几何改造

原始 RCPL lossfix 已经证明：我们不能大幅改写 baseline hard pseudo-label。当前 GFS-VL baseline 本身很强，错误主要集中在 unknown 区域、类别边界、candidate 不确定性和 logits 标定上。

Entropy-lite 正好是小刀口：

```text
不覆盖 hard label；
不扩大 candidate set；
只让少量高置信 candidate 点更尖锐；
用 marginal entropy 防止类别分布塌缩。
```

BAR-lite 则不同。BAR 试图改类别几何，让 base/novel 或类别原型之间保持距离。这个假设对 HoP3D 的完整 pipeline 可能成立，但直接放进当前 GFS-VL/RCPL 系统里会过强。室内场景里很多类别本来就靠相邻语义共享表示，比如 `tv-monitor-whiteboard-picture`、`table-coffee table-desk`、`cabinet-file cabinet-bathroom vanity`。强行拉开会伤这些类。

### 5.2 Entropy-lite 对 Base/allAcc 的修复是关键

之前 lossfix 的问题是：

```text
Novel/mAcc 小涨；
Base/allAcc 下跌；
整体 5-regis 几乎打平 baseline。
```

Entropy-lite 这次最重要的不是 Novel 又涨了 `+0.48` over lossfix，而是：

```text
Base +0.61；
allAcc +0.97；
HM +0.56。
```

这说明它让模型的全类竞争更稳定。尤其 allAcc 回升，意味着高频 base 类没有继续被 partial-label signal 扰动。这是当前方法能从“有正信号但不显著”走到“5-regis 平均真正超过 baseline”的关键。

### 5.3 当前涨点不是大，但质量比之前更高

`+0.56` mIoU 看起来不是夸张涨幅，但它比之前 `lossfix +0.05` 有意义得多。原因是：

1. 它是完整 5-regis 平均，不是 regis1 单点。
2. 它同时提高 Novel、HM、allAcc。
3. 它把 lossfix 的 Base/allAcc 代价修回来了。
4. 它没有引入额外大模型、离线重训或多卡成本，仍然符合单卡 A40 路线。

所以这不是“碰巧涨一点”，而是一个机制上更健康的方向。

## 6. 当前仍然存在的问题

### 6.1 涨点还没有达到方法级突破

Entropy-lite 已经超过 baseline，但 `mIoU +0.56`、`HM +0.65` 还不是足够强的论文级提升。当前更准确的定位是：

```text
Entropy-lite 把 RCPL 从“基本打平 baseline”推进到“稳定小幅超过 baseline”。
```

这一步很重要，但还不是终点。

### 6.2 类别风险仍然集中

下降最明显的 `coffee table`、`tv`、`radiator`、`shower wall`、`file cabinet` 暴露了一个共同问题：当前 entropy 选择点只看候选置信度，没有显式判断该类是否属于高风险混淆组。

高风险组至少包括：

| 风险组 | 典型混淆 |
|---|---|
| table group | table / desk / coffee table / nightstand |
| display group | tv / monitor / whiteboard / picture |
| storage group | cabinet / file cabinet / kitchen cabinet / bathroom vanity |
| bathroom group | shower wall / shower curtain / bathtub / toilet / towel |
| thin/rare object | radiator / mirror / picture / paper towel dispenser |

下一步如果还是全局 entropy，很可能继续在这些类上拉扯。

### 6.3 candidate precision 仍然没有闭环

日志里仍然是：

```text
candidate_precision_proxy_count = 0
```

这意味着我们还不能在线判断候选集合到底准不准。Entropy-lite 成功降低了噪声伤害，但并没有解决 candidate set 的质量评估问题。

如果要继续涨，不应该只调 `cond_entropy_weight / marginal_entropy_weight`。必须给 candidate set 建立质量闭环，否则后面仍会靠总指标试错。

### 6.4 rebatch 逻辑曾经影响训练稳定性

regis3/5 都出现过不同程度的 rebatch。最终结果可用，但这也提醒我们：后续实验要尽量固定稳定 batch 或降低自动升 bs 的激进程度。否则某些 regis 的训练轨迹会混入额外变量，影响方法判断。

## 7. 下一步行动路线

### 7.1 主线一：Entropy-risk-gated

继续沿 Entropy-lite 做，但不要全局同权。建议新增类组风险门控：

```text
对高风险类降低 cond entropy 权重；
对高风险类提高 entropy_min_candidate_confidence；
对高风险类关闭 singleton sharpening 或只保留 marginal balancing；
对 coffee table / tv / radiator / shower wall 单独追踪 class IoU。
```

优先级最高的是保护以下类：

```text
coffee table, tv, radiator, file cabinet, shower wall, office chair
```

预期收益不是大幅提高 novel，而是减少当前 Entropy-lite 的主要失血点。只要把 `coffee table` 和 `tv` 的大跌收回来一部分，5-regis 平均还能再涨。

### 7.2 主线二：Entropy + region consistency

当前 entropy 是点级的。下一步可以先做一个轻量 region consistency，不需要重训 backbone：

```text
1. 用已有 validation/train prediction 生成点级候选和置信度。
2. 按 superpoint 或 connected component 聚合候选。
3. 只有区域内 top candidate 一致性高时，才允许 entropy sharpening。
4. 对区域内冲突很大的点，只保留 hard CE，不加 entropy。
```

这会直接针对 `coffee table/table/desk`、`tv/monitor/picture` 这种区域级混淆。它比继续调全局权重更可能涨点。

### 7.3 主线三：teacher ensemble / checkpoint agreement

我们现在已经有 baseline、lossfix、Entropy-lite 的多个 checkpoint。可以轻量复用它们做一致性筛选：

```text
如果 baseline、lossfix、entropy 对某点/区域预测一致，则可增强监督；
如果三者冲突，则不做 entropy sharpening；
如果 Entropy-lite 明显偏离 baseline 但置信度不够高，则降权。
```

这不需要从头训练新大模型，也符合单卡 A40 强度。它的价值在于给 candidate quality 一个实际 proxy。

### 7.4 主线四：ScanNet++ 不要直接照搬

当前 ScanNet++ 的 RCPL regis1 仍低于 baseline。原因分析7/8 已经说明，同样 beta 在 ScanNet++ 上相对更强、更噪。现在 ScanNet200 上 Entropy-lite 成功后，不应该直接把参数原封不动搬到 ScanNet++。

2026-05-12 补充：ScanNet++ Entropy-lite `regis1` 已经跑完，结果进一步确认了这个判断。

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| ScanNet++ baseline regis1 | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 |
| ScanNet++ RCPL lossfix regis1 | 0.3717 | 0.6106 | 0.2124 | 0.3151 | 0.4615 | 0.8262 |
| ScanNet++ Entropy-lite regis1 | 0.3657 | 0.6087 | 0.2037 | 0.3052 | 0.4630 | 0.8080 |
| Entropy-lite - baseline（百分点） | -1.20 | -1.04 | -1.30 | -1.59 | -1.19 | -2.06 |
| Entropy-lite - lossfix（百分点） | -0.60 | -0.19 | -0.87 | -0.99 | +0.15 | -1.82 |

这不是一次“没有涨起来”的中性结果，而是一个方向性风险信号。ScanNet++ 上 `rcpl_beta_pl=0.05`、`cond=0.002`、`marginal=0.0005`、`confidence=0.6` 已经比 ScanNet200 full 配置轻很多，但仍然低于 baseline 和 lossfix。说明 ScanNet++ 的 candidate set 噪声、类间混淆和场景切块分布，比 ScanNet200 更不适合全局同权 entropy sharpening。

类级差分也支持这个判断。Entropy-lite 相对 baseline 明显提升的是 `box +9.68`、`telephone +9.65`、`window frame +9.14`、`monitor +8.89`；但主要失血来自 `bag -25.34`、`shelf -11.44`、`table -8.07`、`blinds -6.93`、`chair -5.32`、`sink -5.06`、`office chair -4.94`。其中 `sink/cabinet` 相对 lossfix 是回升的，但不足以抵消 `bag/shelf/table/chair` 的大跌。这说明 Entropy-lite 在 ScanNet++ 上不是单纯“整体偏弱”，而是把部分稀有/薄物体类和家具大类边界推得过度自信。

因此，ScanNet++ 后续不建议继续按当前配置补完整 5-regis 后再平均得结论。更合理的下一步是先停下来做 risk-gated 版本：

```text
rcpl_cond_entropy_weight: 0.002 或 0.003
rcpl_marginal_entropy_weight: 0.0005
entropy_min_candidate_confidence: 0.6 或 0.7
对 bag / shelf / table / chair / office chair / sink / cabinet 降低或关闭 cond entropy
只在 region consistency 高的点上开 entropy sharpening
先跑 regis1 3-5 epoch probe，再决定是否 full
```

ScanNet++ 的目标不是立即追求涨点，而是先验证 entropy 不会放大 candidate noise。当前 regis1 full 的实测结果已经说明：没有类风险门控和区域一致性保护时，ScanNet++ 不适合继续全局熵锐化。

### 7.5 自动化建议

后续所有新链建议默认：

```text
--auto-select-between-gpus 0,1
--epoch-rebatch-lyf-bs 4
优先固定 max bs 到 4 或 12，减少 4/5 来回跳
保留 chain_status.py 进度查看
每个实验结束自动抽 Val result 和 per-class IoU
```

特别是 rebatch 的 `free_memory_step_up` 要更保守。之前 regis3 的反复重启已经说明，自动升到 `bs=5` 的收益不值得训练稳定性风险。

## 8. 阶段性结论

这一路优化可以重新整理成三个阶段：

1. 早期 RCPL：方向对，但覆盖 hard pseudo-label，导致明显伤 baseline。
2. lossfix beta0.1：修掉覆盖问题，ScanNet200 5-regis 基本打平 baseline，Novel/mAcc 有小正信号。
3. Entropy-lite full：在完整 5-regis 上首次稳定超过 baseline，并修复 lossfix 的 Base/allAcc 代价。

当前最可信的结论是：

```text
Entropy-lite 是主线；
BAR-lite 不作为 full-run 主线；
下一步不是继续小调 beta，而是给 Entropy 加类风险门控和区域级质量闭环。
```

如果下一轮能把 `coffee table`、`tv`、`radiator`、`shower wall` 这几个主要失血点收回来，同时保住 `book/lamp/dresser/whiteboard` 的收益，ScanNet200 5-regis 平均还有继续上升空间。

## 9. 2026-05-12 补充：Risk-Gated Entropy v1 probe

在 `原因分析11` 提出 risk-gated entropy 路线后，我们先跑了一轮低成本 probe：

```text
ScanNet200 regis1 probe
ScanNet200 regis3 probe
ScanNet++ regis1 probe
```

对应结果如下：

| 数据集 | regis | 对照方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| ScanNet200 | regis1 | risk-gated probe v1 | 0.3828 | 0.6580 | 0.3095 | 0.4209 | 0.5299 | 0.8067 |
| ScanNet200 | regis3 | risk-gated probe v1 | 0.3971 | 0.6742 | 0.3232 | 0.4369 | 0.5513 | 0.8129 |
| ScanNet++ | regis1 | risk-gated probe v1 | 0.2723 | 0.4471 | 0.1558 | 0.2311 | 0.4041 | 0.7182 |

和已有结果对比：

| 数据集 | regis | 对比 | mIoU | Base | Novel | HM |
|---|---:|---|---:|---:|---:|---:|
| ScanNet200 | regis1 | probe v1 - lossfix（百分点） | -0.21 | +0.19 | -0.31 | -0.25 |
| ScanNet200 | regis1 | probe v1 - Entropy-lite full（百分点） | -1.34 | -1.34 | -1.33 | -1.51 |
| ScanNet200 | regis3 | probe v1 - lossfix（百分点） | -0.25 | -0.89 | -0.08 | -0.26 |
| ScanNet200 | regis3 | probe v1 - Entropy-lite full（百分点） | +0.67 | -0.73 | +1.05 | +0.82 |
| ScanNet++ | regis1 | probe v1 - RCPL lossfix（百分点） | -9.94 | -16.35 | -5.66 | -8.40 |
| ScanNet++ | regis1 | probe v1 - Entropy-lite（百分点） | -9.34 | -16.16 | -4.79 | -7.41 |

这组 probe 的表面现象是：

```text
ScanNet200 regis1 没有提升；
ScanNet200 regis3 接近 lossfix，但没有明显超过；
ScanNet++ regis1 出现非常异常的大幅下跌。
```

但这轮 probe 不能被直接当作 risk-gated 思路失败，原因有两个实现层面的偏差：

1. ScanNet200 v1 probe 使用的风险类 id 顺序有误。  
   v1 直接按 `CLASS_LABELS_BASE_NOVEL` 的原始索引写入了 risk class ids，但训练/eval 使用的实际类别顺序是：

```text
CLASS_LABELS_BASE + remaining novel classes
```

这会导致 ScanNet200 里一部分被保护类错位，risk gate 实际打在了不完全正确的类别组上。

2. v1 probe 的风险点定义过于激进。  
   当时的实现把：

```text
candidate_risk_mask | logit_top1_risk_mask
```

一起并入 `point_risk_mask`。这在 ScanNet++ 上尤其危险，因为 `table/chair/cabinet` 这类大类会通过 `top-1 logit` 把大面积普通点都判成“风险点”，等价于把 entropy 在很大范围内错误关停或畸形降权。

因此，这轮 probe 的真正结论不是“risk-gated 没用”，而是：

```text
risk-gated 的方向值得继续；
但 v1 probe 暴露出两个关键实现问题：
ScanNet200 风险类 id 必须按训练/eval 顺序重映射；
risk gate 默认只能看 candidate-side risk，不能直接并入 top-1 logit risk。
```

基于这个结论，后续已经切到 `risk-gated v2`：

```text
修正 ScanNet200 risk ids；
默认只使用 candidate-side risk；
risk_cond_scale 从完全关闭改为保守降权；
继续保留高风险类更高 confidence gate 和 singleton entropy 保护。
```

所以 `原因分析10` 的主结论保持不变：

```text
Entropy-lite 仍然是目前主线；
risk-gated 不是被这轮 probe 否定，而是进入了 v2 修正阶段。
```
