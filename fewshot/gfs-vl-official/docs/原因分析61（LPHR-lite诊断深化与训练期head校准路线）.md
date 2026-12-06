# 原因分析61（LPHR-lite诊断深化与训练期 head 校准路线）

生成时间：2026-05-23  
当前状态：最新可核验实验已完成，暂不挂起新实验。  
承接文档：
- `方案59（跳出候选监督的GFS-VL全链路重构路线）.md`
- `原因分析60（LPHR原型注册regis1结果复盘与下一步head校准计划）.md`

本轮分析对象：

```text
method = LPHR-lite / support prototype initialization
tag = lphr_protoinit_regis1_gpu67_20260523_run2
shot = 5-shot
split = regis1
datasets = ScanNet200 + ScanNet++
GPU = 6/7
```

核验说明：

```text
远端最新完整输出目录仍为：
ScanNet200:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_lphr_protoinit_regis1_lphr_protoinit_regis1_gpu67_20260523_run2_direct_bs12

ScanNet++:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_lphr_protoinit_regis1_lphr_protoinit_regis1_gpu67_20260523_run2_direct_bs12
```

当前没有发现更新的 `LPHR-Reg-B / anchor` 训练结果目录。因此本文只基于已经完整训练、评估、诊断过的 `LPHR-lite run2` 做阶段性判断。

---

## 1. 结论先行

本轮实验的核心结论不是“LPHR 方向失败”，而是：

```text
一次性 support prototype 初始化 novel head 不足以解决 GFS-VL 的 base/novel 决策几何问题。
```

更具体地说，`LPHR-lite` 成功完成了三件事：

```text
1. 每个 novel 类都成功从 support set 中提取 prototype，valid_ratio = 1.0。
2. novel head 的初始 norm 成功对齐到 base head 尺度。
3. support set 上确实存在 novel signal，部分 novel 类在 support 上能压过 base。
```

但它没有解决真正限制 HM 的问题：

```text
1. support prototype 的类别质量高度不均，少量 support 点无法覆盖 novel 类的全局分布。
2. 训练后 validation 分布上 base max logit 系统性压过 novel max logit。
3. 错误不是一个全局 bias 能修好的，而是 class-wise prototype reliability 问题。
4. novel head 只在训练前被注册一次，训练过程中没有持续约束或校准。
```

因此下一步不应该继续做 `prototype norm` 或 `bias` 的盲目扫描，也不应该扩到 full5。下一步应该做训练期 head 校准：

```text
优先路线：LPHR-Reg-B
核心动作：在训练过程中持续约束 novel head 与 support prototype 的方向一致性，
而不是只在 epoch 0 前把 prototype 写进 novel head。
```

---

## 2. 最终指标复盘

### 2.1 LPHR-lite run2 独立 evaluate 结果

| 数据集 | split | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | regis1 | 0.3769 | 0.6635 | 0.3004 | 0.4136 | 0.5230 | 0.8070 |
| ScanNet++ | regis1 | 0.3713 | 0.6105 | 0.2119 | 0.3146 | 0.4869 | 0.8247 |

### 2.2 对 paper baseline 的差距

paper baseline：

| 数据集 | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| ScanNet200 paper | 0.3923 | 0.6757 | 0.3167 | 0.4312 |
| ScanNet++ paper | 0.3702 | 0.6005 | 0.2166 | 0.3182 |

差值 `LPHR-lite - paper`：

| 数据集 | ΔmIoU | ΔBase | ΔNovel | ΔHM | 判断 |
|---|---:|---:|---:|---:|---|
| ScanNet200 | -0.0154 | -0.0122 | -0.0163 | -0.0176 | 明确不通过 |
| ScanNet++ | +0.0011 | +0.0100 | -0.0047 | -0.0036 | Base 略高，但 Novel/HM 未过 |

### 2.3 对近期强点的差距

| 数据集 | 方法 | mIoU | Base | Novel | HM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | v3J regis1 | 0.3934 | 0.6662 | 0.3206 | 0.4329 |
| ScanNet200 | v3U regis1 | 0.4036 | 0.6767 | 0.3308 | 0.4444 |
| ScanNet++ | v3J regis1 | 0.3748 | 0.5800 | 0.2379 | 0.3374 |
| ScanNet++ | v3U regis1 | 0.3775 | 0.6133 | 0.2202 | 0.3241 |

`LPHR-lite` 相比这些强点并没有形成优势：

| 数据集 | 对比对象 | ΔmIoU | ΔBase | ΔNovel | ΔHM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | vs v3J | -0.0165 | -0.0027 | -0.0202 | -0.0193 |
| ScanNet200 | vs v3U | -0.0267 | -0.0132 | -0.0304 | -0.0308 |
| ScanNet++ | vs v3J | -0.0035 | +0.0305 | -0.0260 | -0.0228 |
| ScanNet++ | vs v3U | -0.0062 | -0.0028 | -0.0083 | -0.0095 |

最关键的现象是 ScanNet++：

```text
Base 比 v3J 高 +0.0305，
Novel 比 v3J 低 -0.0260，
HM 低 -0.0228。
```

这说明 LPHR-lite 并不是简单“整体变差”，而是把 base/novel 平衡推向了 base 侧。它托住了 base evidence，但没有同步提升 novel recall。

---

## 3. 诊断统计：失败不是偶然噪声

### 3.1 head 注册本身是生效的

| 数据集 | valid_ratio | head-support cosine mean | support margin mean |
|---|---:|---:|---:|
| ScanNet200 | 1.0000 | 0.6759 | 2.7289 |
| ScanNet++ | 1.0000 | 0.6198 | 1.4533 |

这排除了三个低级原因：

```text
不是 support 类缺失；
不是 novel head 没写进去；
不是 head norm 完全失配。
```

### 3.2 validation 上 base 分支系统性占优

| 数据集 | base_win_ratio | novel_win_ratio | base_max_mean | novel_max_mean | novel-base margin mean |
|---|---:|---:|---:|---:|---:|
| ScanNet200 | 0.6916 | 0.3084 | 8.9472 | 7.4085 | -1.5386 |
| ScanNet++ | 0.7905 | 0.2095 | 8.2773 | 5.3170 | -2.9604 |

这里的 `novel-base margin mean` 指：

```text
novel_max_logit - base_max_logit
```

两个数据集都是负数，ScanNet++ 更严重。也就是说，validation 分布中多数点仍然由 base 分支赢下。尤其 ScanNet++ 的 novel 分支平均低了接近 `3.0` 个 logit 单位，单靠一次 head 初始化很难改变最终决策。

### 3.3 class-wise IoU 与 support 质量强相关

相关性统计：

| 数据集 | IoU 与 log10(support points) | IoU 与 head-support cosine | IoU 与 support margin |
|---|---:|---:|---:|
| ScanNet200 | 0.6365 | 0.4364 | 0.6659 |
| ScanNet++ | 0.6221 | 0.6595 | 0.7723 |

这个结果非常重要。最终 novel IoU 并不是随机地好或坏，而是强烈依赖：

```text
support 点数量够不够；
support prototype 和训练后 head 是否还对齐；
support 上 novel 类能不能压过 base 类。
```

其中 `support margin` 与最终 IoU 的相关性最高，ScanNet++ 达到 `0.7723`。这说明低 IoU 类往往在 support 阶段就已经暴露了风险：它们的 prototype 不是稳定的 novel evidence，而是容易被 base 类竞争压制的局部原型。

---

## 4. 类别失败模式

### 4.1 ScanNet200：低尾、小物体、弱 margin 类崩溃

低 IoU 类：

| class | IoU | support points | head-support cosine | support margin |
|---|---:|---:|---:|---:|
| recycling bin | 0.0000 | 1102 | 0.6027 | 2.1011 |
| jacket | 0.0000 | 3083 | 0.6421 | -1.2775 |
| dresser | 0.0127 | 1857 | 0.6124 | 2.3951 |
| keyboard | 0.0144 | 2467 | 0.5568 | -2.1501 |
| backpack | 0.0435 | 11830 | 0.6522 | 3.2838 |
| telephone | 0.0525 | 918 | 0.5418 | -2.4005 |
| shoe | 0.0661 | 2062 | 0.6777 | -0.6908 |

这里可以看到两类失败：

```text
1. support 点很少，prototype 估计不稳：telephone、recycling bin、dresser、shoe、keyboard。
2. support margin 为负或接近 0，说明在 support 上都难以压过 base：jacket、keyboard、telephone、shoe、picture。
```

即使有些类 support margin 为正，最终也可能很差，例如 `recycling bin` 和 `dresser`。这说明 support 上局部可分并不等于 validation 上可泛化。少样本 prototype 可能只记住了当前几个 support 场景的局部外观。

高 IoU 类则相反：

| class | IoU | support points | head-support cosine | support margin |
|---|---:|---:|---:|---:|
| towel | 0.7750 | 17591 | 0.7547 | 6.8299 |
| sink | 0.7354 | 39832 | 0.6807 | 4.0628 |
| radiator | 0.6938 | 30516 | 0.7814 | 4.7995 |
| bathtub | 0.6658 | 14401 | 0.6051 | 6.1027 |
| armchair | 0.5943 | 56789 | 0.8397 | 3.6047 |

这些类别通常 support 覆盖更多、margin 更强、形态更稳定。因此 LPHR-lite 对它们能工作，但这并不能拉高整体 Novel/HM，因为低尾类被严重拖累。

### 4.2 ScanNet++：support 稀疏类几乎直接归零

低 IoU 类：

| class | IoU | support points | head-support cosine | support margin |
|---|---:|---:|---:|---:|
| mouse | 0.0000 | 197 | 0.3595 | -2.3141 |
| book | 0.0006 | 1892 | 0.5893 | -0.8203 |
| paper | 0.0020 | 3696 | 0.5844 | -0.1199 |
| smoke detector | 0.0038 | 435 | 0.5602 | -2.0763 |
| telephone | 0.0107 | 1675 | 0.3588 | 0.7703 |
| window frame | 0.0109 | 27896 | 0.6704 | -0.4310 |
| bottle | 0.0172 | 433 | 0.2951 | -1.3079 |

ScanNet++ 的失败更尖锐：mouse、bottle、smoke detector 的 support 点极少，而且 cosine/margin 都很差；window frame 虽然 support 点很多，但 support margin 仍为负，说明它不是数据量不足，而是类别边界和 base 类结构强冲突。

高 IoU 类：

| class | IoU | support points | head-support cosine | support margin |
|---|---:|---:|---:|---:|
| monitor | 0.7126 | 19951 | 0.7967 | 5.2554 |
| office chair | 0.5663 | 22117 | 0.8088 | 4.6467 |
| whiteboard | 0.4885 | 33722 | 0.6961 | 1.4363 |
| sink | 0.4390 | 4722 | 0.5456 | 3.0715 |
| shelf | 0.4005 | 19867 | 0.8703 | 2.4881 |

这些类的共同特点是 support 原型更可靠、结构更稳定、margin 更正。它们证明 `prototype head` 对“支持集能代表验证分布”的类别是有效的，但不适合直接作为所有 novel 类的统一处理方式。

---

## 5. global novel bias 为什么不能作为下一步主线

已经做过 eval-only bias sweep：

### 5.1 ScanNet200

| novel_bias | mIoU | Base | Novel | HM |
|---:|---:|---:|---:|---:|
| -1.0 | 0.3764 | 0.6818 | 0.2949 | 0.4117 |
| -0.5 | 0.3778 | 0.6757 | 0.2983 | 0.4139 |
| 0.0 | 0.3760 | 0.6655 | 0.2988 | 0.4124 |
| 0.5 | 0.3718 | 0.6525 | 0.2969 | 0.4081 |
| 1.0 | 0.3634 | 0.6330 | 0.2915 | 0.3992 |

### 5.2 ScanNet++

| novel_bias | mIoU | Base | Novel | HM |
|---:|---:|---:|---:|---:|
| -1.0 | 0.3822 | 0.6435 | 0.2080 | 0.3144 |
| -0.5 | 0.3791 | 0.6384 | 0.2063 | 0.3118 |
| 0.0 | 0.3744 | 0.6298 | 0.2042 | 0.3084 |
| 0.5 | 0.3660 | 0.6150 | 0.1999 | 0.3018 |
| 1.0 | 0.3525 | 0.5904 | 0.1938 | 0.2919 |

如果问题只是“novel 分支整体偏弱”，给 novel 加正 bias 应该提升 Novel/HM。但实际正 bias 会降低 Novel 和 HM。这说明：

```text
错误不只是 novel 分支整体分数低，
而是 novel 分支内部和 base/novel 边界上存在错误竞争。
```

正 bias 会让更多错误 novel 预测进入结果，导致误检增加，Novel IoU 反而下降。负 bias 可以略微提升 Base/mIoU，但会进一步压制 Novel，也不是解决方案。

因此下一步不能做 branch-level global bias。真正需要的是：

```text
class-wise reliability-aware head learning
```

也就是让可靠 prototype 持续发挥作用，让不可靠 prototype 不要强行主导训练。

---

## 6. 深层机制判断

### 6.1 GFS-VL 原链路的关键不对称

GFS-VL 的最终模型是：

```text
PTv3 backbone
+ base linear head
+ novel linear head
```

base head 来自充足 base 数据预训练，novel head 来自少样本 support 和 VLM 伪标签微调。这带来三个不对称：

```text
1. 数据量不对称：base 充分，novel 极少。
2. 监督质量不对称：base label 稳定，novel pseudo/support noisy。
3. head 几何不对称：base head 已经塑造出稳定决策边界，novel head 是后插入的。
```

`LPHR-lite` 只修了第三点的一小部分：novel head 的初始方向。但只修初始方向不足以抵消前两个不对称。

### 6.2 support prototype 不是分类器的充分条件

把 support feature mean 当 novel classifier weight，隐含了一个强假设：

```text
每个 novel 类在 segmentor feature space 中接近单峰分布，
且 5-shot support 能代表 validation 分布。
```

诊断结果说明这个假设只对部分大物体或稳定结构类成立。对于小物体、细粒度物体、上下文依赖强的类别，5-shot support prototype 往往是局部原型，而不是类别原型。

这解释了为什么：

```text
monitor、office chair、sink 等类可以高 IoU；
mouse、bottle、telephone、keyboard、book 等类几乎崩掉。
```

### 6.3 训练过程会抹掉一次性初始化的优势

当前实现是：

```text
训练前：用 support prototype 覆盖 novel head
训练中：仍按 GFS-VL 原 hard CE / pseudo label 流程更新
训练后：没有约束 novel head 是否还接近 prototype
```

所以 prototype 的作用只发生在初始点。只要后续 pseudo label 或 support mix 的梯度把 head 拉向错误方向，LPHR-lite 没有任何机制把它拉回来。

这也是为什么下一步应该从 `initialization` 升级到 `training-time regularization`。

### 6.4 不应该回到 RCCS/ECCS

本轮诊断也支持 `方案59` 的判断：当前问题已经不是“候选标签如何进入 loss”，而是最终 segmentor 的 head/feature 几何没有稳定吸收 novel 语义。

继续做 RCCS/ECCS 变体会回到旧问题：

```text
候选已经来了，应该 hard / partial / ignore？
```

但现在更关键的问题是：

```text
novel head 本身是否有可靠、持续、可泛化的类别几何？
```

因此下一阶段仍应留在 LPHR / head calibration / feature alignment 这条主线。

---

## 7. 下一步行动规划

### 7.1 下一步只做 regis1，不扩 full5

当前通过条件没有满足：

```text
ScanNet200 HM 未达到 paper 0.4312；
ScanNet++ HM 未达到 paper 0.3182；
两数据集均未超过近期强点；
Novel 端仍是主要短板。
```

因此：

```text
不扩 full5；
不跑更多 split；
不做大规模 sweep；
继续 regis1 双数据集小步验证。
```

### 7.2 优先实验：LPHR-Reg-B

下一步最合理的实验是：

```text
LPHR-Reg-B: prototype anchoring regularization
```

核心思想：

```text
不是只在训练开始时把 support prototype 写入 novel head，
而是在训练过程中持续约束 novel head 不要偏离可靠 support prototype。
```

形式上，对每个 novel 类 `c`：

```text
p_c = support prototype
w_c = novel classifier head weight

L_anchor = mean_c [1 - cos(normalize(w_c), normalize(p_c))]

L_total = L_ce + lambda_anchor * L_anchor
```

建议第一轮只用一个保守权重：

```text
lambda_anchor = 0.05
```

原因：

```text
1. 本轮已经证明 support prototype 不是全部可靠，不能强约束。
2. 0.05 的目标是防止 head drift，而不是把 head 锁死。
3. 如果过大，低质量 prototype 会放大错误。
```

### 7.3 LPHR-Reg-B 的通过条件

必须同时满足：

```text
ScanNet200:
HM >= 0.4312，Novel >= 0.3167，或者至少接近 v3J 且不明显低于 paper。

ScanNet++:
HM >= 0.3182，Novel >= 0.2166，且 Base 不出现大幅坍塌。
```

更严格的研究判断：

```text
如果两个数据集 Novel 都涨，说明训练期 anchoring 有价值；
如果只 Base 涨 Novel 不涨，说明 anchoring 仍没有解决 novel recall；
如果 Novel 涨但 Base 大幅跌，说明约束过强或 prototype 噪声过大；
如果 ScanNet200/ScanNet++ 方向相反，不能直接 full5，要继续查 class-wise reliability。
```

### 7.4 如果 LPHR-Reg-B 不通过，进入 class-wise reliability

如果 `lambda_anchor=0.05` 仍然失败，不建议立刻扫 `0.01/0.1/0.2`。应先做可靠性分层：

```text
support_count
head_support_cosine
support_true_minus_base_margin
```

用这些指标给每个 novel 类一个可靠性权重：

```text
r_c = reliability(support_count_c, cosine_c, margin_c)
L_anchor = mean_c r_c * [1 - cos(w_c, p_c)]
```

直觉是：

```text
对 monitor、office chair、sink 这类可靠 prototype，允许 anchoring 更强；
对 mouse、bottle、telephone、keyboard 这类不可靠 prototype，只做弱约束或不约束。
```

这不是回到候选监督，而是 head learning 的 class-wise risk control。它直接作用于 classifier geometry，而不是作用于 pseudo label routing。

### 7.5 如果 reliability 仍不够，再做 text/support hybrid head

如果 class-wise reliability 后仍然无法提升低尾类，说明 support prototype 本身缺少语义覆盖。下一步才考虑：

```text
LPHR-Fuse-C: support prototype + text/VLM prototype hybrid initialization
```

目标：

```text
用 text/VLM semantic direction 补足 5-shot support 的局部性，
特别是 mouse、bottle、telephone、book、keyboard 这类 support 稀疏或外观多变类别。
```

但这个方向工程变量更大，应该放在 Reg-B 和 reliability 之后，不能直接跳过去。

---

## 8. 下一次实验建议配置

暂不挂起，仅记录建议。

```text
experiment = LPHR-Reg-B
shot = 5-shot
split = regis1 only
datasets = ScanNet200 + ScanNet++
GPU = 6/7 only
epoch = 20
eval_epoch = 20
batch_size = 12
lphr_anchor_weight = 0.05
```

建议 tag：

```text
lphr_reg_anchor005_regis1_gpu67_20260523_run1
```

建议保存额外诊断：

```text
1. epoch end 的 head-support cosine。
2. final validation base/novel logit margin。
3. class-wise IoU + support_count + cosine + support_margin。
4. anchor loss 曲线。
```

这样下一轮不是只看最终 HM，而是能回答：

```text
anchoring 是否真的阻止 head drift？
阻止 head drift 后 Novel 是否上涨？
如果 Novel 不涨，是 prototype 本身不可靠，还是 feature space 没对齐？
```

---

## 9. 当前阶段决策

阶段判断：

```text
LPHR-lite proto-init：不通过。
LPHR 主线：保留。
下一步：从一次性初始化转向训练期 head 校准。
当前不允许 full5。
当前不建议 blind sweep。
当前不回 RCCS/ECCS。
```

最重要的机制结论：

```text
support prototype 能提供 novel 类初始方向，
但它不是稳定分类器；
要想让 GFS-VL 真正吸收 novel 语义，
必须在训练过程中持续管理 novel head 与 base head 的竞争关系。
```

下一步执行顺序：

```text
1. 完成 LPHR-Reg-B 代码检查和小规模启动前检查。
2. 只跑 ScanNet200/ScanNet++ regis1。
3. 训练结束后优先看 Novel/HM 和 head drift 诊断。
4. 若双数据集通过，再考虑 regis 多 split。
5. 若 regis 多 split 通过，再考虑 full5。
```

