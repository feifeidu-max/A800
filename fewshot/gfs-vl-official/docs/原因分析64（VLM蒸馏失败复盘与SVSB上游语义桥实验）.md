# 原因分析64（VLM蒸馏失败复盘与SVSB上游语义桥实验）

生成时间：2026-05-24

本次文档只做阶段性复盘。后续实验继续按 `goal.md` 推进，除非出现明确阶段结论或用户要求，否则不再为每一轮单独写 md。

---

## 1. 当前结论

当前已经从 RCCS/ECCS 候选监督路线转向方案59中的更上游链路：不再重点讨论“伪标签来了以后怎么进入 loss”，而是检查 GFS-VL 的最终 3D segmentor 是否真正吸收了 VLM 语义结构。

最新完成的 `vlmdistill_regis1_gpu67_20260523_run1` 没有形成跨数据集稳定突破：

| 数据集 | 方法 | mIoU | Base | Novel | HM | 判断 |
|---|---|---:|---:|---:|---:|---|
| ScanNet200 | paper baseline | 0.3923 | 0.6757 | 0.3167 | 0.4312 | 原文基线 |
| ScanNet200 | VLM dense distill | 0.3904 | 0.6730 | 0.3150 | 0.4291 | 接近但未过 |
| ScanNet++ | paper baseline | 0.3702 | 0.6005 | 0.2166 | 0.3182 | 原文基线 |
| ScanNet++ | VLM dense distill | 0.3711 | 0.6001 | 0.2184 | 0.3203 | 小幅超过 paper，但不强 |

与强参考点比较：

| 数据集 | 参考点 | mIoU | Base | Novel | HM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | v3J | 0.3934 | 0.6662 | 0.3206 | 0.4329 |
| ScanNet200 | v3U | 0.4036 | 0.6767 | 0.3308 | 0.4444 |
| ScanNet++ | v3J | 0.3748 | 0.5800 | 0.2379 | 0.3374 |
| ScanNet++ | v3U | 0.3775 | 0.6133 | 0.2202 | 0.3241 |

`VLM dense distill` 对 ScanNet200 没有超过 paper，对 ScanNet++ 只比 paper HM 高 `+0.0021`，但明显低于 v3J/v3U。因此它不能作为下一阶段主路线扩展到 full5。

---

## 2. 之前几条失败路线的统一复盘

### 2.1 LPHR proto-init：只改 head 初始化不够

`lphr_protoinit_regis1_gpu67_20260523_run2`：

| 数据集 | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| ScanNet200 | 0.3769 | 0.6635 | 0.3004 | 0.4136 |
| ScanNet++ | 0.3713 | 0.6105 | 0.2119 | 0.3146 |

它证明了一个问题：novel classifier head 的初始化确实重要，但只把 novel head 对齐到 support prototype，不能让 PTv3 feature space 自动拥有 novel 类的可分结构。最终预测仍然是：

```text
PTv3 point feature -> base head / novel head -> joint logits
```

如果点特征本身没有把 novel 类组织成稳定簇，head 初始化只是移动最后一层方向，不能稳定提升 Novel/HM。

### 2.2 LPHR Reg-B / Reg-R：support anchor 不是全局类别原型

`lphr_reg_anchor`：

| 数据集 | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| ScanNet200 | 0.3812 | 0.6580 | 0.3074 | 0.4190 |
| ScanNet++ | 0.3748 | 0.6227 | 0.2096 | 0.3136 |

`lphr_reg_reliable_regis1_gpu67_20260523_run1`：

| 数据集 | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| ScanNet200 | 0.3767 | 0.6737 | 0.2975 | 0.4127 |
| ScanNet++ | 0.3582 | 0.6013 | 0.1962 | 0.2959 |

Reg-B 比 proto-init 略好，但仍没有过 paper；Reg-R 更差。关键原因不是 anchor weight 没调好，而是 support prototype 只代表少量场景局部统计，不等于验证集上的真实类别分布。把这种局部 prototype 当成持续约束，会让模型更贴近 support，但不一定更贴近 test distribution。

### 2.3 LPFA-lite：feature-space 方向有信号，但支撑不足

`lpfa_lite_regis1_gpu67_20260523_run1`：

| 数据集 | mIoU | Base | Novel | HM | 判断 |
|---|---:|---:|---:|---:|---|
| ScanNet200 | 0.3824 | 0.6810 | 0.3027 | 0.4191 | Base 高，但 Novel/HM 不够 |
| ScanNet++ | 0.3889 | 0.6368 | 0.2237 | 0.3311 | 目前较好的跨数据集信号 |

LPFA-lite 是当前最有价值的正向信号，因为它从 head 层转向了 feature-space。但它仍然依赖 support prototype，ScanNet200 没有稳定超过 paper，说明“把所有 novel 伪标签点拉向 support prototype”仍然会受 support 局部性和伪标签噪声限制。

### 2.4 LPFA-gated / NoHead / BlendHead / SCBB：简单门控与分支校准不足

| 方法 | ScanNet200 HM | ScanNet++ HM | 结论 |
|---|---:|---:|---|
| LPFA-gated | 0.4166 | 0.3060 | hard gate 过度筛掉训练信号 |
| LPFA-NoHead | 0.4315 | 0.2881 | ScanNet200 接近 paper，ScanNet++ 崩，说明数据集张力明显 |
| LPFA-BlendHead | 0.4178 | 0.2897 | 固定 0.5 head blend 失败 |
| LPFA-SCBB | 0.4151 | 0.3090 | branch bias 不是主瓶颈 |

SCBB 尤其重要。它直接测试“是不是 base/novel 分支偏置导致 novel 被压制”。结果显示 support-calibrated bias 很小：

```text
ScanNet200 bias_mean=0.022345, bias_max=0.507725
ScanNet++ bias_mean=0.002543, bias_max=0.045780
```

这说明主瓶颈不是简单给 novel logits 加 bias，而是 novel 类内部可分性、support 原型泛化性、VLM 语义进入 segmentor 的方式。

### 2.5 VLM dense distillation：不能直接把 VLM 点特征压进 backbone

本轮 `VLM dense distill` 的设定是：训练时在 GFS-VL 原始 CE 之外，把 PTv3 point feature 经投影后对齐到 VLM point feature。它的假设是：如果最终 segmentor 没有吸收 VLM 表征，那就直接用 VLM point feature 做教师。

结果只得到弱信号，原因有三个：

1. VLM 点特征本身服务于 open-vocabulary 检索，不一定是适合 PTv3 segmentation head 的判别空间。
2. 蒸馏点来自 calibrated novel target，仍然会受到伪标签噪声影响。
3. dense feature distillation 会把局部错误和类别混淆扩散到 backbone，而不是只提供干净的语义先验。

因此，继续扫 `vlm_distill_weight` 或 `max_points` 不是优先路线。

---

## 3. 当前机制判断

目前可以排除或降低优先级的方向：

```text
1. 单纯 novel head 初始化；
2. support prototype anchor 权重扫描；
3. reliability-aware anchor；
4. hard logit gate；
5. fixed head blend；
6. support-calibrated branch bias；
7. dense VLM point-feature distillation 权重扫描。
```

保留的核心判断是：

```text
GFS-VL 的瓶颈仍然在更上游：
VLM 语义没有以足够干净、可泛化的方式进入最终 3D segmentor。
```

但 VLM 语义不应再以“所有伪标签点的 dense feature teacher”进入，因为这会重新绑定伪标签噪声。更合理的下一步是只利用 support 真值点，构造类级语义桥。

---

## 4. 下一步实验：SVSB

新实验名称：

```text
SVSB = Support-VLM Semantic Bridge
```

核心设计：

```text
1. 保留 GFS-VL 原文 PS + AI + NB-Mix 伪标签链路；
2. 不使用 RCCS/ECCS candidate supervision；
3. 不对所有 pseudo-label novel 点做 dense VLM distillation；
4. 只在 regis support 的真值 novel 点上引入 VLM 类原型对齐；
5. PTv3 feature 通过一个轻量 projection head 映射到 VLM 空间，再与 support VLM class prototype 做 cosine alignment。
```

训练目标可以写成：

```text
L = L_GFS-VL_CE + lambda * L_SVSB
```

其中：

```text
L_GFS-VL_CE：原文 GFS-VL 经过 PS/AI/NB-Mix 后的交叉熵监督；
L_SVSB：仅在原始 support 真值 novel 点上计算，不使用伪标签点。
```

这样做的目的不是继续修候选监督，而是测试一个更清楚的上游假设：

```text
VLM 语义如果以类级 support bridge 的方式进入 PTv3，
是否比 dense point-feature distillation 更稳。
```

---

## 5. 成败判据

本轮只做 regis1，双数据集，5-shot，GPU6/GPU7。

最低通过标准：

```text
ScanNet200 HM >= paper baseline 0.4312，且 ScanNet++ HM >= paper baseline 0.3182。
```

更强标准：

```text
至少接近或超过 v3J/v3U 中一个强参考点，尤其是 Novel/HM，而不是只提高 Base。
```

如果 SVSB 失败：

```text
不要扫 svsb_weight。
说明 support-only VLM class bridge 仍不足以改变最终 segmentor 的泛化结构。
下一步应转向 prompt/text side 或 region/object-level aggregation，而不是继续在 point-level loss 上加项。
```

如果 SVSB 只提升 ScanNet++：

```text
说明 VLM 语义桥对 ScanNet++ 的语义开放性更友好，但对 ScanNet200 的细粒度/长尾类别仍不足。
不能扩 full5，需要先做类级错误分析。
```

如果 SVSB 双数据集都过 paper：

```text
再考虑 regis2/3 稳定性，不直接 full5。
```
