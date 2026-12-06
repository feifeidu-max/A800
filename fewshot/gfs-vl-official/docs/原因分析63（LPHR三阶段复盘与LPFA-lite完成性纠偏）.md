# 原因分析63：LPHR三阶段复盘与LPFA-lite完成性纠偏

生成时间：2026-05-23

当前状态：已完成的可分析实验是 LPHR proto-init、LPHR-Reg-B、LPHR-Reg-R 三组 regis1；`lpfa_lite_regis1_gpu67_20260523_run1` 在固定路径检查时仍处于训练中，不能作为完成实验纳入最终结论。

---

## 0. 完成性纠偏

本轮先纠正一个流程问题：之前的阻塞判断不可靠，不能再用外部 `wait PID`、`pidwait -F`、`tail --pid` 去猜一个已经 detach 到 PPID=1 的 supervisor 是否完成。后续只采用固定路径完成条件：

```text
1. summary 文件非空；
2. 两个数据集的 test.log 都出现 Eval result: Final；
3. pgrep -af <TAG> 不再出现该 tag 的 train.py / test.py / supervisor；
4. GPU6/GPU7 上不再有该 tag 对应训练进程；
5. 若以上任一条件不满足，实验不能被判定为完成。
```

对当前 `lpfa_lite_regis1_gpu67_20260523_run1` 的固定检查显示：

```text
summary_lpfa_lite_regis1_gpu67_20260523_run1.txt size = 0
ScanNet200 test.log 未出现 Eval result: Final
ScanNet++ test.log 未出现 Eval result: Final
supervisor PID 2052264 仍存在
train.py 仍存在
最近进度约为：
  ScanNet200: epoch 3/20
  ScanNet++: epoch 3/20
```

因此，LPFA-lite 不是已完成实验。本文只分析已经完成的 LPHR 三阶段结果，并把 LPFA-lite 标记为“等待真正完成后再分析”。

---

## 1. 已完成结果总表

### 1.1 LPHR 三阶段 regis1 结果

| 数据集 | 方法 | mIoU | Base | Novel | HM | 判断 |
|---|---|---:|---:|---:|---:|---|
| ScanNet200 | LPHR proto-init | 0.3769 | 0.6635 | 0.3004 | 0.4136 | 未通过 |
| ScanNet200 | LPHR-Reg-B uniform anchor | 0.3812 | 0.6580 | 0.3074 | 0.4190 | 三者中最好，但仍低于强基线 |
| ScanNet200 | LPHR-Reg-R reliable anchor | 0.3767 | 0.6737 | 0.2975 | 0.4127 | Base 高，Novel/HM 低 |
| ScanNet++ | LPHR proto-init | 0.3713 | 0.6105 | 0.2119 | 0.3146 | 接近 paper，但 Novel/HM 未过 |
| ScanNet++ | LPHR-Reg-B uniform anchor | 0.3748 | 0.6227 | 0.2096 | 0.3136 | mIoU/Base 高，Novel/HM 更低 |
| ScanNet++ | LPHR-Reg-R reliable anchor | 0.3582 | 0.6013 | 0.1962 | 0.2959 | 明显退化 |

### 1.2 与 paper baseline 对比

paper baseline：

| 数据集 | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| ScanNet200 | 0.3923 | 0.6757 | 0.3167 | 0.4312 |
| ScanNet++ | 0.3702 | 0.6005 | 0.2166 | 0.3182 |

最佳 LPHR 变体与 paper 对比：

| 数据集 | 当前最佳 LPHR | ΔmIoU | ΔBase | ΔNovel | ΔHM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | Reg-B | -0.0111 | -0.0177 | -0.0093 | -0.0122 |
| ScanNet++ | Reg-B | +0.0046 | +0.0222 | -0.0070 | -0.0046 |

结论很明确：LPHR head-anchor 路线没有跨数据集稳定超过 paper baseline。ScanNet++ 的 mIoU/Base 可以被拉高，但 Novel/HM 没有同步提升；ScanNet200 则整体仍低于 paper。

### 1.3 与近期强参考点对比

| 数据集 | 参考点 | mIoU | Base | Novel | HM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | v3J | 0.3934 | 0.6662 | 0.3206 | 0.4329 |
| ScanNet200 | v3U | 0.4036 | 0.6767 | 0.3308 | 0.4444 |
| ScanNet++ | v3J | 0.3748 | 0.5800 | 0.2379 | 0.3374 |
| ScanNet++ | v3U | 0.3775 | 0.6133 | 0.2202 | 0.3241 |

LPHR-Reg-B 虽然是三组中最强，但仍然有明显短板：

```text
ScanNet200 Reg-B vs v3J:
  Novel -0.0132, HM -0.0139

ScanNet200 Reg-B vs v3U:
  Novel -0.0234, HM -0.0254

ScanNet++ Reg-B vs v3J:
  Base +0.0427, Novel -0.0283, HM -0.0238

ScanNet++ Reg-B vs v3U:
  Base +0.0094, Novel -0.0106, HM -0.0105
```

这说明 LPHR 的收益主要集中在 base 侧或整体 mIoU，而不是 generalized few-shot 任务最关键的 Novel/HM。

---

## 2. 深层原因分析

### 2.1 head 注册只修最后一层，不修特征空间

当前 LPHR 三个版本都围绕 novel classifier head 做文章：

```text
proto-init: 用 support prototype 初始化 novel head
Reg-B: 用统一 anchor loss 持续约束 novel head
Reg-R: 用 support reliability 加权 anchor loss
```

它们的共同点是只改变或约束 `novel_seg_head.weight`。但 GFS-VL 的最终预测链路是：

```text
PTv3 feature -> base/novel classifier heads -> joint logits
```

如果 PTv3 feature space 本身没有把 novel 类组织成可分离结构，只修最后一层线性 head 很难稳定提升 Novel。这个问题在 ScanNet++ 上尤其明显：Base 可以更强，但 Novel/HM 更低，说明决策边界更偏向已学过的 base 结构。

### 2.2 support prototype 不是稳定的类别原型

用 5-shot support 点特征均值作为 novel class prototype，隐含前提是：

```text
少量 support 能代表该 novel 类在验证集中的整体分布。
```

诊断结果已经反复显示这个前提只对一部分大物体、结构稳定类成立，例如 monitor、office chair、sink、towel 等。对小物体、细粒度类、上下文依赖强的类不成立，例如 mouse、bottle、telephone、keyboard、book、paper、smoke detector 等。

所以 LPHR 能改善部分高可靠类，但低尾类仍然崩。Novel mIoU 是所有 novel 类平均，低尾类一旦大量接近 0，整体 HM 就拉不上去。

### 2.3 anchor 约束可能放大错误的局部原型

Reg-B 的统一 anchor 在 ScanNet200 上略微改善 Novel/HM，但在 ScanNet++ 上没有改善 Novel。Reg-R 本来试图降低低可靠 prototype 的影响，但结果更差：

```text
ScanNet++:
proto-init HM = 0.3146
Reg-B HM      = 0.3136
Reg-R HM      = 0.2959
```

这说明失败不只是“anchor 太强或太弱”。更关键的问题是 anchor 的目标本身不够可靠：support 内部看起来可靠，不等于 validation/test 上可泛化。把这种局部 prototype 当作训练期几何约束，可能让 head 更贴近 support，却更远离真实验证分布。

### 2.4 Base/Novel 竞争没有被真正解决

ScanNet++ 的现象最有代表性：

```text
Reg-B vs v3J:
Base +0.0427
Novel -0.0283
HM -0.0238
```

这不是简单训练失败，而是 base/novel 竞争被推向 base 侧。Base head 来自充分预训练，Novel head 来自少量 support 和 noisy pseudo label。只要 feature space 还更贴近 base 的判别结构，novel head 即使初始化或 anchor 得更好，也会在联合推理中被 base evidence 压制。

Reg-R 进一步说明：全局 base/novel margin 变好并不等于 Novel IoU 变好。如果更多点从 base 变成 novel，但落到错误 novel 类，Novel IoU 仍会下降。这意味着下一个优化点不能只看 branch-level bias，而要解决 novel 类内部可分性。

### 2.5 head-anchor 路线已经接近局部上限

三阶段 LPHR 已经覆盖了 head 路线的三个核心问题：

```text
1. novel head 从哪里开始；
2. 训练时是否偏离 support prototype；
3. 不同 prototype 是否应该不同强度约束。
```

结果没有形成跨数据集稳定 Novel/HM 提升。因此继续扫 anchor weight、reliability threshold、margin scale 的价值较低，容易变成局部调参。当前更合理的判断是：GFS-VL 的主要瓶颈不在 head 是否被 prototype 拉住，而在 feature space 是否真正吸收了 novel 语义。

---

## 3. 当前 LPFA-lite 的定位

LPFA-lite 不是 LPHR-head-anchor 的简单延续，而是一次正确的方向切换：

```text
LPHR: W_novel -> support prototype
LPFA: point feature -> support prototype
```

它尝试让 PTv3 输出特征本身靠近对应 novel semantic prototype，而不是只调整最后一层分类器。这个方向更符合前面失败分析：如果 feature space 没有 novel 可分性，head 层再调也有限。

但当前 LPFA-lite 仍未完成，不能评价好坏。后续必须等固定完成条件满足后再进入结果分析：

```text
summary 非空；
ScanNet200 test.log 有 Eval result: Final；
ScanNet++ test.log 有 Eval result: Final；
相关进程消失。
```

---

## 4. 下一步行动规划

### 4.1 立即行动：不启动新实验，等待 LPFA-lite 真正完成

当前不应再挂起新实验。正确动作是等待 `lpfa_lite_regis1_gpu67_20260523_run1` 自己完成 train 和 evaluate，然后只做一次固定完成性检查。

完成后优先读取：

```text
/duqifei/duqifei/fewshot/logs/lpfa_lite/summary_lpfa_lite_regis1_gpu67_20260523_run1.txt

ScanNet200:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_lpfa_lite_regis1_lpfa_lite_regis1_gpu67_20260523_run1_direct_bs12/test.log

ScanNet++:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_lpfa_lite_regis1_lpfa_lite_regis1_gpu67_20260523_run1_direct_bs12/test.log
```

### 4.2 LPFA-lite 完成后的判断标准

LPFA-lite 通过条件：

```text
ScanNet200:
  Novel >= 0.3167 或 HM >= 0.4312，至少不能明显低于 paper。

ScanNet++:
  Novel >= 0.2166 或 HM >= 0.3182，至少不能明显低于 paper。

更强条件：
  两个数据集的 Novel/HM 都高于 LPHR-Reg-B；
  至少一个数据集接近或超过 v3J/v3U；
  另一个数据集不能明显退化。
```

如果 LPFA-lite 两个数据集都提升 Novel/HM：

```text
1. 保留 LPFA 主线；
2. 做一次 regis1 repeat 确认稳定性；
3. 再考虑 regis3；
4. regis1/regis3 都稳定后才考虑 full5。
```

如果只提升 ScanNet200，不提升 ScanNet++：

```text
1. 不判定为成功；
2. 检查 LPFA 是否对 ScanNet++ 小物体/细粒度类造成过拟合；
3. 优先改成 class-wise reliability alignment，而不是直接调大/调小 lambda；
4. 暂不 full5。
```

如果两个数据集都不提升：

```text
1. 停止 support-only LPFA；
2. 进入 text/VLM prototype fusion；
3. 重点解决 support prototype 局部性；
4. 不再回到 head-anchor sweep。
```

### 4.3 可能的下一阶段方法

若 LPFA-lite 不够好，下一阶段建议不是扫 `lpfa_align_weight`，而是做机制升级：

```text
LPFA-R: reliability-aware feature alignment
  对 support count、support margin、prototype cosine 高的类加强 alignment；
  对低可靠类降低 alignment，避免把坏 prototype 写进 feature space。

LPFA-T: text/VLM-guided prototype fusion
  support prototype 只代表局部样本；
  text/VLM prototype 提供类别语义补充；
  融合后再对 feature space 做轻量 alignment。

LPFA-C: contrastive separation
  不是只把 feature 拉向本类 prototype；
  还要显式推远易混淆 novel/base 类；
  重点解决 novel 内部错分和 base->novel 误检。
```

优先级建议：

```text
1. 先看 LPFA-lite 是否已经带来方向性收益；
2. 若有收益但不稳定，做 LPFA-R；
3. 若低尾类仍然崩，做 LPFA-T；
4. 若 novel 内部混淆严重，做 LPFA-C；
5. 不在当前阶段扩 full5。
```

---

## 5. 阶段性结论

当前阶段的结论是：

```text
LPHR-head-anchor 路线暂时失败；
失败原因不是实现没有生效，而是优化层级不够深；
support prototype 可以提供初始方向，但不能稳定代表 novel 类全局分布；
head anchor 不能解决 feature space 缺少 novel 可分性的问题；
下一步应该等待 LPFA-lite 完成，并优先判断 feature-space alignment 是否比 head-anchor 更接近真实瓶颈。
```

当前不挂起新实验，不扩 full5，不继续扫 head-anchor 超参。下一次只在 LPFA-lite 满足固定完成条件后再整理其结果。

