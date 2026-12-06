# 原因分析62（LPHR-Reg-R可靠性锚定失败复盘与下一阶段特征链路转向）

生成时间：2026-05-23  
当前状态：`lphr_reg_reliable_regis1_gpu67_20260523_run1` 已完成训练与独立 evaluate，GPU6/GPU7 已空闲。  
执行要求：本轮只整理结果、分析原因、规划下一步；暂不挂起新实验。

远端结果路径：

```text
summary:
/duqifei/duqifei/fewshot/logs/lphr_reg_reliable/summary_lphr_reg_reliable_regis1_gpu67_20260523_run1.txt

ScanNet200:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_lphr_reg_reliable_regis1_lphr_reg_reliable_regis1_gpu67_20260523_run1_direct_bs12

ScanNet++:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_lphr_reg_reliable_regis1_lphr_reg_reliable_regis1_gpu67_20260523_run1_direct_bs12
```

---

## 1. 结论先行

本轮 `LPHR-Reg-R` 没有通过。更准确地说，它否定了一个关键假设：

```text
“只要按 support count / support margin 给 prototype anchor 做可靠性加权，
就能同时保住 ScanNet200 和 ScanNet++ 的 Novel/HM。”
```

实际结果显示：

```text
1. ScanNet200 只把 Base 拉高，但 Novel/HM 继续下降。
2. ScanNet++ 全面退化，Novel 和 HM 明显低于 proto-init、uniform anchor、paper baseline 和 v3J/v3U 参考点。
3. reliability-aware anchor 没有解决 base/novel 决策几何问题，也没有修复 novel head 与真实验证分布之间的错配。
4. 继续扫 anchor weight、count_thr、margin_scale、min_weight 的收益预期很低，且容易变成无目标调参。
```

阶段性判断：

```text
LPHR 作为“novel head 初始化/锚定”路线暂时停止扩展。
不要扩到 full5。
不要继续围绕 anchor 权重做盲扫。
下一步应从 classifier head 层面转向 feature-space / VLM 表征蒸馏层面。
```

---

## 2. 本轮实验结果

实验配置：

```text
method = LPHR-Reg-R / reliability-aware prototype anchor
tag = lphr_reg_reliable_regis1_gpu67_20260523_run1
shot = 5-shot
split = regis1
datasets = ScanNet200 + ScanNet++
GPU = ScanNet200 on GPU6, ScanNet++ on GPU7
epoch = 20
anchor_weight = 0.05
reliability_count_thr = 2000.0
reliability_margin_scale = 2.0
reliability_min_weight = 0.1
```

独立 evaluate 结果：

| 数据集 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| ScanNet200 | 0.3767 | 0.6737 | 0.2975 | 0.4127 | 0.5209 | 0.8085 |
| ScanNet++ | 0.3582 | 0.6013 | 0.1962 | 0.2959 | 0.4532 | 0.8132 |

训练结束自动 eval 与独立 evaluate 基本一致：

| 数据集 | 来源 | mIoU | Base | Novel | HM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | train.log eval | 0.3758 | 0.6738 | 0.2963 | 0.4116 |
| ScanNet200 | test.log eval | 0.3767 | 0.6737 | 0.2975 | 0.4127 |
| ScanNet++ | train.log eval | 0.3595 | 0.6025 | 0.1974 | 0.2974 |
| ScanNet++ | test.log eval | 0.3582 | 0.6013 | 0.1962 | 0.2959 |

---

## 3. 与关键参考点对比

### 3.1 三个 LPHR 变体内部对比

| 数据集 | 方法 | mIoU | Base | Novel | HM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | LPHR proto-init | 0.3769 | 0.6635 | 0.3004 | 0.4136 |
| ScanNet200 | LPHR-Reg-B uniform anchor | 0.3812 | 0.6580 | 0.3074 | 0.4190 |
| ScanNet200 | LPHR-Reg-R reliable anchor | 0.3767 | 0.6737 | 0.2975 | 0.4127 |
| ScanNet++ | LPHR proto-init | 0.3713 | 0.6105 | 0.2119 | 0.3146 |
| ScanNet++ | LPHR-Reg-B uniform anchor | 0.3748 | 0.6227 | 0.2096 | 0.3136 |
| ScanNet++ | LPHR-Reg-R reliable anchor | 0.3582 | 0.6013 | 0.1962 | 0.2959 |

差值 `Reg-R - proto-init`：

| 数据集 | ΔmIoU | ΔBase | ΔNovel | ΔHM |
|---|---:|---:|---:|---:|
| ScanNet200 | -0.0002 | +0.0102 | -0.0029 | -0.0009 |
| ScanNet++ | -0.0131 | -0.0092 | -0.0157 | -0.0187 |

差值 `Reg-R - uniform anchor`：

| 数据集 | ΔmIoU | ΔBase | ΔNovel | ΔHM |
|---|---:|---:|---:|---:|
| ScanNet200 | -0.0045 | +0.0157 | -0.0099 | -0.0063 |
| ScanNet++ | -0.0166 | -0.0214 | -0.0134 | -0.0177 |

这说明 reliability-aware anchor 没有比 uniform anchor 更稳。它在 ScanNet200 上只换来了 Base 增益，代价是 Novel/HM 下降；在 ScanNet++ 上则直接全面退化。

### 3.2 与 paper baseline 对比

| 数据集 | 对比 | ΔmIoU | ΔBase | ΔNovel | ΔHM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | Reg-R - paper | -0.0156 | -0.0020 | -0.0192 | -0.0185 |
| ScanNet++ | Reg-R - paper | -0.0120 | +0.0008 | -0.0204 | -0.0223 |

本轮没有达到 paper baseline。ScanNet++ 的 Base 与 paper 基本持平，但 Novel/HM 明显更低，这说明问题集中在 novel 决策，而不是整体训练失败。

### 3.3 与近期强参考点对比

| 数据集 | 对比 | ΔmIoU | ΔBase | ΔNovel | ΔHM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | Reg-R - v3J | -0.0167 | +0.0075 | -0.0231 | -0.0202 |
| ScanNet200 | Reg-R - v3U | -0.0269 | -0.0030 | -0.0333 | -0.0317 |
| ScanNet++ | Reg-R - v3J | -0.0166 | +0.0213 | -0.0417 | -0.0415 |
| ScanNet++ | Reg-R - v3U | -0.0193 | -0.0120 | -0.0240 | -0.0282 |

最关键的是 ScanNet++ vs v3J：

```text
Base +0.0213
Novel -0.0417
HM -0.0415
```

这不是普通方差能解释的模式，而是典型的 base/novel 平衡错位：base evidence 被保住甚至更强，但 novel recall 被明显牺牲。

---

## 4. 诊断统计

对本轮最终 checkpoint 额外跑了 `diagnose_lphr_regis1.py`，只做统计，不重新训练。

### 4.1 head/support 对齐

| 数据集 | valid_ratio | head-support cosine mean | support margin mean |
|---|---:|---:|---:|
| ScanNet200 | 1.0000 | 0.7055 | 2.6648 |
| ScanNet++ | 1.0000 | 0.6843 | 1.1497 |

对比前两轮诊断：

| 数据集 | proto-init cosine | uniform anchor cosine | reliable anchor cosine |
|---|---:|---:|---:|
| ScanNet200 | 0.6759 | 0.7114 | 0.7055 |
| ScanNet++ | 0.6198 | 0.7497 | 0.6843 |

可靠性加权确实改变了 anchor 行为：它没有像 uniform anchor 那样强行把所有 novel head 拉向 prototype。ScanNet++ 的 head-support cosine 从 uniform anchor 的 `0.7497` 降到 `0.6843`。但指标没有变好，反而更差。

这说明当前失败不是“anchor 不够强”这么简单。更强的 uniform anchor 已经证明会伤害 ScanNet++；更弱、更可靠性加权的 anchor 也没救回来。问题不是 anchor 强度，而是 anchor 本身锚定的对象不够可靠，且没有改变底层 feature space。

### 4.2 base/novel logit 决策仍然失衡

| 数据集 | base_win_ratio | novel_win_ratio | base_max_mean | novel_max_mean | novel-base margin mean |
|---|---:|---:|---:|---:|---:|
| ScanNet200 | 0.6857 | 0.3143 | 9.2983 | 7.7233 | -1.5750 |
| ScanNet++ | 0.7688 | 0.2312 | 8.7564 | 5.9109 | -2.8455 |

和 proto-init 相比：

```text
ScanNet200:
base_win_ratio 0.6916 -> 0.6857，略降；
novel-base margin -1.5386 -> -1.5750，略差；
最终 Novel 0.3004 -> 0.2975，HM 0.4136 -> 0.4127。

ScanNet++:
base_win_ratio 0.7905 -> 0.7688，略降；
novel-base margin -2.9604 -> -2.8455，表面略好；
最终 Novel 0.2119 -> 0.1962，HM 0.3146 -> 0.2959。
```

ScanNet++ 这里尤其关键：从全局 logit 统计看，base dominance 略有缓解，但 Novel/HM 反而显著下降。这说明简单的 branch-level base/novel 胜率不是充分解释变量。可靠性 anchor 可能让一部分点从 base 错到 novel，但这些 novel 预测并没有落到正确 novel 类上，导致 false positive 和 novel 内部错分增加，最终 IoU 更低。

### 4.3 head norm 仍然不对称

| 数据集 | base head norm mean | novel head norm mean | novel min | novel max |
|---|---:|---:|---:|---:|
| ScanNet200 | 1.6405 | 1.5326 | 1.2848 | 1.9580 |
| ScanNet++ | 1.7486 | 1.4780 | 1.1371 | 1.7341 |

ScanNet++ 的 base/novel head norm 差距明显更大。即使使用 prototype anchor，novel head 的整体尺度仍低于 base head。更重要的是，norm 对齐本身已经在 proto-init 中做过，但效果有限；这进一步说明真正问题不只是尺度，而是分类方向、类间边界和 feature space 未对齐。

---

## 5. 为什么 reliability-aware anchor 会失败

### 5.1 可靠性指标是 support 内部可靠，不等于 validation 泛化可靠

本轮可靠性权重主要来自：

```text
support count
support 阶段 novel-vs-base margin
```

这两个指标能说明一个类在 support set 上是否容易被当前模型识别，但不能保证它在 validation/test 分布上可泛化。少样本语义分割里的 support 往往来自极少数场景，它有两个天然风险：

```text
1. support 场景覆盖的外观、尺度、遮挡、上下文有限；
2. support 中可分的局部 prototype，未必是全局类别 prototype。
```

因此 reliability-aware anchor 可能做了一个“看似合理但目标错位”的动作：它降低了一些低可靠类的 anchor，同时保留了一些 support 上看起来可靠但验证集不泛化的类。最终既没有强到稳定所有 novel head，也没有准到只约束真正可靠的类别。

### 5.2 anchor 约束的是 classifier head，不约束 feature space

GFS-VL 的最终预测来自：

```text
PTv3 feature -> base linear head / novel linear head -> joint logits
```

LPHR 当前三轮都主要改的是 `novel_seg_head.weight`。这会带来一个根本限制：

```text
如果 PTv3 feature space 本身没有把 novel 类聚到正确语义方向，
那么无论 novel head 初始化得多漂亮，最终也只是拿一个线性边界去切一个不够可分的空间。
```

proto-init 只改初始点，uniform anchor 持续拉方向，reliable anchor 选择性拉方向。三者都没有让特征空间吸收 VLM/text/support 的语义结构，所以它们很难从根上提升 Novel。

### 5.3 anchor 会加剧 novel 内部竞争

ScanNet++ 的现象说明，全局 base/novel margin 稍微变好不等于 Novel IoU 变好。原因是 mIoU 不是只看“有没有预测成 novel”，而是看“预测成正确 novel 类”。

可靠性 anchor 可能带来两类错误：

```text
1. 一些本来应保持 base 的点被推向 novel，但落到错误 novel 类，形成误检；
2. 一些 novel 类之间的 head 更接近 support prototype，但类间边界没有变清楚，形成 novel 内部错分。
```

这解释了为什么 ScanNet++ 的 `base_win_ratio` 从 0.7905 降到 0.7688 后，Novel/HM 不是上升，而是下降。

### 5.4 anchor loss 的量级太小，但简单加大不是出路

训练日志中 `loss_lphr_anchor` 大致在：

```text
ScanNet200: 0.003 - 0.0067
ScanNet++: 0.004 左右
```

相对 CE loss，它只是一个弱约束。表面上可以说“加大 anchor weight”，但 uniform anchor 已经给出反证：更强的统一约束只在 ScanNet200 小幅改善，在 ScanNet++ 没有带来 Novel/HM 增益。继续加权重很可能让低质量 prototype 更强地干扰训练。

因此本轮不能得出“anchor 不够强”的结论，而应该得出：

```text
当前 anchor 信号的信息质量不足以作为主优化目标。
```

### 5.5 这一路线已经接近局部上限

三轮 LPHR 的轨迹是：

```text
proto-init:
解决 novel head 从哪里开始。

uniform anchor:
解决 novel head 训练中是否偏离 support prototype。

reliable anchor:
解决所有 prototype 是否应该同等强度约束。
```

这三个问题是合理的，但它们都在同一个层面：classifier head geometry。当前结果说明，只围绕 head 做初始化、锚定、可靠性加权，无法稳定跨数据集提升 HM。继续沿这个层面微调，很可能只是在调局部几何，而不是解决 GFS-VL 全链路的主矛盾。

---

## 6. 阶段性结论

本阶段结论：

```text
LPHR-head-anchor 路线暂不通过。
不扩 full5。
不继续做 anchor 超参扫描。
不把 ScanNet200 的 Base 增益包装成方法有效。
```

更具体地说：

```text
1. Reg-R 没有证明 class-wise reliability anchor 能跨数据集稳定工作。
2. ScanNet++ 的大幅退化说明该机制存在数据分布风险。
3. 当前 GFS-VL 的瓶颈更可能在 feature space 没有吸收 VLM/text/support 语义，而不在 head 是否被 prototype 拉住。
4. 下一步应该从“怎么设 novel head”转向“怎么让 PTv3 feature 具备 novel 语义可分性”。
```

---

## 7. 下一步行动计划

暂不挂起新实验。建议下一步按以下顺序推进。

### 7.1 先做一个无训练诊断

目标：确认是否真的是 feature space 问题，而不是评估脚本、class mapping 或 checkpoint 对比问题。

要做的事：

```text
1. 修正 diagnose_lphr_regis1.py 的 --options 解析问题，确保 save_path 指向当前实验目录。
2. 明确 test.log 中 Class_i 与 novel class/global class 的映射，避免 class-wise IoU 与 support stats 错配。
3. 对 proto-init、uniform anchor、reliable anchor 三个 checkpoint 输出同一格式的诊断表。
4. 重点看：
   - correct novel vs wrong novel 的比例；
   - base->novel 误检和 novel->base 漏检；
   - novel 内部混淆矩阵；
   - feature 到 support prototype / text prototype / VLM prototype 的距离。
```

这一步不需要训练，只需要读取已有 checkpoint 和 validation/test 输出。

### 7.2 下一条主线：Feature-Space Semantic Alignment

建议暂命名为：

```text
LPFA: Language-Prototype Feature Alignment
中文：语言-原型特征对齐
```

核心思想：

```text
不再只把 support/text/VLM 信息写进 novel classifier head，
而是让 PTv3 输出的点特征本身靠近对应的语义原型。
```

形式上，当前 head-anchor 优化的是：

```text
W_novel -> support prototype
```

下一步应优化：

```text
f_theta(x) -> support/text/VLM semantic prototype
```

建议最小实现：

```text
1. 保持 GFS-VL 原有 CE / pseudo-label 训练主流程不变。
2. 新增一个轻量 projection head，把 PTv3 feature 投影到 prototype space。
3. 对 support points 使用真实 novel 标签做 prototype alignment。
4. 对 pseudo-label points 只使用高置信、低冲突样本做弱 alignment。
5. loss 使用 cosine / InfoNCE / supervised contrastive 中最简单稳定的一种。
6. 不直接改 candidate routing，不回到 RCCS/ECCS。
```

这条路线的意义：

```text
head-anchor 只修最后一层；
feature alignment 修最后一层之前的表征空间。
如果 VLM/text/support 的语义能进入 feature space，novel head 才有可能真正获得可泛化边界。
```

### 7.3 第一个可运行实验设计

只做 regis1，双数据集，GPU6/GPU7。

```text
experiment = lpfa_support_align_regis1
datasets = ScanNet200 + ScanNet++
shot = 5-shot
split = regis1
epoch = 20
batch_size = 12
```

最小变更：

```text
新增 loss:
L_total = L_gfsvl + lambda_align * L_align

L_align = 1 - cos(P(f_i), p_y)

其中：
f_i 是 PTv3 点特征；
P 是轻量投影头；
p_y 是该类 support prototype 或融合后的语义 prototype；
lambda_align 先取很小值，例如 0.01 或 0.02。
```

通过条件：

```text
ScanNet200:
至少不低于 paper HM 0.4312，理想上接近或超过 v3J 0.4329。

ScanNet++:
至少不低于 paper HM 0.3182，且 Novel 不低于 0.2166。

更重要的是：
不能出现一个数据集涨、另一个数据集大幅跌。
```

### 7.4 备选路线

如果 LPFA-lite 实现成本过高，备选做一个更轻量的 representation regularization：

```text
Proto-Contrast Lite:
在 support + NB-Mix patch 内做同类拉近、异类推远；
不直接使用 candidate supervision 改 loss；
不改 head anchor；
只改变 feature space 的类间结构。
```

如果仍然失败，再考虑：

```text
Text/VLM prototype fusion:
用 text prototype 或 VLM prototype 改善 support prototype 的泛化性，
但它必须进入 feature alignment 或 contrastive learning，
不能只继续写入 head。
```

---

## 8. 明确不做的事

下一阶段不建议做：

```text
1. 不继续扫 lphr_anchor_weight。
2. 不继续扫 reliability_count_thr / margin_scale / min_weight。
3. 不扩 full5。
4. 不只在 ScanNet++ 上特异性优化。
5. 不回到 RCCS/ECCS/candidate routing。
6. 不把 Base 上涨当作成功，核心仍然看 Novel/HM。
```

---

## 9. 本次阻塞问题复盘

这次监督/等待出错的原因需要单独记录，避免下次重复。

错误点：

```text
1. Bash wait 只能等待当前 shell 的子进程，不能等待已经 detach 到 PPID=1 的 supervisor。
2. pidwait -F 在当前远端环境里没有按预期阻塞，不能作为完成判据。
3. tail --pid 这类日志等待方式也不适合本项目，因为日志写入和进程退出之间存在多层 supervisor/train/eval 关系。
```

后续固定完成判据：

```text
1. summary 文件非空；
2. 对应 test.log 出现 “Eval result: Final”；
3. pgrep -af <TAG> 无 train.py/test.py/supervisor 残留；
4. GPU6/GPU7 不再有该 tag 相关训练进程。
```

后续如果需要阻塞等待，应该写一个明确的 supervisor 内部同步逻辑：在同一个 shell 中保存 train/eval PID，并在该 shell 内 `wait $PID`；不要再从外部猜已经 detach 的进程状态。

