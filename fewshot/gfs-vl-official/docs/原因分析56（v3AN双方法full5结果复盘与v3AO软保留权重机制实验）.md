# 原因分析56（v3AN双方法full5结果复盘与v3AO软保留权重机制实验）

生成时间：2026-05-22

本文承接：

- `原因分析54（v3AM低尾三split结果复盘与v3AN双方法full5计划）.md`
- `阶段分析55（20260522候选监督框架论文化阶段总结）.md`
- `论文素材3（Risk-Controlled Candidate Supervision论文初稿素材）.md`

统一口径：

```text
ScanNet200 paper:  mIoU/Base/Novel/HM = 0.3923/0.6757/0.3167/0.4312
ScanNet++ paper:   mIoU/Base/Novel/HM = 0.3702/0.6005/0.2166/0.3182
batch size = 12
rcpl_similarity_chunk_size = 32768
epoch = 20
eval_epoch = 20
后续实验只使用 GPU6/GPU7
```

## 1. 本轮最重要结论

`v3AN / v3j_vs_v3u full5 paired evaluation` 已全部完成。GPU6 跑 ScanNet200，GPU7 跑 ScanNet++；每个数据集同时覆盖 `v3J regis1-5` 与 `v3U regis1-5`，总计 20 个任务均有正式 `Val result`。

一句话判断：

```text
v3J 仍然是当前论文主线；v3U 不是全局升级版，而是一个有价值但需要权重/触发强度校准的 evidence-aware soft-retain 模块。
```

更细的判断：

```text
ScanNet200: v3U 平均 HM=0.4407，低于 v3J 的 0.4425，但仍高于 paper 0.4312；同时 HM 方差从 0.0091 降到 0.0057。
ScanNet++: v3U 平均 HM=0.3193，略高于 v3J 的 0.3178，也略高于 paper 0.3182；HM 方差从 0.0207 降到 0.0125。
```

所以这轮不是“v3U 打败 v3J”，也不是“v3U 失败”。更准确的解释是：

```text
v3U 正在改变监督风险分布：它减少极差 split，增强一部分局部/细粒度类，但也会在一些 split 中压低 Novel 或打穿稳定上下文类。
```

这说明论文主方法不能直接写成 v3U。当前更稳的论文结构应是：

```text
RCCS 主干 = v3J base-conflict singleton guard
RCCS 扩展 = v3U evidence-aware soft retention
下一步 = 校准 soft-retain 的权重和触发强度
```

## 2. v3AN 完整结果

### 2.1 ScanNet200

| 方法 | split | mIoU | Base | Novel | HM | mAcc | allAcc | ΔHM vs paper |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v3J | regis1 | 0.3934 | 0.6662 | 0.3206 | 0.4329 | 0.5551 | 0.8080 | +0.0017 |
| v3J | regis2 | 0.4060 | 0.6921 | 0.3297 | 0.4466 | 0.5538 | 0.8213 | +0.0154 |
| v3J | regis3 | 0.4151 | 0.6923 | 0.3412 | 0.4571 | 0.5533 | 0.8245 | +0.0259 |
| v3J | regis4 | 0.4028 | 0.6941 | 0.3251 | 0.4428 | 0.5373 | 0.8221 | +0.0116 |
| v3J | regis5 | 0.3937 | 0.6747 | 0.3187 | 0.4329 | 0.5643 | 0.8041 | +0.0017 |
| v3U | regis1 | 0.4036 | 0.6767 | 0.3308 | 0.4444 | 0.5602 | 0.8099 | +0.0132 |
| v3U | regis2 | 0.3921 | 0.6823 | 0.3147 | 0.4307 | 0.5601 | 0.8138 | -0.0005 |
| v3U | regis3 | 0.4065 | 0.6774 | 0.3343 | 0.4477 | 0.5659 | 0.8120 | +0.0165 |
| v3U | regis4 | 0.3996 | 0.6857 | 0.3233 | 0.4394 | 0.5449 | 0.8197 | +0.0082 |
| v3U | regis5 | 0.4013 | 0.6897 | 0.3245 | 0.4413 | 0.5497 | 0.8207 | +0.0101 |

均值与方差：

| 数据集 | 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | HM std | HM min | HM max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | v3J | 0.4022 | 0.6839 | 0.3271 | 0.4425 | 0.5528 | 0.8160 | 0.0091 | 0.4329 | 0.4571 |
| ScanNet200 | v3U | 0.4006 | 0.6824 | 0.3255 | 0.4407 | 0.5562 | 0.8152 | 0.0057 | 0.4307 | 0.4477 |

paired diff，`v3U - v3J`：

| split | ΔmIoU | ΔBase | ΔNovel | ΔHM | ΔmAcc | ΔallAcc |
|---|---:|---:|---:|---:|---:|---:|
| regis1 | +0.0102 | +0.0105 | +0.0102 | +0.0115 | +0.0051 | +0.0019 |
| regis2 | -0.0139 | -0.0098 | -0.0150 | -0.0159 | +0.0063 | -0.0075 |
| regis3 | -0.0086 | -0.0149 | -0.0069 | -0.0094 | +0.0126 | -0.0125 |
| regis4 | -0.0032 | -0.0084 | -0.0018 | -0.0034 | +0.0076 | -0.0024 |
| regis5 | +0.0076 | +0.0150 | +0.0058 | +0.0084 | -0.0146 | +0.0166 |
| mean | -0.0016 | -0.0015 | -0.0015 | -0.0018 | +0.0034 | -0.0008 |

ScanNet200 的结论：

```text
v3J 在 full5 均值上更高，是当前主线。
v3U 虽然均值略低，但仍高于 paper，并且明显降低 HM 方差。
v3U 的问题集中在 regis2/regis3，说明 soft-retain 不是普适收益，而是 split-sensitive 的风险控制旋钮。
```

### 2.2 ScanNet++

| 方法 | split | mIoU | Base | Novel | HM | mAcc | allAcc | ΔHM vs paper |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v3J | regis1 | 0.3748 | 0.5800 | 0.2379 | 0.3374 | 0.4729 | 0.7872 | +0.0192 |
| v3J | regis2 | 0.3784 | 0.6079 | 0.2254 | 0.3288 | 0.4906 | 0.7935 | +0.0106 |
| v3J | regis3 | 0.3843 | 0.6113 | 0.2330 | 0.3374 | 0.4760 | 0.8219 | +0.0192 |
| v3J | regis4 | 0.3468 | 0.5689 | 0.1988 | 0.2947 | 0.4789 | 0.7700 | -0.0235 |
| v3J | regis5 | 0.3547 | 0.5988 | 0.1920 | 0.2908 | 0.4738 | 0.8064 | -0.0274 |
| v3U | regis1 | 0.3775 | 0.6133 | 0.2202 | 0.3241 | 0.4844 | 0.7867 | +0.0059 |
| v3U | regis2 | 0.3822 | 0.6011 | 0.2362 | 0.3392 | 0.4879 | 0.8101 | +0.0210 |
| v3U | regis3 | 0.3717 | 0.6133 | 0.2106 | 0.3135 | 0.4940 | 0.8108 | -0.0047 |
| v3U | regis4 | 0.3797 | 0.6296 | 0.2131 | 0.3184 | 0.4825 | 0.7989 | +0.0002 |
| v3U | regis5 | 0.3506 | 0.5693 | 0.2048 | 0.3013 | 0.4712 | 0.7574 | -0.0169 |

均值与方差：

| 数据集 | 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | HM std | HM min | HM max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ScanNet++ | v3J | 0.3678 | 0.5934 | 0.2174 | 0.3178 | 0.4784 | 0.7958 | 0.0207 | 0.2908 | 0.3374 |
| ScanNet++ | v3U | 0.3723 | 0.6053 | 0.2170 | 0.3193 | 0.4840 | 0.7928 | 0.0125 | 0.3013 | 0.3392 |

paired diff，`v3U - v3J`：

| split | ΔmIoU | ΔBase | ΔNovel | ΔHM | ΔmAcc | ΔallAcc |
|---|---:|---:|---:|---:|---:|---:|
| regis1 | +0.0027 | +0.0333 | -0.0177 | -0.0133 | +0.0115 | -0.0005 |
| regis2 | +0.0038 | -0.0068 | +0.0108 | +0.0104 | -0.0027 | +0.0166 |
| regis3 | -0.0126 | +0.0020 | -0.0224 | -0.0239 | +0.0180 | -0.0111 |
| regis4 | +0.0329 | +0.0607 | +0.0143 | +0.0237 | +0.0036 | +0.0289 |
| regis5 | -0.0041 | -0.0295 | +0.0128 | +0.0105 | -0.0026 | -0.0490 |
| mean | +0.0045 | +0.0119 | -0.0004 | +0.0015 | +0.0056 | -0.0030 |

ScanNet++ 的结论：

```text
v3U 把 v3J 的最差 split 从 HM=0.2908 抬到 0.3013，并把 HM std 从 0.0207 降到 0.0125。
但 v3U 没有真正抬高 Novel 均值，Novel 反而从 0.2174 微降到 0.2170。
因此 v3U 的收益主要来自 Base/HM 稳定性与最差 split 修复，而不是稳定 Novel 增益。
```

## 3. 训练统计解释

### 3.1 两个数据集的监督强度完全不同

最终 `Train result` 的均值：

| 数据集 | 方法 | candidate_size | candidate_size_on_ignore | partial_to_hard | hard_supervision | base_reject | cand_conf | cand_margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | v3J | 0.3576 | 1.2192 | 0.0088 | 0.7029 | 0.2320 | 0.2871 | 0.0431 |
| ScanNet200 | v3U | 0.3588 | 1.2155 | 0.0091 | 0.7001 | 0.2285 | 0.2906 | 0.0434 |
| ScanNet++ | v3J | 0.9321 | 2.1097 | 0.0281 | 0.5528 | 0.3859 | 0.3008 | 0.0512 |
| ScanNet++ | v3U | 0.9562 | 2.1384 | 0.0276 | 0.5491 | 0.3895 | 0.2919 | 0.0476 |

这张表解释了为什么同一套 v3U 机制在两个数据集上表现不同：

```text
ScanNet200 的 candidate supervision 很轻，hard supervision 约 70%，partial_to_hard 约 0.009。
ScanNet++ 的 candidate supervision 很重，hard supervision 只有约 55%，partial_to_hard 约 0.028。
```

也就是说，ScanNet200 上 v3U 更像一个轻微补证据项；ScanNet++ 上 v3U 进入了更高风险的监督主干区域。相同的 soft-retain 权重在 ScanNet++ 上会产生更强的决策边界扰动。

### 3.2 soft-retain 触发比例很小，但影响很大

v3U 的 soft-retain 均值：

| 数据集 | soft_retain_on_ignore | retain_to_base_conflict_singleton | teacher_top2_agree | soft_retain_weight_mean |
|---|---:|---:|---:|---:|
| ScanNet200 | 0.0003 | 0.2364 | 0.5160 | 0.1806 |
| ScanNet++ | 0.0005 | 0.1757 | 0.5526 | 0.1934 |

这里有一个容易误读的点：

```text
soft_retain_on_ignore 很小，不代表它无关紧要。
```

原因是 v3U 恢复的是一个非常窄的高杠杆桶：本来会被 v3J block 的 base-conflict singleton。这个桶的绝对比例小，但它常常位于 base/novel 边界、局部物体、细粒度物体或上下文强相关区域。一旦进入训练，它对某些类别 IoU 的影响会被放大。

这也解释了 v3AN 的现象：

```text
全局均值只变化千分位到百分位，但 split/class 级别可以出现 0.05 甚至 0.10 以上的 IoU 摆动。
```

### 3.3 v3U 的收益不是来自“候选更多”，而是来自“风险路由变化”

ScanNet200 上 v3J 与 v3U 的 `candidate_size` 几乎一样：

```text
v3J = 0.3576
v3U = 0.3588
```

ScanNet++ 上 v3U 的 `candidate_size` 只略高：

```text
v3J = 0.9321
v3U = 0.9562
```

因此 v3U 不是简单增加 candidate coverage。它真正改变的是：

```text
原本被 v3J 丢弃的 base-conflict singleton，在满足 dynamic/static/teacher 多源证据一致时，被转入低权重 partial-label 通道。
```

这对论文叙事很关键。我们不是在说“多加一些 partial label 就更好”，而是在说：

```text
候选监督的核心问题是路由：hard、partial、ignore 三个通道的风险不同。
```

## 4. 类别级变化揭示的失败模式

### 4.1 ScanNet200：v3U 更偏向局部物体收益，但会伤害稳定上下文/强 base 类

v3U 相对 v3J 的平均 class IoU 增益前列：

| 类别 | ΔIoU |
|---|---:|
| coffee table | +0.0566 |
| book | +0.0499 |
| towel | +0.0294 |
| stool | +0.0285 |
| kitchen counter | +0.0240 |
| radiator | +0.0207 |
| chair | +0.0191 |
| table | +0.0165 |
| sink | +0.0162 |
| monitor | +0.0158 |

v3U 相对 v3J 的平均 class IoU 下降前列：

| 类别 | ΔIoU |
|---|---:|
| toilet | -0.0756 |
| armchair | -0.0635 |
| plant | -0.0465 |
| office chair | -0.0456 |
| cabinet | -0.0433 |
| shower curtain | -0.0298 |
| ceiling | -0.0250 |
| paper towel dispenser | -0.0249 |
| bookshelf | -0.0228 |
| doorframe | -0.0170 |

这说明 v3U 的 soft-retain 有两个方向：

```text
正向：对小物体、局部物体、桌面相关物体补充 novel/边界证据。
负向：对上下文强、base evidence 强、边界依赖大的类产生干扰。
```

ScanNet200 的 regis2/regis3 下滑，很可能不是整体候选失效，而是若干强上下文类被小比例 soft-retain 扰动后，HM 被 Novel/Base 联合拉低。

### 4.2 ScanNet++：v3U 对细粒度类有强收益，但类别方向高度 split-dependent

v3U 相对 v3J 的平均 class IoU 增益前列：

| 类别 | ΔIoU |
|---|---:|
| heater | +0.0926 |
| keyboard | +0.0529 |
| windowsill | +0.0453 |
| trash can | +0.0435 |
| light switch | +0.0312 |
| table | +0.0291 |
| door | +0.0249 |
| chair | +0.0207 |
| window | +0.0183 |
| window frame | +0.0167 |

v3U 相对 v3J 的平均 class IoU 下降前列：

| 类别 | ΔIoU |
|---|---:|
| ceiling lamp | -0.0500 |
| sink | -0.0493 |
| shelf | -0.0357 |
| cabinet | -0.0349 |
| bottle | -0.0259 |
| telephone | -0.0257 |
| blinds | -0.0169 |
| monitor | -0.0126 |
| ceiling | -0.0105 |
| book | -0.0057 |

ScanNet++ 的关键不是“哪些类固定收益/固定受害”，而是同一类别在不同 split 的方向会反转：

```text
sink: regis2 +0.177、regis5 +0.191，但 regis1 -0.178、regis3 -0.199、regis4 -0.238。
ceiling lamp: regis1 +0.288，但 regis5 -0.391。
cabinet: regis4 +0.116，但 regis1 -0.122、regis5 -0.160。
```

这说明 ScanNet++ 的 v3U 不是数据集特异性优化，而是证据质量高度 split-dependent。相同机制在不同 split 上遇到的 support prototype、teacher top2 证据、场景上下文不同，所以同一类可能被救，也可能被扰动。

## 5. 深层原因：v3U 为什么降低方差却不稳定提升均值

### 5.1 v3J 的本质是“风险截断”

v3J 做的事很克制：

```text
遇到 base-conflict singleton，不把它转成 hard novel label。
```

它的优势是稳定，因为它主要减少错误 hard supervision 的代价。它的局限也明显：一部分真实 novel evidence 会被一起 block，尤其是边界、小物体或 teacher/base 仍然犹豫的点。

所以 v3J 是很适合做论文主干的：

```text
它表达了 base-preserving supervision routing 的核心思想，且 full5 证据更稳。
```

### 5.2 v3U 的本质是“弱恢复”，不是“更强监督”

v3U 没有推翻 v3J，而是在 v3J block 后恢复一个窄桶：

```text
dynamic singleton
+ static partial contains dynamic label
+ teacher novel top2 agree
=> low-weight partial supervision
```

这个设计方向是对的，因为它避免了 keep/drop 二值化。但 v3AN 告诉我们：

```text
当前 weight=0.35 对某些 split 仍然偏强。
```

证据是：

```text
ScanNet200 regis1/regis5 受益，但 regis2/regis3 下降。
ScanNet++ regis2/regis4/regis5 受益，但 regis1/regis3 的 Novel 被压低。
```

如果触发桶完全错误，应该几乎所有 split 都下降；如果权重完全合适，应该多数 split 单调提升。现在处在中间态，更像是：

```text
触发桶有信息，但部分样本/类别的监督强度过高。
```

### 5.3 为什么 lower weight 是下一步最干净的实验

下一步不能立刻改 teacher 条件、改 static candidate 条件、改 class quota，因为那会把变量混在一起。最干净的诊断是：

```text
保持 v3U 触发条件完全不变，只把 soft-retain partial weight 从 0.35 降到 0.20。
```

这样可以直接回答一个问题：

```text
v3AN 的失败主要来自触发桶质量不够，还是来自保留证据权重过强？
```

如果 `w020` 修复 regis2/regis3/regis1 这类失败 split，同时保留 regis4/regis5 的收益，说明 v3U 应升级为“可校准软保留”。如果 `w020` 仍失败，说明问题在触发条件，需要进一步引入 adaptive teacher-margin / class-risk gate。

## 6. 当前方法定位：避免论文写成简单增量

v3AN 后，论文叙事应该更清楚地把 RCPL 和 RCCS 分开：

```text
RCPL = candidate proposal / partial-label primitive
RCCS = supervision routing and risk-control framework
```

当前最稳的包装方式：

```text
1. RCPL-style candidate proposal 只回答“哪些 novel 类可能成立”。
2. RCCS 的核心贡献是回答“这些候选应该进 hard、partial 还是 ignore”。
3. v3J 是 RCCS 的主干：base-conflict singleton guard。
4. v3U 是 RCCS 的扩展：evidence-aware soft retention。
5. v3AO 要验证 soft retention 是否需要更弱的校准权重。
```

这样就不是“我试了 v3J/v3U/v3AO 三个增量版本”，而是一个系统方法：

```text
先提出 candidate supervision 的风险路由问题；
再识别最危险的 base-conflict singleton；
再用 guard 截断 hard-label 风险；
最后用 evidence-aware retain 恢复一部分可疑但有价值的弱证据。
```

## 7. 下一步行动：v3AO 六任务机制实验

### 7.1 实验假设

v3AO 的假设：

```text
v3U 的触发桶包含有效 novel evidence，但 weight=0.35 对高敏感 split 偏强。
把 soft-retain partial weight 降到 0.20，可以减少负向扰动，同时保留正向局部物体收益。
```

配置变化只有一项：

```python
rcpl_v3u_soft_retain_partial_weight = 0.20
```

### 7.2 任务选择

本轮只跑 6 个任务，每个数据集 3 个 split，只使用 GPU6/GPU7：

| GPU | 数据集 | split | 选择理由 |
|---|---|---|---|
| GPU6 | ScanNet200 | regis1 | v3U 正收益，验证降权后是否保留收益 |
| GPU6 | ScanNet200 | regis2 | v3U 明显负收益，验证降权后是否修复 collapse |
| GPU6 | ScanNet200 | regis5 | v3U 正收益，验证降权后是否保留收益 |
| GPU7 | ScanNet++ | regis1 | v3U Base 升但 Novel 降，验证降权后是否恢复 Novel |
| GPU7 | ScanNet++ | regis3 | v3U 最明显负收益，验证降权是否修复 |
| GPU7 | ScanNet++ | regis4 | v3U 最明显正收益，验证降权后是否保留收益 |

这个选择比随机跑 3 个 split 更有诊断价值，因为它同时覆盖：

```text
正向 split、负向 split、Base/Novel trade-off split、强收益 split。
```

### 7.3 成功标准

v3AO 通过的最低标准：

```text
ScanNet200 regis2 HM 明显高于 v3U 的 0.4307，最好接近或超过 v3J 的 0.4466。
ScanNet200 regis1/regis5 不应明显丢掉 v3U 的收益。
ScanNet++ regis1/regis3 的 Novel drop 要明显减轻。
ScanNet++ regis4 不应从 0.3184 大幅回落到 v3J 的 0.2947。
```

如果结果满足：

```text
负向 split 修复，正向 split 基本保留
```

则下一步可以把 soft-retain 写成可校准模块，并进入 full5 `w020` 对照。如果结果不满足，则说明静态降权不够，需要做 adaptive weight。

### 7.4 v3AO 后的分支

分支 A，`w020` 明显更稳：

```text
跑 v3AP: v3U-w020 full5 paired，对 v3J 做完整复验。
论文中把 soft retention 写成 low-risk optional extension。
```

分支 B，`w020` 修复负向但丢掉正向：

```text
做 adaptive weight: 根据 teacher top2 margin / candidate second-gap / class risk 调整 0.10-0.35。
```

分支 C，`w020` 仍无法修复负向：

```text
soft-retain 的问题不是权重，而是触发桶质量。
下一步要增加 teacher-margin 下限或 class-level risk gate，优先保护 sink/cabinet/ceiling lamp/office chair 等高波动类。
```

分支 D，`w020` 全面退化：

```text
v3U 暂不进入论文主方法，只保留为分析模块。
论文主线聚焦 v3J / RCCS guard，避免把未稳定扩展写成核心贡献。
```

## 8. 本轮新实验文件

新增配置：

```text
gfs-vl-rcpl-incremental-exp/configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3u_static_partial_soft_retain_w020.py
gfs-vl-rcpl-incremental-exp/configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3u_static_partial_soft_retain_w020.py
```

新增脚本：

```text
scripts/run_v3ao_v3u_w020_mechanism_gpu67_20260522.sh
```

推荐监控：

```bash
cd /duqifei/duqifei/fewshot
python scripts/watch_progress.py --tag v3ao_v3u_w020_mechanism_dual_dataset_20260522
tail -f logs/v3ao_v3u_w020_mechanism/v3ao_v3ao_v3u_w020_mechanism_dual_dataset_20260522.log
```

## 9. 结论

v3AN 的最大价值不是给出一个更高的单点分数，而是把方法边界画清楚了：

```text
v3J 是稳定主干。
v3U 是可解释的软保留扩展。
v3U 的问题不是方向完全错，而是监督强度和触发质量还需要校准。
```

因此下一步不应该继续盲目堆 trick，而应该做机制诊断：

```text
先用 v3AO-w020 判断权重是否是主要矛盾；
再决定是否进入 adaptive retain 或 full5 复验。
```

这条路线对论文也更干净：我们不是把实验编号包装成方法，而是把实验收敛到一个明确科学问题：

```text
在 generalized few-shot 3D segmentation 中，novel candidate supervision 不应被简单 harden，也不应被粗暴丢弃；它需要一个 base-preserving、risk-controlled、evidence-aware 的监督路由机制。
```
