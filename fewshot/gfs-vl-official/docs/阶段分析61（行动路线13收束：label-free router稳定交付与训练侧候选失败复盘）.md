# 阶段分析61：行动路线13收束

生成时间：2026-05-28

## 1. 当前结论

行动路线13的核心目标是：先把 label-free router 做稳，再尝试给 router 扩展更强的 eval-only / training-side 候选；只有候选在低尾 split 上证明跨数据集、可信、稳定，才进入 full5。

本阶段结论很明确：

1. **P0 label-free router 已经是当前可交付主线。**
   - exact router 在低 query even-b12 多 seed 下基本复现 oracle 选择。
   - family-collapse router 牺牲极小精度，换来更少微动作、更好解释性和更低过拟合风险。

2. **P1 eval-only 新动作没有产生可扩展候选。**
   - `v3U_guarded_CW` 对 ScanNet++ r4/r5 只有极小变化，且 gate 基本未真正介入。
   - `dynamic_budget_CW` 明显破坏 base-novel 平衡，两个数据集都下降。

3. **P2 training-side 候选出现单点亮点，但没有通用性。**
   - NB-Mix 能救部分 ScanNet++ 低尾 split，但伤 ScanNet200。
   - classwise PS/AI 能救 ScanNet++ r4，但 r5 和 ScanNet200 均不成立。
   - 因此不能进入 full5，也不应该继续围绕该方向做盲目调参。

最终建议：**P3 以 P0 family-collapse router 作为稳定交付线；P1/P2 作为机制分析和消融证据，不作为主方法扩展。**

## 2. P0：label-free router 稳定性

### 2.1 low-query multi-seed 复现

使用 `max_val_batches=12`、`val_sample_mode=even`、不使用 test label / IoU / split id，仅使用：

- `support_margin_mean`
- `support_negative_count`
- `base_win_ratio`

结果：

| seed | exact match | family match | ScanNet200 HM | ScanNet++ HM |
|---|---:|---:|---:|---:|
| 20260529 | 10/10 | 10/10 | 0.4472 | 0.3274 |
| 20260530 | 10/10 | 10/10 | 0.4472 | 0.3274 |
| 20260531 | 9/10 | 9/10 | 0.4471 | 0.3274 |

唯一不稳定点是 ScanNet200 r4 在 `CW_0.50` 与 `BudgetCW_top3` 之间切换，代价只有约 `-0.0005 HM`。这说明 router 不是靠大规模 query 或 split 记忆生效，而是一个低 query 条件下可复现的选择规则。

### 2.2 family-collapse 稳定交付

family-collapse 固定为：

- `v3U -> v3U`
- `CW -> CW_0.50`
- `BudgetCW -> BudgetCW_top2`

结果：

| 方法 | ScanNet200 HM | ScanNet++ HM |
|---|---:|---:|
| exact router | 0.4472 | 0.3274 |
| family-collapse router | 0.4469 | 0.3274 |

family-collapse 几乎不损失 ScanNet++，ScanNet200 只损失 `0.0003 HM`，但显著减少了 `CW_0.10/0.50`、`top2/top3` 这类微动作选择带来的“像调参”的风险。

### 2.3 feature-noise 压力测试

在 1000 次扰动中：

| 扰动级别 | exact stability | family stability | ScanNet200 mean HM | ScanNet++ mean HM |
|---|---:|---:|---:|---:|
| b0.002/m0.03 | 1.000 | 1.000 | 0.4472 | 0.3274 |
| b0.005/m0.05 | 1.000 | 1.000 | 0.4472 | 0.3274 |
| b0.010/m0.10/n1 | 0.935 | 0.941 | 0.4467 | 0.3274 |

即使在较强扰动下，ScanNet200 平均 HM 只从 `0.4472` 到 `0.4467`，ScanNet++ 基本不变。这个结果支持把 P0 作为稳定交付线。

## 3. P1：eval-only 候选失败原因

### 3.1 `v3U_guarded_CW`

目标是让 v3U 保守主干保留，同时给可靠 novel 类小幅 classwise CW 恢复。

低尾结果：

| split | router HM | P1-A HM | 变化 |
|---|---:|---:|---:|
| ScanNet++ r4 | 0.3184 | 0.3189 | +0.0005 |
| ScanNet++ r5 | 0.3013 | 0.3033 | +0.0020 |

失败原因不是方向完全错误，而是 gate 过于保守，实际 active 类几乎为 0。换句话说，它没有真的改变决策，只是在 v3U 附近产生微小波动。因此不构成新 action。

### 3.2 `dynamic_budget_CW`

目标是让 top-k / budget 随 support_negative_count 和 query margin 动态变化。

结果明显下降：

| split | router HM | P1-B HM | 变化 |
|---|---:|---:|---:|
| ScanNet200 r1 | 0.4444 | 0.4336 | -0.0108 |
| ScanNet200 r5 | 0.4413 | 0.4324 | -0.0089 |
| ScanNet++ r4 | 0.3184 | 0.2939 | -0.0245 |
| ScanNet++ r5 | 0.3013 | 0.2904 | -0.0109 |

失败原因是 dynamic budget 把“候选类扩张”变成了过度重分配。对 GFS-VL 这种 strong base evidence 场景，novel 端预算变化稍微激进，就会打破 base-novel balance。这个方向不适合继续扩网格。

## 4. P2-A：NB-Mix 候选失败原因

### 4.1 cpNB_A：`nbmix_fgtight_halo`

| split | router HM | cpNB_A HM | 变化 |
|---|---:|---:|---:|
| ScanNet++ r4 | 0.3184 | 0.3182 | -0.0002 |
| ScanNet++ r5 | 0.3013 | 0.3285 | +0.0272 |
| ScanNet200 r1 | 0.4444 | 0.4339 | -0.0105 |
| ScanNet200 r5 | 0.4413 | 0.4343 | -0.0070 |

cpNB_A 的亮点是 ScanNet++ r5 大幅恢复 novel，但代价是 ScanNet200 下滑。这说明 halo/context-preserving 对 ScanNet++ 某些低尾 support 稀疏 split 有帮助，但它不是通用训练策略。

### 4.2 cpNB_D：`nbmix_survival_aware`

| split | router HM | cpNB_D HM | 变化 |
|---|---:|---:|---:|
| ScanNet++ r4 | 0.3184 | 0.3241 | +0.0057 |
| ScanNet++ r5 | 0.3013 | 0.2912 | -0.0101 |
| ScanNet200 r1 | 0.4444 | 0.4353 | -0.0091 |
| ScanNet200 r5 | 0.4413 | 0.4299 | -0.0114 |

它能救 r4，但毁 r5 和 ScanNet200，说明 survival-aware 不是稳定提升，而是在不同 split 间改变了前景保留和上下文扰动的平衡。

### 4.3 cpNB_C：`halo_bgcap`

| split | router HM | cpNB_C HM | 变化 |
|---|---:|---:|---:|
| ScanNet++ r4 | 0.3184 | 0.2954 | -0.0230 |
| ScanNet++ r5 | 0.3013 | 0.2900 | -0.0113 |
| ScanNet200 r1 | 0.4444 | 0.4433 | -0.0011 |
| ScanNet200 r5 | 0.4413 | 0.4318 | -0.0095 |

background cap 能缓解 ScanNet200 r1 的损伤，但 ScanNet++ 低尾崩掉，说明这类混合约束会压缩必要上下文，尤其对 ScanNet++ 的细粒度/稀有结构不友好。

## 5. P2-B：classwise PS/AI 机制拆分

P2-B 的目的不是继续调阈值，而是验证训练标签生成链路中“伪标签筛选”和“AI 背景补全”哪个环节更容易造成不稳定。

### 5.1 cwPAA：风险类硬过滤 PS + 抬高 AI 阈值

| split | router HM | cwPAA HM | 变化 |
|---|---:|---:|---:|
| ScanNet++ r4 | 0.3184 | 0.3312 | +0.0128 |
| ScanNet++ r5 | 0.3013 | 0.2913 | -0.0100 |
| ScanNet200 r1 | 0.4444 | 0.4183 | -0.0261 |
| ScanNet200 r5 | 0.4413 | 0.4231 | -0.0182 |

cwPAA 是一个典型的“单点很亮、整体不可用”的结果。它能明显救 ScanNet++ r4，但对 r5 和 ScanNet200 的伤害太大。

训练日志显示，硬过滤非常激进：

| split | logged keep ratio | zero-kept risk lines |
|---|---:|---:|
| ScanNet200 r1 | 0.4625 | 24/40 |
| ScanNet200 r5 | 0.5566 | 17/40 |
| ScanNet++ r4 | 0.6917 | 26/40 |
| ScanNet++ r5 | 0.6035 | 21/40 |

大量类即使整体 VLM prototype similarity 很高，也会因为 local consensus 为 0 被删成 `kept=0/xx`。这说明 cwPAA 的主要风险不是 AI 扩张，而是把本来可用的 novel seed 监督删掉了。

### 5.2 cwPAB：保留 PS，只对风险类抬高 AI 阈值

| split | router HM | cwPAB HM | 变化 |
|---|---:|---:|---:|
| ScanNet++ r4 | 0.3184 | 0.3301 | +0.0117 |
| ScanNet++ r5 | 0.3013 | 0.3103 | +0.0090 |
| ScanNet200 r1 | 0.4444 | 0.4238 | -0.0206 |
| ScanNet200 r5 | 0.4413 | 0.4232 | -0.0181 |

cwPAB 证明了一个关键机制：**保留 PS seed 可以修复 cwPAA 对 ScanNet++ r5 的伤害**。r5 从 `0.2913` 回到 `0.3103`，说明硬删 seed 是 cwPAA 失败的重要原因。

但 ScanNet200 仍然在 `0.423` 左右，远低于 router 的 `0.441-0.444`。这说明仅靠 PS/AI 训练侧重排，不能跨数据集通用地超过 eval-only router。ScanNet200 的 base evidence 更强、base-novel 边界更稳定，训练侧错误伪标签会被 cross-entropy 放大，代价比 ScanNet++ 更高。

## 6. 系统性原因分析

### 6.1 为什么 eval-only router 更稳

eval-only router 不改变训练分布，只在推理/评估阶段基于 support 与 query 诊断选择 action。它的优势是：

- 不把错误 novel 监督写入训练过程；
- 不通过 cross-entropy 放大早期伪标签错误；
- 可以根据 split 的 base evidence 与 support evidence 做轻量选择；
- family-collapse 后不依赖微小超参差异。

因此它更像“风险受控的决策层”，而不是“重新塑造模型参数”。

### 6.2 为什么训练侧候选容易单点上涨、整体失败

训练侧候选有两个放大器：

1. **伪标签放大器。**
   - PS / AI 产生的错误标签会被 CE 当作确定真值。
   - 一旦 novel 类错误进入大量背景点，模型会学习到错误边界。

2. **数据集结构放大器。**
   - ScanNet++ 的低尾 split 更依赖 novel 恢复，适度增强可能有收益。
   - ScanNet200 的 base evidence 更强，训练侧 novel 扩张更容易破坏已有 base/novel 平衡。

这解释了为什么 NB-Mix、PS/AI 都能救个别 ScanNet++ split，但几乎都伤 ScanNet200。

### 6.3 为什么不能把 cwPAB 当主线

cwPAB 在 ScanNet++ r4/r5 都超过 router：

- r4: `+0.0117`
- r5: `+0.0090`

但同时 ScanNet200 明显下降：

- r1: `-0.0206`
- r5: `-0.0181`

路线13明确要求方法必须通用，不能针对某个数据集做特异性优化。因此 cwPAB 只能作为“训练侧候选可救 ScanNet++ 低尾，但跨数据集不稳”的机制证据，不能进入 full5。

## 7. 下一步行动

### 7.1 立即停止继续 P2 调参

不继续：

- NB-Mix 细调；
- PS/AI 全局阈值扫参；
- 只为 ScanNet++ 低尾设计特异策略；
- 把 cwPAA/cwPAB 扩到 full5。

原因：当前证据已经足够说明训练侧候选没有跨数据集通用性，继续调参大概率只会制造数据集特异结果。

### 7.2 P3 稳定交付线

P3 应交付：

1. exact router 主表；
2. family-collapse router 主表；
3. P0 多 seed 稳定性表；
4. feature-noise 稳健性表；
5. P1/P2 低尾候选失败表；
6. 训练侧机制分析：为什么不进入主线。

主线推荐写法：

```text
我们最终采用 label-free family-collapse router 作为稳定主方法：它不依赖 test label / IoU / split id，只使用 support 与 query 的低成本诊断特征，在两个数据集上稳定接近 exact oracle，并且避免训练侧伪标签噪声被 CE 放大的风险。
```

### 7.3 如果后续还要继续探索

只建议做两类“有机制价值”的实验：

1. **router negative control / ablation**
   - support-only
   - query-only
   - permuted support feature
   - permuted query feature

2. **P0 exact vs family-collapse full5 报告整理**
   - 如果论文主线需要更强呈现，优先整理可审计结果，而不是继续启动训练侧候选。

## 8. 当前状态

GPU6/7 上本轮 P2-B cwPAA 与 cwPAB 均已完成，未出现 OOM。

本阶段不再建议挂起新训练。行动路线13可以进入 P3 收束：**以 family-collapse router 为主，exact router 为增强结果，P1/P2 为机制性消融。**
