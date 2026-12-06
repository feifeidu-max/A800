# 原因分析35：CQG-v3O 八方法结果复盘与 v3P 确认计划

生成时间：2026-05-19

本文承接：

- `原因分析34（CQG-v3J-current结果复盘与v3O九方法重启计划）.md`
- `原因分析32（CQG-v3L-lightboost失败分析与v3M-wide-singleton计划）.md`
- `行动路线3（候选质量主线与下一阶段执行计划）.md`

本轮原计划是 v3O 九方法 `regis1` sweep。当前 M01-M08 已完成；M09 `region-prior-ultralight` 单轮耗时明显更长，且 region 路线此前已经暴露成本高、收益不稳的问题，因此按当前决策停止，不纳入结果结论。链路状态已从 `running` 改为 `stopped_after_m08_by_user_skip_m09`，M09 两个数据集标记为 `skipped_by_user_too_slow_after_m08`。

统一口径仍然是：

```text
官方 baseline 只使用论文原文 GFS-VL (ours)
ScanNet200 paper:  mIoU/Base/Novel/HM = 0.3923/0.6757/0.3167/0.4312
ScanNet++ paper:   mIoU/Base/Novel/HM = 0.3702/0.6005/0.2166/0.3182
batch size = 12
rcpl_similarity_chunk_size = 32768
OOM 也不降 bs，不改 chunk
每个方法都是 regis1 probe，且从旧初始化 checkpoint 启动
评价优先 HM / Novel，允许适度牺牲 Base，但 HM 必须上涨
```

## 1. v3O 八方法结果总表

### 1.1 ScanNet200

| 方法 | 核心变化 | mIoU | Base | Novel | HM | ΔHM vs paper | ΔHM vs v3J-current |
|---|---|---:|---:|---:|---:|---:|---:|
| paper GFS-VL | 官方论文基线 | 0.3923 | 0.6757 | 0.3167 | 0.4312 | - | - |
| v3J-current | singleton guard 当前参考 | 0.3956 | 0.6728 | 0.3216 | 0.4352 | +0.40pp | - |
| M01 | prob50-margin10 | 0.3894 | 0.6699 | 0.3145 | 0.4281 | -0.31pp | -0.71pp |
| M02 | prob55-margin05 | 0.4042 | 0.6768 | 0.3315 | 0.4450 | +1.38pp | +0.98pp |
| M03 | prob50-margin05 | 0.3965 | 0.6721 | 0.3230 | 0.4363 | +0.51pp | +0.11pp |
| M04 | prob60-margin10 | 0.3967 | 0.6689 | 0.3241 | 0.4367 | +0.55pp | +0.15pp |
| M05 | prob55-margin15 | 0.3994 | 0.6831 | 0.3238 | 0.4393 | +0.81pp | +0.41pp |
| M06 | no-top1 | 0.3898 | 0.6547 | 0.3192 | 0.4292 | -0.20pp | -0.60pp |
| M07 | low-conf-floor03 | 0.4044 | 0.6759 | 0.3319 | 0.4452 | +1.40pp | +1.00pp |
| M08 | candidate-cap4 | 0.4048 | 0.6881 | 0.3292 | 0.4454 | +1.42pp | +1.02pp |

ScanNet200 单看非常容易误导：M02、M07、M08 都很强，尤其 M08 同时拉高 Base 和 Novel。但这些方法必须放到 ScanNet++ 一起看，才能判断是否通用。

### 1.2 ScanNet++

| 方法 | 核心变化 | mIoU | Base | Novel | HM | ΔHM vs paper | ΔHM vs v3J-current |
|---|---|---:|---:|---:|---:|---:|---:|
| paper GFS-VL | 官方论文基线 | 0.3702 | 0.6005 | 0.2166 | 0.3182 | - | - |
| v3J-current | singleton guard 当前参考 | 0.3808 | 0.6182 | 0.2225 | 0.3273 | +0.91pp | - |
| M01 | prob50-margin10 | 0.3701 | 0.6165 | 0.2058 | 0.3086 | -0.96pp | -1.87pp |
| M02 | prob55-margin05 | 0.3592 | 0.5791 | 0.2126 | 0.3110 | -0.72pp | -1.63pp |
| M03 | prob50-margin05 | 0.3856 | 0.6136 | 0.2336 | 0.3384 | +2.02pp | +1.11pp |
| M04 | prob60-margin10 | 0.3821 | 0.6078 | 0.2316 | 0.3354 | +1.72pp | +0.81pp |
| M05 | prob55-margin15 | 0.3666 | 0.5685 | 0.2320 | 0.3295 | +1.13pp | +0.22pp |
| M06 | no-top1 | 0.3752 | 0.6177 | 0.2135 | 0.3173 | -0.09pp | -1.00pp |
| M07 | low-conf-floor03 | 0.3494 | 0.5775 | 0.1974 | 0.2943 | -2.39pp | -3.30pp |
| M08 | candidate-cap4 | 0.3647 | 0.5832 | 0.2191 | 0.3185 | +0.03pp | -0.88pp |

ScanNet++ 是本轮真正的筛选器。M02/M07/M08 在 ScanNet200 上很亮，但到了 ++ 要么 HM 低于 paper，要么只擦线。M03/M04/M05 是仅有的三个双数据集同时超过 paper、同时超过 v3J-current HM 的方法。

### 1.3 双数据集平均指标总览

这里的“平均”是把 ScanNet200 和 ScanNet++ 两个数据集的结果直接取均值，只用于横向比较方法，不替代逐数据集判断。

| 方法 | 平均 mIoU | 平均 Base | 平均 Novel | 平均 HM | Δ平均 HM vs paper | Δ平均 HM vs v3J-current | 判断 |
|---|---:|---:|---:|---:|---:|---:|---|
| paper GFS-VL | 0.3813 | 0.6381 | 0.2667 | 0.3747 | - | - | 官方基线 |
| v3J-current | 0.3882 | 0.6455 | 0.2720 | 0.3813 | +0.66pp | - | 当前参考 |
| M03 prob50-margin05 | 0.3911 | 0.6429 | 0.2783 | 0.3873 | +1.26pp | +0.61pp | 第一候选 |
| M04 prob60-margin10 | 0.3894 | 0.6384 | 0.2779 | 0.3861 | +1.13pp | +0.48pp | 第二候选 |
| M05 prob55-margin15 | 0.3830 | 0.6258 | 0.2779 | 0.3844 | +0.97pp | +0.32pp | Novel/HM trade-off 候选 |
| M08 candidate-cap4 | 0.3848 | 0.6356 | 0.2742 | 0.3820 | +0.73pp | +0.07pp | 200 强，++ 不稳 |
| M02 prob55-margin05 | 0.3817 | 0.6280 | 0.2720 | 0.3780 | +0.33pp | -0.32pp | 非通用 |
| M06 no-top1 | 0.3825 | 0.6362 | 0.2664 | 0.3733 | -0.14pp | -0.80pp | 失败 |
| M07 low-conf-floor03 | 0.3769 | 0.6267 | 0.2647 | 0.3698 | -0.50pp | -1.15pp | 非通用 |
| M01 prob50-margin10 | 0.3798 | 0.6432 | 0.2602 | 0.3683 | -0.64pp | -1.29pp | 失败 |

如果进一步看平均指标而不只看 HM，可以得到更细的排序：

```text
M03：平均 Novel 最高，平均 HM 最高，平均 mIoU 也最高，是当前最完整的正向候选。
M04：平均 mIoU / Novel / HM 都接近 M03，但平均 Base 更低一些，属于更保守但仍然有效的备选。
M05：平均 Novel 与 M04 接近，但平均 Base 明显更低，因此更像主动用 Base 换 Novel/HM 的 trade-off 版本。
M08：平均 mIoU 不差，但平均 Novel/HM 不如 M03/M04，且通用性被 ScanNet++ 拉低。
```

## 2. 训练统计信号

取最后一个训练 epoch 的 `Train result` 作为机制观察，不把它当作严格因果证明。

| 方法 | 数据集 | candidate_size | on_base_ignore | added_singleton | added_partial | partial_to_hard | base_reject | singleton_blocked | partial_loss_scale |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M03 | ScanNet200 | 0.3194 | 1.0823 | 0.0078 | 0.0151 | 0.0064 | 0.2544 | 0.0007 | 0.0064 |
| M03 | ScanNet++ | 1.0101 | 2.2106 | 0.0187 | 0.0466 | 0.0401 | 0.4831 | 0.0025 | 1.0000 |
| M04 | ScanNet200 | 0.3228 | 1.0834 | 0.0082 | 0.0149 | 0.0067 | 0.2014 | 0.0005 | 0.0067 |
| M04 | ScanNet++ | 1.0033 | 2.1773 | 0.0165 | 0.0421 | 0.0364 | 0.4509 | 0.0008 | 1.0000 |
| M05 | ScanNet200 | 0.3227 | 1.0976 | 0.0067 | 0.0162 | 0.0069 | 0.2159 | 0.0003 | 0.0069 |
| M05 | ScanNet++ | 0.9654 | 2.1383 | 0.0181 | 0.0474 | 0.0388 | 0.4497 | 0.0015 | 1.0000 |
| M08 | ScanNet200 | 0.1387 | 0.4721 | 0.0076 | 0.0171 | 0.0071 | 0.2314 | 0.0008 | 0.0071 |
| M08 | ScanNet++ | 0.5678 | 1.2690 | 0.0178 | 0.0481 | 0.0397 | 0.4735 | 0.0014 | 1.0000 |

这里最关键的信号是：

```text
ScanNet++ 的 candidate pool 远密于 ScanNet200。
ScanNet200 的 partial_loss_scale 只有约 0.006-0.007。
ScanNet++ 的 partial_loss_scale 是 1.0。
```

因此，任何删除候选、限制 candidate-count、或调整 partial 监督的动作，在 ScanNet++ 上都会被放大。ScanNet200 上看似强的 candidate 清理，在 ScanNet++ 上可能直接切掉 true novel 覆盖。

## 3. 系统性原因分析

### 3.1 真正通过的是阈值窗口，不是候选清理

本轮最强的通用信号不是 M08 的 candidate cap，也不是 M07 的低置信过滤，而是 M03/M04/M05 都通过了：

```text
M03: prob 0.50, margin 0.05
M04: prob 0.60, margin 0.10
M05: prob 0.55, margin 0.15
```

这说明当前有效区间不是一个单点，而是一个围绕 singleton hard-label protection 的稳定窗口。它们共同特点是：

```text
不 boost partial；
不 downweight partial；
不做 quota；
不做 teacher agreement；
不引入 region；
只围绕 base-conflict singleton hard label 的阻断边界做小调整。
```

也就是说，v3J 的主判断被加强了：最该处理的是错误 hard singleton，而不是 partial candidate 本身。

### 3.2 为什么 M03 是第一候选

M03 的平均 `mIoU / Novel / HM` 都是本轮最高，并且双数据集都超过 paper 和 v3J-current。更重要的是它在 ScanNet++ 上取得了本轮最高的 Novel/HM：

```text
ScanNet++ M03: Novel 0.2336, HM 0.3384
相对 paper: Novel +1.70pp, HM +2.02pp
相对 v3J-current: HM +1.11pp
```

M03 的机制解释是：同时放宽 prob 和 margin 后，它能覆盖更多低边界 base-conflict singleton，但仍然只处理 singleton hard label，不破坏 partial pool。对 ScanNet++ 这种 dense candidate 场景，这比 candidate cap 更合适，因为它没有直接删除大量多候选 novel 证据。

### 3.3 为什么 M04/M05 也值得保留

M04 比 M03 更严格，但依然双数据集正向。这说明收益不完全依赖“阻断更多 singleton”的数量，可能还来自训练过程中减少少数高危 hard label 的尖锐错误。M04 的优势是双数据集 `mIoU / Novel / HM` 都稳定正向，同时 Base 没有像 M05 那样出现明显 trade-off，适合作为稳定性备选。

M05 在 ScanNet++ 上明显牺牲 Base：

```text
ScanNet++ M05 Base 0.5685，低于 paper 3.20pp
但 Novel 0.2320，HM 0.3295，仍高于 paper 和 v3J-current
```

按照当前策略，允许 Base trade-off，只要 HM 上涨。因此 M05 不是失败；它是更偏 Novel/HM 的候选。但它不能直接作为最终路线，必须 repeat 确认 Base 下跌是否会在 full5 中累计放大。

### 3.4 为什么 M08 不能作为通用主线

M08 是 ScanNet200 最强：

```text
ScanNet200 M08 HM 0.4454，相对 paper +1.42pp
```

但 ScanNet++ 只有：

```text
ScanNet++ M08 HM 0.3185，相对 paper +0.03pp，低于 v3J-current 0.88pp
```

训练统计也很清楚：M08 的 `over_count_reject_ratio` 在两个数据集都超过 0.70，实际是一个很强的 candidate pool 截断。ScanNet200 的候选池较稀，截断多候选噪声可能有利；ScanNet++ 的候选池更密，很多 true novel 证据也存在于大 candidate set 里，被 cap 掐掉后 Novel/HM 收益不足。

因此 M08 可以记录为 ScanNet200 专项参考，但不适合进入通用路线。

### 3.5 为什么 M01/M02/M06/M07 被淘汰

M01 双数据集都低于 paper HM，说明只放宽 prob 而保持 margin=0.10，会把阻断边界推向不合适的位置，既没有稳定保留 Novel，又没有带来 HM 增益。

M02 在 ScanNet200 很强，但 ScanNet++ 低于 paper。说明只放宽 margin 对 200 的候选结构有利，但不能迁移到 ++。

M06 去掉 top1 条件后双数据集 HM 都低于 paper 或接近失败。这个结果非常重要：`require_top1=True` 不是多余条件。没有 top1 限制，base-conflict 判定会覆盖更多暧昧区域，反而破坏 HM。

M07 在 200 强、++ 崩，且最后 epoch 的 low-conf reject 指标没有提供足够强的可解释证据。因此它不能被当作通用有效方法，只能说明 ScanNet200 对轻量候选清理比较敏感。

## 4. 阶段结论

强结论：

```text
当前最可靠的主线仍是 singleton hard-label protection。
候选清理和 partial 调权不适合作为通用主线。
M03/M04/M05 是本轮唯一双数据集同时超过 paper 与 v3J-current 的候选；其中 M03 在平均 mIoU、平均 Novel、平均 HM 上都排第一。
```

中等强度结论：

```text
M03 是当前第一候选，平均 mIoU、平均 Novel、平均 HM 都最高；
M04 是稳定性备选，完整指标口径最均衡；
M05 是 Novel/HM 优先下的 trade-off 备选，代价是 Base 更低。
```

不能下的结论：

```text
不能因为 M08 在 ScanNet200 很高，就把 candidate cap 作为通用路线；
不能因为 M05 HM 上涨，就忽略它在 ScanNet++ 上较大的 Base 代价；
不能直接 full5，至少应先做一次 regis1 repeat 确认。
```

## 5. 下一步行动：v3P 确认计划

下一步不再做九方法大扫，也不继续 M09 region。应该集中算力做确认：

| 优先级 | 实验 | 目的 | 通过标准 |
|---|---|---|---|
| P0 | M03 exact repeat，双数据集 regis1 | 确认第一候选是否可复现 | 双数据集 HM 均高于 paper，且平均 mIoU / Novel / HM 仍高于 v3J-current |
| P1 | M04 exact repeat，双数据集 regis1 | 确认更保守阈值是否更稳 | 双数据集 HM 高于 paper，且 Base / Novel 不出现明显反向波动 |
| P2 | M05 exact repeat，双数据集 regis1 | 验证 Novel/HM trade-off 是否可控 | HM 高于 paper，Novel 保持正向，且 ScanNet++ Base 不继续扩大下跌 |

决策规则：

```text
如果 M03 repeat 仍然双数据集胜过 v3J-current：
  进入 M03 full5。

如果 M03 repeat 波动明显，但 M04 repeat 稳：
  进入 M04 full5。

如果 M05 repeat HM 最高，但 Base 继续明显下跌：
  只作为 Novel/HM trade-off 参考，不直接作为最终路线。

如果 M03/M04/M05 repeat 都不能稳定超过 v3J-current：
  收束回 v3J-current，不再扩大候选清理或 region 路线。
```

建议的执行顺序：

```text
1. 先挂 M03 exact repeat，ScanNet200 和 ScanNet++ 同时跑。
2. M03 出结果后再决定是否继续 M04/M05 repeat。
3. 只有 repeat 通过后才进入 full5。
4. 全程继续固定 bs=12、chunk=32768，不因显存或速度改口径。
```

## 6. 文件与链路记录

本轮链路：

```text
exp_chains/cqg_v3o_method_sweep_regis1_20260518_v3o_nine_methods_after_v3j_m01/chain_state.json
exp_chains/cqg_v3o_method_sweep_regis1_20260518_v3o_nine_methods_after_v3j_m01/chain.log
```

M01-M08 的训练日志位于：

```text
gfs-vl-rcpl-incremental-exp/exp/scannet200/*v3o*20260518_v3o_nine_methods_after_v3j_m01*m0[1-8]*/*train.log
gfs-vl-rcpl-incremental-exp/exp/scannetpp/*v3o*20260518_v3o_nine_methods_after_v3j_m01*m0[1-8]*/*train.log
```

M09 已停止，不进入本文结果表，不作为失败样本解释。
