# 原因分析19：CQG-v3D full5 旧初始化复跑总结与下一步

生成时间：2026-05-15

本文承接 `原因分析18（系统性阶段总结-CQG-v3D与整体路线）.md`。本轮已经把 `REQUIRED_CHECKPOINTS_FOR_NEW_SERVER_20260515` 中的 10 个旧 checkpoint 恢复到原路径，并按原因分析18的口径，把 ScanNet200 与 ScanNet++ 的 5-regis 全部重新跑完。

本轮是干净复跑：训练日志确认旧权重已成功加载，`missing_keys=[]`，`final_batch_size=12`，`oom_seen=false`。因此这次结果可以作为“旧初始化恢复后”的正式 full5 结论，不再受缺权重回退的干扰。

## 1. 先说结论

第一，`CQG-v3D base-soft-quota` 不是一个单点就能判死活的方法。它在两个数据集上都表现出明显的 regis 敏感性，尤其是 ScanNet++。

第二，ScanNet200 的 full5 平均已经超过 baseline，也超过了 Entropy-lite 和 Risk-Gated v2，但仍然没有超过 `CQG-v3 no-entropy` 的 5-regis 平均。也就是说，quota 这一步有效，但还不够强。

第三，ScanNet++ 的 full5 平均仍然低于 baseline。它虽然把 Novel/HM 和 allAcc 比 no-entropy 拉回了一些，但 Base 仍然被削得太多，说明当前 quota 版本还不能作为最终主线。

第四，两个数据集里最强的单点都是 `regis5`，但 `regis2-4` 明显拖均值。这说明方法本身是“能涨”的，但稳定性不够，单点 probe 不能代表完整 5-regis。

## 2. 5-regis 结果

### 2.1 ScanNet200

| regis | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| regis1 | 0.4009 | 0.6762 | 0.3275 | 0.4412 | 0.5413 | 0.8157 |
| regis2 | 0.3929 | 0.6720 | 0.3185 | 0.4322 | 0.5516 | 0.8130 |
| regis3 | 0.3987 | 0.6972 | 0.3191 | 0.4378 | 0.5364 | 0.8250 |
| regis4 | 0.3943 | 0.6739 | 0.3198 | 0.4338 | 0.5541 | 0.8100 |
| regis5 | 0.4178 | 0.6950 | 0.3439 | 0.4601 | 0.5615 | 0.8246 |
| avg | 0.4009 | 0.6829 | 0.3258 | 0.4410 | 0.5490 | 0.8177 |
| std | 0.0089 | 0.0109 | 0.0096 | 0.0100 | 0.0090 | 0.0061 |

对照当前已完成的 5-regis 结果：

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 |
| Entropy-lite full 5-regis avg | 0.3987 | 0.6785 | 0.3241 | 0.4385 | 0.5552 | 0.8159 |
| Risk-Gated Entropy v2 5-regis avg | 0.4020 | 0.6780 | 0.3284 | 0.4425 | 0.5561 | 0.8149 |
| CQG-v3 no-entropy 5-regis avg | 0.4049 | 0.6878 | 0.3294 | 0.4455 | 0.5545 | 0.8190 |
| CQG-v3D base-soft-quota full5 | 0.4009 | 0.6829 | 0.3258 | 0.4410 | 0.5490 | 0.8177 |

### 2.2 ScanNet++

| regis | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| regis1 | 0.3569 | 0.5750 | 0.2115 | 0.3092 | 0.4699 | 0.7994 |
| regis2 | 0.3767 | 0.6167 | 0.2168 | 0.3208 | 0.4774 | 0.8236 |
| regis3 | 0.3471 | 0.5523 | 0.2104 | 0.3047 | 0.4609 | 0.8017 |
| regis4 | 0.3848 | 0.6162 | 0.2306 | 0.3356 | 0.5086 | 0.8146 |
| regis5 | 0.3950 | 0.6271 | 0.2402 | 0.3474 | 0.5161 | 0.8050 |
| avg | 0.3721 | 0.5975 | 0.2219 | 0.3235 | 0.4866 | 0.8089 |
| std | 0.0177 | 0.0288 | 0.0116 | 0.0160 | 0.0218 | 0.0090 |

对照当前已完成的 5-regis 结果：

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline 5-regis avg | 0.3876 | 0.6219 | 0.2315 | 0.3372 | 0.4923 | 0.8264 |
| CQG-v3 no-entropy 5-regis avg | 0.3729 | 0.6085 | 0.2158 | 0.3184 | 0.4932 | 0.8029 |
| CQG-v3D base-soft-quota full5 | 0.3721 | 0.5975 | 0.2219 | 0.3235 | 0.4866 | 0.8089 |

## 3. 差值怎么读

### 3.1 相对 baseline

| 数据集 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| ScanNet200 | +0.78 | +0.39 | +0.89 | +0.90 | +0.05 | +0.52 |
| ScanNet++ | -1.55 | -2.44 | -0.96 | -1.37 | -0.57 | -1.75 |

### 3.2 相对 no-entropy

| 数据集 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| ScanNet200 | -0.40 | -0.49 | -0.36 | -0.45 | -0.55 | -0.13 |
| ScanNet++ | -0.08 | -1.10 | +0.61 | +0.51 | -0.66 | +0.60 |

这组差值很关键：

- ScanNet200：quota 版本已经能稳住并略超 baseline，但仍然没有打过 no-entropy。说明它更像“保守修补”，不是“更强监督”。
- ScanNet++：quota 版本把 Novel/HM 和 allAcc 拉回了一些，但 Base 仍然明显下滑，最终 mIoU 还是没站起来。说明当前 quota 还在误伤 base-like 区域。

## 4. 为什么会这样

### 4.1 先把一个重要干扰项排掉

这次不是“缺旧权重后从 backbone 重新训练一遍”的情况。旧 checkpoint 已按 manifest 恢复回原路径，训练日志也明确显示 `Loaded weight ... (epoch 20)`，而且 `missing_keys=[]`。

因此，这次的掉点或涨点不能再归因于“没找到旧权重”。真正影响结果的是：

- quota 本身的收缩力度；
- 各个 regis 的候选分布差异；
- 以及 batch size 口径和 probe 口径不一致带来的训练轨迹差异。

### 4.2 当前方法的共同特征：候选很少，quota 还在继续删

最后一个训练统计里，两个数据集的 candidate 都很小：

- ScanNet200：`rcpl_candidate_size` 平均约 `0.0025`
- ScanNet++：`rcpl_candidate_size` 平均约 `0.0033`

也就是说，这不是“很多候选在乱进”，而是“候选本来就少”。在这个前提下，quota 仍然删除了接近一半的候选：

- ScanNet200：`rcpl_cqg_class_quota_removed_ratio` 平均约 `0.4807`
- ScanNet++：`rcpl_cqg_class_quota_removed_ratio` 平均约 `0.4764`

这就解释了为什么它很难成为一个大幅拉升的方法。它是在很薄的一层候选上再做收缩，容易把有用信号一起切掉。

### 4.3 ScanNet200：中间 regis 被删得太狠

ScanNet200 的平均 `baseline_ignore_ratio` 只有约 `0.3012`，候选池本来就不大。当前 full5 里，`regis2-4` 的 quota 删除比例更高，分别在 `0.4655~0.5482` 附近，而 `regis5` 反而最强。

这说明：

- quota 对 ScanNet200 是有帮助的，但它在中间 regis 上过于保守；
- `regis5` 之所以能冲上去，是因为候选质量和后验分布更好，quota 没有把它压死；
- 但 `regis2-4` 的损失足以把 full5 平均拉回去，所以整体还是输给 no-entropy。

一句话：ScanNet200 不是不能加 quota，而是当前 quota 参数太像“统一收口”，不够精细。

### 4.4 ScanNet++：问题不在“quota 太松”，而在 base 保护仍然不够

ScanNet++ 的平均 `baseline_ignore_ratio` 约 `0.4652`，比 ScanNet200 高出很多，说明它本来就有更大的不确定区。

但当前 quota 版本里，`rcpl_cqg_base_reject_ratio` 平均约 `0.4444`，`class_quota_removed_ratio` 平均约 `0.4764`。这意味着：

- 该删的删了很多；
- 不该动的 base-like 区域也还是在被动到；
- 结果就是 Novel/HM 被部分拉回，Base 却没有恢复到 baseline。

这也是为什么 ScanNet++ 的 full5 平均仍然不如 baseline。它不是单纯“候选太少”，而是“候选的判别边界还不够对”，继续收紧 quota 只会更伤 Novel。

### 4.5 regis5 说明方法有潜力，但不稳定

两个数据集的 `regis5` 都是最强点：

- ScanNet200 regis5：`0.4178 / 0.6950 / 0.3439 / 0.4601`
- ScanNet++ regis5：`0.3950 / 0.6271 / 0.2402 / 0.3474`

这说明方法不是没效果，而是它对源 checkpoint 的成熟度和候选分布非常敏感。`regis1-4` 没有跟上，才让 full5 平均不够漂亮。

所以这条线当前的核心问题不是“能不能涨”，而是“能不能稳定地涨”。

### 4.6 为什么不能再拿原因分析18里的单点 probe 直接当最终结论

原因分析18 里的 `regis1` 只是单点探针，而且那批结果是在不同 batch 口径下得到的。对比本轮 full5 时可以看到，当前实验统一固定在 `batch_size=12`，并且没有 OOM fallback。

这意味着：

- 单点 probe 有参考价值，但容易偏乐观；
- full5 才能看出中段 regis 是否把方法拖垮；
- batch size、恢复路径、候选密度都会影响最终结果，不能把不同口径的 probe 直接视为同一条曲线。

## 5. 当前阶段的系统性判断

1. `CQG-v3D base-soft-quota` 证明了“类级配额”确实能修正一部分 v3C 的问题，但它还不是最终版。
2. ScanNet200 上，这条路已经超过 baseline，但没有超过 no-entropy，说明它更像稳定修补，而不是最终最优。
3. ScanNet++ 上，这条路还没有解决 Base/allAcc 的掉点，说明需要比 point-level quota 更强的结构性约束。
4. `regis5` 强、`regis2-4` 弱，说明当前方法很吃训练阶段和候选分布，稳定性不足。

这里需要特别澄清一点：上面的判断不是要给 ScanNet200 和 ScanNet++ 设计两条不同的专属优化路线。更准确的说法是，同一个通用方法在两个数据集上暴露出了不同失败模式。ScanNet200 暴露的是“quota 收缩后未必强过 no-entropy”，ScanNet++ 暴露的是“candidate 质量边界不稳时会误伤 Base/allAcc”。因此，下一步可以优先用 ScanNet++ 作为诊断入口，但最终方法必须保持同一套机制，并同时回到 ScanNet200 与 ScanNet++ 的 5-regis 平均上验证。

## 6. 下一步行动

### P0：冻结当前可写结论

可以先写进总报告/论文素材的结论是：

- ScanNet200：`CQG-v3 no-entropy 5-regis avg` 仍是当前最稳的完整结果。
- ScanNet++：baseline 5-regis avg 仍然是整体稳定性的上限参照，`CQG-v3D base-soft-quota` 还不是最终答案。
- `CQG-v3D` 的价值在于证明了 quota 方向是对的，但它还需要更高层的质量门控。

### P1：后续不要继续大范围重复 full5

后面不建议再用同一套 quota 参数继续盲跑两套 full5。下一轮如果继续做，目标不应该是“为某个数据集单独调一套更好看的参数”，而应该是验证一个跨数据集可复用的 candidate quality gate：

- ScanNet200：如果只是追完整结果，先以 no-entropy 作为当前最终稳定线，不再继续扩 quota 搜索；
- ScanNet++：可以作为下一步诊断 candidate quality gate 的主要压力测试，因为它的 Base/allAcc 掉点更明显；
- 任何新 gate 都必须用同一套规则同时跑 ScanNet200 与 ScanNet++，不能为单个数据集单独改阈值、改 quota 或改保护策略。

### P2：下一层应是通用的 region / teacher agreement

如果还要往前走，下一层不应是继续压低或抬高 point-level 阈值，而应是给 candidate 多一个通用外部证据。优先考虑：

- region / superpoint consistency；
- teacher agreement cache；
- base evidence protection；
- scene 级别的候选预算；
- class 级别的风险统计只用于诊断，不用于给具体类别写 special case。

核心不是让阈值再低一点或再高一点，而是给 candidate 多一个外部证据，避免成片误删或误放。`table / chair / office chair / cabinet / shelf / sink / coffee table / kitchen cabinet / shower wall / file cabinet` 这类易混类可以作为错误分析对象，用来观察 region/teacher gate 是否真的减少了混淆；但不能给这些类单独设置阈值、单独 quota 或单独保护规则。否则即使结果上涨，也会有明显的数据集/类别过拟合风险。

### P3：实验规则保持不变

- 所有最终结论只看 5-regis 平均；
- 单 regis 只当探针；
- 以后继续实验时，保留当前这次的旧权重恢复方式；
- batch size 统一记录，避免再把 bs3 / bs4 / bs12 混成一条线；
- 任何新方法都先看 Base/allAcc 会不会掉，再看 Novel/HM 能不能涨；
- 同一个新方法必须在 ScanNet200 与 ScanNet++ 上使用同一套规则；
- 不做 dataset-specific special case，也不做 class-specific special case；
- per-class 统计只作为解释和诊断依据，不能变成手工调参入口。

## 7. 数据来源

本轮 full5 结果：

- `gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_base_soft_quota_regis1_full5_legacyinit_bs12_20260515_attempt01_bs12_chunk32768/train.log`
- `gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_base_soft_quota_regis2_full5_legacyinit_bs12_20260515_attempt01_bs12_chunk32768/train.log`
- `gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_base_soft_quota_regis3_full5_legacyinit_bs12_20260515_attempt01_bs12_chunk32768/train.log`
- `gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_base_soft_quota_regis4_full5_legacyinit_bs12_20260515_attempt01_bs12_chunk32768/train.log`
- `gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_base_soft_quota_regis5_full5_legacyinit_bs12_20260515_attempt01_bs12_chunk32768/train.log`
- `gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_base_soft_quota_regis1_full5_legacyinit_bs12_20260515_attempt01_bs12_chunk32768/train.log`
- `gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_base_soft_quota_regis2_full5_legacyinit_bs12_20260515_attempt01_bs12_chunk32768/train.log`
- `gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_base_soft_quota_regis3_full5_legacyinit_bs12_20260515_attempt01_bs12_chunk32768/train.log`
- `gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_base_soft_quota_regis4_full5_legacyinit_bs12_20260515_attempt01_bs12_chunk32768/train.log`
- `gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_base_soft_quota_regis5_full5_legacyinit_bs12_20260515_attempt01_bs12_chunk32768/train.log`

状态与恢复口径：

- `exp_chains/cqg_v3_base_soft_quota_full5_legacyinit_bs12_20260515_scannet200_gpu0/chain_state.json`
- `exp_chains/cqg_v3_base_soft_quota_full5_legacyinit_bs12_20260515_scannetpp_gpu5/chain_state.json`
- `REQUIRED_CHECKPOINTS_FOR_NEW_SERVER_20260515/MANIFEST.tsv`
- `REQUIRED_CHECKPOINTS_FOR_NEW_SERVER_20260515/restore_checkpoints.sh`

一句话总结：这次 full5 不是“缺权重导致掉点”的假结果，而是一条被完整恢复、完整跑完之后的真实结果。它证明了 CQG-v3D 方向是有价值的，但也把问题说得更清楚了：现在真正缺的不是再加一点 quota，也不是给 ScanNet++ 或某些易混类做专门优化，而是一套能跨数据集、跨类别复用的候选质量控制机制。
