# 原因分析22：CQG-v3F bs12 regis1 总结与下一步 region 路线

生成时间：2026-05-16

本文承接 `原因分析21（batch-size口径复盘与bs12-regis1重启计划）.md`。本轮只看两个干净的 `bs=12 regis1` probe：ScanNet200 与 ScanNet++ 的 `CQG-v3F base-evidence-soft-keep`。两个任务均已完成，均为 `attempt01_bs12_chunk32768`，没有 OOM、没有 rebatch、没有 recovery，因此本轮结果可以作为强 probe 证据。

## 1. 先说结论

第一，`CQG-v3F base-evidence-soft-keep` 不应扩展到 full5。它在两个数据集的 regis1 上都没有通过验收：

```text
ScanNet200 v3F regis1: 0.3959 / 0.6741 / 0.3217 / 0.4355 / 0.5475 / 0.8031
ScanNet++  v3F regis1: 0.3549 / 0.5818 / 0.2036 / 0.3016 / 0.4684 / 0.7980
```

第二，v3F 的失败不是 batch size、旧权重或 OOM 造成的。两个实验都是纯 bs12、一次成功，并且使用了指定旧初始化。失败原因更像机制本身：它只把 base-conflict candidate 的 partial loss 降权，没有真正提高 candidate 质量。

第三，v3F 说明“只保留 candidate 覆盖 + soft weight 保护 base”不够。ScanNet++ 上 Base 比 v3D bs12 regis1 略好，但 Novel/HM 继续下降；ScanNet200 上也低于 no-entropy regis1 和 v3D bs12 regis1。

第四，下一步不应继续 point-level gate 的局部变体，不应继续扫 confidence / margin / teacher-agreement / soft weight。更合理的方向是进入统一的 region-level consistency 或离线 teacher-cache 证据：先用同一套规则做双数据集 bs12 regis1 probe，过关后再谈 full5。

## 2. 实验完成状态

### 2.1 ScanNet200

```text
chain:
exp_chains/cqg_v3_base_soft_keep_regis1_bsaudit_bs12_20260516_v3f_retry1_scannet200_gpu0/chain_state.json

supervisor:
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_base_soft_keep_regis1_regis1_bsaudit_bs12_20260516_v3f_retry1/supervisor_state.json

final_batch_size: 12
final_rcpl_similarity_chunk_size: 32768
oom_seen: false
checkpoint:
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_base_soft_keep_regis1_regis1_bsaudit_bs12_20260516_v3f_retry1_attempt01_bs12_chunk32768/model/regis1_model_last.pth

init_from:
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_regis1_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth
```

### 2.2 ScanNet++

```text
chain:
exp_chains/cqg_v3_base_soft_keep_regis1_bsaudit_bs12_20260516_v3f_scannetpp_gpu5/chain_state.json

supervisor:
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_base_soft_keep_regis1_regis1_bsaudit_bs12_20260516_v3f/supervisor_state.json

final_batch_size: 12
final_rcpl_similarity_chunk_size: 32768
oom_seen: false
checkpoint:
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_base_soft_keep_regis1_regis1_bsaudit_bs12_20260516_v3f_attempt01_bs12_chunk32768/model/regis1_model_last.pth

init_from:
gfs-vl-official/exp/scannetpp/scannetpp_k5_baseline_original_gpu1_regis1_orderfix_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth
```

## 3. regis1 结果对照

### 3.1 ScanNet200

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 证据口径 |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 | 原文对照主基线 |
| CQG-v3 no-entropy regis1 | 0.4022 | 0.6835 | 0.3272 | 0.4425 | 0.5453 | 0.8189 | 重要参照，最终排序前仍需补 bs12 manifest |
| CQG-v3D base-soft-quota regis1，原因19 bs12 | 0.4009 | 0.6762 | 0.3275 | 0.4412 | 0.5413 | 0.8157 | 强 probe |
| CQG-v3E teacher-agreement regis1 | 0.3962 | 0.6761 | 0.3215 | 0.4358 | 0.5527 | 0.8081 | 强 probe |
| CQG-v3F base-soft-keep regis1 | 0.3959 | 0.6741 | 0.3217 | 0.4355 | 0.5475 | 0.8031 | 本轮强 probe |

差值，单位为百分点：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| v3F - baseline avg | +0.28 | -0.49 | +0.48 | +0.35 | -0.10 | -0.94 |
| v3F - no-entropy regis1 | -0.63 | -0.94 | -0.55 | -0.70 | +0.22 | -1.58 |
| v3F - v3D bs12 regis1 | -0.50 | -0.21 | -0.58 | -0.57 | +0.62 | -1.26 |
| v3F - v3E regis1 | -0.03 | -0.20 | +0.02 | -0.03 | -0.52 | -0.50 |

ScanNet200 的结论是：v3F 只比 baseline avg 略高，但它低于 no-entropy regis1、低于 v3D bs12 regis1，并且和已经判负的 v3E 几乎同档。这个结果不能支持 full5。

### 3.2 ScanNet++

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 证据口径 |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline regis1 | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 | 原文对照主基线 |
| CQG-v3 no-entropy regis1 | 0.3770 | 0.6146 | 0.2186 | 0.3225 | 0.5097 | 0.8063 | 重要参照，最终排序前仍需补 bs12 manifest |
| CQG-v3D base-soft-quota regis1，原因19 bs12 | 0.3569 | 0.5750 | 0.2115 | 0.3092 | 0.4699 | 0.7994 | 强 probe |
| CQG-v3E teacher-agreement regis1 | 0.3543 | 0.5748 | 0.2072 | 0.3046 | 0.4495 | 0.8088 | 强 probe |
| CQG-v3F base-soft-keep regis1 | 0.3549 | 0.5818 | 0.2036 | 0.3016 | 0.4684 | 0.7980 | 本轮强 probe |

差值，单位为百分点：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| v3F - baseline regis1 | -2.28 | -3.73 | -1.31 | -1.95 | -0.65 | -3.06 |
| v3F - no-entropy regis1 | -2.21 | -3.28 | -1.50 | -2.09 | -4.13 | -0.83 |
| v3F - v3D bs12 regis1 | -0.20 | +0.68 | -0.79 | -0.76 | -0.15 | -0.14 |
| v3F - v3E regis1 | +0.06 | +0.70 | -0.36 | -0.30 | +1.89 | -1.08 |

ScanNet++ 的结论更明确：v3F 只把 Base 相对 v3D 拉回了 0.68 个百分点，但 Novel 和 HM 继续下降，mIoU 没有回升。也就是说，soft keep 的 base 保护有一点作用，但它牺牲了更关键的新增类监督质量。

## 4. 训练统计揭示的机制问题

本轮 v3F 的核心配置是：

```text
rcpl_cqg_enable = True
rcpl_cqg_base_reject_enable = True
rcpl_cqg_base_reject_mode = "soft_weight"
rcpl_cqg_base_conflict_partial_weight = 0.25
rcpl_cqg_class_quota_factor = 0.0
rcpl_cqg_teacher_agreement_enable = False
```

也就是说，v3F 不删 candidate，不做 quota，不做 teacher-agreement，只对 base-conflict 的 partial loss 降权。

最终训练统计：

| 数据集 | candidate_size | candidate_size_on_baseline_ignore | baseline_ignore_ratio | base_reject_ratio | partial_loss_weight_mean | candidate_conf_mean | candidate_margin_mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | 0.3276 | 1.1181 | 0.2995 | 0.2186 | 0.8871 | 0.2727 | 0.0413 |
| ScanNet++ | 1.0049 | 2.2509 | 0.4515 | 0.4546 | 0.7918 | 0.3078 | 0.0436 |

这组统计解释了为什么 v3F 不是答案。

第一，candidate 覆盖被保留了，但质量没有提高。`rcpl_cqg_candidate_reject_ratio = 0`、`class_quota_removed_ratio = 0`、`teacher_agreement_removed_ratio = 0`，说明 v3F 几乎等同于 no-entropy candidate 池加一个 soft weight。它没有新增“谁更可信”的证据。

第二，candidate margin 很低。两个数据集的 `candidate_margin_mean` 都只有约 0.04，这说明 candidate 之间非常接近。此时点级 logits 的单点 soft weight 很难修复边界，只会让训练信号变弱。

第三，ScanNet++ 的不确定区域更大，也更冲突。它的 `baseline_ignore_ratio = 0.4515`，`candidate_size_on_baseline_ignore = 2.2509`，`base_reject_ratio = 0.4546`，都显著高于 ScanNet200。这说明 ScanNet++ 不是缺少 candidate，而是 candidate 之间缺少结构性判别依据。

第四，v3F 在 ScanNet++ 上的表现正好符合这个诊断：Base 略回升，但 Novel/HM 继续下降。soft weight 把一部分 base-conflict partial 监督变弱了，却没有把 novel candidate 变得更准，因此最终不是净收益。

第五，ScanNet200 上 v3F 也没有优势。它接近 v3E，但低于 v3D bs12 和 no-entropy regis1。说明 base-conflict soft keep 不是 ScanNet200 当前的瓶颈，继续调权重很可能只是小幅摆动。

## 5. 对当前路线的修正

当前可以保留的强结论：

```text
1. 原文 baseline 继续作为主基线。
2. 原因19 的 v3D bs12 full5 是当前最干净的 CQG-v3D 证据。
3. 原因20 的 v3E bs12 regis1 负结论成立。
4. 原因22 的 v3F bs12 regis1 负结论成立。
5. 原因18 的 bs3/bs4 高分只能作为小 batch 参考信号。
```

当前需要停止的方向：

```text
1. 不扩 v3F full5。
2. 不继续做 point-level confidence / margin 阈值搜索。
3. 不继续做 point-level teacher-agreement 硬筛。
4. 不为 ScanNet200 和 ScanNet++ 分别设计不同阈值。
5. 不为单个类别做专门修补。
```

当前最重要的判断是：

```text
问题已经不是 candidate 数量，而是 candidate 质量证据不够。
下一步需要从 point-level gate 转到 region-level / teacher-cache 证据。
```

## 6. 下一步行动计划

### P0：停止 v3F full5 扩展

v3F regis1 已经没有过关，因此不启动、不恢复、不补跑 v3F 的 regis2-5。保留当前两个 regis1 checkpoint 作为负向 probe 证据即可。

### P1：先做统一的 region-consistency 设计，不做数据集 special case

下一版建议命名为：

```text
CQG-v3G region-consistency soft evidence
```

设计原则：

```text
同一套规则同时用于 ScanNet200 和 ScanNet++；
不按数据集改阈值；
不按类别改阈值；
先 regis1，bs=12；
若 OOM fallback 后最终不是 bs12，则自动降级为参考；
只有双数据集 regis1 过关后，才扩 full5。
```

机制方向：

```text
1. 不再只看单点 teacher/confidence/margin。
2. 对 candidate 做局部 region 聚合，统计一个局部区域内候选类别是否一致。
3. region 内候选一致时，提高 partial supervision 权重。
4. region 内候选分裂或 base-conflict 很强时，回退到 no-entropy 或低权重，而不是硬选某个 novel 类。
5. 对每个点保留可解释统计：region_agreement、region_entropy、region_base_conflict、region_candidate_coverage、region_empty_restore_ratio。
```

这里的 region 可以先用现有训练数据中稳定可得的空间邻域或 voxel 邻域构造，不要求一开始就引入复杂外部 superpoint。关键不是换一个数据集专属结构，而是让候选质量来自局部一致性，而不是单点 logits。

### P2：先做 logging-only 或 dry-run 统计

在正式训练前，先加一层低成本统计，确认 region 证据是否真的能区分好坏 candidate：

```text
ScanNet200 regis1 old init
ScanNet++ regis1 old init
bs=12
只记录 region candidate 分布与 base-conflict 分布
不先 full5
```

需要新增或检查的日志项：

```text
rcpl_region_candidate_agreement_mean
rcpl_region_candidate_entropy_mean
rcpl_region_base_conflict_ratio
rcpl_region_accept_ratio
rcpl_region_downweight_ratio
rcpl_region_empty_restore_ratio
rcpl_region_candidate_coverage_on_baseline_ignore
```

如果这些统计显示 region agreement 不能明显区分 candidate，则不要进入训练，直接换离线 teacher-cache 方向。

### P3：v3G regis1 验收线

ScanNet200 最低要求：

```text
mIoU >= 0.4009
Novel >= 0.3275
HM >= 0.4412
allAcc 不应明显低于 0.8157
```

更强要求是接近或超过 no-entropy regis1：

```text
0.4022 / 0.6835 / 0.3272 / 0.4425 / 0.5453 / 0.8189
```

ScanNet++ 最低要求：

```text
mIoU > 0.3569
Novel > 0.2115
HM > 0.3092
Base 与 allAcc 不应继续低于 v3D bs12 regis1
```

更强要求是接近 no-entropy / baseline regis1：

```text
no-entropy regis1: 0.3770 / 0.6146 / 0.2186 / 0.3225 / 0.5097 / 0.8063
baseline regis1  : 0.3777 / 0.6191 / 0.2167 / 0.3211 / 0.4749 / 0.8286
```

只有双数据集都达到最低要求，才扩 full5。

### P4：补 no-entropy bs12 manifest

`no-entropy` 仍然是最重要的历史参照，但 `原因分析21` 已经标注它还缺完整 bs12 manifest。因此，在写最终排行榜或论文式结论前，需要补齐：

```text
chain_state.json
supervisor_state.json
每个 regis 的 final_batch_size
每个 regis 是否 OOM/rebatch
每个 regis 的 train.log final metric
```

这一步不是为了推翻当前 v3F 结论。v3F 已经低于 v3D bs12 regis1，负结论成立。补 manifest 是为了让后续 full5 总表更干净。

## 7. 数据来源

v3F ScanNet200:

```text
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_base_soft_keep_regis1_regis1_bsaudit_bs12_20260516_v3f_retry1_attempt01_bs12_chunk32768/train.log
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_base_soft_keep_regis1_regis1_bsaudit_bs12_20260516_v3f_retry1/supervisor_state.json
exp_chains/cqg_v3_base_soft_keep_regis1_bsaudit_bs12_20260516_v3f_retry1_scannet200_gpu0/chain_state.json
```

v3F ScanNet++:

```text
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_base_soft_keep_regis1_regis1_bsaudit_bs12_20260516_v3f_attempt01_bs12_chunk32768/train.log
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_base_soft_keep_regis1_regis1_bsaudit_bs12_20260516_v3f/supervisor_state.json
exp_chains/cqg_v3_base_soft_keep_regis1_bsaudit_bs12_20260516_v3f_scannetpp_gpu5/chain_state.json
```

对照来源：

```text
gfs-vl-official/docs/原因分析19（CQG-v3D-full5旧初始化复跑总结与下一步）.md
gfs-vl-official/docs/原因分析20（CQG-v3E-teacher-agreement失败分析与v3F路线）.md
gfs-vl-official/docs/原因分析21（batch-size口径复盘与bs12-regis1重启计划）.md
```

一句话总结：v3F 是一个有价值的负实验。它把问题边界缩小了：单点 soft keep 不能解决候选质量问题，下一步应转向统一的 region-level 证据，并且仍然坚持 bs12、regis1 先行、双数据集同规则验证。
