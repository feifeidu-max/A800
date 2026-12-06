# 原因分析23：CQG-v3G bs12 regis1 总结与 v3H prior-only 计划

生成时间：2026-05-16

本文承接 `原因分析22（CQG-v3F-bs12-regis1总结与下一步region路线）.md`。本轮完成的是双数据集、同口径、`bs=12`、`regis1-only` 的 `CQG-v3G region-consistency soft evidence` probe。两个实验都是 `attempt01_bs12_chunk32768`，没有 OOM，没有 rebatch，没有 batch fallback，因此可以作为强 probe 证据。

## 1. 先说结论

第一，`CQG-v3G region-consistency soft evidence` 不能扩 full5。它没有通过原因分析22设定的验收线：

```text
ScanNet200 v3G regis1: 0.3944 / 0.6727 / 0.3202 / 0.4339 / 0.5353 / 0.8089
ScanNet++  v3G regis1: 0.3625 / 0.5978 / 0.2056 / 0.3060 / 0.5131 / 0.8002
```

第二，v3G 不是完全无效。ScanNet++ 相对 v3D/v3F 拉回了 Base 和 mAcc，说明 region 证据确实捕捉到了一部分结构信息；但 Novel/HM 没有起来，说明当前用法把新增监督压得太弱，不能作为最终路线。

第三，主要失败原因不是 batch size，也不是初始化。更像是机制层面的“过度再分配”：v3G 用 region accept/downweight 把大多数候选区域判为 downweight，同时 block 了一部分 singleton。这样能保护部分 Base，却削弱了 Novel 所需要的新增监督。

第四，下一步不做 full5，也不继续扩大阈值搜索。只做一个更保守的 regis1 probe：`CQG-v3H region-prior-only`。它保留 region 统计和轻量 candidate prior，但移除 v3G 的大面积 partial-loss downweight 和 singleton block。

## 2. 实验完成状态

### 2.1 ScanNet200

```text
chain:
exp_chains/cqg_v3_region_consistency_probe_bs12_20260516_v3g_scannet200_gpu0/chain_state.json

supervisor:
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_region_consistency_regis1_bs12_20260516_v3g/supervisor_state.json

final_batch_size: 12
final_rcpl_similarity_chunk_size: 32768
oom_seen: false
checkpoint:
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_region_consistency_regis1_bs12_20260516_v3g_attempt01_bs12_chunk32768/model/regis1_model_last.pth

init_from:
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_regis1_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth
```

### 2.2 ScanNet++

```text
chain:
exp_chains/cqg_v3_region_consistency_probe_bs12_20260516_v3g_scannetpp_gpu5/chain_state.json

supervisor:
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_region_consistency_regis1_bs12_20260516_v3g/supervisor_state.json

final_batch_size: 12
final_rcpl_similarity_chunk_size: 32768
oom_seen: false
checkpoint:
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_region_consistency_regis1_bs12_20260516_v3g_attempt01_bs12_chunk32768/model/regis1_model_last.pth

init_from:
gfs-vl-official/exp/scannetpp/scannetpp_k5_baseline_original_gpu1_regis1_orderfix_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth
```

## 3. regis1 结果对照

### 3.1 ScanNet200

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 证据口径 |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 | 原文对照主基线 |
| CQG-v3 no-entropy regis1 | 0.4022 | 0.6835 | 0.3272 | 0.4425 | 0.5453 | 0.8189 | 重要参照 |
| CQG-v3D base-soft-quota regis1，原因19 bs12 | 0.4009 | 0.6762 | 0.3275 | 0.4412 | 0.5413 | 0.8157 | 强 probe |
| CQG-v3E teacher-agreement regis1 | 0.3962 | 0.6761 | 0.3215 | 0.4358 | 0.5527 | 0.8081 | 强 probe |
| CQG-v3F base-soft-keep regis1 | 0.3959 | 0.6741 | 0.3217 | 0.4355 | 0.5475 | 0.8031 | 强 probe |
| CQG-v3G region-consistency regis1 | 0.3944 | 0.6727 | 0.3202 | 0.4339 | 0.5353 | 0.8089 | 本轮强 probe |

差值，单位为百分点：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| v3G - baseline avg | +0.13 | -0.63 | +0.33 | +0.19 | -1.32 | -0.36 |
| v3G - no-entropy regis1 | -0.78 | -1.08 | -0.70 | -0.86 | -1.00 | -1.00 |
| v3G - v3D bs12 regis1 | -0.65 | -0.35 | -0.73 | -0.73 | -0.60 | -0.68 |
| v3G - v3F regis1 | -0.15 | -0.14 | -0.15 | -0.16 | -1.22 | +0.58 |

ScanNet200 的结论：v3G 只比 baseline avg 略高，但明显低于 no-entropy 和 v3D bs12 regis1。它没有提供扩 full5 的理由。

### 3.2 ScanNet++

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 证据口径 |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline regis1 | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 | 原文对照主基线 |
| CQG-v3 no-entropy regis1 | 0.3770 | 0.6146 | 0.2186 | 0.3225 | 0.5097 | 0.8063 | 重要参照 |
| CQG-v3D base-soft-quota regis1，原因19 bs12 | 0.3569 | 0.5750 | 0.2115 | 0.3092 | 0.4699 | 0.7994 | 强 probe |
| CQG-v3E teacher-agreement regis1 | 0.3543 | 0.5748 | 0.2072 | 0.3046 | 0.4495 | 0.8088 | 强 probe |
| CQG-v3F base-soft-keep regis1 | 0.3549 | 0.5818 | 0.2036 | 0.3016 | 0.4684 | 0.7980 | 强 probe |
| CQG-v3G region-consistency regis1 | 0.3625 | 0.5978 | 0.2056 | 0.3060 | 0.5131 | 0.8002 | 本轮强 probe |

差值，单位为百分点：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| v3G - baseline regis1 | -1.52 | -2.13 | -1.11 | -1.51 | +3.82 | -2.84 |
| v3G - no-entropy regis1 | -1.45 | -1.68 | -1.30 | -1.65 | +0.34 | -0.61 |
| v3G - v3D bs12 regis1 | +0.56 | +2.28 | -0.59 | -0.32 | +4.32 | +0.08 |
| v3G - v3F regis1 | +0.76 | +1.60 | +0.20 | +0.44 | +4.47 | +0.22 |

ScanNet++ 的结论：v3G 比 v3D/v3F 更健康，但还远低于 baseline/no-entropy。它说明 region 方向有信号，但当前实现主要修复 Base/mAcc，没有解决 Novel/HM。

## 4. 训练统计揭示的机制问题

v3G 的核心配置是：

```text
rcpl_region_consistency_apply_mode = "soft_weight"
rcpl_region_candidate_prior_strength = 0.50
rcpl_region_accept_partial_weight = 1.00
rcpl_region_downweight_partial_weight = 0.75
rcpl_region_block_downweight_singleton = True
```

最终训练统计：

| 数据集 | candidate_size | candidate_size_on_baseline_ignore | baseline_ignore_ratio | base_conflict | region_agreement | region_entropy | region_accept | region_downweight | region_coverage_on_baseline_ignore | region_partial_weight |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | 0.3316 | 1.1371 | 0.2999 | 0.2202 | 0.1951 | 0.5308 | 0.0819 | 0.9181 | 0.1264 | 0.8214 |
| ScanNet++ | 0.9142 | 1.9956 | 0.4628 | 0.4739 | 0.2551 | 0.5693 | 0.1503 | 0.8497 | 0.3442 | 0.8280 |

这组统计解释了结果。

第一，region accept 太少。ScanNet200 只有 8.19% 的可评估候选被 accept，ScanNet++ 也只有 15.03%。也就是说，v3G 的主要行为不是“找到高质量 region 并增强”，而是“把绝大多数 region 放进 downweight 分支”。

第二，downweight 分支还会 block singleton。对 Novel 来说，singleton 是最直接的新增 hard signal。v3G 在不确定 region 上阻断 singleton，能降低错误 hard label 风险，但也会减少真正有用的 Novel 学习入口。

第三，ScanNet++ 的 base conflict 仍然很高。`region_base_conflict_ratio = 0.4739`，说明接近一半可评估候选都和 base evidence 冲突。v3G 的 soft evidence 在这里更像保护 Base，而不是提高 Novel candidate 质量。

第四，region agreement 并不够强。两个数据集的 agreement 均低于 0.26，entropy 约 0.53/0.57，说明 region 内候选分布仍然分裂。直接用 accept/downweight 进行训练权重再分配，会放大少量被 accept 区域的影响，同时削弱大面积候选监督。

第五，ScanNet++ 的 mAcc 明显升高但 allAcc 不升，说明 v3G 可能改善了一些中小类平均准确率，但没有改善主像素/点分布上的总体判断。这个现象不能支撑 full5，只能说明 region 统计有诊断价值。

## 5. 对当前路线的修正

保留的强结论：

```text
1. 原文 baseline 仍是主基线。
2. 原因19 的 v3D bs12 full5 是 v3D 最干净证据。
3. 原因20 的 v3E bs12 regis1 负结论成立。
4. 原因22 的 v3F bs12 regis1 负结论成立。
5. 本文的 v3G bs12 regis1 不通过 full5 扩展，但 region 方向不是完全无信号。
```

停止的方向：

```text
1. 不扩 v3G full5。
2. 不继续直接调 region accept 阈值来追求更高 accept ratio。
3. 不做数据集专属阈值。
4. 不做类别专属修补。
5. 不再把大面积 downweight + singleton block 当作默认 region 用法。
```

新的判断是：

```text
region 证据可以保留，但它不应直接承担“删/压监督”的主动作。
下一步应把 region 从 gate 改成 gentle prior，只轻微调整 candidate 权重，不改变监督覆盖。
```

## 6. 下一步行动计划：CQG-v3H region-prior-only

下一步只跑：

```text
CQG-v3H region-prior-only
ScanNet200 regis1
ScanNet++ regis1
bs=12
不跑 full5
```

设计原则：

```text
同一套配置用于 ScanNet200 和 ScanNet++；
保留 base-soft-keep；
保留 region 统计；
保留轻量 candidate prior；
不做 region partial-loss downweight；
不做 region singleton block；
不恢复空 candidate；
先看 regis1，过不了就停止。
```

核心配置：

```text
rcpl_region_candidate_prior_strength = 0.25
rcpl_region_accept_partial_weight = 1.00
rcpl_region_downweight_partial_weight = 1.00
rcpl_region_block_downweight_singleton = False
rcpl_region_restore_empty = False
```

验收线：

```text
ScanNet200:
至少不低于 v3F/v3G，并尽量回到 v3D bs12 regis1 的 mIoU/HM 附近。

ScanNet++:
必须在不牺牲 Base 的前提下，明显修复 Novel/HM；
如果 Novel/HM 仍低于 v3D 或接近 v3F，则说明 online region prior 也不够。
```

如果 v3H 失败，下一步不再继续 online point/region gate，而转向两个更干净的方向：

```text
1. 补齐 no-entropy bs12 manifest，把当前最稳线整理成最终主线；
2. 做离线 teacher-cache / pseudo-label cache，先提高 candidate 质量，再进入训练。
```

## 7. 已挂起的下一步训练

已新增配置：

```text
gfs-vl-rcpl-incremental-exp/configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_region_prior_only.py
gfs-vl-rcpl-incremental-exp/configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_region_prior_only.py
```

已用 `screen` 挂起两个 regis1-only 训练：

```text
screen session:
v3h_scannet200_regis1
v3h_scannetpp_regis1

exp:
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_region_prior_only_regis1_bs12_20260516_v3h
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_region_prior_only_regis1_bs12_20260516_v3h

outer logs:
logs/scannet200_region_prior_only_v3h_20260516.log
logs/scannetpp_region_prior_only_v3h_20260516.log
```

监控命令：

```bash
screen -ls
ps -ef | rg 'region_prior_only|auto_resume_train.py|tools/train.py' | rg -v rg
python scripts/watch_progress.py --no-gpu
```

## 8. 数据来源

v3G ScanNet200:

```text
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_region_consistency_regis1_bs12_20260516_v3g_attempt01_bs12_chunk32768/train.log
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_region_consistency_regis1_bs12_20260516_v3g/supervisor_state.json
exp_chains/cqg_v3_region_consistency_probe_bs12_20260516_v3g_scannet200_gpu0/chain_state.json
```

v3G ScanNet++:

```text
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_region_consistency_regis1_bs12_20260516_v3g_attempt01_bs12_chunk32768/train.log
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_region_consistency_regis1_bs12_20260516_v3g/supervisor_state.json
exp_chains/cqg_v3_region_consistency_probe_bs12_20260516_v3g_scannetpp_gpu5/chain_state.json
```

对照来源：

```text
gfs-vl-official/docs/原因分析19（CQG-v3D-full5旧初始化复跑总结与下一步）.md
gfs-vl-official/docs/原因分析20（CQG-v3E-teacher-agreement失败分析与v3F路线）.md
gfs-vl-official/docs/原因分析21（batch-size口径复盘与bs12-regis1重启计划）.md
gfs-vl-official/docs/原因分析22（CQG-v3F-bs12-regis1总结与下一步region路线）.md
```

一句话总结：v3G 证明 region 方向有信息，但当前把 region 用作大面积降权门控会伤 Novel/HM。下一步 v3H 把 region 降级为 gentle prior，只跑双数据集 bs12 regis1，先确认这个更保守的假设是否成立。
