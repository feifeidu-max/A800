# 原因分析24：CQG-v3H bs12 regis1 总结与 no-region 加速复核计划

生成时间：2026-05-17

本文承接 `原因分析23（CQG-v3G-bs12-regis1总结与v3H-prior-only计划）.md`。本轮完成的是双数据集、同口径、`bs=12`、`regis1-only` 的 `CQG-v3H region-prior-only`。两个实验均为 `attempt01_bs12_chunk32768`，没有 OOM，没有 batch fallback，因此可以作为强 probe 证据。

## 1. 先说结论

第一，`CQG-v3H region-prior-only` 不应扩展 full5。ScanNet200 有回暖，但没有超过 no-entropy regis1；ScanNet++ 仍然明显低于 baseline/no-entropy，尤其 Novel/HM 没有修复。

第二，v3H 的失败比 v3G 更有诊断价值。v3H 已经移除了 v3G 的 region partial-loss downweight 和 singleton block，但 Novel/HM 仍然上不来。这说明问题不只是“region gate 太硬”，而是 online region prior 本身没有创造足够可靠的新监督。

第三，region 统计仍有分析价值，但暂时不应继续作为训练期 online gate/prior。它在 ScanNet200 上能保护 Base 和 allAcc，在 ScanNet++ 上也能回收一部分 Base/allAcc；但这些收益没有转化为 Novel/HM。

第四，下一步不做 full5，不做数据集专属调参，不做类别专属修补。先把当前最稳的 no-entropy 路线在当前服务器上用 `bs=12`、`regis1-only`、较大 `rcpl_similarity_chunk_size=65536` 复核一遍；这一步同时验证一个实际加速点。

## 2. 实验完成状态

### 2.1 ScanNet200

```text
exp:
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_region_prior_only_regis1_bs12_20260516_v3h

attempt:
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_region_prior_only_regis1_bs12_20260516_v3h_attempt01_bs12_chunk32768

status: success
final_batch_size: 12
final_rcpl_similarity_chunk_size: 32768
oom_seen: false
started_at: 2026-05-16 23:51:20
finished_at: 2026-05-17 10:21:50
wall time: 10h30m30s

init_from:
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_regis1_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth
```

### 2.2 ScanNet++

```text
exp:
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_region_prior_only_regis1_bs12_20260516_v3h

attempt:
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_region_prior_only_regis1_bs12_20260516_v3h_attempt01_bs12_chunk32768

status: success
final_batch_size: 12
final_rcpl_similarity_chunk_size: 32768
oom_seen: false
started_at: 2026-05-16 23:51:20
finished_at: 2026-05-17 17:56:56
wall time: 18h05m36s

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
| CQG-v3F base-soft-keep regis1 | 0.3959 | 0.6741 | 0.3217 | 0.4355 | 0.5475 | 0.8031 | 强 probe |
| CQG-v3G region-consistency regis1 | 0.3944 | 0.6727 | 0.3202 | 0.4339 | 0.5353 | 0.8089 | 强 probe |
| CQG-v3H region-prior-only regis1 | 0.4001 | 0.6897 | 0.3229 | 0.4399 | 0.5438 | 0.8197 | 本轮强 probe |

差值，单位为百分点：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| v3H - baseline avg | +0.70 | +1.07 | +0.60 | +0.79 | -0.47 | +0.72 |
| v3H - no-entropy regis1 | -0.21 | +0.62 | -0.43 | -0.26 | -0.15 | +0.08 |
| v3H - v3D bs12 regis1 | -0.08 | +1.35 | -0.46 | -0.13 | +0.25 | +0.40 |
| v3H - v3G regis1 | +0.57 | +1.70 | +0.27 | +0.60 | +0.85 | +1.08 |

ScanNet200 的结论：v3H 相比 v3G 明显恢复，且高于 baseline avg；但它没有超过 no-entropy，也没有超过 v3D 的 Novel/HM。它是“可用但不领先”的信号，不足以启动 full5。

### 3.2 ScanNet++

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 证据口径 |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline regis1 | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 | 原文对照主基线 |
| CQG-v3 no-entropy regis1 | 0.3770 | 0.6146 | 0.2186 | 0.3225 | 0.5097 | 0.8063 | 重要参照 |
| CQG-v3D base-soft-quota regis1，原因19 bs12 | 0.3569 | 0.5750 | 0.2115 | 0.3092 | 0.4699 | 0.7994 | 强 probe |
| CQG-v3F base-soft-keep regis1 | 0.3549 | 0.5818 | 0.2036 | 0.3016 | 0.4684 | 0.7980 | 强 probe |
| CQG-v3G region-consistency regis1 | 0.3625 | 0.5978 | 0.2056 | 0.3060 | 0.5131 | 0.8002 | 强 probe |
| CQG-v3H region-prior-only regis1 | 0.3659 | 0.6082 | 0.2043 | 0.3058 | 0.4689 | 0.8123 | 本轮强 probe |

差值，单位为百分点：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| v3H - baseline regis1 | -1.18 | -1.09 | -1.24 | -1.53 | -0.60 | -1.63 |
| v3H - no-entropy regis1 | -1.11 | -0.64 | -1.43 | -1.67 | -4.08 | +0.60 |
| v3H - v3D bs12 regis1 | +0.90 | +3.32 | -0.72 | -0.34 | -0.10 | +1.29 |
| v3H - v3G regis1 | +0.34 | +1.04 | -0.13 | -0.02 | -4.42 | +1.21 |

ScanNet++ 的结论：v3H 主要修复 Base 和 allAcc，没有修复 Novel/HM。它比 v3D/v3G 更稳一点，但仍远低于 baseline/no-entropy，因此不能作为下一条主线。

## 4. 训练统计揭示的原因

v3H 的核心配置是：

```text
rcpl_region_candidate_prior_strength = 0.25
rcpl_region_accept_partial_weight = 1.00
rcpl_region_downweight_partial_weight = 1.00
rcpl_region_block_downweight_singleton = False
rcpl_region_restore_empty = False
```

这意味着 v3H 已经不再用 region 去压 partial loss，也不再阻断 singleton。最终训练统计如下：

| 数据集 | candidate_size | candidate_size_on_baseline_ignore | baseline_ignore_ratio | added_singleton_on_ignore | added_partial_on_ignore | base_conflict | region_agreement | region_entropy | region_accept | region_coverage_on_ignore | region_partial_weight |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | 0.3249 | 1.1199 | 0.2967 | 0.0075 | 0.0177 | 0.2293 | 0.1999 | 0.5225 | 0.0849 | 0.1309 | 1.0000 |
| ScanNet++ | 1.0187 | 2.2453 | 0.4601 | 0.0193 | 0.0419 | 0.4944 | 0.2256 | 0.6136 | 0.1318 | 0.3431 | 1.0000 |

这组统计说明了三个关键问题。

第一，新增监督覆盖仍然太薄。ScanNet200 在 baseline ignore 上新增 singleton 只有 0.75%，新增 partial 只有 1.77%；ScanNet++ 虽然候选池更大，但新增 singleton/partial 也只有 1.93%/4.19%。Novel/HM 需要的是更多正确的新监督，而 v3H 只是轻微重排已有候选。

第二，ScanNet++ 的候选质量仍然不够。`base_conflict=0.4944`，`region_entropy=0.6136`，说明候选既和 base evidence 冲突，又在 region 内部分裂。v3H 不再删监督，所以它能保住一部分 allAcc；但它也没有更强的机制把错候选改成对候选。

第三，region accept 不是正信号入口。两个数据集的 `region_accept` 只有 8.49% 和 13.18%。即使不再 downweight，region prior 的主要作用也只是把权重轻微偏向局部一致候选；这不足以改变 Novel 学习的主导分布。

## 5. 为什么这轮训练这么慢

本轮耗时不是由 eval 造成的。ScanNet200 最后 eval 约 5 分钟，ScanNet++ 最后 eval 约 1 分半；主要时间在训练循环。

关键观测：

```text
ScanNet200: 20 epoch x 100 iter，最后 epoch 平均 Batch 18.743s，总耗时约 10.5h
ScanNet++ : 20 epoch x 59 iter，最后 epoch 平均 Batch 54.100s，总耗时约 18.1h
```

ScanNet++ iter 数更少，但单步明显更慢，原因主要是场景点数更大、候选池更厚、online RCPL/region 计算在大场景上更重。数据加载不是瓶颈，日志中稳定阶段 `Data` 约 0.01s；eval 也不是瓶颈。因此盲目加 `num_worker` 或只改 eval batch，对总耗时帮助很小。

可执行的加速判断：

```text
1. 短期：停止 online region 分支，回到 no-entropy 复核，减少训练期 region 统计/权重计算。
2. 短期：在 80GB 空闲 GPU 上把 rcpl_similarity_chunk_size 从 32768 提到 65536；如果 OOM，只降 chunk，不降 bs。
3. 中期：后续机制筛选可以先跑 5/10 epoch scout，但强结论仍需 20 epoch bs12。
4. 中期：如果继续做 teacher/region，应转为离线 cache，再把训练期在线计算拿掉。
```

## 6. 路线修正

保留的强结论：

```text
1. 原文 baseline 仍是主基线。
2. 原因19 的 v3D bs12 full5 是 v3D 的正式证据。
3. 原因22/23 的 v3F/v3G bs12 regis1 负结论成立。
4. 本文的 v3H bs12 regis1 不通过 full5 扩展。
5. online region 方向目前只有诊断价值，不再作为下一轮训练主动作。
```

停止的方向：

```text
1. 不扩 v3H full5。
2. 不继续扫描 region threshold。
3. 不做 ScanNet200/ScanNet++ 各自一套优化路线。
4. 不做类别专属规则。
5. 不继续用 online region prior 追 Novel/HM。
```

下一步路线：

```text
P0：当前立即跑 no-entropy bs12 regis1 speed probe。
目标不是发明新方法，而是确认当前服务器、当前权重、当前 bs=12 下，最稳参考线是否可复现，同时测试 chunk=65536 是否能缩短耗时。

P1：如果 no-entropy regis1 复现稳定且明显快于 region 系列，再考虑补 no-entropy manifest/full5；若要 full5，先只挂一个数据集或一个 stage，不再一次挂双数据集 full5。

P2：如果还要继续方法创新，优先做离线 teacher-cache / pseudo-label cache，而不是继续在线 gate/prior。离线 cache 的验收目标是提高 candidate precision 和 Novel/HM，同时把训练期耗时从 online region 计算里释放出来。
```

## 7. 已挂起训练

本轮文档形成后已挂起两个 regis1-only 训练：

```text
config:
semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_no_entropy

dataset:
ScanNet200 regis1
ScanNet++ regis1

batch:
bs=12 固定

chunk:
初始 rcpl_similarity_chunk_size=65536
若 OOM，只允许 chunk fallback 到 32768/16384/...，不降低 bs

epoch:
20

目的:
复核 no-entropy 稳定线，并验证 no-region + 大 chunk 是否能缩短 regis1 耗时
```

实际挂起信息：

```text
screen:
noentropy_s200_regis1_fastprobe
noentropy_spp_regis1_fastprobe

exp:
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk65536_20260517_speedprobe
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk65536_20260517_speedprobe

attempt:
attempt01_bs12_chunk65536

launcher logs:
logs/noentropy_speedprobe_scannet200_20260517.log
logs/noentropy_speedprobe_scannetpp_20260517.log
```

启动后早期状态：

```text
ScanNet200: status=running, active_batch_size=12, rcpl_similarity_chunk_size=65536
ScanNet++ : status=running, active_batch_size=12, rcpl_similarity_chunk_size=65536

早期 batch time:
ScanNet200 约 1.9s/batch
ScanNet++  约 1.7-2.0s/batch
```

这个早期速度不能替代最终耗时统计，但已经说明慢点主要来自 region-online 分支，而不是数据加载或 eval。

验收线：

```text
ScanNet200:
应接近或超过历史 no-entropy regis1 0.4022 / 0.6835 / 0.3272 / 0.4425。

ScanNet++:
应接近或超过历史 no-entropy regis1 0.3770 / 0.6146 / 0.2186 / 0.3225；
至少不能像 v3H 一样继续卡在 Novel/HM 0.2043 / 0.3058 附近。
```

一句话总结：v3H 证明“把 region 做成更温和的 prior”仍然不够，问题已经从 gate 强弱转移到候选质量本身。下一步先回到 no-region 的最稳参考线做当前服务器复核和加速验证，后续真正的新方法应转向离线 cache，而不是继续在线调 region。
