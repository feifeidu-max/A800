# 原因分析25：no-entropy bs12 speedprobe 总结与 chunk 控制计划

生成时间：2026-05-18

本文承接 `原因分析24（CQG-v3H-bs12-regis1总结与no-region加速复核计划）.md`。本轮完成的是双数据集、同口径、`bs=12`、`regis1-only` 的 `CQG-v3 no-entropy` speedprobe。两个实验均为 `attempt01_bs12_chunk65536`，没有 OOM，没有 batch fallback，也没有 rebatch，因此本轮可以作为当前服务器、当前代码、当前旧初始化下的强 probe 证据。

这份分析先只讨论已经完成的两次训练。后续是否继续挂起新训练，不反过来影响本文对当前结果的判断。

## 1. 先说结论

第一，`no-region + no-entropy + chunk65536` 的加速效果成立。ScanNet200 从 v3H 的约 10.5 小时降到约 1.2 小时，ScanNet++ 从 v3H 的约 18.1 小时降到约 1.0 小时。慢点主要来自 online region 分支，而不是 eval 或 dataloader。

第二，`CQG-v3 no-entropy` 仍是当前最值得保留的参考线，但这次 speedprobe 不能简单写成“全面更强”。ScanNet200 基本复现历史 no-entropy；ScanNet++ 则出现了更明显的 Novel/HM 与 Base/allAcc 交换。

第三，ScanNet++ 当前 speedprobe 的特点是 Novel/HM 好看，但 Base/allAcc 不健康。它相对 baseline regis1 的 Novel/HM 分别提高 `+0.96/+0.63pp`，但 Base/allAcc 分别下降 `-2.75/-6.66pp`。因此不能直接扩 full5。

第四，v3G/v3H 的 online region 路线继续暂停。region 分支太慢，而且没有把 Novel/HM 拉起来；no-entropy speedprobe 证明去掉 region 后 Novel/HM 反而恢复，但也暴露出 Base retention 仍是核心矛盾。

第五，下一步不跑 full5。先只做一个 `regis1` 控制实验：固定 `bs=12`，把 `rcpl_similarity_chunk_size` 从 `65536` 回到历史口径 `32768`，优先在 ScanNet++ 上复核。目的不是追新高，而是隔离“速度参数/运行路径”是否导致 ScanNet++ Base/allAcc 的异常下滑。

## 2. 实验完成状态

### 2.1 ScanNet200

```text
exp:
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk65536_20260517_speedprobe

attempt:
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk65536_20260517_speedprobe_attempt01_bs12_chunk65536

status: success
final_batch_size: 12
final_rcpl_similarity_chunk_size: 65536
oom_seen: false
started_at: 2026-05-17 18:12:28
finished_at: 2026-05-17 19:24:19
wall time: 1h11m51s

init_from:
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_regis1_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth
```

### 2.2 ScanNet++

```text
exp:
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk65536_20260517_speedprobe

attempt:
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk65536_20260517_speedprobe_attempt01_bs12_chunk65536

status: success
final_batch_size: 12
final_rcpl_similarity_chunk_size: 65536
oom_seen: false
started_at: 2026-05-17 18:12:28
finished_at: 2026-05-17 19:12:39
wall time: 1h00m11s

init_from:
gfs-vl-official/exp/scannetpp/scannetpp_k5_baseline_original_gpu1_regis1_orderfix_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth
```

两组日志均确认旧权重正常加载，`missing_keys=[]`，不是缺权重或从 backbone 重新训练造成的结果差异。

## 3. regis1 结果对照

### 3.1 ScanNet200

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 证据口径 |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 | 原文对照主基线 |
| 历史 no-entropy regis1，chunk32768 | 0.4022 | 0.6835 | 0.3272 | 0.4425 | 0.5453 | 0.8189 | 重要参照 |
| v3D base-soft-quota regis1，bs12 | 0.4009 | 0.6762 | 0.3275 | 0.4412 | 0.5413 | 0.8157 | 强 probe |
| v3G region-consistency regis1 | 0.3944 | 0.6727 | 0.3202 | 0.4339 | 0.5353 | 0.8089 | 强 probe |
| v3H region-prior-only regis1 | 0.4001 | 0.6897 | 0.3229 | 0.4399 | 0.5438 | 0.8197 | 强 probe |
| 本轮 no-entropy speedprobe，chunk65536 | 0.4018 | 0.6753 | 0.3288 | 0.4423 | 0.5423 | 0.8169 | 本轮强 probe |

差值，单位为百分点：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| speedprobe - baseline avg | +0.87 | -0.37 | +1.19 | +1.03 | -0.62 | +0.44 |
| speedprobe - 历史 no-entropy | -0.04 | -0.82 | +0.16 | -0.02 | -0.30 | -0.20 |
| speedprobe - v3H | +0.17 | -1.44 | +0.59 | +0.24 | -0.15 | -0.28 |

ScanNet200 的结论：本轮基本复现 no-entropy 的主效果。Base 比历史 no-entropy 低一些，但 Novel/HM 与 mIoU 没有实质掉线。因此在 ScanNet200 上，no-region fast path 是可用的。

### 3.2 ScanNet++

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 证据口径 |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline regis1 | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 | 原文对照主基线 |
| 历史 no-entropy regis1，chunk32768 | 0.3770 | 0.6146 | 0.2186 | 0.3225 | 0.5097 | 0.8063 | 重要参照 |
| v3D base-soft-quota regis1，bs12 | 0.3569 | 0.5750 | 0.2115 | 0.3092 | 0.4699 | 0.7994 | 强 probe |
| v3G region-consistency regis1 | 0.3625 | 0.5978 | 0.2056 | 0.3060 | 0.5131 | 0.8002 | 强 probe |
| v3H region-prior-only regis1 | 0.3659 | 0.6082 | 0.2043 | 0.3058 | 0.4689 | 0.8123 | 强 probe |
| 本轮 no-entropy speedprobe，chunk65536 | 0.3724 | 0.5916 | 0.2263 | 0.3274 | 0.5090 | 0.7620 | 本轮强 probe |

差值，单位为百分点：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| speedprobe - baseline regis1 | -0.53 | -2.75 | +0.96 | +0.63 | +3.41 | -6.66 |
| speedprobe - 历史 no-entropy | -0.46 | -2.30 | +0.77 | +0.49 | -0.07 | -4.43 |
| speedprobe - v3H | +0.65 | -1.66 | +2.20 | +2.16 | +4.01 | -5.03 |

ScanNet++ 的结论：本轮相对 v3H 明显修复 Novel/HM，但牺牲了 Base/allAcc。它说明 online region 不是答案，但也说明 no-entropy 不是最终答案。

## 4. 训练统计揭示的机制

最终 epoch 的核心统计如下：

| 数据集 | candidate_size | candidate_size_on_baseline_ignore | baseline_ignore_ratio | added_singleton_on_ignore | added_partial_on_ignore | partial_to_hard | candidate_reject | base_reject | candidate_conf | candidate_margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | 0.0054 | 0.0187 | 0.2941 | 0.0063 | 0.0050 | 0.0021 | 0.9096 | 0.0000 | 0.2809 | 0.0432 |
| ScanNet++ | 0.0134 | 0.0316 | 0.4254 | 0.0083 | 0.0062 | 0.0045 | 0.9231 | 0.0000 | 0.3431 | 0.0543 |

这组统计解释了两个数据集的分化。

第一，no-entropy 并没有覆盖 baseline hard pseudo-label。两个数据集的 `baseline_kept_by_rcpl_ratio=1.0000`，说明掉点不是因为把原 baseline hard label 直接覆盖掉。

第二，ScanNet++ 的 relative intervention 更强。它的 `baseline_ignore_ratio=0.4254`，明显高于 ScanNet200 的 `0.2941`；`partial_to_hard=0.0045`，约为 ScanNet200 的两倍。也就是说，同样写着 `bs=12`、同样是 no-entropy，ScanNet++ 上新增 partial/singleton 对主训练目标的扰动更大。

第三，no-entropy 的收益来自放开 Novel 信号，而不是提高 candidate 质量。本轮 `base_reject=0`、`region_* = 0`，没有新的外部质量证据。它只是让剩余候选进入训练。ScanNet++ 的 Novel/HM 上升，说明这批候选里确实有有用 Novel；但 Base/allAcc 下滑，说明候选质量仍不足以直接替代更强的 base prior。

第四，chunk65536 是加速变量，但不能先验当成完全无害的纯工程变量。理论上 chunk size 只是相似度计算的分块大小；但在当前 RCPL/CQG 管线里，候选排序、低置信过滤和训练轨迹都可能因为数值路径、显存行为和 dataloader 时间点而发生轻微变化。ScanNet200 对这种变化不敏感，ScanNet++ 明显更敏感。

## 5. 为什么训练快了这么多

本轮耗时：

```text
ScanNet200 no-entropy speedprobe: 1h11m51s
ScanNet++  no-entropy speedprobe: 1h00m11s
```

对照 v3H：

```text
ScanNet200 v3H region-prior-only: 10h30m30s
ScanNet++  v3H region-prior-only: 18h05m36s
```

主要原因不是 eval 变快，而是训练循环变轻：

```text
1. 去掉 online region consistency/prior 计算。
2. 去掉 region agreement / entropy / base-conflict 的逐点区域聚合。
3. chunk 从 32768 提到 65536，减少相似度分块循环开销。
4. 两轮均无 OOM、无 rebatch、无 checkpoint 反复恢复。
```

因此，后续加速的第一原则已经很清楚：

```text
优先减少训练期 online 证据计算；
优先使用 no-region fast path；
chunk 可以作为加速旋钮，但必须单独验证质量影响。
```

## 6. 对当前路线的修正

可以保留的强结论：

```text
1. bs=12 口径成立。本轮没有 batch fallback，因此不是小 batch 高分。
2. 旧初始化成立。两组均成功加载旧 checkpoint，missing_keys=[]。
3. no-region fast path 成立。它把 regis1 成本从十小时级降到一小时级。
4. online region-prior/consistency 不应继续作为主训练路线。
5. no-entropy 是当前最重要参考线，但不是 ScanNet++ 的最终答案。
```

不能继续写成强结论的是：

```text
1. chunk65536 的 no-entropy 可以直接替代历史 no-entropy。
2. ScanNet++ 已经稳定超过 baseline。
3. 当前结果可以直接扩 full5。
4. 继续调 region gate/region prior 能解决 Novel/HM。
5. 可以用单个 regis1 的 Novel/HM 上涨忽略 Base/allAcc 大幅下滑。
```

## 7. 下一步路线

### P0：不扩 full5

当前不启动 no-entropy full5，也不恢复任何 v3G/v3H 的 full5。原因很直接：ScanNet++ 的 Base/allAcc 下滑太大，full5 只会把成本花在一个尚未解释清楚的 trade-off 上。

### P1：先做 chunk32768 regis1 控制实验

下一步只跑：

```text
CQG-v3 no-entropy
ScanNet++ regis1
bs=12
rcpl_similarity_chunk_size=32768
不降 bs
不跑 full5
```

这个实验回答一个具体问题：

```text
如果 chunk32768 复现历史 no-entropy 的 Base/allAcc，则说明 chunk65536 是高收益但需谨慎的速度档；
如果 chunk32768 仍接近本轮 speedprobe，则说明当前代码/当前服务器下 no-entropy 本身就是 Novel/HM-positive、Base/allAcc-negative 的路线。
```

验收口径：

```text
优先看 ScanNet++：
Base 是否回到 0.61 附近；
allAcc 是否回到 0.80 附近；
Novel/HM 是否仍不低于 baseline regis1。
```

### P2：控制实验之后再决定方法创新

如果 chunk32768 控制恢复 Base/allAcc：

```text
后续质量敏感实验默认 chunk32768；
chunk65536 只作为快速 scout；
no-entropy 可以继续作为当前主参考线。
```

如果 chunk32768 仍不能恢复：

```text
停止继续在线调 gate；
下一步转离线 teacher-cache / pseudo-label cache；
训练期只读取 cache 权重或 mask，不再在线算 region/teacher agreement。
```

### P3：保持通用性边界

后续仍然坚持：

```text
不做 ScanNet200/ScanNet++ 两套专属方法；
不做 class-specific 手工阈值；
per-class 只做诊断，不做规则入口；
任何新方法最终必须同一套规则回到双数据集验证。
```

## 8. 已挂起的 regis1-only 后续

按本文结论，已经挂起一个控制实验，而不是 full5：

```text
dataset:
ScanNet++ regis1

config:
semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_no_entropy

exp:
scannetpp_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk32768_20260518_control

batch:
bs=12 固定

chunk:
rcpl_similarity_chunk_size=32768 固定

目的:
隔离 chunk65536 speedprobe 的质量影响，尤其是 Base/allAcc 下滑是否可复现。
```

实际挂起信息：

```text
screen:
noentropy_spp_chunk32768_control

launcher log:
logs/noentropy_spp_chunk32768_control_20260518.log

supervisor:
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk32768_20260518_control/supervisor_state.json

attempt:
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk32768_20260518_control_attempt01_bs12_chunk32768

started_at:
2026-05-18 00:39:31

early status:
status=running
active_batch_size=12
rcpl_similarity_chunk_size=32768
init checkpoint loaded successfully, missing_keys=[]
```

监控建议：

```bash
screen -ls
python scripts/watch_progress.py --no-gpu
cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp
python scripts/auto_resume_train.py --status --dataset scannetpp --exp-name scannetpp_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk32768_20260518_control
```

## 9. 数据来源

本轮 speedprobe：

```text
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk65536_20260517_speedprobe/supervisor_state.json
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk65536_20260517_speedprobe_attempt01_bs12_chunk65536/train.log

gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk65536_20260517_speedprobe/supervisor_state.json
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk65536_20260517_speedprobe_attempt01_bs12_chunk65536/train.log
```

历史对照：

```text
原因分析15（CQG-v3-no-entropy扩展前总结）.md
原因分析23（CQG-v3G-bs12-regis1总结与v3H-prior-only计划）.md
原因分析24（CQG-v3H-bs12-regis1总结与no-region加速复核计划）.md
```

一句话总结：这轮实验真正确认的是“no-region fast path 很快，no-entropy 仍是最重要参考线”；但它也暴露出 ScanNet++ 的 Base/allAcc 对运行路径非常敏感。现在不该急着 full5，而应该用一个固定 `bs=12/chunk32768` 的 regis1 控制实验先把变量拆清楚。
