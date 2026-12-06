# 原因分析17：CQG-v3C soft 总结与 v3D quota 小规模路线

生成时间：2026-05-14

本文整理 `CQG-v3C base-soft` 的 regis1 双数据集结果，并规划下一步只跑小规模 regis1 的 `CQG-v3D base-soft-quota`。本文暂不扩 5-regis，因为 v3C 仍没有通过稳定性验收。

## 1. 本轮结果

### 1.1 ScanNet++ regis1

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline regis1 | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 |
| CQG-v3 no-entropy regis1 | 0.3770 | 0.6146 | 0.2186 | 0.3225 | 0.5097 | 0.8063 |
| CQG-v3B hard base-reject regis1 | 0.3679 | 0.6068 | 0.2087 | 0.3105 | 0.4694 | 0.8080 |
| CQG-v3C base-soft regis1 | 0.3736 | 0.5880 | 0.2308 | 0.3314 | 0.4909 | 0.8062 |

差值，单位为百分点：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| v3C - baseline | -0.41 | -3.11 | +1.41 | +1.03 | +1.60 | -2.24 |
| v3C - no-entropy | -0.34 | -2.66 | +1.22 | +0.89 | -1.88 | -0.01 |
| v3C - hard reject | +0.57 | -1.88 | +2.21 | +2.09 | +2.15 | -0.18 |

ScanNet++ 的结论很明确：软化 base-conflict 比硬删除更好，Novel/HM 提升明显，但 Base 被进一步压低。也就是说，base-conflict 信号本身不是无效，错误在于它仍然是点级处理，无法判断哪些类/区域正在过量侵入 base 空间。

### 1.2 ScanNet200 regis1

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 |
| Risk-Gated Entropy v2 regis1 | 0.4046 | 0.6776 | 0.3318 | 0.4455 | 0.5465 | 0.8196 |
| CQG-v3 no-entropy regis1 | 0.4022 | 0.6835 | 0.3272 | 0.4425 | 0.5453 | 0.8189 |
| CQG-v3B hard base-reject regis1 | 0.4044 | 0.6653 | 0.3348 | 0.4455 | 0.5539 | 0.8119 |
| CQG-v3C base-soft regis1 | 0.4035 | 0.6661 | 0.3334 | 0.4444 | 0.5485 | 0.8116 |

差值，单位为百分点：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| v3C - Risk-Gated v2 | -0.11 | -1.15 | +0.16 | -0.11 | +0.20 | -0.80 |
| v3C - no-entropy | +0.13 | -1.74 | +0.62 | +0.19 | +0.32 | -0.73 |
| v3C - hard reject | -0.09 | +0.08 | -0.14 | -0.11 | -0.54 | -0.03 |

ScanNet200 上 v3C 没有超过 Risk-Gated v2。它相比 no-entropy 的 Novel 有提升，但 Base/allAcc 损失明显；相比 hard reject 只是微弱交换，没有形成新优势。

## 2. 关键原因

### 2.1 hard reject 与 soft reject 都在证明同一个问题

hard reject 直接删除 base-conflict candidate，会损失 novel 覆盖；soft reject 保留 candidate、降低 partial 权重、禁止 singleton hard，能把 Novel/HM 拉回来。但两者都没有解决“哪一类 candidate 正在过量进入 base 区域”的问题。

这解释了 ScanNet++ 的现象：v3C Novel 从 `0.2186` 提到 `0.2308`，HM 从 `0.3225` 提到 `0.3314`，但 Base 从 `0.6146` 掉到 `0.5880`。新增弱监督确实更偏向 novel，但它仍在侵蚀 base 边界。

### 2.2 当前 gate 是点级 gate，不是分布级 gate

当前 CQG 主要看单点 confidence、margin、candidate_count、base-conflict。它能判断“这个点看起来是否可靠”，但不能判断“这一类 candidate 在当前 scene/batch 内是否过量”。ScanNet++ 的主要风险往往不是单个低置信点，而是高频家具/结构类在局部区域成片进入 candidate。

这也是为什么只调 `base_reject_prob` 或 `partial_weight` 不够。阈值更硬会丢 Novel，更软会伤 Base；缺失的是 class-level 或 region-level 的数量约束。

### 2.3 ScanNet200 的最好路线仍是 Risk-Gated v2

截至当前，ScanNet200 的最好稳定结果仍是 `Risk-Gated Entropy v2`。CQG 系列能保护部分 candidate 质量，但新增监督覆盖变少；base reject 又会把 Novel 与 Base 的边界推向另一个折中点。v3C 没有形成超过 v2 的净收益。

因此，下一步不应扩 v3C 到 5-regis，而应该先验证一个更具体的补丁：在 soft base-conflict 之上加类级 quota，限制过量 candidate。

## 3. 下一步行动：CQG-v3D base-soft-quota

下一步只跑 regis1 小规模探针，仍然双数据集：

```text
ScanNet++  v3D base-soft-quota regis1
ScanNet200 v3D base-soft-quota regis1
```

实现原则：

```text
保留 v3C：base-conflict 不硬删，只降 partial 权重并禁止 singleton hard；
新增 class quota：在每个 scene 的 target_region 内，对每个 novel class 的 candidate 数量设上限；
risk class 使用更严格 quota；
不重新打开 entropy；
不引入外部 teacher/cache，避免工程变量过多。
```

验收标准：

ScanNet++：

```text
Novel/HM 尽量保持 v3C 的提升；
Base 至少要比 v3C 明显回升；
allAcc 不能继续低于 no-entropy；
如果 Base 仍在 0.59 以下，不扩展。
```

ScanNet200：

```text
Novel/HM 不应低于 no-entropy；
Base/allAcc 要比 v3C 回升；
若仍不能接近 Risk-Gated v2，则 CQG-base-conflict 线暂停。
```

如果 v3D 失败，下一步不要继续扫 quota 阈值，而是转向 `原因分析13` 中更系统的路线：离线 teacher agreement cache 或 region consistency gate。

## 4. 本次代码更新

新增训练逻辑：

```text
rcpl_cqg_class_quota_factor
rcpl_cqg_risk_class_quota_factor
rcpl_cqg_class_quota_max_ratio
rcpl_cqg_risk_class_quota_max_ratio
rcpl_cqg_class_quota_min_count
```

新增配置：

```text
gfs-vl-rcpl-incremental-exp/configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_soft_quota.py
gfs-vl-rcpl-incremental-exp/configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_soft_quota.py
```

负载均衡调度器新增：

```text
python scripts/run_cqg_v3_base_reject_balanced_chain.py --variant base_soft_quota
```

同时修正 `chain_status.py`：没有真实 live process 的旧 running chain 不再优先覆盖最新运行链。

## 5. 数据来源

- `exp_chains/cqg_v3_base_soft_balanced_20260514/chain_state.json`
- `gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_base_soft_regis1_from_baseline_20260514_attempt11_bs12_chunk1024/train.log`
- `gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_base_soft_regis1_from_lossfix_20260514_attempt01_bs12_chunk32768/train.log`
- `gfs-vl-official/docs/原因分析13（全网论文调研-Candidate Quality Gate v3）.md`
- `gfs-vl-official/docs/行动路线2（Candidate Quality Gate v3轻量实验路线）.md`
- `gfs-vl-official/docs/原因分析16（CQG-v3B-hard-reject总结与v3C-soft下一步）.md`
