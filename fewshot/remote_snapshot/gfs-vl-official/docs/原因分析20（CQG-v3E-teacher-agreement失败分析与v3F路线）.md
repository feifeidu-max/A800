# 原因分析20：CQG-v3E teacher-agreement probe 总结与 v3F 下一步

生成时间：2026-05-16

本文承接 `原因分析19（CQG-v3D-full5旧初始化复跑总结与下一步）.md`。原因分析19 之后，我们按“通用机制、双数据集验证、不做数据集/类别 special case”的口径，做了 `CQG-v3E teacher-agreement` 的双数据集 regis1 probe。两个 probe 都已完成，均使用旧初始化、`batch_size=12`，没有 OOM，也没有从 backbone 回退。

## 1. 先说结论

第一，`CQG-v3E teacher-agreement` 不应该扩展到 5-regis。它在两个数据集的 regis1 上都低于更早的 no-entropy / v3D 参照，尤其 ScanNet++ 明显低于 baseline 和原因分析18中的 v3D probe。

第二，v3E 的问题不是旧权重、batch size 或 OOM，而是机制本身太像“point-level 再筛选”。它没有引入真正的 region-level 外部证据，只是用当前 teacher logits 对本来已经很薄的 candidate set 再筛一遍。

第三，当前候选池已经很小，继续叠加 confidence / margin / teacher-agreement 硬过滤，会让新增监督覆盖进一步下降。ScanNet200 和 ScanNet++ 都显示 `rcpl_cqg_candidate_reject_ratio` 超过 0.90，说明 gate 强度已经远高于候选池能承受的范围。

第四，下一步不应继续 v3E，也不应继续扫 teacher 阈值。更值得做的是一个完整 5-regis 的隔离实验：`CQG-v3F base-evidence-soft-keep`。它只保留 base evidence 的 soft protection，不做 class quota，不做 teacher-agreement 硬筛选，用来判断“保留 candidate 覆盖 + 只软降 base-conflict partial loss”能否比 no-entropy 更稳。

## 2. 本轮 v3E regis1 结果

### 2.1 ScanNet200

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 |
| CQG-v3 no-entropy regis1 | 0.4022 | 0.6835 | 0.3272 | 0.4425 | 0.5453 | 0.8189 |
| CQG-v3D base-soft-quota regis1（原因18 probe） | 0.4083 | 0.6665 | 0.3394 | 0.4498 | 0.5572 | 0.8085 |
| CQG-v3D base-soft-quota regis1（原因19 bs12 full5口径） | 0.4009 | 0.6762 | 0.3275 | 0.4412 | 0.5413 | 0.8157 |
| CQG-v3E teacher-agreement regis1 | 0.3962 | 0.6761 | 0.3215 | 0.4358 | 0.5527 | 0.8081 |

差值，单位为百分点：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| v3E - no-entropy regis1 | -0.60 | -0.74 | -0.57 | -0.67 | +0.74 | -1.08 |
| v3E - v3D bs12 regis1 | -0.47 | -0.01 | -0.60 | -0.54 | +1.14 | -0.76 |
| v3E - baseline avg | +0.31 | -0.29 | +0.46 | +0.38 | +0.42 | -0.44 |

ScanNet200 的 v3E 仍然略高于 baseline 平均，但已经低于 no-entropy regis1，也低于 v3D bs12 regis1。它没有提供扩 5-regis 的理由。

### 2.2 ScanNet++

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline regis1 | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 |
| CQG-v3 no-entropy regis1 | 0.3770 | 0.6146 | 0.2186 | 0.3225 | 0.5097 | 0.8063 |
| CQG-v3D base-soft-quota regis1（原因18 probe） | 0.3852 | 0.6016 | 0.2409 | 0.3441 | 0.5229 | 0.8142 |
| CQG-v3D base-soft-quota regis1（原因19 bs12 full5口径） | 0.3569 | 0.5750 | 0.2115 | 0.3092 | 0.4699 | 0.7994 |
| CQG-v3E teacher-agreement regis1 | 0.3543 | 0.5748 | 0.2072 | 0.3046 | 0.4495 | 0.8088 |

差值，单位为百分点：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| v3E - baseline regis1 | -2.34 | -4.43 | -0.95 | -1.65 | -2.54 | -1.98 |
| v3E - no-entropy regis1 | -2.27 | -3.98 | -1.14 | -1.79 | -6.02 | +0.25 |
| v3E - v3D bs12 regis1 | -0.26 | -0.02 | -0.43 | -0.46 | -2.04 | +0.94 |

ScanNet++ 的 v3E 结论更明确：它没有修复 v3D 的 Base 问题，也进一步压低了 Novel/HM。allAcc 看起来略高于 no-entropy 和 v3D bs12 regis1，但这是以 mIoU/Base/Novel/HM 全面下降为代价，不是可取方向。

## 3. 关键统计怎么解释

本轮两个 probe 的最后 Train result：

| 数据集 | candidate_size | on_baseline_ignore | candidate_reject | base_reject | teacher_removed | teacher_empty | partial_weight_mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | 0.0044 | 0.0152 | 0.9051 | 0.2209 | 0.2757 | 0.0187 | 0.8765 |
| ScanNet++ | 0.0165 | 0.0365 | 0.9181 | 0.4730 | 0.1745 | 0.0067 | 0.8147 |

这组统计说明了三件事。

第一，candidate 本来就很少。ScanNet200 平均 candidate_size 只有 0.0044，ScanNet++ 也只有 0.0165。即使只看 baseline_ignore 区域，也分别只有 0.0152 和 0.0365。这样的候选池不是“需要继续过滤的大池子”，而是“很薄的一层弱新增监督”。

第二，v3E 的拒绝比例过高。两个数据集的 `rcpl_cqg_candidate_reject_ratio` 都超过 0.90，这意味着大部分本来可进入 RCPL 的点都被门控挡掉了。与其说 teacher-agreement 提高了质量，不如说它把新增监督覆盖降到了接近不可用。

第三，teacher agreement 在当前实现里不是独立 teacher cache。它使用同一轮模型的 `seg_scores` 作为点级证据，本质仍是 point-level logit agreement。它缺少原因分析19里真正想要的 region/superpoint consistency 或离线 teacher cache，所以不能解决“成片误删/误放”的结构性问题。

## 4. 为什么 v3E 不扩 full5

v3E 没有通过 probe 阶段验收：

- ScanNet200：低于 no-entropy regis1，也低于 v3D bs12 regis1；
- ScanNet++：明显低于 baseline/no-entropy/v3D probe；
- 两个数据集的 candidate reject 都超过 0.90；
- teacher-agreement 没有带来 Base/Novel 的共同改善；
- 机制仍停留在 point-level，不是原因分析19要求的真正 region/teacher 外部证据。

因此继续跑 v3E full5 只会验证一个已经暴露问题的方向，成本不划算。

## 5. 下一步：CQG-v3F base-evidence-soft-keep full5

下一步挂起的实验是：

```text
CQG-v3F base-evidence-soft-keep full5
ScanNet200 regis1-5
ScanNet++  regis1-5
batch_size = 12
旧初始化恢复方式不变
```

v3F 的设计原则：

```text
保留 no-entropy 主体；
保留 base-conflict 检测；
base-conflict 不硬删 candidate，只降低 partial loss 权重；
不做 confidence/margin 硬过滤；
不做 max candidate count；
不做 class quota；
不做 teacher-agreement point-level 再筛选；
两个数据集使用同一套参数。
```

它要回答的问题非常具体：

```text
如果不再额外删除 candidate，只对 base-conflict partial loss 做 soft downweight，
是否可以保留 no-entropy 的稳定性，同时缓解 base-like 区域被 novel candidate 侵蚀的问题？
```

验收口径：

- ScanNet200：优先看是否接近或超过 no-entropy full5 avg `0.4049 / 0.6878 / 0.3294 / 0.4455`；
- ScanNet++：优先看是否超过 no-entropy full5 avg `0.3729 / 0.6085 / 0.2158 / 0.3184`，同时 allAcc 不应继续明显低于 `0.8029`；
- 如果 v3F 仍然掉点，说明 base-conflict soft weight 本身也不足以提供净收益，下一步就不应继续 CQG 点级 gate，而要真正实现 region/superpoint consistency 或离线 teacher cache。

## 6. 当前阶段的路线判断

1. no-entropy 仍是 ScanNet200 当前最稳的完整线。
2. v3D 证明 quota 有一定价值，但 full5 没有超过 no-entropy，且 ScanNet++ 仍伤 Base。
3. v3E 证明“point-level teacher agreement”不是答案，它只是更复杂的候选删减。
4. v3F 是一个必要的隔离实验：判断是否只保留 base evidence 的 soft keep 就够了。
5. 之后如果还要推进 teacher/region，必须是真正的 region/superpoint 或离线 teacher cache，而不是当前模型 logits 的即时再筛选。

## 7. 数据来源

v3E probe：

- `gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_teacher_agreement_regis1_full5_legacyinit_bs12_20260515_v3e_attempt01_bs12_chunk32768/train.log`
- `gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_teacher_agreement_regis1_full5_legacyinit_bs12_20260515_v3e_attempt01_bs12_chunk32768/train.log`
- `gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_teacher_agreement_regis1_full5_legacyinit_bs12_20260515_v3e/supervisor_state.json`
- `gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_teacher_agreement_regis1_full5_legacyinit_bs12_20260515_v3e/supervisor_state.json`

v3F 配置与启动：

- `gfs-vl-rcpl-incremental-exp/configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_soft_keep.py`
- `gfs-vl-rcpl-incremental-exp/configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_soft_keep.py`
- `scripts/run_cqg_v3_base_soft_keep_full5_chain.py`
