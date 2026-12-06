# 原因分析31：CQG-v3K bs12 regis1 总结与 v3L 轻量 boost 计划

生成时间：2026-05-18

本文承接：

- `原因分析30（CQG-v3J复跑确认与Novel-HM优先路线）.md`
- `原因分析29（CQG-v3J-bs12-regis1总结与复跑确认计划）.md`
- `行动路线3（候选质量主线与下一阶段执行计划）.md`

本文只讨论已经完成的 `CQG-v3K base-singleton-boost` 双数据集 regis1 结果，并据此规划下一轮 `CQG-v3L base-singleton-boost110`。判断口径继续保持：

```text
官方 baseline 统一使用论文原文 GFS-VL (ours)；
batch size 固定 12；
rcpl_similarity_chunk_size 固定 32768；
不因显存或速度问题修改 bs/chunk；
当前阶段先做 regis1 probe，不直接 full5；
主目标是 Novel / HM，允许 Base 适度 trade-off，但 HM 不能掉回官方 baseline 以下。
```

## 1. 实验口径

本轮 v3K 是正式官方口径：

| 数据集 | exp | 状态 | bs | chunk | regis | OOM/fallback | 结束时间 |
|---|---|---:|---:|---:|---:|---|---|
| ScanNet200 | `scannet200_k5_rcpl_cqg_v3_base_singleton_boost_regis1_bs12_chunk32768_20260518_v3k_hmboost` | success | 12 | 32768 | regis1 | 无 | 2026-05-18 09:23:41 |
| ScanNet++ | `scannetpp_k5_rcpl_cqg_v3_base_singleton_boost_regis1_bs12_chunk32768_20260518_v3k_hmboost` | success | 12 | 32768 | regis1 | 无 | 2026-05-18 09:12:33 |

v3K 机制：

```text
_base_ = v3J base-singleton-guard
rcpl_cqg_base_reject_enable = True
rcpl_cqg_base_reject_mode = "soft_weight"
rcpl_cqg_base_conflict_partial_weight = 1.25
confidence / margin gate = 关闭
candidate-count gate = 关闭
quota = 关闭
teacher agreement = 关闭
region = 关闭
```

含义是：继续阻断 strong base-conflict singleton hard label，同时把 strong base-conflict partial candidate 的 loss 权重从 1.00 提到 1.25。

官方 baseline：

| 数据集 | mIoU | Base | Novel | HM | 来源 |
|---|---:|---:|---:|---:|---|
| ScanNet200 | 0.3923 | 0.6757 | 0.3167 | 0.4312 | `GFS_VL_PAPER_RESULTS.md` |
| ScanNet++ | 0.3702 | 0.6005 | 0.2166 | 0.3182 | `GFS_VL_PAPER_RESULTS.md` |

## 2. 结果汇总

### 2.1 ScanNet200

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| 官方 baseline paper | 0.3923 | 0.6757 | 0.3167 | 0.4312 | - | - | 论文主基线 |
| P0 logging-only regis1 | 0.3984 | 0.6750 | 0.3247 | 0.4384 | 0.5459 | 0.8167 | no-entropy 行为 + CQG 统计 |
| v3J 首跑 regis1 | 0.4002 | 0.6627 | 0.3303 | 0.4408 | 0.5445 | 0.8139 | singleton guard |
| v3J 复跑 regis1 | 0.3988 | 0.6733 | 0.3256 | 0.4389 | 0.5441 | 0.8138 | singleton guard rerun |
| v3K regis1 | 0.4047 | 0.6816 | 0.3308 | 0.4455 | 0.5495 | 0.8202 | 本轮完成 |

v3K 相对官方 baseline：

```text
mIoU  +1.24pp
Base  +0.59pp
Novel +1.41pp
HM    +1.43pp
```

v3K 相对 v3J 复跑：

```text
mIoU  +0.59pp
Base  +0.83pp
Novel +0.52pp
HM    +0.66pp
```

ScanNet200 是强正向结果。它不仅满足“牺牲 Base 换 HM”的宽松口径，而且四项主指标全部高于官方 baseline，且全面高于 v3J 复跑。

### 2.2 ScanNet++

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| 官方 baseline paper | 0.3702 | 0.6005 | 0.2166 | 0.3182 | - | - | 论文主基线 |
| P0 logging-only regis1 | 0.3713 | 0.5939 | 0.2230 | 0.3242 | 0.5053 | 0.7960 | no-entropy 行为 + CQG 统计 |
| v3J 首跑 regis1 | 0.3766 | 0.6118 | 0.2198 | 0.3234 | 0.4849 | 0.8047 | singleton guard |
| v3J 复跑 regis1 | 0.3848 | 0.6200 | 0.2280 | 0.3334 | 0.5024 | 0.8158 | singleton guard rerun |
| v3K regis1 | 0.3666 | 0.6271 | 0.1929 | 0.2950 | 0.4857 | 0.8062 | 本轮完成 |

v3K 相对官方 baseline：

```text
mIoU  -0.36pp
Base  +2.66pp
Novel -2.37pp
HM    -2.32pp
```

v3K 相对 v3J 复跑：

```text
mIoU  -1.82pp
Base  +0.71pp
Novel -3.51pp
HM    -3.84pp
```

ScanNet++ 是明确失败结果。它不是我们允许的“Base 小降、Novel/HM 上涨”trade-off，而是 Base 上涨、Novel/HM 明显下跌。HM 已经掉到官方 baseline 以下，因此 v3K 不能作为通用路线进入 full5。

## 3. 关键训练统计

| 数据集/方法 | candidate_size | on_baseline_ignore | baseline_ignore | added_singleton | added_partial | partial_to_hard | base_conflict | singleton_blocked | partial_weight_mean | partial_loss_scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 v3J 复跑 | 0.3207 | 1.1100 | 0.2954 | 0.0079 | 0.0165 | 0.0067 | 0.2297 | 0.0006 | 1.0000 | - |
| ScanNet200 v3K | 0.3207 | 1.0863 | 0.3002 | 0.0079 | 0.0160 | 0.0067 | 0.2357 | 0.0007 | 1.0476 | 0.0067 |
| ScanNet++ v3J 复跑 | 0.8239 | 1.9165 | 0.4384 | 0.0244 | 0.0677 | 0.0520 | 0.4022 | 0.0038 | 1.0000 | - |
| ScanNet++ v3K | 0.9268 | 1.9891 | 0.4732 | 0.0200 | 0.0481 | 0.0427 | 0.4724 | 0.0021 | 1.0898 | 1.0000 |

最关键的现象是：

```text
ScanNet200：partial_weight_mean 只从 1.0000 到 1.0476，且 partial_loss_scale≈0.0067；
ScanNet++：partial_weight_mean 到 1.0898，且 partial_loss_scale=1.0000。
```

因此同样的 `rcpl_cqg_base_conflict_partial_weight=1.25`，在两个数据集上的真实训练强度完全不同。ScanNet200 上它被极小的 partial loss scale 稀释，表现为温和正则；ScanNet++ 上它是直接作用在主 loss 里的强干预。

## 4. 系统性原因分析

### 4.1 v3K 证明“partial boost 有潜力”，但也证明“强度不能无脑放大”

ScanNet200 的 v3K 很有价值。它说明 v3J 不是最终上限：在保留 singleton hard-label 风险控制的基础上，适度提高 base-conflict partial 的权重，确实可能进一步提升 Novel/HM。

但 ScanNet++ 的结果同样重要。它说明 strong base-conflict partial 并不能被直接等价为“可信 Novel 信号”。在候选更密、baseline_ignore 更高、base_conflict 更高的数据集上，这一池子里混有大量边界点、基类先验点和不确定 novel 点。把它整体乘 1.25，会把噪声 partial 也一起放大。

### 4.2 ScanNet++ 的失败不是 Base trade-off，而是 Novel 学习被稀释

如果 v3K 是合理的 Novel/HM-first trade-off，我们应该看到：

```text
Base 小降或持平；
Novel 上涨；
HM 上涨。
```

但 ScanNet++ 实际是：

```text
Base +2.66pp；
Novel -2.37pp；
HM -2.32pp。
```

这更像是 ambiguous partial loss 被加重后，模型没有学到更好的 novel 边界，反而强化了 base-friendly 的保守解。v3K 的 boost 对 ScanNet++ 来说不是“释放 Novel”，而是在高密度候选池中加重了不够干净的弱监督。

### 4.3 两个数据集不应分叉路线，但下一步必须收缩强度

这轮结果容易诱惑我们给 ScanNet200 继续 v3K、给 ScanNet++ 回退 v3J。但这会降低方法通用性，也容易变成对数据集调参。更合理的判断是：

```text
v3K 方向可能对 HM 有用；
1.25 对 ScanNet++ 过强；
下一步应在同一机制下收缩强度，而不是拆成两个数据集专属路线。
```

因此下一步不做 full5，不做数据集特化，而是用同一配置验证：

```text
v3L = v3J singleton guard + base-conflict partial weight 1.10
```

### 4.4 为什么不是直接回退 v3J

v3J 已经是当前稳定候选，但 v3K 在 ScanNet200 上给出了目前最强的 200 regis1：

```text
ScanNet200 v3K HM = 0.4455
官方 baseline HM = 0.4312
v3J 复跑 HM = 0.4389
```

如果直接回退 v3J，我们会丢掉一个可能真实存在的 HM 提升方向。更好的做法是先验证“强度是否过大”。如果 1.10 能保住 ScanNet200 的部分收益，同时不再压坏 ScanNet++，说明 partial boost 可以保留为轻量调节项；如果 1.10 仍压坏 ++，则应把 partial boost 判为不通用，回到 v3J。

## 5. 下一步行动：v3L light boost 1.10

下一轮实验定义：

```text
_base_ = v3J base-singleton-guard
rcpl_cqg_base_reject_mode = "soft_weight"
rcpl_cqg_base_conflict_partial_weight = 1.10
bs = 12
chunk = 32768
regis_train_list = [regis1]
epoch = 20
eval_epoch = 20
num_worker = 8
不改 bs
不改 chunk
不做 auto speedup
不做 epoch rebatch
```

新增配置：

```text
gfs-vl-rcpl-incremental-exp/configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_boost110.py
gfs-vl-rcpl-incremental-exp/configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_boost110.py
```

计划挂起：

| 数据集 | config | exp | GPU | 口径 |
|---|---|---|---:|---|
| ScanNet200 | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_boost110` | `scannet200_k5_rcpl_cqg_v3_base_singleton_boost110_regis1_bs12_chunk32768_20260518_v3l_lightboost110` | 0 | bs12/chunk32768/regis1 |
| ScanNet++ | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_boost110` | `scannetpp_k5_rcpl_cqg_v3_base_singleton_boost110_regis1_bs12_chunk32768_20260518_v3l_lightboost110` | 5 | bs12/chunk32768/regis1 |

验收标准：

```text
强通过：
ScanNet200 HM 接近或高于 v3K，ScanNet++ HM 回到 v3J/P0/官方 baseline 以上。

弱通过：
ScanNet200 仍高于 v3J 复跑，ScanNet++ 至少不低于官方 baseline。

失败：
ScanNet++ Novel/HM 继续低于官方 baseline，或两个数据集都退回 v3J 以下。
这种情况说明 base-conflict partial boost 不具备通用性，应回退 v3J。
```

后续决策：

```text
若 v3L 强通过：做一次 regis1 复跑确认，再考虑 full5；
若 v3L 弱通过：继续 1.05 或 1.10 复跑，确认是否只是强度边界；
若 v3L 失败：停止 partial boost 路线，v3J 作为当前 CQG 正式候选。
```

## 6. 执行记录

已于 2026-05-18 09:30:15 按上述计划 detached 挂起：

```text
chain_state:
exp_chains/cqg_v3_base_singleton_boost110_20260518_v3l_lightboost110/chain_state.json

launcher PID: 4073987
ScanNet200 auto_resume PID: 4073988
ScanNet++ auto_resume PID: 4073989

当前已确认进入真实 train 进程：
ScanNet200 tools/train.py PID: 4074048
ScanNet++ tools/train.py PID: 4074046

运行口径：
bs=12
chunk=32768
regis_train_list=[regis1]
GPU0: ScanNet200
GPU5: ScanNet++
```
