# 原因分析32：CQG-v3L lightboost 失败分析与 v3M wide-singleton 计划

生成时间：2026-05-18

追加修订：2026-05-18。原第 5-6 节记录的是当时从 v3L 走向 v3M 的历史计划；在 v3M、v3J full5-regis1 当前阶段结果之后，本文追加第 7-10 节作为新的执行口径。新的口径为：保留当前正在跑的 v3J regis1，停止原 full5 的 regis2-5，把后续算力改为九种方法的 regis1 批量 probe。

本文承接：

- `原因分析31（CQG-v3K-bs12-regis1总结与v3L轻量boost计划）.md`
- `原因分析30（CQG-v3J复跑确认与Novel-HM优先路线）.md`
- `原因分析29（CQG-v3J-bs12-regis1总结与复跑确认计划）.md`

本文只讨论已经完成的 `CQG-v3L base-singleton-boost110` 双数据集 regis1 结果，并据此规划下一轮 `CQG-v3M wide-singleton-guard`。判断口径继续固定：

```text
官方 baseline 使用论文原文 GFS-VL (ours)；
batch size 固定 12；
rcpl_similarity_chunk_size 固定 32768；
不因显存或速度问题修改 bs/chunk；
当前阶段只做 regis1 probe，不直接 full5；
目标优先级是 Novel / HM，允许 Base trade-off，但 HM 不能掉回官方 baseline 以下。
```

## 1. 实验口径

本轮 v3L 是正式官方口径：

| 数据集 | exp | 状态 | bs | chunk | regis | OOM/fallback | 结束时间 |
|---|---|---:|---:|---:|---:|---|---|
| ScanNet200 | `scannet200_k5_rcpl_cqg_v3_base_singleton_boost110_regis1_bs12_chunk32768_20260518_v3l_lightboost110` | success | 12 | 32768 | regis1 | 无 | 2026-05-18 10:42:25 |
| ScanNet++ | `scannetpp_k5_rcpl_cqg_v3_base_singleton_boost110_regis1_bs12_chunk32768_20260518_v3l_lightboost110` | success | 12 | 32768 | regis1 | 无 | 2026-05-18 10:30:20 |

v3L 机制：

```text
_base_ = v3J base-singleton-guard
rcpl_cqg_base_reject_mode = "soft_weight"
rcpl_cqg_base_conflict_partial_weight = 1.10
confidence / margin gate = 关闭
candidate-count gate = 关闭
quota = 关闭
teacher agreement = 关闭
region = 关闭
```

也就是说：v3L 保留 v3J 的 singleton hard-label 阻断，同时把 v3K 的 partial boost 从 1.25 收缩到 1.10。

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
| v3J 复跑 regis1 | 0.3988 | 0.6733 | 0.3256 | 0.4389 | 0.5441 | 0.8138 | singleton guard |
| v3K regis1 | 0.4047 | 0.6816 | 0.3308 | 0.4455 | 0.5495 | 0.8202 | partial boost 1.25 |
| v3L regis1 | 0.3975 | 0.6698 | 0.3249 | 0.4375 | 0.5427 | 0.8102 | 本轮完成，partial boost 1.10 |

v3L 相对官方 baseline：

```text
mIoU  +0.52pp
Base  -0.59pp
Novel +0.82pp
HM    +0.63pp
```

v3L 相对 v3J 复跑：

```text
mIoU  -0.13pp
Base  -0.35pp
Novel -0.07pp
HM    -0.14pp
```

v3L 相对 v3K：

```text
mIoU  -0.72pp
Base  -1.18pp
Novel -0.59pp
HM    -0.80pp
```

ScanNet200 的结果是弱正向但不优于 v3J。它仍高于官方 baseline 的 mIoU/Novel/HM，但已经失去 v3K 的强增益，也略低于 v3J 复跑。因此 v3L 不能被视为有效改进。

### 2.2 ScanNet++

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| 官方 baseline paper | 0.3702 | 0.6005 | 0.2166 | 0.3182 | - | - | 论文主基线 |
| P0 logging-only regis1 | 0.3713 | 0.5939 | 0.2230 | 0.3242 | 0.5053 | 0.7960 | no-entropy 行为 + CQG 统计 |
| v3J 复跑 regis1 | 0.3848 | 0.6200 | 0.2280 | 0.3334 | 0.5024 | 0.8158 | singleton guard |
| v3K regis1 | 0.3666 | 0.6271 | 0.1929 | 0.2950 | 0.4857 | 0.8062 | partial boost 1.25 |
| v3L regis1 | 0.3640 | 0.6131 | 0.1980 | 0.2993 | 0.4736 | 0.8207 | 本轮完成，partial boost 1.10 |

v3L 相对官方 baseline：

```text
mIoU  -0.62pp
Base  +1.26pp
Novel -1.86pp
HM    -1.89pp
```

v3L 相对 v3J 复跑：

```text
mIoU  -2.08pp
Base  -0.69pp
Novel -3.00pp
HM    -3.41pp
```

v3L 相对 v3K：

```text
mIoU  -0.26pp
Base  -1.40pp
Novel +0.51pp
HM    +0.43pp
```

ScanNet++ 的结果仍是明确失败。1.10 比 1.25 略微缓解 Novel/HM 下跌，但远没有回到官方 baseline，更不用说 v3J/P0。因此问题不是“v3K 的 boost 太大一点”，而是 base-conflict partial boost 这类机制本身不够通用。

## 3. 关键训练统计

| 数据集/方法 | candidate_size | on_baseline_ignore | baseline_ignore | added_singleton | added_partial | partial_to_hard | base_conflict | singleton_blocked | partial_weight_mean | partial_loss_scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 v3J 复跑 | 0.3207 | 1.1100 | 0.2954 | 0.0079 | 0.0165 | 0.0067 | 0.2297 | 0.0006 | 1.0000 | - |
| ScanNet200 v3K | 0.3207 | 1.0863 | 0.3002 | 0.0079 | 0.0160 | 0.0067 | 0.2357 | 0.0007 | 1.0476 | 0.0067 |
| ScanNet200 v3L | 0.3183 | 1.1106 | 0.2957 | 0.0075 | 0.0164 | 0.0066 | 0.2385 | 0.0009 | 1.0193 | 0.0066 |
| ScanNet++ v3J 复跑 | 0.8239 | 1.9165 | 0.4384 | 0.0244 | 0.0677 | 0.0520 | 0.4022 | 0.0038 | 1.0000 | - |
| ScanNet++ v3K | 0.9268 | 1.9891 | 0.4732 | 0.0200 | 0.0481 | 0.0427 | 0.4724 | 0.0021 | 1.0898 | 1.0000 |
| ScanNet++ v3L | 0.9835 | 2.2001 | 0.4583 | 0.0201 | 0.0541 | 0.0444 | 0.4897 | 0.0021 | 1.0431 | 1.0000 |

这张表说明三件事。

第一，v3L 在 ScanNet200 上几乎没有改变有效训练强度。`partial_weight_mean=1.0193`，再乘上 `partial_loss_scale≈0.0066`，真实影响极小。它低于 v3K，说明 v3K 在 200 上的强结果很可能来自一次有利的训练随机性与较弱 boost 的共同作用，而不是一个稳健可复用的机制。

第二，v3L 在 ScanNet++ 上仍然是强干预。虽然 `partial_weight_mean` 从 v3K 的 1.0898 降到 1.0431，但 `partial_loss_scale=1.0000`，这意味着它仍直接作用在主损失上。ScanNet++ 的 candidate pool 很密，`on_baseline_ignore=2.2001`，base-conflict 区域混有大量不确定 partial；即使 1.10 也会放大含噪弱监督。

第三，v3L 的 `singleton_blocked` 并没有提高。ScanNet++ 仍只有 0.0021，低于 v3J 复跑的 0.0038。这说明 v3L 的主要变化不是更好地控制 hard singleton 风险，而是在 partial loss 上继续做扰动。结果也证明这条扰动不是当前最稳方向。

## 4. 系统性原因分析

### 4.1 partial boost 路线应被阶段性停止

v3K 和 v3L 一强一弱地测试了同一个假设：

```text
strong base-conflict partial candidate 是否应该被提高权重？
```

答案现在更偏否定。v3K 在 ScanNet200 上很强，但 ScanNet++ 明显失败；v3L 降低强度后，ScanNet++ 仍失败，ScanNet200 也不再优于 v3J。也就是说，这不是一个简单调强度能解决的问题。

原因在于 strong base-conflict partial 本身不是纯净 Novel 信号。它是一个混合池：

```text
1. 真 base 点，被 novel candidate 误覆盖；
2. base / novel 边界点，teacher 和 RCPL 都不稳定；
3. 真 novel 难例，teacher 被 base prior 吸住；
4. 多候选 partial 点，candidate 集合里同时有对和错。
```

boost 会同时放大 2/3/4，也会放大 1 的错误监督。ScanNet++ 的候选更密，混合池更大，所以失败更明显。

### 4.2 v3J 的核心仍然成立：只动 hard singleton，不动 partial

v3J 的成功点不是“利用 base-conflict 增强 Novel”，而是更朴素：

```text
只阻断 strong base-conflict 下最尖锐的 singleton hard label；
partial candidate 保持原权重；
candidate set 不做大规模过滤；
不把 base-conflict 当作 partial loss 调参信号。
```

v3K/v3L 连续失败反过来加强了这个判断。partial supervision 是当前 Novel/HM 的主来源，尤其在 ScanNet++ 上更是如此。它可以被保护，但不适合被 base-conflict 信号粗暴加权。

### 4.3 下一步不应回到 region / teacher / quota，也不应 full5

目前已经有几类失败经验：

```text
teacher agreement / quota：容易过筛或引入强数据集依赖；
region 路线：成本高，且此前没有形成稳定正向；
partial downweight：v3I 已证明会压坏 Novel/HM；
partial boost：v3K/v3L 已证明不通用。
```

所以下一步不应该继续扩展复杂机制，也不应该直接 full5。最稳的推进方式是沿着 v3J 的唯一有效变量继续做最小实验：只改变 singleton hard-label 阻断的覆盖范围。

## 5. 下一步行动：v3M wide-singleton-guard

v3M 的目标不是增强 partial，而是回答一个更干净的问题：

```text
如果只把 v3J 的 singleton hard-label 阻断稍微放宽，能否减少更多错误 hard label，同时保留 partial 监督？
```

v3M 定义：

```text
_base_ = v3J base-singleton-guard
rcpl_cqg_base_reject_mode = "singleton_block"
rcpl_cqg_base_conflict_partial_weight = 1.00
rcpl_cqg_base_reject_prob = 0.50
rcpl_cqg_base_reject_margin = 0.05
rcpl_cqg_base_reject_require_top1 = True
confidence / margin gate = 关闭
candidate-count gate = 关闭
quota = 关闭
teacher agreement = 关闭
region = 关闭
```

相对 v3J 的唯一实质变化：

```text
base_conflict 判定从 prob>=0.55 且 margin>=0.10
放宽到 prob>=0.50 且 margin>=0.05
```

它仍然不删除 candidate，不压 partial，不 boost partial。这样如果结果变好，归因就比较清楚：收益来自更宽的 risky singleton hard-label 阻断，而不是 partial loss 调权。

新增配置：

```text
gfs-vl-rcpl-incremental-exp/configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard_wide.py
gfs-vl-rcpl-incremental-exp/configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard_wide.py
```

计划挂起：

| 数据集 | config | exp | GPU | 口径 |
|---|---|---|---:|---|
| ScanNet200 | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard_wide` | `scannet200_k5_rcpl_cqg_v3_base_singleton_guard_wide_regis1_bs12_chunk32768_20260518_v3m_wideguard` | 0 | bs12/chunk32768/regis1 |
| ScanNet++ | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard_wide` | `scannetpp_k5_rcpl_cqg_v3_base_singleton_guard_wide_regis1_bs12_chunk32768_20260518_v3m_wideguard` | 5 | bs12/chunk32768/regis1 |

验收标准：

```text
强通过：
双数据集 HM 都高于官方 baseline，且至少一个数据集高于 v3J 复跑。

弱通过：
双数据集 HM 都高于官方 baseline，但不超过 v3J 复跑。

失败：
任一数据集 HM 低于官方 baseline，或 ScanNet++ Novel 继续低于官方 baseline。
```

后续决策：

```text
若 v3M 强通过：做 regis1 复跑确认；
若 v3M 弱通过：v3J/v3M 二选一，以复跑稳定性决定；
若 v3M 失败：停止线上 CQG 调参，回到 v3J 作为当前候选，并优先准备 v3J 的 full5 或复跑统计。
```

## 6. 执行记录

已于 2026-05-18 10:55:56 按上述计划 detached 挂起：

```text
chain_state:
exp_chains/cqg_v3_base_singleton_guard_wide_20260518_v3m_wideguard/chain_state.json

launcher PID: 4173503
ScanNet200 auto_resume PID: 4173504
ScanNet++ auto_resume PID: 4173505

当前已确认进入真实 train 进程：
ScanNet200 tools/train.py PID: 4173560
ScanNet++ tools/train.py PID: 4173558

运行口径：
bs=12
chunk=32768
regis_train_list=[regis1]
GPU0: ScanNet200
GPU5: ScanNet++
```

## 7. 追加复盘：为什么有的指标高，有的指标低

从 v3J、v3K、v3L、v3M 这一组结果看，指标高低不是随机孤立事件，而是由“干预对象是否足够窄”和“partial 信号是否被错误放大/削弱”共同决定。

### 7.1 高指标来自窄干预，而不是大范围过滤

v3J 两次 regis1 都能高于论文官方 baseline 的关键，不是它过滤了很多点，而是它只处理 strong base-conflict 下最尖锐的 singleton hard label：

```text
只阻断高风险 singleton hard label；
不删除 candidate set；
不压 partial；
不 boost partial；
不引入 region/teacher/quota 的额外数据集依赖。
```

这类 hard singleton 的错误梯度最硬，一旦确认错类，会对 Novel/HM 产生明显伤害；但它的覆盖面又很小，所以阻断后不至于大量丢失弱监督。v3J 的高分本质上来自“少量高风险 hard label 的精确刹车”。

### 7.2 低指标来自把混合池当成纯 Novel 信号

v3K/v3L 的 partial boost 和 v3M 的宽阈值都在尝试扩大 v3J 的作用范围，但扩大后进入的是一个混合池：

```text
1. 真实 novel 难例；
2. base/novel 边界点；
3. teacher 或 baseline top1 不稳定点；
4. 多候选 partial 点；
5. 被 novel candidate 误覆盖的真实 base 点。
```

当这个混合池被 boost、downweight 或更宽泛地标记为 conflict 后，ScanNet200 可能因为 partial_loss_scale 很小而只表现为温和扰动，甚至偶尔给出高分；ScanNet++ 的 candidate 更密、partial loss 作用更直接，于是同样机制会明显压坏 Novel/HM。这解释了为什么 v3K 在 ScanNet200 很高，但 ScanNet++ 明确失败；v3L 减弱 boost 后仍救不回来；v3M 不调 partial 权重也会因为阈值放宽而损失有用弱监督。

### 7.3 当前不能再把单个高点当成强结论

现在能形成的强结论只有三条：

```text
1. v3J 类窄 singleton guard 是有效候选；
2. partial boost/downweight 的方向有信号，但不稳定，不能直接 full5；
3. 宽阈值、强 region、teacher/quota 这类大范围规则容易把有用 partial 一起伤掉。
```

因此后续不再用一个方法直接接 full5，而是把剩余算力改成同一口径下的 regis1 横向 probe。只有双数据集 regis1 都过，才考虑 full5。

## 8. 九种方法设计

统一口径：

```text
数据集：ScanNet200 + ScanNet++
regis：只跑 regis1
batch_size：12
rcpl_similarity_chunk_size：32768
epoch/eval_epoch：20/20
OOM：不降 bs，不改 chunk，只按相同官方口径等待重试
初始化：继续使用原因18口径的旧初始化 regis1 权重
```

九种方法如下。其中 M01 是当前正在跑的 v3J regis1，不重新启动；M02-M09 挂到 M01 后面排队执行。

| 编号 | 方法 | 配置 | 目的 |
|---|---|---|---|
| M01 | v3J current base-singleton-guard | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard` | 当前正在跑的窄 singleton guard，作为本轮 sweep 的第一种方法 |
| M02 | v3M wide singleton | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard_wide` | 复核“放宽 singleton 阈值是否必然伤害 ++” |
| M03 | v3N strict singleton | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3n_strict_singleton` | 测试 v3J 是否应更窄，只拦更高纯度 conflict |
| M04 | v3N prob50-margin10 singleton | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3n_prob50_margin10_singleton` | 只放宽 probability，不放宽 margin，拆解 v3M 失败来源 |
| M05 | v3N tiny partial boost 1.03 | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3n_tiny_boost103` | 验证低于 1.10 的极轻 boost 是否还能保留 200 的高分信号 |
| M06 | v3N mild partial downweight 0.90 | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3n_tiny_downweight090` | 区分 v3I 的失败是 downweight 本身错误，还是 0.50 过强 |
| M07 | v3N confidence floor | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3n_conf_floor` | 只去掉最低置信候选，避免大范围伤 partial |
| M08 | v3N candidate cap3 | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3n_candidate_cap3` | 检查大 candidate set 是否是噪声主要来源 |
| M09 | v3N light region prior | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3n_region_prior_light` | 保留 region 只做弱先验，不做 downweight/block |

这九种方法不是九个数据集定制方案，而是围绕同一个问题的变量拆解：

```text
singleton 阈值到底要窄还是宽；
partial 是完全不动，还是只能极轻微调；
噪声主要来自低 confidence，还是来自过大的 candidate set；
region 信息是否只能作为弱 prior，而不能作为训练期强 gate。
```

## 9. 执行策略调整

原 full5 的 regis2-5 不再继续。当前正在跑的 M01/v3J regis1 保留到自然结束，因为它本身就是九方法之一；原 full5 launcher 已停止，避免 regis1 结束后继续进入 regis2-5。

新增队列脚本：

```text
scripts/run_cqg_v3n_method_sweep_regis1_chain.py
```

当前执行记录：

```text
chain_state:
exp_chains/cqg_v3n_method_sweep_regis1_20260518_v3n_method_sweep_after_current_v3j/chain_state.json

detached launcher PID:
142190

当前状态：
waiting_for_current_m01
```

队列行为：

```text
1. 等待当前 ScanNet200/ScanNet++ 两条 v3J regis1 supervisor 均为 success；
2. 然后按 M02 -> M09 顺序执行；
3. 每个方法同时启动 ScanNet200/GPU0 与 ScanNet++/GPU5；
4. 一个方法的两个数据集都结束后，才启动下一个方法；
5. 任一方法出现非 success，队列停止，避免继续堆无效实验。
```

## 10. 验收标准

本轮不直接追 full5，先看 regis1 横向排序。

强通过：

```text
双数据集 HM 都高于论文官方 baseline；
Novel 至少不低于官方 baseline；
至少一个数据集 HM 高于 v3J 复跑或当前 M01。
```

弱通过：

```text
双数据集 HM 都高于论文官方 baseline；
但没有明显超过 v3J，只能作为备选机制。
```

失败：

```text
任一数据集 HM 低于论文官方 baseline；
或 ScanNet++ Novel 明显低于 baseline；
或收益只出现在 ScanNet200、ScanNet++ 继续掉点。
```

后续决策：

```text
若 M03/M04 优于 M01：说明 singleton guard 的有效区间还可微调；
若 M05/M06 过线：说明 partial 只能极轻干预，不能用 v3K/v3L 强度；
若 M07/M08 过线：下一阶段转向 candidate-quality filter；
若 M09 过线：region 只能保留为弱 prior；
若全部低于 M01：收束到 v3J，不再扩线上 CQG gate。
```
