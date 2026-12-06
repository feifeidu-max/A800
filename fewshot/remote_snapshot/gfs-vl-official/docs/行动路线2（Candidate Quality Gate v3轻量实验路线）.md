# 行动路线2：Candidate Quality Gate v3 单卡 A40 轻量实验路线

生成时间：2026-05-13

本文承接：

- `原因分析12（阶段性总结-Risk-Gated Entropy v2）.md`
- `原因分析13（全网论文调研-Candidate Quality Gate v3）.md`

目标很明确：不要继续围着 `entropy weight / beta / k_max` 做小范围调参，而是验证一个更关键的判断：

```text
当前涨点上限主要卡在 candidate set 质量，而不是 loss 权重。
```

因此下一阶段只围绕 `Candidate Quality Gate v3` 展开。实验必须满足单卡 A40 可承受、复用现有 checkpoint、不从头训练 backbone、不引入大规模 2D/3D foundation pipeline 的约束。

## 1. 当前判断

`Risk-Gated Entropy v2` 已经是目前最稳的一版轻量改造。ScanNet200 5-regis 平均相对 baseline 有正收益：

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 |
| Risk-Gated Entropy v2 5-regis avg | 0.4020 | 0.6780 | 0.3284 | 0.4425 | 0.5561 | 0.8149 |
| v2 - baseline（百分点） | +0.89 | -0.10 | +1.15 | +1.05 | +0.76 | +0.24 |

但 ScanNet++ 上 v2 仍未超过 baseline：

| regis | 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---|---:|---:|---:|---:|---:|---:|
| regis1 | baseline | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 |
| regis1 | v2 | 0.3725 | 0.6178 | 0.2089 | 0.3123 | 0.4808 | 0.8058 |
| regis2 | baseline | 0.3848 | 0.6161 | 0.2306 | 0.3356 | 0.4908 | 0.8273 |
| regis2 | v2 | 0.3748 | 0.5916 | 0.2302 | 0.3315 | 0.5010 | 0.8034 |

这里的关键信号是：

1. ScanNet200 的 Novel/HM 能涨，说明 RCPL + entropy/risk gate 不是无效。
2. ScanNet++ 的 Novel 没有明显赢，Base/allAcc 还掉，说明 candidate 噪声仍在扰动 base/novel 边界。
3. v2 的改动主要发生在 entropy 使用阶段，仍没有真正证明 candidate 本身可靠。

所以 v3 的目标不是“再强一点 entropy”，而是：

```text
在 candidate_mask 进入 singleton / partial / entropy 前，先筛掉高风险、低 margin、过量、base-conflict 的 candidate。
```

## 2. 单卡实验原则

所有实验按以下原则执行：

1. 只用单卡 A40。
2. 复用现有 backbone 和 checkpoint。
3. 不从头训 backbone。
4. 不重训 VLM。
5. 不一开始跑 5-regis full-chain。
6. ScanNet++ 至少用 full 20 epoch 单 regis 判断，不只看 1-3 epoch 趋势。
7. ScanNet200 用 regis1/regis3 做代表性验证，再决定是否扩到 5-regis。
8. 所有训练继续沿用现有 `auto_resume_train.py` 的 OOM 降 batch、chunk fallback、epoch rebatch checkpoint wait 保护。

不建议做的事情：

1. 不继续扫全局 `rcpl_cond_entropy_weight`。
2. 不重新打开 v1 的 `logit_top1_risk`。
3. 不扩大 candidate set。
4. 不优先做 BAR 或 prototype repulsion。
5. 不马上引入完整 OpenMask3D/Open3DIS 式外部 pipeline。

## 3. v3 的最小可落地定义

v3 分成三个层级，不要一次全部做完。

### 3.1 CQG-v3A：Point Gate

这是第一版主实验，只改 `target_calibrate_rcpl()` 内的 candidate 质量控制。

位置：

```text
gfs-vl-rcpl-incremental-exp/pointcept/engines/train.py
target_calibrate_rcpl()
```

插入点：

```text
local_candidate = nonconformity <= q_values[None, :]
...
if rcpl_topk_fallback > 0:
    ...

新增 CQG-v3A gate

candidate_mask[global_idx[:, None], class_ids[None, :]] = local_candidate
```

第一版只使用当前函数里已经有的信号：

| 信号 | 来源 | 用途 |
|---|---|---|
| candidate confidence | `softmax(-nonconformity / temp)` | 过滤低置信候选 |
| top1-top2 margin | `similarities.topk(2)` | 过滤类别区分度不足候选 |
| candidate count | `local_candidate.sum(dim=1)` | 控制过宽 candidate |
| risk class membership | config 中的 risk class ids | 对高风险类使用更严阈值 |
| class quota | batch/scene 内每类选中比例 | 防止 table/chair/cabinet 等类过量进入 loss |
| singleton safety | `candidate_count == 1` | 风险或弱 margin singleton 不转 hard |

注意：`target_calibrate_rcpl()` 里还没有当前训练模型的 `seg_logits`，所以第一版不要假装能用 online model logits 做 base reject。v3A 的 base 保护先通过更严 candidate gate 和 singleton safety 完成。

建议配置：

| 参数 | ScanNet200 建议 | ScanNet++ 建议 |
|---|---:|---:|
| `rcpl_cqg_min_confidence` | 0.60 | 0.65 |
| `rcpl_cqg_risk_min_confidence` | 0.75 | 0.78 |
| `rcpl_cqg_min_margin` | 0.03 | 0.04 |
| `rcpl_cqg_risk_min_margin` | 0.06 | 0.08 |
| `rcpl_cqg_max_candidate_count` | 3 | 2 |
| `rcpl_cqg_risk_max_candidate_count` | 2 | 2 |
| `rcpl_cqg_disable_risk_singleton_hard` | True | True |
| `rcpl_cqg_class_quota_factor` | 3.0 | 2.0 |

预期行为：

```text
低置信 candidate：丢掉
margin 太小 candidate：丢掉
risk 类 candidate：阈值更高
candidate_count 太宽：只保留 top-k 或 ignore
某类在 batch/scene 内过量：提高该类阈值或降权
risk singleton：不直接转 hard target
```

### 3.2 CQG-v3B：Teacher Base Reject

这是第二层，不建议和 v3A 同时上。v3A 如果能收回 ScanNet++ allAcc/Base，再做 v3B。

v3B 引入低成本 teacher cache，而不是训练双网络。

teacher 来源：

```text
ScanNet200:
  baseline checkpoint
  lossfix checkpoint
  Risk-Gated v2 checkpoint

ScanNet++:
  baseline checkpoint
  lossfix checkpoint 或 v2 checkpoint
```

缓存内容：

```text
scene_name.npy:
  top1_label
  top1_prob
  top2_margin
  base_novel_margin
```

训练时读取 cache，对 candidate 加 base reject：

```text
strong_base_conflict:
  teacher top1 是 base
  teacher top1_prob >= 0.60
  teacher margin >= 0.10
  RCPL candidate 是 novel

处理：
  strong_base_conflict -> ignore candidate
  weak_base_conflict -> candidate_weight *= 0.25，且禁止 singleton hard
  no_conflict -> 正常使用
```

这一步的核心是保护 ScanNet++ 的 Base/allAcc。它不是为了直接扩大 Novel，而是先阻止错误 novel candidate 改坏 base 区域。

### 3.3 CQG-v3C：Region Consistency Gate

这是第三层。只有 v3A 或 v3B 单点实验通过后再做。

第一版不要接复杂 superpoint 模型，用轻量 connected component：

```text
输入：
  coord / grid_coord / color / normal / candidate top1

构图：
  voxel 邻接或半径邻接

断边：
  空间距离过大
  normal 差异过大
  candidate top1 不一致

输出：
  region_id
```

region 统计：

| 统计项 | 用途 |
|---|---|
| `region_candidate_majority_ratio` | 判断区域内候选是否一致 |
| `region_avg_candidate_count` | 判断区域是否候选过宽 |
| `region_risk_ratio` | 判断是否风险类过多 |
| `region_base_teacher_ratio` | 配合 teacher base reject |

第一版规则：

```text
region_majority_ratio < 0.55:
  禁止 entropy，partial weight x0.25 或 ignore

region_base_teacher_ratio > 0.60:
  base reject

region_risk_ratio 高 且 region_avg_candidate_count > 1.5:
  只保留 margin 足够的 top1 candidate
```

这一步工程变量更多，因此不是第一优先级。

## 4. 建议新增配置文件

建议新增四个配置，先不要覆盖 v2：

```text
gfs-vl-rcpl-incremental-exp/configs/scannet200/
  semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_point.py
  semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_no_entropy.py

gfs-vl-rcpl-incremental-exp/configs/scannetpp/
  semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_point.py
  semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_no_entropy.py
```

建议继承：

```text
ScanNet200:
  _base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_entropy_risk_gated_v2_full.py"]

ScanNet++:
  _base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_entropy_risk_gated_v2_full.py"]
```

`cqg_v3_point` 保留 v2 entropy/risk gate，但在 candidate 进入 loss 前过滤。

`cqg_v3_no_entropy` 则用于判断：

```text
如果关掉 cond entropy 后 Base/allAcc 明显恢复，
说明当前主要问题仍是 entropy sharpening；

如果关掉 entropy 后仍然掉，
说明 candidate 本身或 partial loss 就在伤害 base/novel 边界。
```

建议参数：

```python
rcpl_cqg_enable = True
rcpl_cqg_min_confidence = 0.65
rcpl_cqg_risk_min_confidence = 0.78
rcpl_cqg_min_margin = 0.04
rcpl_cqg_risk_min_margin = 0.08
rcpl_cqg_max_candidate_count = 2
rcpl_cqg_risk_max_candidate_count = 2
rcpl_cqg_disable_risk_singleton_hard = True
rcpl_cqg_class_quota_factor = 2.0
rcpl_cqg_log_stats = True
```

ScanNet200 可以稍放松：

```python
rcpl_cqg_min_confidence = 0.60
rcpl_cqg_risk_min_confidence = 0.75
rcpl_cqg_min_margin = 0.03
rcpl_cqg_risk_min_margin = 0.06
rcpl_cqg_max_candidate_count = 3
rcpl_cqg_class_quota_factor = 3.0
```

## 5. 代码实现路线

### 5.1 第一步：只加统计，不改变训练

先加诊断统计，保证不会改变训练行为。

新增 stats：

```text
rcpl_cqg_candidate_confidence_mean
rcpl_cqg_candidate_margin_mean
rcpl_cqg_candidate_reject_ratio
rcpl_cqg_risk_reject_ratio
rcpl_cqg_low_conf_reject_ratio
rcpl_cqg_low_margin_reject_ratio
rcpl_cqg_over_quota_reject_ratio
rcpl_cqg_singleton_blocked_ratio
```

最好额外记录 per-class 近似统计：

```text
rcpl_cqg_class_selected_ratio_<class_id>
rcpl_cqg_class_reject_ratio_<class_id>
```

如果日志过长，则只记录 risk class。

验收标准：

1. smoke 能跑完 1 epoch。
2. 训练结果和 v2 基本一致。
3. 日志能看到 gate 前后的 candidate 数量。
4. `chain_status.py` 能正常读当前任务。

### 5.2 第二步：启用 v3A point gate

启用过滤逻辑，但先不做 teacher cache。

建议伪代码：

```python
weights_all = torch.softmax(-nonconformity / rcpl_weight_temp, dim=1)
top_values, top_indices = similarities.topk(k=2, dim=1)
candidate_margin = top_values[:, 0] - top_values[:, 1]

candidate_confidence = (weights_all * local_candidate.float()).max(dim=1).values
candidate_top1_local = top_indices[:, 0]
candidate_top1_class = candidate_top1_local + num_bases

point_has_risk = local_candidate[:, risk_local_ids].any(dim=1)

min_conf = torch.where(point_has_risk, risk_min_conf, min_conf)
min_margin = torch.where(point_has_risk, risk_min_margin, min_margin)

keep_point = (
    (candidate_confidence >= min_conf)
    & (candidate_margin >= min_margin)
)

local_candidate = local_candidate & keep_point[:, None]
```

candidate_count 过宽时：

```python
if candidate_count > max_count:
    只保留 similarity top-k 中仍属于 candidate 的类别
```

不要简单把所有 `candidate_count > max_count` 的点都 ignore；ScanNet200 上这会损失 Novel 覆盖。ScanNet++ 可以更严。

singleton safety：

```python
if rcpl_cqg_disable_risk_singleton_hard:
    risk singleton 不写入 hard_target
    可以转成 partial 或 ignore
```

建议第一版直接 ignore 风险 singleton，避免把高风险错候选变成 hard pseudo label。

### 5.3 第三步：class quota

class quota 先做 batch/scene 级，不做跨 epoch memory bank。跨 epoch 状态会增加恢复复杂度，不适合第一轮。

建议逻辑：

```text
对每个 cloud：
  统计 local_candidate 每个 novel class 的 selected count
  计算 mean_selected_count
  如果某类 selected_count > mean * quota_factor：
      对该类只保留 margin/confidence 更高的 top fraction
```

ScanNet++ 默认 `quota_factor=2.0`，ScanNet200 默认 `3.0`。

这一步主要针对：

```text
ScanNet++: table, cabinet, chair, office chair, blinds, shelf, sink, bag
ScanNet200: desk, table, monitor, tv, coffee table, office chair, file cabinet
```

### 5.4 第四步：no-entropy 消融

如果 v3A point gate 的 ScanNet++ 结果仍然掉 allAcc，马上跑 `cqg_v3_no_entropy`。

配置：

```python
rcpl_cond_entropy_weight = 0.0
rcpl_marginal_entropy_weight = 0.0
```

或者保留很小 marginal：

```python
rcpl_cond_entropy_weight = 0.0
rcpl_marginal_entropy_weight = 0.0005
```

判断：

1. no-entropy 比 point gate 明显更稳：entropy sharpening 仍是 ScanNet++ 的主要伤害源。
2. no-entropy 仍掉：candidate/partial loss 本身有噪声，继续做 teacher base reject。

### 5.5 第五步：teacher base reject

这一步不要一开始做，因为它需要额外缓存和数据读取逻辑。

先写离线脚本：

```text
scripts/cache_teacher_predictions.py
```

输出目录：

```text
gfs-vl-rcpl-incremental-exp/exp/teacher_cache/
  scannet200/
  scannetpp/
```

缓存粒度优先用 scene。不要一开始做过细的点云增强多视角缓存。

训练时只读当前 scene 的 teacher prediction，并生成：

```text
teacher_agree
teacher_base_conflict
teacher_candidate_hit
```

第一版规则：

```text
teacher_base_conflict 强：
  candidate ignore

teacher_base_conflict 弱：
  candidate_weight *= 0.25
  singleton 不转 hard

teacher agree 且 candidate_hit：
  正常使用
```

## 6. 实验矩阵

### 6.1 P0：诊断 smoke

| 实验 | 数据集 | regis | epoch | 初始化 | 目的 |
|---|---|---|---:|---|---|
| diag_cqg_stats_s200_r1 | ScanNet200 | regis1 | 1 | lossfix regis1 | 确认统计正常 |
| diag_cqg_stats_spp_r1 | ScanNet++ | regis1 | 1 | baseline 或 lossfix regis1 | 确认 ScanNet++ candidate 分布 |

通过条件：

1. 不 OOM 或能自动降 batch 恢复。
2. 不是只跑 test。
3. 日志中出现 CQG stats。
4. candidate 过滤前后统计合理，没有全被过滤。

### 6.2 P1：v3A point gate 单 regis

先跑 ScanNet++，因为当前最大问题在那里。

| 实验 | 数据集 | regis | epoch | 初始化 | 判断重点 |
|---|---|---|---:|---|---|
| cqg_v3_point_spp_r1 | ScanNet++ | regis1 | 20 | 与 v2 对齐 | Base/allAcc 是否止血 |
| cqg_v3_point_spp_r2 | ScanNet++ | regis2 | 20 | 与 v2 对齐 | 是否稳定复现 |
| cqg_v3_point_s200_r1 | ScanNet200 | regis1 | 20 | lossfix regis1 | 是否不破坏 ScanNet200 正收益 |

通过条件：

```text
ScanNet++ regis1/regis2:
  allAcc 相对 baseline >= -0.5pp
  Base 相对 baseline >= -0.5pp
  Novel 不低于 v2，最好高于 baseline
  HM 不低于 v2，最好高于 baseline

ScanNet200 regis1:
  mIoU/HM 不低于 v2 超过 0.2pp
  Novel 不明显回退
```

如果 `cqg_v3_point_spp_r1` 失败，不要继续跑 ScanNet++ regis2，直接进入 no-entropy 消融。

### 6.3 P2：no-entropy 消融

| 实验 | 数据集 | regis | epoch | 目的 |
|---|---|---|---:|---|
| cqg_v3_no_entropy_spp_r1 | ScanNet++ | regis1 | 20 | 判断 entropy 是否仍伤害 ScanNet++ |
| cqg_v3_no_entropy_s200_r1 | ScanNet200 | regis1 | 20 | 判断 ScanNet200 的涨点是否依赖 entropy |

判断：

```text
如果 no_entropy 的 Base/allAcc 明显恢复，但 Novel/HM 下降：
  后续做更弱 cond entropy 或只保留 marginal。

如果 no_entropy 的 Base/allAcc 仍低：
  优先做 teacher base reject。

如果 no_entropy 在 ScanNet200 也掉：
  说明 entropy 是 ScanNet200 涨点来源，不能全关，只能对 ScanNet++ 风险点关。
```

### 6.4 P3：teacher base reject 单 regis

| 实验 | 数据集 | regis | epoch | 目的 |
|---|---|---|---:|---|
| cqg_v3_teacher_spp_r1 | ScanNet++ | regis1 | 20 | 保护 Base/allAcc |
| cqg_v3_teacher_spp_r2 | ScanNet++ | regis2 | 20 | 复验 |
| cqg_v3_teacher_s200_r1 | ScanNet200 | regis1 | 20 | 确认不伤 ScanNet200 |

通过条件：

```text
ScanNet++:
  Base/allAcc 明显优于 v2
  Novel 不低于 baseline 太多
  HM 至少接近 baseline

ScanNet200:
  仍高于 baseline 5-regis avg 的单点水平
```

### 6.5 P4：扩展到 5-regis

只有满足下面条件才扩展：

```text
ScanNet++ r1/r2 至少一个超过 baseline HM；
另一个不低于 baseline HM 超过 -0.3pp；
ScanNet200 r1 不低于 v2 明显超过 -0.2pp。
```

扩展顺序：

```text
1. ScanNet++ regis1-5
2. ScanNet200 regis1-5
```

如果目标是先稳住 ScanNet200 论文表，则顺序可以反过来：

```text
1. ScanNet200 regis1-5
2. ScanNet++ regis1-5
```

但从方法风险看，ScanNet++ 更适合作为过滤策略的压力测试。

## 7. 推荐链脚本

新增：

```text
scripts/run_candidate_quality_gate_v3_chain.py
```

建议支持参数：

```text
--dataset scannet200|scannetpp|both
--variant point|no_entropy|teacher
--regis-list regis1,regis2
--epochs 20
--gpu auto
--init-mode aligned|latest|explicit
```

默认行为：

```text
dataset=scannetpp
variant=point
regis-list=regis1
epochs=20
gpu=auto
```

必须保留当前 supervisor 逻辑：

```text
--bs-list 12
--oom-fallback-bs 2
--recovery-bs-list 2,4,6,8,10,12
--rcpl-chunk-list 32768,16384,8192,4096,2048,1024
--auto-speedup-on-idle
--epoch-rebatch
--epoch-rebatch-free-mb 15360
--epoch-rebatch-aggressive-bs 12
--epoch-rebatch-max-bs 12
--epoch-rebatch-lyf-bs 4
```

同时继续使用自动选卡逻辑，让脚本在 GPU0/GPU1 中选择综合显存和计算负载更低的一张。

## 8. 初始化策略

为了区分“方法有效”和“只是从更好 checkpoint 继续训”，初始化分两类。

### 8.1 开发和 smoke

开发阶段可以从最新 v2 checkpoint 继续，节省时间：

```text
ScanNet200: Risk-Gated v2 checkpoint
ScanNet++: Risk-Gated v2 checkpoint 或 baseline checkpoint
```

这只用于看代码是否稳定、gate stats 是否合理，不用于最终结论。

### 8.2 结果判断

结果判断必须和 v2 对齐：

```text
ScanNet200:
  从 lossfix 对应 regis checkpoint 初始化

ScanNet++:
  从当前 v2 链使用的对应 checkpoint 初始化
  或明确标注为 from-baseline 版本
```

文档里必须写清楚 `from_lossfix / from_baseline / from_v2`，不能混在同一张表里比较。

## 9. 结果记录格式

每个实验至少记录：

```text
exp_name
dataset
regis
init_from
config
epoch
final_checkpoint
mIoU
Base
Novel
HM
mAcc
allAcc
CQG reject ratio
CQG risk reject ratio
CQG singleton blocked ratio
candidate size on baseline ignore
partial ratio
singleton ratio
```

新增结果文档建议：

```text
gfs-vl-official/docs/原因分析14（Candidate Quality Gate v3实验总结）.md
```

表格必须分开：

1. ScanNet++ 单 regis。
2. ScanNet200 单 regis。
3. 5-regis 平均。
4. 消融表。

不要把 incomplete ScanNet++ 平均和完整 ScanNet200 平均混在一起。

## 10. 成功标准

### 10.1 最低成功标准

如果 v3 只做到下面几点，也算值得继续：

```text
ScanNet++:
  allAcc 从 v2 的 -2pp 级别回收到 -0.5pp 内；
  Base 不再大幅低于 baseline；
  Novel/HM 不比 v2 更差。

ScanNet200:
  维持 v2 的 mIoU/HM 正收益；
  Novel 不明显回退。
```

### 10.2 理想成功标准

```text
ScanNet++:
  HM 超过 baseline +0.3pp 以上；
  allAcc 不低于 baseline 超过 -0.5pp；

ScanNet200:
  5-regis avg 比 v2 再涨 +0.3pp mIoU 或 +0.5pp HM；
  Base 不继续下降。
```

### 10.3 失败判据

满足任意一条就停止当前分支：

```text
candidate reject ratio > 80%，且 Novel 明显下降；
singleton 被大量阻断后 mIoU/HM 全面下降；
ScanNet++ allAcc 仍低于 baseline 超过 1.5pp；
ScanNet200 Novel 回退超过 0.7pp；
训练频繁重复同一 epoch 或 checkpoint 不前进。
```

## 11. 风险和防坑

### 11.1 不要再犯 class id 错位

ScanNet200 的 risk class id 必须遵循：

```text
CLASS_LABELS_BASE + remaining novel classes
```

不要直接用 raw `CLASS_LABELS_BASE_NOVEL` 索引。

### 11.2 不要重新引入 top1-logit risk

v1 已经证明 `candidate_risk | logit_top1_risk` 会把 ScanNet++ 大类区域压得过宽。v3 的 risk gate 只使用 candidate-side membership，除非后续有明确诊断证明需要改。

### 11.3 base reject 不要误用 online logits

`target_calibrate_rcpl()` 中没有当前训练模型的 `seg_logits`。如果要用 online logits 做 reject，必须把 reject 放到 forward 之后，并同步改 partial loss/entropy mask；这会更复杂。第一版优先用 teacher cache。

### 11.4 不要只看短探针

ScanNet++ 的 Base/allAcc 问题常常在后期才显现。1 epoch smoke 只能证明代码没坏，不能证明方法有效。

### 11.5 保留自动训练防卡死逻辑

当前 `auto_resume_train.py` 里已经有 checkpoint wait 保护：

```text
看到 Saving checkpoint 日志后，不立刻 SIGTERM；
先等待 .pth 文件真正出现；
超时则跳过 rebatch，不杀进程。
```

新链脚本必须继续走这个 supervisor，不要手写裸 `tools/train.py`。

## 12. 推荐执行顺序

实际执行按下面顺序：

```text
1. 新增 CQG stats，但默认不改变训练。
2. 跑 ScanNet++ regis1 1 epoch smoke，确认 stats 与训练正常。
3. 跑 ScanNet++ regis1 cqg_v3_point full 20 epoch。
4. 如果 r1 失败，跑 ScanNet++ regis1 cqg_v3_no_entropy full 20 epoch。
5. 如果 r1 通过，跑 ScanNet++ regis2 cqg_v3_point full 20 epoch。
6. 跑 ScanNet200 regis1 cqg_v3_point full 20 epoch。
7. 如果 ScanNet++ r1/r2 与 ScanNet200 r1 都通过，再扩展 5-regis。
8. 如果 point gate 仍不能收回 Base/allAcc，做 teacher base reject。
9. teacher 仍不够，再做 region consistency。
```

不建议一开始就：

```text
ScanNet200 5-regis + ScanNet++ 5-regis 全量一起挂。
```

这会消耗大量单卡时间，而且很难定位失败原因。

## 13. 预期结论形态

v3 的结果大概率不是一次性大涨，而是先改变错误结构：

```text
ScanNet++:
  Base/allAcc 失血减少；
  Novel 不再被错误 entropy/candidate 拖低；
  HM 回到 baseline 附近或小幅超过。

ScanNet200:
  维持 v2 的 Novel/HM 正收益；
  尽量减少 Base 的 -0.10pp 回退。
```

如果这个结构成立，说明路线已经从“调 loss 使用方式”进入“candidate 质量闭环”。这比继续调小权重更有上限。

如果这个结构不成立，下一步才考虑 region/teacher 或外部开放词表 cache。不要在 point gate 失败后继续盲目加 entropy 变体。

