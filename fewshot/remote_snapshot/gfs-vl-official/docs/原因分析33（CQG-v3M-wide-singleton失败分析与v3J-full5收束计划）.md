# 原因分析33：CQG-v3M wide-singleton 失败分析与 v3J full5 收束计划

生成时间：2026-05-18

本文承接：

- `原因分析32（CQG-v3L-lightboost失败分析与v3M-wide-singleton计划）.md`
- `原因分析30（CQG-v3J复跑确认与Novel-HM优先路线）.md`
- `原因分析29（CQG-v3J-bs12-regis1总结与复跑确认计划）.md`

本文只讨论已经完成的 `CQG-v3M wide-singleton-guard` 双数据集 regis1 结果，并据此决定下一步 overnight 任务。判断口径保持不变：

```text
官方 baseline 使用论文原文 GFS-VL (ours)；
batch size 固定 12；
rcpl_similarity_chunk_size 固定 32768；
不因显存或速度问题修改 bs/chunk；
当前结论优先看 Novel / HM，允许 Base 适度 trade-off，但 HM 必须涨。
```

## 1. 实验口径

v3M 是 v3J 的最小放宽版：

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

相对 v3J，唯一实质变化是把 strong base-conflict 判定从 `prob>=0.55 && margin>=0.10` 放宽到 `prob>=0.50 && margin>=0.05`。它不删 candidate，不调 partial loss，只扩大 singleton hard-label 阻断的覆盖范围。

| 数据集 | exp | 状态 | bs | chunk | regis | OOM/fallback | 结束时间 |
|---|---|---:|---:|---:|---:|---|---|
| ScanNet200 | `scannet200_k5_rcpl_cqg_v3_base_singleton_guard_wide_regis1_bs12_chunk32768_20260518_v3m_wideguard` | success | 12 | 32768 | regis1 | 无降档 | 2026-05-18 12:08:22 |
| ScanNet++ | `scannetpp_k5_rcpl_cqg_v3_base_singleton_guard_wide_regis1_bs12_chunk32768_20260518_v3m_wideguard` | success | 12 | 32768 | regis1 | 无降档 | 2026-05-18 12:08:22 |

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
| v3J 复跑 regis1 | 0.3988 | 0.6733 | 0.3256 | 0.4389 | 0.5441 | 0.8138 | singleton guard |
| v3K regis1 | 0.4047 | 0.6816 | 0.3308 | 0.4455 | 0.5495 | 0.8202 | partial boost 1.25 |
| v3L regis1 | 0.3975 | 0.6698 | 0.3249 | 0.4375 | 0.5427 | 0.8102 | partial boost 1.10 |
| v3M regis1 | 0.3974 | 0.6723 | 0.3241 | 0.4374 | 0.5531 | 0.8143 | 本轮完成，wide singleton |

v3M 相对官方 baseline：

```text
mIoU  +0.51pp
Base  -0.34pp
Novel +0.74pp
HM    +0.62pp
```

v3M 相对 v3J 复跑：

```text
mIoU  -0.14pp
Base  -0.10pp
Novel -0.15pp
HM    -0.15pp
```

ScanNet200 的 v3M 不是灾难，但也没有提供新收益。它仍高于官方 baseline 的 mIoU/Novel/HM，不过全面低于 v3J 复跑，说明“放宽 singleton 阻断”没有把 v3J 的收益继续放大。

### 2.2 ScanNet++

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| 官方 baseline paper | 0.3702 | 0.6005 | 0.2166 | 0.3182 | - | - | 论文主基线 |
| P0 logging-only regis1 | 0.3713 | 0.5939 | 0.2230 | 0.3242 | 0.5053 | 0.7960 | no-entropy 行为 + CQG 统计 |
| v3J 首跑 regis1 | 0.3766 | 0.6118 | 0.2198 | 0.3234 | 0.4849 | 0.8047 | singleton guard |
| v3J 复跑 regis1 | 0.3848 | 0.6200 | 0.2280 | 0.3334 | 0.5024 | 0.8158 | singleton guard |
| v3K regis1 | 0.3666 | 0.6271 | 0.1929 | 0.2950 | 0.4857 | 0.8062 | partial boost 1.25 |
| v3L regis1 | 0.3640 | 0.6131 | 0.1980 | 0.2993 | 0.4736 | 0.8207 | partial boost 1.10 |
| v3M regis1 | 0.3620 | 0.6118 | 0.1955 | 0.2963 | 0.4742 | 0.7955 | 本轮完成，wide singleton |

v3M 相对官方 baseline：

```text
mIoU  -0.82pp
Base  +1.13pp
Novel -2.11pp
HM    -2.19pp
```

v3M 相对 v3J 复跑：

```text
mIoU  -2.28pp
Base  -0.82pp
Novel -3.25pp
HM    -3.71pp
```

ScanNet++ 是明确失败：Base 仍高于官方 baseline，但 Novel/HM 掉得太多，且 HM 低于官方 baseline。按当前“可以牺牲 Base，但 HM 必须上涨”的口径，v3M 不能继续。

## 3. 训练统计

| 数据集/方法 | candidate_size | on_baseline_ignore | baseline_ignore | added_singleton | added_partial | partial_to_hard | base_conflict | singleton_blocked | partial_weight_mean | partial_loss_scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 v3J 复跑 | 0.3207 | 1.1100 | 0.2954 | 0.0079 | 0.0165 | 0.0067 | 0.2297 | 0.0006 | 1.0000 | - |
| ScanNet200 v3M | 0.3094 | 1.0560 | 0.3014 | 0.0074 | 0.0166 | 0.0070 | 0.2565 | 0.0004 | 1.0000 | 0.0070 |
| ScanNet++ v3J 复跑 | 0.8239 | 1.9165 | 0.4384 | 0.0244 | 0.0677 | 0.0520 | 0.4022 | 0.0038 | 1.0000 | - |
| ScanNet++ v3M | 0.8898 | 2.0006 | 0.4527 | 0.0206 | 0.0562 | 0.0454 | 0.4215 | 0.0042 | 1.0000 | 1.0000 |

这张表的关键信息是：

第一，v3M 的 base-conflict 覆盖确实更宽。ScanNet200 从 `0.2297` 到 `0.2565`，ScanNet++ 从 `0.4022` 到 `0.4215`。因此 v3M 没有失败在“没有生效”，而是失败在“扩大覆盖后没有带来更纯净的监督”。

第二，ScanNet200 的 `singleton_blocked` 反而从 `0.0006` 降到 `0.0004`，说明放宽阈值新增的 base-conflict 点大多不是最关键的 singleton hard label；它更多改变的是风险区域标记，而不是有效拦截更多尖锐错误 hard label。

第三，ScanNet++ 的 `singleton_blocked` 从 `0.0038` 到 `0.0042`，只增加了 `0.04pp`，但 `added_singleton` 和 `added_partial` 同时下降，Novel/HM 大幅下降。也就是说，v3M 在 ++ 上更像是删掉了一部分仍有价值的新增弱监督，而不是精准删除错误 hard label。

## 4. 系统性原因分析

### 4.1 singleton guard 的有效区间很窄

v3J 的成功不是因为“大量过滤”，而是因为它只处理最尖锐的一小类风险点：strong base-conflict 下的 singleton hard label。这个点的梯度形态比 partial 更硬，所以少量阻断可能带来收益。

v3M 证明这个机制不能简单扩大。阈值从 `0.55/0.10` 放宽到 `0.50/0.05` 后，新增覆盖区里混入了更多边界点、弱 confidence 点和仍有用的 singleton/partial 信号。它们不是高纯度错误点，扩大拦截会稀释 v3J 的“只动最危险 hard label”的优势。

### 4.2 ScanNet++ 对弱监督删减更敏感

ScanNet++ 的 candidate pool 更密，`on_baseline_ignore=2.0006`，`partial_loss_scale=1.0000`，partial supervision 是 Novel/HM 的关键来源。v3M 虽然不直接调 partial weight，但它扩大 base-conflict 区域后，仍会减少一部分 hard singleton 信号，并改变新增监督的结构。

这解释了为什么 ScanNet200 只是轻微回落，而 ScanNet++ 出现明显 Novel/HM 下跌：++ 的 Novel 依赖更多细碎新增监督，宽阈值把一部分有用的弱监督也当成风险处理了。

### 4.3 最近几轮 CQG 的收束结论

到 v3M 为止，近期线上 CQG 调参可以收束成四条结论：

```text
1. partial downweight 不通用：v3I 压坏 Novel/HM；
2. partial boost 不通用：v3K/v3L 在 ScanNet++ 明确失败；
3. singleton guard 有效但窄：v3J 两次 regis1 都过，v3M 放宽后失败；
4. region/teacher/quota 暂不作为主线：复杂度高，且此前没有形成双数据集稳定正向。
```

因此下一步不应继续发明更复杂的 gate，也不应继续给 ScanNet200 和 ScanNet++ 分别调参。最稳的动作是把唯一通过两次 regis1 复核的 v3J 放到 full5 里接受平均结果检验。

## 5. 下一步行动：v3J full5 官方口径验证

虽然前面一直谨慎避免过早 full5，但当前用户明确希望挂一个 overnight 长任务；同时 v3M 已失败，继续 regis1 搜索的边际价值下降。因此下一步直接跑：

```text
方法：CQG-v3J base-singleton-guard
数据集：ScanNet200 + ScanNet++
regis：regis1, regis2, regis3, regis4, regis5
bs：12
chunk：32768
init：原因分析18/旧初始化口径中的 lossfix/baseline regis 对应权重
OOM 策略：不降 bs，不改 chunk，只等待后按相同口径重试
```

新增启动脚本：

```text
scripts/run_cqg_v3_base_singleton_guard_full5_chain.py
```

计划挂起：

| 数据集 | config | GPU | 口径 |
|---|---|---:|---|
| ScanNet200 | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard` | 0 | full5 / bs12 / chunk32768 |
| ScanNet++ | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard` | 5 | full5 / bs12 / chunk32768 |

明天验收标准：

```text
强通过：
双数据集 5regis 平均 HM 都高于论文官方 baseline，且 Novel 至少不低于官方 baseline。

可接受：
双数据集 5regis 平均 HM 高于论文官方 baseline；Base 可以小幅 trade-off。

失败：
任一数据集 5regis 平均 HM 低于论文官方 baseline，或 Novel 低于 baseline 太多导致 HM 无法上涨。
```

若 v3J full5 通过，它就是当前 CQG 线上干预的正式候选；若 full5 不通过，则停止线上 gate 调参，回到 no-entropy/P0 或 offline candidate-quality 作为主线。

## 6. 执行记录

已按上述计划挂起 v3J full5：

| 数据集 | chain_state | launcher PID | auto_resume PID | 当前 train PID | GPU | 当前阶段 |
|---|---|---:|---:|---:|---:|---|
| ScanNet200 | `/duqifei/duqifei/fewshot/exp_chains/cqg_v3_base_singleton_guard_full5_official_bs12_chunk32768_20260518_v3j_scannet200_gpu0/chain_state.json` | 91727 | 91732 | 91802 | 0 | regis1 |
| ScanNet++ | `/duqifei/duqifei/fewshot/exp_chains/cqg_v3_base_singleton_guard_full5_official_bs12_chunk32768_20260518_v3j_scannetpp_gpu5/chain_state.json` | 91729 | 91733 | 91805 | 5 | regis1 |

查看进度：

```bash
cd /duqifei/duqifei/fewshot
python scripts/watch_progress.py
```

本次正式链路使用 `setsid` 独立挂起；普通 `nohup` 在当前执行环境里会被父 shell 清理，未形成有效 chain_state。此前误触发的 `drycheck_no_launch` 临时目录已经删除，不进入结果统计。
