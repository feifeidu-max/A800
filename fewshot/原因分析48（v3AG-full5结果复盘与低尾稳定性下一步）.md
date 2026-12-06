# 原因分析48（v3AG-full5结果复盘与低尾稳定性下一步）

生成时间：2026-05-20

本文承接：
- `原因分析47（v3AF纯v3J复跑确认与v3AG-full5正式计划）.md`
- `原因分析46（v3AE方差控制结果复盘与v3AF纯v3J复跑计划）.md`
- `原因分析44（v3AB与v3J指标对比及主线判断）.md`

统一口径继续固定：
```text
官方 baseline 只使用论文原文 GFS-VL (ours)
ScanNet200 paper:  mIoU/Base/Novel/HM = 0.3923/0.6757/0.3167/0.4312
ScanNet++ paper:   mIoU/Base/Novel/HM = 0.3702/0.6005/0.2166/0.3182
batch size = 12
rcpl_similarity_chunk_size = 32768
OOM 不降 bs，不改 chunk
评价优先 HM，其次 Novel；允许 Base trade-off，但 HM 不能低于官方 baseline
first 高点必须 repeat 或 full5 通过后才进入主线
```

## 1. 本轮实验结论

本轮 `v3AG / v3j_full5_official_after_v3af` 已完成，两个数据集的 `regis1-5` 链均为 `success`：
```text
ScanNet++:  GPU6, bs=12, chunk=32768, 2026-05-20 04:41:22 -> 09:35:20
ScanNet200: GPU7, bs=12, chunk=32768, 2026-05-20 04:41:22 -> 10:35:11
```

执行口径干净：
```text
配置：semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard
机制：纯 v3J base-singleton-guard
不启用 v3R/v3T logging
不叠加 v3AB/v3U/v3X 等候选增强
每个 regis 使用对应 legacy init checkpoint
epoch=20, eval_epoch=20, batch_size_val=1, batch_size_test=1
```

最终判断：
```text
v3AG full5 平均结果已经达到“论文主结果候选”的最低门槛：两个数据集的平均 HM/Novel 均高于 paper。
但它没有证明 split 稳定性已经解决：ScanNet200 regis4 和 ScanNet++ regis5 出现低尾，尤其 ScanNet++ regis5 明显低于 paper。
所以 v3J 可以升级为当前主线候选，但下一步不应急着叠新模块，而应先做低尾复核与最小稳定化。
```

## 2. full5 结果表

### 2.1 ScanNet200

| split | mIoU | Base | Novel | HM | 相对 paper HM |
|---|---:|---:|---:|---:|---:|
| paper | 0.3923 | 0.6757 | 0.3167 | 0.4312 | 0.0000 |
| v3AG regis1 | 0.3923 | 0.6480 | 0.3242 | 0.4321 | +0.0009 |
| v3AG regis2 | 0.4081 | 0.6891 | 0.3331 | 0.4491 | +0.0179 |
| v3AG regis3 | 0.4051 | 0.6841 | 0.3307 | 0.4459 | +0.0147 |
| v3AG regis4 | 0.3867 | 0.6562 | 0.3148 | 0.4255 | -0.0057 |
| v3AG regis5 | 0.4027 | 0.6828 | 0.3280 | 0.4431 | +0.0119 |
| v3AG full5 avg | 0.3990 | 0.6720 | 0.3262 | 0.4391 | +0.0079 |

ScanNet200 读法：
```text
平均过 paper：mIoU +0.67pp，Novel +0.95pp，HM +0.79pp。
regis2/3/5 是明确正样本，regis1 基本贴 paper，regis4 是低尾。
Base 平均略低于 paper 0.37pp，但 Novel/HM 均高于 paper；这符合当前目标优先级。
```

### 2.2 ScanNet++

| split | mIoU | Base | Novel | HM | 相对 paper HM |
|---|---:|---:|---:|---:|---:|
| paper | 0.3702 | 0.6005 | 0.2166 | 0.3182 | 0.0000 |
| v3AG regis1 | 0.3888 | 0.6291 | 0.2286 | 0.3353 | +0.0171 |
| v3AG regis2 | 0.3994 | 0.6321 | 0.2442 | 0.3523 | +0.0341 |
| v3AG regis3 | 0.3653 | 0.5877 | 0.2171 | 0.3171 | -0.0011 |
| v3AG regis4 | 0.3809 | 0.5981 | 0.2361 | 0.3385 | +0.0203 |
| v3AG regis5 | 0.3593 | 0.6037 | 0.1963 | 0.2963 | -0.0219 |
| v3AG full5 avg | 0.3787 | 0.6101 | 0.2245 | 0.3279 | +0.0097 |

ScanNet++ 读法：
```text
平均过 paper：mIoU +0.85pp，Base +0.96pp，Novel +0.79pp，HM +0.97pp。
regis1/2/4 是明确正样本，regis3 基本贴 paper，regis5 是明显低尾。
ScanNet++ 的 split 方差比 ScanNet200 更大，HM range 达到 5.60pp。
```

## 3. 与 v3AF / 历史 v3J 的关系

| 方法 | ScanNet200 mIoU/Base/Novel/HM | ScanNet++ mIoU/Base/Novel/HM | 判定 |
|---|---|---|---|
| paper GFS-VL | 0.3923/0.6757/0.3167/0.4312 | 0.3702/0.6005/0.2166/0.3182 | 官方 baseline |
| v3J first | 0.4002/0.6627/0.3303/0.4408 | 0.3766/0.6118/0.2198/0.3234 | regis1 正信号 |
| v3J rerun | 0.3988/0.6733/0.3256/0.4389 | 0.3848/0.6200/0.2280/0.3334 | regis1 稳定复跑 |
| v3AF | 0.4091/0.6931/0.3334/0.4502 | 0.3974/0.6327/0.2405/0.3485 | regis1 强确认 |
| v3AG regis1 | 0.3923/0.6480/0.3242/0.4321 | 0.3888/0.6291/0.2286/0.3353 | full5 中的 regis1 |
| v3AG full5 avg | 0.3990/0.6720/0.3262/0.4391 | 0.3787/0.6101/0.2245/0.3279 | 平均过 paper |

关键变化：

1. `v3AG full5 avg` 低于 `v3AF regis1` 高点，但仍高于 paper。这说明 v3AF 不是偶然完全不可推广的 first peak，v3J 在 full5 上仍有平均收益。
2. `v3AG regis1` 与 `v3AF regis1` 差距较大，尤其 ScanNet200 HM 从 `0.4502` 回到 `0.4321`。这说明即便方法、bs、chunk、init 口径一致，单 split 仍有明显运行方差。
3. full5 平均结果比单次 v3AF 更可信。论文主张不能只拿 v3AF 的高点，而应以 v3AG full5 avg 作为当前最稳口径。

因此当前最稳表述应改成：
```text
v3J base-singleton-guard 是当前唯一完成双数据集 full5 平均过 paper 的方法候选；
它已经具备进入论文主结果候选的资格，但仍需要解决低尾 split，不能把 v3AF regis1 高点当作最终方法收益。
```

## 4. 低尾原因分析

### 4.1 机制层面：v3J 是保护器，不是主动增强器

`v3J base-singleton-guard` 的核心配置是：
```text
rcpl_cqg_base_reject_enable = True
rcpl_cqg_base_reject_prob = 0.55
rcpl_cqg_base_reject_margin = 0.10
rcpl_cqg_base_reject_require_top1 = True
rcpl_cqg_base_reject_mode = "singleton_block"
rcpl_cqg_base_conflict_partial_weight = 1.00
rcpl_cqg_class_quota_factor = 0.0
rcpl_cqg_teacher_agreement_enable = False
```

也就是说，v3J 的主要动作是：
```text
当候选退化成 singleton，并且这个 singleton 与高置信 base prediction 冲突时，把它挡掉；
其他 partial candidate 基本保持原 RCPL 路径。
```

这能解释本轮结果形态：
```text
它能减少部分 base-conflict singleton 的负迁移，所以 full5 平均过 paper；
但它没有主动提高 novel candidate 的覆盖和质量，所以遇到低覆盖/低质量 split 时，低尾仍会出现。
```

### 4.2 训练统计：低尾不是单纯“候选越多越好”

ScanNet200 末轮统计：

| split | HM | rcpl_candidate_size | partial_to_hard | added_partial_on_base_ignore | base_reject |
|---|---:|---:|---:|---:|---:|
| regis1 | 0.4321 | 0.3258 | 0.0070 | 0.0178 | 0.2231 |
| regis2 | 0.4491 | 0.3395 | 0.0059 | 0.0148 | 0.2286 |
| regis3 | 0.4459 | 0.2927 | 0.0131 | 0.0312 | 0.2267 |
| regis4 | 0.4255 | 0.4148 | 0.0114 | 0.0252 | 0.2498 |
| regis5 | 0.4431 | 0.4187 | 0.0079 | 0.0183 | 0.2122 |

ScanNet200 的低尾 `regis4` 反而有更大的 `rcpl_candidate_size` 和较高 `partial_to_hard`，说明问题不是“候选太少”。更可能是：
```text
regis4 的新增 partial 中噪声或 base-conflict 更高；
singleton_block 只挡住极少量 base-conflict singleton，挡不住多候选 partial 内部的错误质量。
```

ScanNet++ 末轮统计：

| split | HM | rcpl_candidate_size | partial_to_hard | added_partial_on_base_ignore | base_reject |
|---|---:|---:|---:|---:|---:|
| regis1 | 0.3353 | 1.0417 | 0.0411 | 0.0499 | 0.4476 |
| regis2 | 0.3523 | 1.0625 | 0.0242 | 0.0266 | 0.4788 |
| regis3 | 0.3171 | 0.8957 | 0.0151 | 0.0184 | 0.3588 |
| regis4 | 0.3385 | 1.0223 | 0.0416 | 0.0449 | 0.4796 |
| regis5 | 0.2963 | 1.0359 | 0.0196 | 0.0241 | 0.3161 |

ScanNet++ 的 `regis5` 低尾更清楚：
```text
candidate size 不低，但 partial_to_hard 只有 0.0196；
base_reject 只有 0.3161，是 full5 中最低；
candidate_confidence_mean 也最低，为 0.2540。
```

这意味着 `regis5` 不是简单缺候选，而是有效 novel supervision 不够强，同时 base-conflict 防护也没有充分触发。候选集合看起来有规模，但真正能提供稳定 novel 学习信号的部分偏弱。

### 4.3 split 方差：v3J 已能抬均值，但不能抬低尾

full5 波动：
```text
ScanNet200 HM avg/std/min/max/range = 0.4391 / 0.0089 / 0.4255 / 0.4491 / 0.0236
ScanNet++  HM avg/std/min/max/range = 0.3279 / 0.0194 / 0.2963 / 0.3523 / 0.0560
```

这说明：
```text
ScanNet200：v3J 的 full5 收益比较温和，低尾只小幅低于 paper。
ScanNet++：v3J 的 full5 收益更受 split 影响，regis5 会显著拖低平均。
```

因此下一步不该再问“v3J 是否有效”，这个问题已经由 full5 avg 回答；更重要的问题是：
```text
如何在不破坏 v3J 平均收益的前提下，把 ScanNet++ regis5 和 ScanNet200 regis4 的低尾拉回 paper 以上？
```

## 5. 当前主线判断

### 5.1 v3J 升级为论文候选主线，但以 full5 avg 口径为准

`v3AG full5 avg` 双数据集过 paper，满足 `原因分析47` 中的最低成功判据：
```text
ScanNet200: Novel 0.3262 > 0.3167, HM 0.4391 > 0.4312
ScanNet++:  Novel 0.2245 > 0.2166, HM 0.3279 > 0.3182
```

所以：
```text
v3J 可以作为当前论文候选主线继续推进。
```

但主结果应优先汇报 `v3AG full5 avg`，不要用 `v3AF regis1` 高点作为主要结论。v3AF 的价值是证明纯 v3J 有上行能力，v3AG 的价值才是 full5 口径下的可靠平均收益。

### 5.2 v3AB / v3U / v3X 不应直接叠到 full5

之前多条增强路线的问题还没有被低尾证伪逻辑消化完：
```text
v3AB first 高但 repeat 不稳；
v3AE logging-only 路径疑似带来扰动；
v3U/v3X 等候选保留/增强路线还没有 full5 级别稳定证据。
```

现在 v3AG 已经给出一个平均过 paper 的主线，继续大规模叠模块会让变量重新变乱。下一步应做“小步、可证伪”的稳定化，而不是一次性做新方法大组合。

## 6. 下一步行动规划

### 6.1 P0：低尾 repeat，先确认低尾是不是可复现

实验名建议：
```text
v3AH / v3j_lowtail_repeat_20260520
```

只复跑低尾 split：
```text
ScanNet200 regis4: 当前 HM 0.4255，低于 paper 0.4312
ScanNet++  regis5: 当前 HM 0.2963，明显低于 paper 0.3182
```

执行原则：
```text
仍使用纯 v3J base-singleton-guard
bs=12, chunk=32768, epoch=20, eval_epoch=20
使用相同 legacy init
不启用 v3R/v3T logging
不叠加新机制
每个低尾 split 做 exact repeat
```

判读规则：
```text
如果 repeat 回到 paper 以上：低尾主要是运行方差，v3J full5 avg 可以继续作为主线，下一步做表格和消融。
如果 repeat 仍低于 paper：低尾是 split 结构性问题，进入 P1 稳定化。
如果 repeat 更差：暂停方法叠加，优先查 init、数据 split、loader 顺序和 checkpoint 口径。
```

### 6.2 P1：最小稳定化，只针对多候选 partial 质量

若 P0 确认低尾可复现，下一步不是扩大 singleton block，而是处理多候选 partial 的质量。原因是低尾 split 的候选规模并不小，问题更像“候选质量和有效监督强度不够”。

候选实验建议：
```text
v3AI / partial-confidence-floor-light
```

最小改动方向：
```text
保留 v3J singleton_block；
对非 singleton partial 增加极轻量质量下限，例如只对 candidate_confidence_mean 很低的 partial 降权；
不要启用 class quota、teacher agreement、prototype fusion；
优先只跑 ScanNet++ regis5 和 ScanNet200 regis4。
```

成功判据：
```text
ScanNet++ regis5 HM 至少回到 0.3182 以上，同时 regis2/4 不应明显损失；
ScanNet200 regis4 HM 至少回到 0.4312 以上，同时 Novel 不低于 0.3167；
若低尾改善但高 split 明显掉线，则该方向不进 full5。
```

### 6.3 P2：整理论文表格与消融

如果 P0 显示低尾主要是方差，或者 P1 找到不伤均值的轻量稳定化，则进入表格阶段：
```text
主表：paper vs v3J full5 avg
补充表：per-regis v3AG
消融表：base-singleton-guard 是否启用
风险说明：full5 split 方差，尤其 ScanNet++ regis5
```

目前可以提前整理但不应最终定稿，因为低尾 repeat 还没有完成。

## 7. 已挂起的新实验

已挂起 `v3AH`，只做低尾 exact repeat：
```text
python scripts/run_cqg_v3_base_singleton_guard_full5_chain.py \
  --dataset scannet200 \
  --gpu 7 \
  --run-tag v3ah_lowtail_repeat_20260520 \
  --regis-list regis4

python scripts/run_cqg_v3_base_singleton_guard_full5_chain.py \
  --dataset scannetpp \
  --gpu 6 \
  --run-tag v3ah_lowtail_repeat_20260520 \
  --regis-list regis5
```

启动时间：
```text
2026-05-20 约 10:48
```

链路状态目录：
```text
/duqifei/duqifei/fewshot/exp_chains/cqg_v3_base_singleton_guard_v3ah_lowtail_repeat_20260520_scannet200_gpu7
/duqifei/duqifei/fewshot/exp_chains/cqg_v3_base_singleton_guard_v3ah_lowtail_repeat_20260520_scannetpp_gpu6
```

资源建议：
```text
GPU6/GPU7 当前空闲，适合挂新实验。
GPU1/GPU2/GPU3/GPU4 当前有高显存占用，不建议抢占。
```

预期耗时：
```text
ScanNet++ regis5 约 1 小时；
ScanNet200 regis4 约 1.1 小时；
两者并行约 1.2 小时内可得到结果。
```

## 8. 一句话结论

`v3AG full5` 是一个正结果：v3J base-singleton-guard 在双数据集 full5 平均上均超过 paper，可以升级为论文候选主线；但它仍有低尾 split，尤其 ScanNet++ regis5。下一步先挂 `v3AH lowtail repeat` 验证低尾是否可复现，再决定是直接整理主表，还是做只针对多候选 partial 质量的最小稳定化。
