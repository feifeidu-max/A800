# 原因分析34：CQG-v3J-current 结果复盘与 v3O 九方法重启计划

生成时间：2026-05-18

本文承接：

- `原因分析32（CQG-v3L-lightboost失败分析与v3M-wide-singleton计划）.md`
- `原因分析33（CQG-v3M-wide-singleton失败分析与v3J-full5收束计划）.md`

本轮用户要求：当前第一个 `regis1` 已经跑完后，先整理结果并系统性分析原因，再重新形成九种不同方法，写入新的原因分析 md，最后重新挂起九种方法的 `regis1` 训练。本文的结论与计划只采用官方口径：

```text
官方 baseline 使用论文原文 GFS-VL (ours)
batch size = 12
rcpl_similarity_chunk_size = 32768
OOM 也不降 bs / 不改 chunk
当前只做 regis1 probe，不直接 full5
每个方法都从旧初始化 checkpoint 启动，不串接上一个方法的输出
目标优先 HM / Novel，允许适度牺牲 Base，但 HM 必须高于官方 baseline
```

## 1. 当前完成实验

当前完成的是 `CQG-v3J base-singleton-guard` 的双数据集 `regis1`，来自此前 full5 链里的第一个 stage，但实际训练列表固定为 `regis_train_list=[regis1]`。

| 数据集 | exp | 状态 | bs | chunk | OOM | 结束时间 |
|---|---|---:|---:|---:|---|---|
| ScanNet200 | `scannet200_k5_rcpl_cqg_v3_base_singleton_guard_regis1_full5_official_bs12_chunk32768_20260518_v3j` | success | 12 | 32768 | 无 | 2026-05-18 13:37:17 |
| ScanNet++ | `scannetpp_k5_rcpl_cqg_v3_base_singleton_guard_regis1_full5_official_bs12_chunk32768_20260518_v3j` | success | 12 | 32768 | 无 | 2026-05-18 13:24:57 |

旧的 v3N sweep 已经在 M01 完成后自动推进到旧 M02；由于本轮需要重做九方法计划，这条旧队列已停止，并标记为 `stopped_by_replan_after_m01`。旧 M02 没有完成评估，不进入本文结论。

## 2. 结果汇总

官方 baseline 继续使用论文原文 `GFS_VL_PAPER_RESULTS.md`：

| 数据集 | 方法 | mIoU | Base | Novel | HM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | paper GFS-VL | 0.3923 | 0.6757 | 0.3167 | 0.4312 |
| ScanNet200 | v3J current regis1 | 0.3956 | 0.6728 | 0.3216 | 0.4352 |
| ScanNet++ | paper GFS-VL | 0.3702 | 0.6005 | 0.2166 | 0.3182 |
| ScanNet++ | v3J current regis1 | 0.3808 | 0.6182 | 0.2225 | 0.3273 |

相对官方 baseline 的变化：

| 数据集 | ΔmIoU | ΔBase | ΔNovel | ΔHM | 判断 |
|---|---:|---:|---:|---:|---|
| ScanNet200 | +0.33pp | -0.29pp | +0.49pp | +0.40pp | 弱正向，Base trade-off 可接受 |
| ScanNet++ | +1.06pp | +1.77pp | +0.59pp | +0.91pp | 明确正向 |

与之前 v3J 复跑高点相比，当前结果偏低。之前记录的 v3J 复跑约为：ScanNet200 `0.3988/0.6733/0.3256/0.4389`，ScanNet++ `0.3848/0.6200/0.2280/0.3334`。因此，当前不能说 v3J 的这个单次结果已经是最好点；更合理的结论是：在官方 bs/chunk 与旧初始化下，`singleton-only` 保护仍然是双数据集正向，但单次 regis1 存在明显波动。

## 3. 训练统计信号

取最后一个训练 epoch 的 `Train result` 作为机制观察口径：

| 数据集 | candidate_size | on_baseline_ignore | added_singleton | added_partial | base_conflict | singleton_blocked | partial_weight | partial_loss_scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | 0.3288 | 1.1238 | 0.0075 | 0.0171 | 0.2310 | 0.0004 | 1.0000 | 0.0072 |
| ScanNet++ | 0.9295 | 2.0551 | 0.0177 | 0.0557 | 0.4659 | 0.0019 | 1.0000 | 1.0000 |

这里有两个关键差异。

第一，ScanNet++ 的候选池密度远高于 ScanNet200。`on_baseline_ignore=2.0551`、`added_partial=0.0557`，说明 Novel 主要收益来自较密的 partial candidate pool。这个池子同时也带来更高 `base_conflict=0.4659`，因此把错误 singleton hard label 阻断掉，会比在 ScanNet200 上更有价值。

第二，ScanNet200 的 partial loss 在当前口径下实际缩放很小，`partial_loss_scale=0.0072`；ScanNet++ 则是 `1.0000`。这解释了为什么 partial boost/downweight 系列在两个数据集上表现不一致：同样的 partial 调权，在 200 上可能只是弱扰动，在 ++ 上就是直接改主监督结构。

## 4. 系统性原因分析

### 4.1 为什么 v3J-current 仍然有效

v3J 的有效点不在于“增强 Novel candidate”，而在于只做一个很窄的保护动作：

```text
保留 no-entropy / 原 candidate set；
不动 partial candidate 权重；
只在 strong base-conflict 且 singleton 的情况下，阻断其变成 hard label。
```

这会减少最危险的错误监督：把本来更像 base 的点，因为 candidate 集合只剩一个 novel 类，而强行转成 novel hard label。这个错误一旦发生，比 partial candidate 的噪声更尖锐，因为 hard label 的梯度方向更确定。v3J 的收益来自去掉这种尖锐错误，而不是引入新的强监督。

### 4.2 为什么之前有些实验高、有些低

近期实验可以分成四类。

`singleton-only` 类：v3J/current 是双数据集正向，但不同 run 的数值有波动。它说明机制方向靠谱，但单次 regis1 不能当最终强结论。

`partial boost/downweight` 类：v3K 在 ScanNet200 一度很高，但 v3K/v3L 在 ScanNet++ 明显伤 Novel/HM。根因是 partial candidate 是混合池：里面有真 novel、边界点、base 误覆盖和多候选噪声。对这个池子直接加权会把对的和错的一起放大，尤其 ScanNet++ 的 partial loss scale 为 1.0，风险最大。

`confidence / candidate cap` 类：它们可能有效，但必须极轻。候选池里确实有低置信和大 candidate-count 噪声；但过筛会伤 Novel 覆盖，所以只能测试 floor=0.03、cap=4 这种小动作。

`region / teacher` 类：此前强 region 或 teacher agreement 容易过筛、成本高，也容易形成数据集依赖。它们不应作为主线，但可以保留一个超轻 region prior，验证“只作为弱先验、不做 downweight/block”时是否还有正向。

### 4.3 当前结论的强弱边界

强结论：

```text
当前最稳路线是保护 singleton hard label，而不是调 partial loss 权重。
```

中等强度结论：

```text
v3J 在双数据集 official bs12/chunk32768 下相对论文 baseline 为正向。
```

不能下的结论：

```text
不能说 v3J 当前阈值 0.55/0.10 已经最优；
不能把之前 v3J 高点当成必然可复现；
不能因为 ScanNet200 某次 partial boost 高，就把 partial boost 作为通用路线。
```

## 5. 下一步行动：v3O 九方法 regis1 sweep

本轮重新形成九种方法，全部使用同一套参数在 ScanNet200 和 ScanNet++ 上验证，不做数据集专属调参。

| 编号 | 方法 | 核心变化 | 目的 |
|---|---|---|---|
| M01 | `prob50-margin10 singleton` | base prob 0.55 -> 0.50，margin 保持 0.10 | 只扩大概率边界 |
| M02 | `prob55-margin05 singleton` | prob 保持 0.55，margin 0.10 -> 0.05 | 只扩大 margin 边界 |
| M03 | `prob50-margin05 wide singleton` | prob 0.50，margin 0.05 | 双向扩大，复核 v3M 思路 |
| M04 | `prob60-margin10 strict-prob singleton` | prob 0.60，margin 0.10 | 检查 v3J 是否过度阻断 |
| M05 | `prob55-margin15 strict-margin singleton` | prob 0.55，margin 0.15 | 检查 margin 更严是否更稳 |
| M06 | `no-top1 singleton` | 阈值同 v3J，但不要求 base 是 teacher top1 | 检查 top1 条件是否漏掉 base-conflict |
| M07 | `low-conf-floor03` | 只移除 conf < 0.03 / risk conf < 0.06 | 极轻低置信清理 |
| M08 | `candidate-cap4` | max candidate=4，risk max=3 | 极轻多候选清理 |
| M09 | `region-prior-ultralight` | region prior strength=0.05，不 downweight / 不 block | 只测弱空间先验 |

统一执行方式：

```text
ScanNet200: GPU0
ScanNet++ : GPU5
每个方法两个数据集并行；
方法之间串行；
bs=12；
chunk=32768；
OOM 只等待并用相同 bs/chunk 重试；
不自动降 bs；
不自动改 chunk；
每个方法都从旧初始化 checkpoint 启动。
```

验收规则：

```text
强通过：
  双数据集 HM 都高于官方 baseline，且平均 HM 高于 v3J-current。

候选通过：
  双数据集 HM 都高于官方 baseline，但平均 HM 只与 v3J-current 接近。
  这种情况需要 repeat regis1，而不是直接 full5。

失败：
  任一数据集 HM 低于官方 baseline；
  或 ScanNet++ Novel 明显低于 0.2166；
  或提升只来自 Base，Novel/HM 不动。
```

后续动作：

```text
1. 跑完 v3O 九方法 regis1 sweep。
2. 只按官方 paper baseline 与 v3J-current 评价，不引用用户旧 5regis baseline。
3. 如果出现一个双数据集稳定胜出的候选，先做一次 regis1 repeat。
4. repeat 仍成立后，再考虑 full5。
5. 如果九方法都只是接近 v3J-current，则收束到 v3J，并把后续精力放到复现稳定性与 full5 均值。
```

## 6. 已落地文件

新增配置：

```text
gfs-vl-rcpl-incremental-exp/configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3o_*.py
gfs-vl-rcpl-incremental-exp/configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3o_*.py
```

新增启动脚本：

```text
scripts/run_cqg_v3o_method_sweep_regis1_chain.py
```

计划状态文件：

```text
exp_chains/cqg_v3o_method_sweep_regis1_20260518_v3o_nine_methods_after_v3j_m01/chain_state.json
```
