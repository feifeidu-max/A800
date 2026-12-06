# 原因分析16：CQG-v3B hard-reject 总结与 v3C soft 下一步

生成时间：2026-05-14

本文承接：

- `原因分析13（全网论文调研-Candidate Quality Gate v3）.md`
- `行动路线2（Candidate Quality Gate v3轻量实验路线）.md`
- `原因分析15（CQG-v3完整实验总结与v3B下一步）.md`

本轮新增实验是 `CQG-v3B-lite base-reject regis1`，用新的双卡负载均衡调度器同时跑：

```text
GPU0: ScanNet++ base-reject regis1
GPU1: ScanNet200 base-reject regis1
```

两个任务均已完成。

## 1. 结论

`CQG-v3B hard base-reject` 没有通过验收。

它的有效信号是：ScanNet200 Novel 继续上升，ScanNet++ allAcc 比 no-entropy 略微恢复。

它的问题更关键：hard reject 把 candidate 打得过稀，ScanNet++ mIoU/Base/Novel/HM 全部低于 no-entropy；ScanNet200 虽然 mIoU 接近 Risk-Gated v2，但 Base/allAcc 明显回退。

因此当前判断是：

```text
base-conflict 这个信号有用；
hard reject 的使用方式过强；
下一步不扩 5-regis，先做 soft base-conflict 1-regis 探针。
```

## 2. 最新结果

### 2.1 ScanNet++

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline regis1 | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 |
| CQG-v3 no-entropy regis1 | 0.3770 | 0.6146 | 0.2186 | 0.3225 | 0.5097 | 0.8063 |
| CQG-v3B hard base-reject regis1 | 0.3679 | 0.6068 | 0.2087 | 0.3105 | 0.4694 | 0.8080 |

差值（百分点）：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| hard reject - baseline | -0.98 | -1.23 | -0.80 | -1.06 | -0.55 | -2.06 |
| hard reject - no-entropy | -0.91 | -0.78 | -0.99 | -1.20 | -4.03 | +0.17 |

ScanNet++ 的 hard reject 只把 allAcc 从 no-entropy 的 `0.8063` 拉到 `0.8080`，但 mIoU/HM 明显更差。这说明它确实拦住了一部分会伤整体准确率的点，但同时误杀了太多对 Novel/HM 有贡献的候选。

### 2.2 ScanNet200

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 |
| Risk-Gated Entropy v2 regis1 | 0.4046 | 0.6776 | 0.3318 | 0.4455 | 0.5465 | 0.8196 |
| CQG-v3 no-entropy regis1 | 0.4022 | 0.6835 | 0.3272 | 0.4425 | 0.5453 | 0.8189 |
| CQG-v3B hard base-reject regis1 | 0.4044 | 0.6653 | 0.3348 | 0.4455 | 0.5539 | 0.8119 |

差值（百分点）：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| hard reject - Risk-Gated v2 regis1 | -0.02 | -1.23 | +0.30 | +0.00 | +0.74 | -0.77 |
| hard reject - no-entropy regis1 | +0.22 | -1.82 | +0.76 | +0.30 | +0.86 | -0.70 |

ScanNet200 的结果更像“Base 换 Novel”。hard reject 让 Novel 到 `0.3348`，高于 Risk-Gated v2 regis1 的 `0.3318`，但 Base 从 no-entropy 的 `0.6835` 掉到 `0.6653`，allAcc 也掉到 `0.8119`。

这个方向不适合直接作为主线扩 5-regis。它可能提升小类/novel，但代价是破坏原本最稳的 Base/allAcc。

## 3. 训练日志解释

ScanNet++ 最后一轮训练统计：

```text
rcpl_candidate_size_on_baseline_ignore = 0.0177
rcpl_added_singleton_ratio_on_baseline_ignore = 0.0059
rcpl_added_partial_ratio_on_baseline_ignore = 0.0018
rcpl_cqg_candidate_reject_ratio = 0.9505
rcpl_cqg_base_reject_ratio = 0.4665
```

ScanNet200 最后一轮训练统计：

```text
rcpl_candidate_size_on_baseline_ignore = 0.0163
rcpl_added_singleton_ratio_on_baseline_ignore = 0.0059
rcpl_added_partial_ratio_on_baseline_ignore = 0.0044
rcpl_cqg_candidate_reject_ratio = 0.9237
rcpl_cqg_base_reject_ratio = 0.2306
```

这两个数字组很关键。

ScanNet++ 本来 baseline-ignore 区域就难，v3A no-entropy 已经只留下很少候选；v3B 又在这些候选里 hard reject 了接近一半的 base-conflict 点。最后能进入训练的新增监督太少，模型基本只是在原 baseline 周围轻微扰动，所以 mIoU/HM 没有足够上涨。

ScanNet200 的 base-conflict 比例低很多，只有 `23.06%`，所以 mIoU/HM 没崩，Novel 还有上升。但 Base/allAcc 仍然掉，说明被删掉的候选并不全是噪声，其中一部分可能是有用的边界或中小类补充监督。

## 4. 底层原因

### 4.1 hard reject 把“冲突证据”误当成“错误证据”

当前 base reject 的逻辑是：

```text
如果 VLM top1 是 base 类；
且 base prob 足够高；
且 base prob - novel prob 足够大；
就删除该点所有 novel candidate。
```

这个判断太绝对。VLM 的 base top1 高，不一定表示 novel candidate 错。室内点云里很多 novel 类和 base 类天然共享局部几何，例如：

```text
table / desk / coffee table
chair / office chair / armchair
cabinet / file cabinet / kitchen cabinet / bathroom vanity
shelf / bookshelf
monitor / tv / whiteboard
```

在这些区域，base-conflict 更像“不确定边界”的信号，而不是“必须删除”的信号。直接 hard reject 会把本来可作为弱 partial-label 的点删掉。

### 4.2 ScanNet++ 的问题不是只靠 base reject 能解决

ScanNet++ hard reject 后：

```text
allAcc 只比 no-entropy +0.17pp；
mIoU 比 no-entropy -0.91pp；
HM 比 no-entropy -1.20pp。
```

这说明 ScanNet++ 的 Base/allAcc 失血并不只是“novel candidate 错压 base”。还有两个更深的问题：

1. candidate 本身覆盖太少，删掉后没有足够 Novel/HM 正信号。
2. 高风险类别之间的混淆并不一定表现为 base-vs-novel 冲突，也可能是 novel-vs-novel 或同族家具类互相抢边界。

因此，hard base reject 不能替代 teacher agreement / region consistency。它最多是一个风险调节信号。

### 4.3 ScanNet200 的正信号说明 base-conflict 仍值得保留

ScanNet200 hard reject 的 Novel 是 `0.3348`，比 Risk-Gated v2 regis1 高 `+0.30pp`，比 no-entropy 高 `+0.76pp`。这说明 base-conflict 信号并非无效。

更合理的解释是：

```text
base-conflict 点不应该直接变 hard novel；
但也不应该一律删除；
它应该进入“弱 partial、低权重、禁止 singleton hard”的通道。
```

这正是下一版 v3C 的目的。

## 5. 下一步行动

不继续扩 `CQG-v3B hard base-reject` 到 5-regis。

下一步只做小规模 `regis1` 探针：

```text
CQG-v3C base-soft regis1
ScanNet++: 从 baseline regis1 初始化
ScanNet200: 从 lossfix regis1 初始化
双卡负载均衡调度器自动分配
```

v3C 的改动：

```text
base-conflict 点不删除 candidate；
base-conflict singleton 不允许转 hard label；
base-conflict partial-label loss 权重降到 0.25；
entropy 仍然关闭。
```

验收标准：

ScanNet++：

```text
优先看是否恢复 no-entropy 的 mIoU/HM；
allAcc 不能比 no-entropy 更差；
如果 allAcc 仍只有 0.806-0.808 且 mIoU/HM 继续低，则 base-conflict 这条轻量线暂停。
```

ScanNet200：

```text
如果 Novel 保持高于 no-entropy，同时 Base/allAcc 比 hard reject 回升，则 v3C 有扩 5-regis 的价值；
如果仍然 Base/allAcc 掉，ScanNet200 继续保留 CQG-v3 no-entropy 或 Risk-Gated v2，不扩 v3C。
```

若 v3C 仍不通过，下一步不再调 base reject 阈值，而是进入 `原因分析13` 里更系统的路线：

```text
离线 teacher agreement cache；
region / superpoint consistency；
class-balanced candidate quota。
```

## 6. 已做代码更新

新增软 base-conflict 支持：

```text
rcpl_cqg_base_reject_mode = "soft_weight"
rcpl_cqg_base_conflict_partial_weight = 0.25
```

新增配置：

```text
gfs-vl-rcpl-incremental-exp/configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_soft.py
gfs-vl-rcpl-incremental-exp/configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_soft.py
```

负载均衡调度器已支持：

```text
python scripts/run_cqg_v3_base_reject_balanced_chain.py --variant base_soft
```

## 7. 数据来源

- `exp_chains/cqg_v3_base_reject_balanced_20260514/chain_state.json`
- `gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_base_reject_regis1_from_baseline_20260514_attempt01_bs12_chunk32768/train.log`
- `gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_base_reject_regis1_from_lossfix_20260514_attempt01_bs12_chunk32768/train.log`
