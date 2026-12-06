# 原因分析28：CQG-v3I 失败分析与 v3J singleton-only 计划

生成时间：2026-05-18

本文承接：

- `原因分析27（CQG-v3 logging-only P0总结与v3I最小质量门控计划）.md`
- `行动路线3（候选质量主线与下一阶段执行计划）.md`
- `原因分析26（region路线阶段总结与官方口径收束计划）.md`

本文只讨论刚完成的 `CQG-v3I base-soft-guard` 双数据集 regis1 结果。后续挂起训练不反过来影响本文结论。

## 1. 实验口径

这轮 v3I 使用统一、正式口径：

| 数据集 | exp | bs | chunk | regis | 训练状态 | 评估说明 |
|---|---|---:|---:|---|---|---|
| ScanNet200 | `scannet200_k5_rcpl_cqg_v3_base_soft_guard_regis1_bs12_chunk32768_20260518_v3i` | 12 | 32768 | regis1 | 20 epoch 完成，已保存 `regis1_model_last.pth` | 原 after-train eval 因 `BrokenPipeError` 中断，已用保存权重补评估 |
| ScanNet++ | `scannetpp_k5_rcpl_cqg_v3_base_soft_guard_regis1_bs12_chunk32768_20260518_v3i` | 12 | 32768 | regis1 | 20 epoch 完成，已保存 `regis1_model_last.pth` | 原 after-train eval 因 `BrokenPipeError` 中断，已用保存权重补评估 |

`BrokenPipeError` 发生在训练结束后的 precise evaluation dataloader 启动阶段，不是训练 OOM，也不是权重损坏。两边均使用同一个 `model/regis1_model_last.pth` 进行 standalone test 补评估。

## 2. 先说结论

v3I 不成立，不扩 full5。

它验证了一个负结论：

```text
strong base conflict 不能直接等价为“应该削弱 partial novel supervision”。
```

v3I 的设计是：

```text
不删除 candidate；
不做 confidence / margin gate；
不做 quota；
不做 teacher agreement；
不做 region；
只在 strong base conflict 点：
1. 阻断 singleton hard label；
2. 将 partial loss 权重从 1.00 下调到 0.50。
```

实际结果说明，第 2 点是主要问题。它确实在 ScanNet++ 上把 Base 拉回来了，但代价是 Novel/HM 被明显压坏；在 ScanNet200 上也没有带来稳定收益。

因此下一步不应该继续加强 base conflict 的 partial downweight，也不应该回到 region / teacher / quota 的复杂组合。下一步只做一个最小消融：

```text
CQG-v3J base-singleton-guard

保留 P0/no-entropy 的 candidate 与 partial loss；
只阻断 strong base conflict singleton 的 hard-label 转换；
不下调 partial loss。
```

这个实验的意义不是追求大涨点，而是隔离问题源：

```text
如果 v3J 接近 P0，说明 v3I 失败主要来自 partial downweight；
如果 v3J 也不如 P0，说明 online base-conflict gate 本身价值很小；
如果 v3J 在不伤 Novel/HM 的情况下恢复 Base/allAcc，才说明 singleton hard label 是值得保留的最小保护。
```

## 3. 完成结果汇总

### 3.1 ScanNet200

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 | 主基线 |
| P0 logging-only regis1 | 0.3984 | 0.6750 | 0.3247 | 0.4384 | 0.5459 | 0.8167 | no-entropy 行为 + CQG 统计 |
| v3I base-soft-guard regis1 | 0.3908 | 0.6612 | 0.3187 | 0.4300 | 0.5495 | 0.8024 | 本轮完成 |

v3I 相对 baseline 5-regis avg：

```text
mIoU  -0.23pp
Base  -1.78pp
Novel +0.18pp
HM    -0.20pp
mAcc  +0.10pp
allAcc -1.01pp
```

v3I 相对 P0：

```text
mIoU  -0.76pp
Base  -1.38pp
Novel -0.60pp
HM    -0.84pp
mAcc  +0.36pp
allAcc -1.43pp
```

ScanNet200 的结论很直接：v3I 不仅没有超过 P0，连 baseline avg 的 Base/allAcc 也没守住。它不是一个值得 full5 的方向。

### 3.2 ScanNet++

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline regis1 | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 | 主基线 |
| no-entropy regis1 chunk32768 control | 0.3636 | 0.5869 | 0.2146 | 0.3143 | 0.4991 | 0.7959 | 官方 chunk 控制 |
| P0 logging-only regis1 | 0.3713 | 0.5939 | 0.2230 | 0.3242 | 0.5053 | 0.7960 | no-entropy 行为 + CQG 统计 |
| v3I base-soft-guard regis1 | 0.3642 | 0.6156 | 0.1967 | 0.2981 | 0.4746 | 0.8065 | 本轮完成 |

v3I 相对 baseline regis1：

```text
mIoU  -1.35pp
Base  -0.35pp
Novel -2.00pp
HM    -2.30pp
mAcc  -0.03pp
allAcc -2.21pp
```

v3I 相对 P0：

```text
mIoU  -0.71pp
Base  +2.17pp
Novel -2.63pp
HM    -2.61pp
mAcc  -3.07pp
allAcc +1.05pp
```

ScanNet++ 的结果更有诊断价值：v3I 把 Base 从 P0 的 `0.5939` 拉到 `0.6156`，接近 baseline；但 Novel 从 `0.2230` 掉到 `0.1967`，HM 从 `0.3242` 掉到 `0.2981`。这不是稳定改进，而是把训练目标重新推回 Base 侧。

## 4. 关键统计对照

| 数据集/方法 | candidate_size | on_baseline_ignore | baseline_ignore | added_singleton | added_partial | partial_to_hard | base_conflict | singleton_blocked | partial_weight_mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 P0 | 0.3176 | 1.0871 | 0.3009 | 0.0076 | 0.0163 | 0.0070 | 0.2221 | 0.0000 | 1.0000 |
| ScanNet200 v3I | 0.3263 | 1.1132 | 0.3005 | 0.0085 | 0.0163 | 0.0066 | 0.2245 | 0.0006 | 0.9170 |
| ScanNet++ P0 | 0.8607 | 1.9674 | 0.4452 | 0.0207 | 0.0578 | 0.0446 | 0.3998 | 0.0000 | 1.0000 |
| ScanNet++ v3I | 0.8763 | 1.9771 | 0.4497 | 0.0196 | 0.0532 | 0.0422 | 0.3961 | 0.0028 | 0.8290 |

这张表说明三件事。

第一，v3I 没有真正清理 candidate。`candidate_size` 和 `on_baseline_ignore` 与 P0 几乎同量级，甚至略高。它的主要作用不是让候选更干净，而是改变这些候选进入 loss 的力度。

第二，`singleton_blocked` 非常小。ScanNet200 只有 `0.0006`，ScanNet++ 只有 `0.0028`。这说明 singleton hard label 可能不是主噪声源，至少不是 v3I 结果变化的主因。

第三，`partial_weight_mean` 明显下降，尤其 ScanNet++ 从 `1.0000` 降到 `0.8290`。考虑到 ScanNet++ 的 `partial_to_hard=0.0422` 本来就远高于 ScanNet200，这个降权会直接削弱 Novel 学习信号。

## 5. 结果形成的系统性原因

### 5.1 base conflict 是危险信号，但不是删除或降权标签

`base_conflict` 的含义是 teacher 在某个点上仍然强烈偏向 base 类，同时 RCPL 又给出了 novel candidate。这个信号确实提示风险，但它不是高精度噪声标签。

这类点里至少混有三种情况：

```text
1. 真正的 base 点：继续施加 novel partial 会伤 Base；
2. novel / base 边界点：teacher 偏 base，但 novel candidate 仍有价值；
3. 难例 novel 点：baseline 无法接收，teacher 仍被 base prior 吸住。
```

v3I 用同一个 `partial_weight=0.50` 覆盖了这三类点，于是会把第 2 类和第 3 类的有用 Novel 梯度一起压掉。

### 5.2 ScanNet++ 更容易被 partial downweight 影响

ScanNet++ 的候选密度和 partial 比例都高于 ScanNet200。P0 已经显示：

```text
candidate_size: 0.8607 vs 0.3176
candidate_on_baseline_ignore: 1.9674 vs 1.0871
partial_to_hard: 0.0446 vs 0.0070
base_conflict: 0.3998 vs 0.2221
```

因此同样一个 `base_conflict partial downweight`，在 ScanNet++ 上会覆盖更大的有效监督面积。它恢复 Base 是合理的，但 Novel/HM 下滑也几乎必然。

### 5.3 v3I 在 ScanNet200 也没有稳住，说明不是单纯的 ++ 特例

如果 v3I 只是在 ScanNet++ 上表现为 Base/Novel 交换，而 ScanNet200 明显变好，还可以理解为数据集差异。但 ScanNet200 上 v3I 相对 P0 也是全面低于主指标：

```text
mIoU -0.76pp
Base -1.38pp
Novel -0.60pp
HM -0.84pp
allAcc -1.43pp
```

这说明当前这种在线 partial downweight 并不是一个通用改进。它不是“对 ScanNet++ 太强”，而是机制本身没有证明能提高 candidate quality。

## 6. 这轮之后应停止什么

停止以下方向作为主路线：

```text
1. 继续加大 base-conflict partial downweight；
2. 把 v3I 扩 full5；
3. 为了救 v3I 重新做数据集专属阈值；
4. 回到 region / teacher / quota 的组合式修补；
5. 只看 Base/allAcc 回升而忽略 Novel/HM 掉点。
```

v3I 的价值是帮我们排除一个假设：

```text
“strong base conflict 点只要统一降 partial loss，就能同时保 Base 和 Novel”
```

这个假设不成立。

## 7. 下一步行动：v3J base-singleton-guard

下一步仍然只挂 regis1，双数据集，官方口径：

```text
batch_size = 12
rcpl_similarity_chunk_size = 32768
regis_train_list = [regis1]
epoch = 20
eval_epoch = 20
不改 bs
不改 chunk
不做 rebatch
不做 auto speedup
不挂 full5
```

新实验：

```text
CQG-v3J base-singleton-guard
```

机制：

```text
rcpl_cqg_enable = True
rcpl_cqg_logging_only = False

rcpl_cqg_base_reject_enable = True
rcpl_cqg_base_reject_prob = 0.55
rcpl_cqg_base_reject_margin = 0.10
rcpl_cqg_base_reject_require_top1 = True
rcpl_cqg_base_reject_mode = "singleton_block"
rcpl_cqg_base_conflict_partial_weight = 1.00

confidence / margin gate = 关闭
candidate-count gate = 关闭
quota = 关闭
teacher agreement = 关闭
region = 关闭
```

也就是说，v3J 只做一件事：

```text
如果某个点只有一个 novel candidate，
但 teacher 同时给出 strong base conflict，
则不把这个点转成 hard label；
它不会下调多候选 partial loss。
```

## 8. v3J 验收标准

v3J 不是为了证明新路线已经成功，而是为了完成 v3I 的最小消融。

ScanNet200：

```text
优先对照 P0：0.3984 / 0.6750 / 0.3247 / 0.4384 / 0.5459 / 0.8167
至少不能像 v3I 一样全面低于 P0；
若 Novel/HM 接近 P0，同时 Base/allAcc 不继续掉，才算 singleton-only 有保留价值。
```

ScanNet++：

```text
优先对照 P0：0.3713 / 0.5939 / 0.2230 / 0.3242 / 0.5053 / 0.7960
Novel/HM 不能像 v3I 一样跌到 0.1967 / 0.2981；
若 Base/allAcc 比 P0 略好，同时 Novel/HM 保住，才算通过。
```

失败后的路线：

```text
如果 v3J 仍不如 P0：
    online base-conflict gate 阶段性收束；
    下一步转向 offline candidate cache / candidate-quality audit。

如果 v3J 接近 P0 但没有改善：
    保留 P0/no-entropy 作为当前参考；
    不扩 full5；
    转离线候选质量统计。

如果 v3J 同时保住 Novel/HM 并恢复 Base/allAcc：
    先做一次 regis1 复跑确认稳定性；
    不直接 full5。
```

## 9. 本轮落地文件

新增配置：

```text
gfs-vl-rcpl-incremental-exp/configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard.py
gfs-vl-rcpl-incremental-exp/configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard.py
```

新增启动脚本：

```text
scripts/run_cqg_v3_base_singleton_guard_chain.py
```

计划挂起的实验名：

```text
scannet200_k5_rcpl_cqg_v3_base_singleton_guard_regis1_bs12_chunk32768_20260518_v3j
scannetpp_k5_rcpl_cqg_v3_base_singleton_guard_regis1_bs12_chunk32768_20260518_v3j
```

## 10. 执行记录

已按本文计划挂起 v3J 双数据集 regis1：

| 数据集 | GPU | supervisor PID | train PID | 状态 |
|---|---:|---:|---:|---|
| ScanNet200 | 0 | 3662616 | 3662680 | running |
| ScanNet++ | 5 | 3662617 | 3662683 | running |

启动链：

```text
scripts/run_cqg_v3_base_singleton_guard_chain.py
```

链路状态：

```text
exp_chains/cqg_v3_base_singleton_guard_20260518_v3j/chain_state.json
```

当前确认项：

```text
batch_size = 12
rcpl_similarity_chunk_size = 32768
rcpl_cqg_base_reject_mode = "singleton_block"
rcpl_cqg_base_conflict_partial_weight = 1.00
regis_train_list = [regis1]
```

一句话总结：v3I 证明“base conflict 上统一压 partial loss”不是通用解法；下一步只隔离 singleton hard-label 风险，做 v3J 最小消融。如果 v3J 也不能优于 P0，online gate 路线就应该收束到离线候选质量分析。
