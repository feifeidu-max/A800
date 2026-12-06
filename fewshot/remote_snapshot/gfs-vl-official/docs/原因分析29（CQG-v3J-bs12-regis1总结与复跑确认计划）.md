# 原因分析29：CQG-v3J bs12 regis1 总结与复跑确认计划

生成时间：2026-05-18

本文承接：

- `原因分析28（CQG-v3I失败分析与v3J-singleton-only计划）.md`
- `原因分析27（CQG-v3 logging-only P0总结与v3I最小质量门控计划）.md`
- `行动路线3（候选质量主线与下一阶段执行计划）.md`

本文只讨论已经完成的 `CQG-v3J base-singleton-guard` 双数据集 regis1 结果。后续挂起训练只作为执行记录，不反过来改变本轮结论。

## 1. 实验口径

本轮 v3J 是正式口径下的双数据集 regis1 probe：

| 数据集 | exp | 状态 | attempt | bs | chunk | OOM / fallback | 结束时间 |
|---|---|---:|---:|---:|---:|---|---|
| ScanNet200 | `scannet200_k5_rcpl_cqg_v3_base_singleton_guard_regis1_bs12_chunk32768_20260518_v3j` | success | 1 | 12 | 32768 | 无 | 2026-05-18 06:17:52 |
| ScanNet++ | `scannetpp_k5_rcpl_cqg_v3_base_singleton_guard_regis1_bs12_chunk32768_20260518_v3j` | success | 1 | 12 | 32768 | 无 | 2026-05-18 06:06:16 |

固定条件：

```text
batch_size = 12
rcpl_similarity_chunk_size = 32768
regis_train_list = [regis1]
epoch = 20
eval_epoch = 20
num_worker = 8
不改 bs
不改 chunk
不做 rebatch
不做 auto speedup
```

v3J 机制：

```text
rcpl_cqg_enable = True
rcpl_cqg_logging_only = False
rcpl_cqg_base_reject_enable = True
rcpl_cqg_base_reject_mode = "singleton_block"
rcpl_cqg_base_conflict_partial_weight = 1.00

confidence / margin gate = 关闭
candidate-count gate = 关闭
quota = 关闭
teacher agreement = 关闭
region = 关闭
```

也就是说，v3J 只阻断 strong base conflict 下的 singleton hard label，不删除 candidate，也不下调 partial loss。

baseline 口径说明：

```text
从本文开始，baseline 默认统一使用原文官方结果：
ScanNet200 5-shot GFS-VL (ours): 67.57 / 31.67 / 39.23 / 43.12
ScanNet++ 5-shot GFS-VL (ours): 60.05 / 21.66 / 37.02 / 31.82

即：
Base / Novel / mIoU / HM 以论文为主基线；
mAcc / allAcc 原文未给出，只保留为本地辅助参考，不作为主结论基线。
```

## 2. 总结论

v3J 是当前 CQG 线上干预里最值得保留的一轮正向信号，但还不是可以直接 full5 的最终结论。

它证明了一个关键判断：

```text
v3I 的主要问题不是 base-conflict 信号本身，而是把 base-conflict 直接用于 partial loss downweight。
```

v3I 把 strong base conflict 区域的 partial loss 权重压到 0.50，ScanNet++ 的 Novel/HM 直接被压坏。v3J 把 `partial_weight_mean` 恢复为 1.00，只阻断极少量高风险 singleton hard label 后，两个数据集都明显摆脱了 v3I 的失败形态。

但 v3J 的收益仍是 trade-off 型：

```text
ScanNet200：mIoU / Novel / HM 高于论文 baseline 和 P0，但 Base 低于论文 baseline / P0。
ScanNet++：四项主指标整体高于论文 baseline，但 allAcc 仍只宜相对本地参考线讨论。
```

因此本轮结论应写成：

```text
singleton-only base conflict guard 是有效的最小干预候选；
它优于 partial downweight；
但需要 regis1 复跑确认稳定性，不直接扩 full5。
```

## 3. 结果汇总

### 3.1 ScanNet200

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| 官方 baseline 5-shot paper | 0.3923 | 0.6757 | 0.3167 | 0.4312 | - | - | 原文 `GFS-VL (ours)` |
| P0 logging-only regis1 | 0.3984 | 0.6750 | 0.3247 | 0.4384 | 0.5459 | 0.8167 | no-entropy 行为 + CQG 统计 |
| v3I base-soft-guard regis1 | 0.3908 | 0.6612 | 0.3187 | 0.4300 | 0.5495 | 0.8024 | partial downweight 失败线 |
| v3J singleton-guard regis1 | 0.4002 | 0.6627 | 0.3303 | 0.4408 | 0.5445 | 0.8139 | 本轮完成 |

v3J 相对官方 baseline：

```text
mIoU  +0.79pp
Base  -1.30pp
Novel +1.36pp
HM    +0.76pp
```

v3J 相对 P0：

```text
mIoU  +0.18pp
Base  -1.23pp
Novel +0.56pp
HM    +0.24pp
mAcc  -0.14pp
allAcc -0.28pp
```

v3J 相对 v3I：

```text
mIoU  +0.94pp
Base  +0.15pp
Novel +1.16pp
HM    +1.08pp
mAcc  -0.50pp
allAcc +1.15pp
```

ScanNet200 的结果说明：v3J 不是简单恢复 Base 的方法，而是更偏向释放 Novel/HM。它相对论文 baseline 与 P0 都有 mIoU/Novel/HM 增益，但 Base 仍低于论文 baseline，且 allAcc 也没有形成足够强的独立支撑，所以不能直接进入 full5。

### 3.2 ScanNet++

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| 官方 baseline 5-shot paper | 0.3702 | 0.6005 | 0.2166 | 0.3182 | - | - | 原文 `GFS-VL (ours)` |
| no-entropy chunk32768 control | 0.3636 | 0.5869 | 0.2146 | 0.3143 | 0.4991 | 0.7959 | 官方 chunk 控制 |
| P0 logging-only regis1 | 0.3713 | 0.5939 | 0.2230 | 0.3242 | 0.5053 | 0.7960 | no-entropy 行为 + CQG 统计 |
| v3I base-soft-guard regis1 | 0.3642 | 0.6156 | 0.1967 | 0.2981 | 0.4746 | 0.8065 | partial downweight 失败线 |
| v3J singleton-guard regis1 | 0.3766 | 0.6118 | 0.2198 | 0.3234 | 0.4849 | 0.8047 | 本轮完成 |

v3J 相对官方 baseline：

```text
mIoU  +0.64pp
Base  +1.13pp
Novel +0.32pp
HM    +0.52pp
```

v3J 相对 P0：

```text
mIoU  +0.53pp
Base  +1.79pp
Novel -0.32pp
HM    -0.08pp
mAcc  -2.04pp
allAcc +0.87pp
```

v3J 相对 v3I：

```text
mIoU  +1.24pp
Base  -0.38pp
Novel +2.31pp
HM    +2.53pp
mAcc  +1.03pp
allAcc -0.18pp
```

ScanNet++ 的结果比 ScanNet200 更支持 v3J：按论文官方四项主指标看，它已经整体高于 baseline；同时它明显修复了 v3I 的 Novel/HM 崩塌。但原文没有给出 mAcc/allAcc，所以这两项只能相对本地 no-entropy / P0 参考线讨论，不能再写成“低于官方 baseline”。

## 4. 关键训练统计

| 数据集/方法 | candidate_size | on_baseline_ignore | baseline_ignore | added_singleton | added_partial | partial_to_hard | base_conflict | singleton_blocked | partial_weight_mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 P0 | 0.3176 | 1.0871 | 0.3009 | 0.0076 | 0.0163 | 0.0070 | 0.2221 | 0.0000 | 1.0000 |
| ScanNet200 v3I | 0.3263 | 1.1132 | 0.3005 | 0.0085 | 0.0163 | 0.0066 | 0.2245 | 0.0006 | 0.9170 |
| ScanNet200 v3J | 0.3207 | 1.1100 | 0.2954 | 0.0079 | 0.0165 | 0.0067 | 0.2297 | 0.0006 | 1.0000 |
| ScanNet++ P0 | 0.8607 | 1.9674 | 0.4452 | 0.0207 | 0.0578 | 0.0446 | 0.3998 | 0.0000 | 1.0000 |
| ScanNet++ v3I | 0.8763 | 1.9771 | 0.4497 | 0.0196 | 0.0532 | 0.0422 | 0.3961 | 0.0028 | 0.8290 |
| ScanNet++ v3J | 0.8239 | 1.9165 | 0.4384 | 0.0244 | 0.0677 | 0.0520 | 0.4022 | 0.0038 | 1.0000 |

这张表给出本轮最重要的因果证据。

第一，v3J 并没有靠大规模删除 candidate 获益。`candidate_size`、`on_baseline_ignore` 与 P0/v3I 同量级，ScanNet++ 甚至仍然保持很高 candidate 密度。它不是一个强过滤器。

第二，v3J 的 `singleton_blocked` 很小。ScanNet200 为 `0.0006`，ScanNet++ 为 `0.0038`。这个比例小，但它阻断的是 singleton hard label，而 hard label 的梯度比 partial loss 更尖锐，所以少量高风险 hard label 被阻断，也可能带来可见的稳定性变化。

第三，v3J 和 v3I 的核心差异是 `partial_weight_mean`。v3I 在 ScanNet++ 上降到 `0.8290`，Novel/HM 随之大幅下滑；v3J 恢复到 `1.0000` 后，Novel/HM 回到接近 P0 且高于论文 baseline 的区间。这说明 strong base conflict 可以用来保护 singleton hard label，但不适合无差别压制 partial supervision。

## 5. 结果形成的系统性原因

### 5.1 strong base conflict 是风险信号，不是 partial 删除信号

strong base conflict 的含义是 teacher 对某个点仍有强 base evidence，同时 RCPL 给出了 novel candidate。这个信号确实能提示 hard-label 风险，但它不能简单等价为“novel partial 都不可信”。

这类点里混有三种样本：

```text
1. 真 base 点：继续注入 novel supervision 会伤 Base；
2. base / novel 边界点：teacher 偏 base，但 novel candidate 仍有学习价值；
3. 难例 novel 点：baseline 无法接收，teacher 仍被 base prior 吸住。
```

v3I 把三类点都做 partial downweight，于是 Novel/HM 被压坏。v3J 只拦 singleton hard label，相当于只处理最尖锐、最容易造成错误确认偏差的部分，因此更稳。

### 5.2 singleton hard label 的风险小而集中

从比例看，singleton blocked 极小，很容易误判为“不重要”。但 hard label 的影响不是按数量线性看的。

singleton candidate 一旦被转成 hard pseudo label，训练目标就从“候选集合内即可”变成“必须预测这一类”。如果这个点又同时有 strong base evidence，错误 singleton 会比普通 partial candidate 更容易把边界拉歪。

因此 v3J 的合理性在于：

```text
不动大面积 partial signal；
只拦少量强冲突 singleton hard label；
保留 Novel/HM 的学习信号；
降低最尖锐的错误确认。
```

这正好解释了为什么 v3J 能修复 v3I 的 Novel/HM 掉点。

### 5.3 ScanNet200 与 ScanNet++ 的收益形态不同，但机制是一致的

ScanNet200 的 candidate 更稀疏，`partial_to_hard=0.0067`，新增监督占比低。v3J 在这里主要表现为 Novel/HM 小幅释放，但 Base 仍然低于论文 baseline/P0。这说明 200 的问题不只是少量 singleton hard label，还有新增 candidate 对 Base 边界的持续轻微扰动。

ScanNet++ 的 candidate 更密，`partial_to_hard=0.0520`，`base_conflict=0.4022`。它对 partial downweight 极其敏感，所以 v3I 失败明显；v3J 恢复 partial weight 后，Novel/HM 立刻回来。++ 的结果更明确地证明了“不要压 partial”的判断。

两个数据集不是需要不同路线，而是同一机制在不同 candidate 密度下表现不同：

```text
ScanNet200：弱监督扰动较小，v3J 带来 Novel/HM 增益，但 Base 仍需复核。
ScanNet++：弱监督冲突较大，v3J 明显优于 v3I，但 allAcc 仍未完全恢复。
```

### 5.4 为什么不能直接 full5

v3J 有正向价值，但还有三个风险：

```text
1. 它仍是单个 regis1 结果，需要确认不是随机波动；
2. ScanNet200 的 Base 相对论文 baseline / P0 仍低；
3. ScanNet++ 虽然四项主指标高于论文 baseline，但本地 allAcc 仍未形成足够强的稳定性证据。
```

如果现在直接 full5，可能得到一个“Novel/HM 更好，但 Base/allAcc 持续低”的长链结果。这样的 full5 成本高，结论也不够干净。

更合理的推进顺序是：

```text
先双数据集 regis1 复跑确认稳定性；
若复跑仍保持同向收益，再考虑更长 regis 链；
若复跑不稳，v3J 只能作为现象证据，主线回到 offline candidate-quality。
```

## 6. 下一步行动

下一步执行 `CQG-v3J base-singleton-guard rerun1`，仍然只跑 regis1，双数据集同步，完全官方口径：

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

复跑验收标准：

```text
ScanNet200：
  mIoU / Novel / HM 应继续高于论文官方 baseline；
  最好保持接近或高于 P0 的 mIoU/HM；
  Base 不能比 v3J 首跑继续明显恶化。

ScanNet++：
  mIoU / Novel / HM 应继续不低于论文官方 baseline；
  allAcc 至少不应低于 P0/no-entropy 官方 chunk 控制线。
```

复跑后的决策：

```text
如果双数据集同向稳定：
    v3J 可以作为候选主线，下一步再讨论 2-regis pilot 或受控 full5。

如果只有一个数据集稳定：
    不做数据集专属调参；记录为机制不充分，回到 offline candidate-quality。

如果复跑整体回落：
    online CQG gate 阶段性收束，v3J 只保留为 partial downweight 的反证。
```

## 7. 已挂起的下一轮实验

新增启动脚本：

```text
scripts/run_cqg_v3_base_singleton_guard_rerun_chain.py
```

启动命令：

```text
setsid /duqifei/duqifei/.conda/envs/pointcept/bin/python scripts/run_cqg_v3_base_singleton_guard_rerun_chain.py > logs/cqg_v3j_base_singleton_guard_rerun1_20260518.out 2>&1 &
```

链路状态：

```text
exp_chains/cqg_v3_base_singleton_guard_20260518_v3j_rerun1/chain_state.json
```

已启动实验：

| 数据集 | exp | GPU | supervisor PID | train PID | 当前状态 |
|---|---|---:|---:|---:|---|
| ScanNet200 | `scannet200_k5_rcpl_cqg_v3_base_singleton_guard_regis1_bs12_chunk32768_20260518_v3j_rerun1` | 0 | 3857060 | 3857161 | running |
| ScanNet++ | `scannetpp_k5_rcpl_cqg_v3_base_singleton_guard_regis1_bs12_chunk32768_20260518_v3j_rerun1` | 5 | 3857061 | 3857162 | running |

启动后已确认：

```text
batch_size = 12
rcpl_similarity_chunk_size = 32768
rcpl_cqg_base_reject_mode = "singleton_block"
rcpl_cqg_base_conflict_partial_weight = 1.00
active_batch_size = 12
oom_retry_cycle = 0
```

一句话总结：v3J 首跑已经证明 singleton-only guard 比 partial downweight 更合理，但它还不是最终答案；当前最正确的动作是用完全相同的官方口径做双数据集 regis1 复跑，先确认信号稳定，再决定是否进入更长 regis 链。
