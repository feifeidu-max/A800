# 原因分析27：CQG-v3 logging-only P0 总结与 v3I 最小质量门控计划

生成时间：2026-05-18

本文承接：

- `行动路线3（候选质量主线与下一阶段执行计划）.md`
- `原因分析26（region路线阶段总结与官方口径收束计划）.md`
- `原因分析25（no-entropy-bs12-speedprobe总结与chunk控制计划）.md`

本文只讨论刚完成的 `CQG-v3 logging-only P0` 双数据集 regis1 结果，并据此规划下一步。后续挂起训练不反过来影响这里的判断。

## 1. 先说结论

这轮 `P0 logging-only` 是一次有效的诊断实验，但不是一个新的有效训练方法。

它的训练口径是干净的：

| 数据集 | exp | 状态 | attempt | bs | chunk | OOM / fallback |
|---|---|---:|---:|---:|---:|---|
| ScanNet200 | `scannet200_k5_rcpl_cqg_v3_logging_only_regis1_bs12_chunk32768_20260518_p0_retry2` | success | 1 | 12 | 32768 | 无 |
| ScanNet++ | `scannetpp_k5_rcpl_cqg_v3_logging_only_regis1_bs12_chunk32768_20260518_p0_retry2` | success | 1 | 12 | 32768 | 无 |

但它的机制不是“新 gate 生效”，而是：

```text
保留 no-entropy 的训练行为；
打开 CQG 统计；
只记录 base-conflict、candidate confidence、candidate margin；
不实际过滤 candidate；
不实际下调 partial loss；
不阻断 singleton hard label。
```

因此，这轮结果应被解释为：

```text
no-entropy 训练 + 更完整的 candidate-quality 诊断。
```

最重要的发现是：

```text
ScanNet++ 不是缺 candidate；
ScanNet++ 的问题是 candidate 太密、冲突太高、弱监督更容易伤到 Base/allAcc。
```

这进一步支持 `行动路线3` 的核心判断：下一阶段继续围绕 candidate quality 做最小训练 probe，而不是回到 online region 或类别专属调参。

## 2. 完成结果汇总

### 2.1 ScanNet200

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 | 主基线 |
| no-entropy regis1 chunk65536 | 0.4018 | 0.6753 | 0.3288 | 0.4423 | 0.5423 | 0.8169 | 参考线，非官方 chunk |
| 历史 no-entropy regis1 chunk32768 | 0.4022 | 0.6835 | 0.3272 | 0.4425 | 0.5453 | 0.8189 | 高价值参考 |
| P0 logging-only regis1 chunk32768 | 0.3984 | 0.6750 | 0.3247 | 0.4384 | 0.5459 | 0.8167 | 本轮完成 |

相对 baseline 5-regis avg：

```text
mIoU  +0.53
Base  -0.40
Novel +0.78
HM    +0.64
mAcc  -0.26
allAcc +0.42
```

ScanNet200 的 P0 仍然是一个正向信号：Novel/HM 高于 baseline 平均，allAcc 也没有明显损伤。但它低于 no-entropy 的强参考点，所以不能写成“logging-only 找到了新涨点”。更合理的说法是：

```text
ScanNet200 的 candidate 噪声可控；
no-entropy / logging-only 这类不加复杂在线 gate 的路线，仍然能稳定释放一部分 Novel 信号。
```

### 2.2 ScanNet++

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline regis1 | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 | 主基线 |
| no-entropy regis1 chunk65536 | 0.3724 | 0.5916 | 0.2263 | 0.3274 | 0.5090 | 0.7620 | 参考线，非官方 chunk |
| no-entropy regis1 chunk32768 control | 0.3636 | 0.5869 | 0.2146 | 0.3143 | 0.4991 | 0.7959 | 官方 chunk 控制 |
| P0 logging-only regis1 chunk32768 | 0.3713 | 0.5939 | 0.2230 | 0.3242 | 0.5053 | 0.7960 | 本轮完成 |

相对 baseline regis1：

```text
mIoU  -0.64
Base  -2.52
Novel +0.63
HM    +0.31
mAcc  +3.04
allAcc -3.26
```

相对官方 chunk 的 no-entropy control：

```text
mIoU  +0.77
Base  +0.70
Novel +0.84
HM    +0.99
mAcc  +0.62
allAcc +0.01
```

ScanNet++ 的 P0 比同口径 no-entropy control 明显好，但仍然没有回到 baseline 的 Base/allAcc。这说明：

```text
新增 candidate 确实能帮助 Novel/HM；
但新增弱监督同时在持续侵蚀 Base/allAcc；
ScanNet++ 的核心矛盾不是“Novel 没信号”，而是“Novel 信号和强 Base evidence 冲突太频繁”。
```

## 3. P0 诊断统计

最终 train result 的关键统计如下：

| 数据集 | candidate_size | candidate_unknown | candidate_on_baseline_ignore | baseline_ignore | baseline_ignore_unknown | added_singleton_on_ignore | added_partial_on_ignore | partial_to_hard | base_conflict | conf_mean | margin_mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | 0.3176 | 0.5650 | 1.0871 | 0.3009 | 0.5278 | 0.0076 | 0.0163 | 0.0070 | 0.2221 | 0.2792 | 0.0416 |
| ScanNet++ | 0.8607 | 1.4472 | 1.9674 | 0.4452 | 0.7409 | 0.0207 | 0.0578 | 0.0446 | 0.3998 | 0.3313 | 0.0521 |

几个差异非常关键：

| 指标 | ScanNet++ / ScanNet200 | 解释 |
|---|---:|---|
| `candidate_size` | 2.71x | ++ 的候选密度明显更高 |
| `candidate_size_on_baseline_ignore` | 1.81x | ++ 在 baseline ignore 区塞入更多候选 |
| `baseline_ignore_ratio` | 1.48x | ++ 本身可被弱监督影响的区域更大 |
| `added_partial_on_ignore` | 3.55x | ++ 更容易产生多候选 partial 监督 |
| `partial_to_hard_ratio` | 6.37x | ++ 的 partial/hard 比例远高于 200 |
| `base_conflict` | 1.80x | ++ 的强 base 冲突显著更高 |

这组数把问题讲得很清楚：

```text
ScanNet200 的候选更稀疏，base conflict 较低，因此 no-entropy 类路线比较容易转成 Novel/HM 收益。

ScanNet++ 的候选更密，baseline ignore 区更大，partial/hard 比例更高，base conflict 也更高；
它不是没有 Novel 候选，而是过多候选在训练中形成了更强的噪声注入。
```

## 4. 为什么 P0 有价值，但不能直接扩 full5

第一，P0 的结果本质仍接近 no-entropy。

`rcpl_cqg_logging_only=True` 时，代码只记录 `base_conflict` 等统计；`local_candidate` 不会被 point gate 实际改写，base-conflict singleton block 和 partial downweight 也不会生效。因此 P0 不能被当成一种新训练策略。

第二，ScanNet++ 的 trade-off 仍然明显。

P0 在 ScanNet++ 上提高了 Novel/HM，但相对 baseline：

```text
Base  -2.52
allAcc -3.26
```

这说明如果直接扩 full5，很可能得到一个“Novel/HM 小涨但 Base/allAcc 持续受损”的路线。这个风险不符合当前阶段的验收标准。

第三，P0 的主要贡献是给 P1 定标。

P0 告诉我们，下一步不应该再回到：

```text
online region consistency
teacher-agreement 过滤
class quota
数据集专属阈值
full5 长链
```

而应该做一个最小、统一、可解释的 candidate-quality intervention。

## 5. 结果形成的系统性原因

### 5.1 ScanNet200 为什么相对稳定

ScanNet200 的 `candidate_size` 和 `partial_to_hard_ratio` 都低得多。换句话说，RCPL 新增监督在整体 loss 中没有变成一个过强的噪声源。

同时，`base_conflict=0.2221` 虽然不低，但还没有达到主导训练方向的程度。因此 no-entropy / logging-only 能比较稳定地把一部分 baseline ignore 区转成 Novel/HM 收益。

这也是为什么 ScanNet200 上多条路线看起来都没有彻底崩掉：

```text
候选少；
冲突少；
partial 监督比例低；
Base 被弱监督拖偏的风险相对可控。
```

### 5.2 ScanNet++ 为什么更难

ScanNet++ 的 `candidate_size=0.8607`，`candidate_on_baseline_ignore=1.9674`，说明 baseline ignore 区里经常不是“一个可信候选”，而是“多个候选共同进入 partial loss”。

这会带来两个后果：

1. `partial loss` 的监督方向更模糊。  
   候选多时，模型更容易被推向“只要在候选集合里就行”的宽松目标，Novel/HM 可能受益，但 Base 边界会被冲淡。

2. 强 base evidence 被频繁覆盖。  
   `base_conflict=0.3998` 意味着约四成有候选点同时被 teacher 认为强 base。这类点如果继续作为正常 partial/singleton 训练，很容易伤到 Base/allAcc。

因此 ScanNet++ 的问题不是简单调阈值能解决的。它需要先把强 base conflict 区域从“正常新增监督”里分出来。

### 5.3 为什么 region 路线没有解决这个问题

region 系列尝试用局部一致性来判断 candidate 是否可靠，但实际统计显示：

```text
region agreement 不够高；
region entropy 不够低；
accept 少，downweight 多；
训练时间显著变长。
```

也就是说，online region 只是把已有 candidate 再解释一遍，没有真正让 candidate 变干净。P0 进一步说明，主瓶颈仍然是 candidate 与强 base evidence 的冲突，而不是 region gate 的松紧。

## 6. 下一步行动：v3I 最小质量门控

下一步只挂 regis1，不挂 full5。两个数据集都跑，同一套规则。

实验名：

```text
CQG-v3I base-soft-guard
```

核心思想：

```text
沿用 P0 统计出来的 strong base conflict 信号；
不删除 candidate；
不做 class quota；
不做 teacher-agreement；
不做 region；
只在 strong base conflict 点上：
1. 阻断 singleton hard label；
2. 将 partial loss 权重从 1.00 下调到 0.50。
```

这与 v3F 的区别：

```text
v3F 的 partial weight = 0.25，容易过度压制 ScanNet200 的可用 Novel 信号；
v3I 的 partial weight = 0.50，是更保守的最小干预；
两个数据集使用完全相同阈值，避免数据集专属优化。
```

固定口径：

```text
batch_size = 12
rcpl_similarity_chunk_size = 32768
regis_train_list = [regis1]
epoch = 20
eval_epoch = 20
不改 bs
不改 chunk
不做 OOM 降档
不做 epoch rebatch
不做 auto speedup
```

配置参数：

```text
rcpl_cqg_base_reject_prob = 0.55
rcpl_cqg_base_reject_margin = 0.10
rcpl_cqg_base_reject_require_top1 = True
rcpl_cqg_base_reject_mode = "soft_weight"
rcpl_cqg_base_conflict_partial_weight = 0.50
```

## 7. v3I 验收标准

### 7.1 ScanNet200

最低要求：

```text
不能明显低于 P0 logging-only；
Novel/HM 不能低于 baseline 平均；
Base/allAcc 不能出现新增明显损伤。
```

理想结果：

```text
接近或超过 no-entropy 强参考线，
同时保留 Base/allAcc。
```

### 7.2 ScanNet++

最低要求：

```text
相对 P0：
Base/allAcc 至少要回升；
Novel/HM 不能明显回吐。
```

理想结果：

```text
保住 P0 的 Novel/HM 增益，
同时缩小相对 baseline 的 Base/allAcc 缺口。
```

如果 v3I 只提高 Base/allAcc、但 Novel/HM 回到 baseline 以下，则说明 soft guard 太保守；下一步应做离线 pseudo-label cache，而不是继续在线 gate 调参。

如果 v3I 继续伤 Base/allAcc，则说明 strong base conflict 仅靠 loss 权重不足以解决，下一步应转向训练前 candidate 清洗。

## 8. 后续路线

v3I 完成后只根据双数据集 regis1 做判断：

```text
1. 双数据集都过线：再讨论是否挑一个数据集先做 full5，不默认全量扩。
2. 只 ScanNet200 过线：不做数据集专属路线，回到 offline candidate cache。
3. 只 ScanNet++ 过线：不做类别/数据集专属优化，先复核是否存在 Base/allAcc trade-off。
4. 两者都不过线：停止 online guard 系列，进入训练前 pseudo-label / teacher cache 质量清洗。
```

当前挂起动作：

```text
立即挂起 ScanNet200 + ScanNet++ 的 v3I regis1 probe；
不挂 full5；
结果完成后再形成原因分析28。
```
