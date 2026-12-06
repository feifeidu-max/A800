# 原因分析14：CQG-v3 no-entropy 阶段总结

生成时间：2026-05-13

本文承接：

- `原因分析12（阶段性总结-Risk-Gated Entropy v2）.md`
- `原因分析13（全网论文调研-Candidate Quality Gate v3）.md`
- `行动路线2（Candidate Quality Gate v3轻量实验路线）.md`

本文只总结已经完成的 ScanNet++ `regis1` 结果。当前 ScanNet200 `cqg_v3_point_regis1` 仍在训练中，不纳入最终结论。

## 1. 结论先行

ScanNet++ `CQG-v3 no-entropy regis1` 的结果是：

```text
mIoU/Base/Novel/HM/mAcc/allAcc
0.3770 / 0.6146 / 0.2186 / 0.3225 / 0.5097 / 0.8063
```

与当前几条主线对比：

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| ScanNet++ baseline regis1 | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 |
| ScanNet++ Risk-Gated v2 regis1 | 0.3725 | 0.6178 | 0.2089 | 0.3123 | 0.4808 | 0.8058 |
| ScanNet++ CQG-v3 point regis1 | 0.3590 | 0.5843 | 0.2088 | 0.3077 | 0.4915 | 0.7859 |
| ScanNet++ CQG-v3 no-entropy regis1 | 0.3770 | 0.6146 | 0.2186 | 0.3225 | 0.5097 | 0.8063 |

差值（百分点）：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| no-entropy - baseline | -0.07 | -0.45 | +0.19 | +0.14 | +3.48 | -2.23 |
| no-entropy - Risk-Gated v2 | +0.45 | -0.32 | +0.97 | +1.02 | +2.89 | +0.05 |
| no-entropy - CQG-v3 point | +1.80 | +3.03 | +0.98 | +1.48 | +1.82 | +2.04 |

核心判断：

1. `CQG-v3 point + entropy` 在 ScanNet++ 上失败，主要表现为 Base/allAcc 大幅下降。
2. 关闭 entropy 后，ScanNet++ regis1 基本回到 baseline 附近，Novel/HM 还略高于 baseline。
3. 因此 ScanNet++ 的主要伤害源之一确实是 entropy sharpening；但 no-entropy 的 allAcc 仍低于 baseline `-2.23pp`，说明 CQG 过滤本身仍没有解决 base 区域稳定性。
4. 当前 no-entropy 是“比 v2 和 point 版本更健康”的方向，但还不能写成完整正收益，因为 allAcc 明显没有恢复。

## 2. 这次实验验证了什么

### 2.1 entropy 是 ScanNet++ 的明显风险项

`CQG-v3 point` 和 `CQG-v3 no-entropy` 只有一个关键差异：后者关闭了：

```text
rcpl_cond_entropy_weight = 0.0
rcpl_marginal_entropy_weight = 0.0
```

结果直接从：

```text
0.3590 / 0.5843 / 0.2088 / 0.3077 / 0.4915 / 0.7859
```

恢复到：

```text
0.3770 / 0.6146 / 0.2186 / 0.3225 / 0.5097 / 0.8063
```

这说明 ScanNet++ 上的 entropy sharpening 不是轻微扰动，而是会系统性伤 Base/allAcc。原因不是 entropy 数学形式本身错，而是它把少量候选点的局部偏差放大成了模型决策边界变化。ScanNet++ 的 ignore 区域大、家具类和小物体混淆强，候选一旦错，entropy 会把“不确定”推向“更确定的错”。

### 2.2 no-entropy 不是简单退回 baseline

no-entropy 相对 baseline：

```text
Novel +0.19pp
HM    +0.14pp
mAcc  +3.48pp
```

这说明 CQG 过滤后留下的 partial/singleton 信号并非完全无效。它对一部分小类和 novel 类仍有帮助。

类别层面，no-entropy 相对 baseline 增益较大的类包括：

| 类别 | baseline IoU | no-entropy IoU | 差值（百分点） |
|---|---:|---:|---:|
| keyboard | 0.1915 | 0.3288 | +13.73 |
| windowsill | 0.0012 | 0.1196 | +11.84 |
| monitor | 0.6397 | 0.7163 | +7.66 |
| box | 0.3370 | 0.3895 | +5.25 |
| shelf | 0.4035 | 0.4444 | +4.09 |
| heater | 0.6600 | 0.6988 | +3.88 |
| window | 0.4228 | 0.4534 | +3.06 |

这些类别有两个特点：

1. 很多是小物体或边界清晰物体，适合“少量高质量候选”补充监督。
2. 它们不一定需要 entropy 继续锐化；只要 partial-label 不过度放大，就能从候选中获益。

### 2.3 但 allAcc 仍然没有恢复

no-entropy 相对 baseline 的主要下跌类是：

| 类别 | baseline IoU | no-entropy IoU | 差值（百分点） |
|---|---:|---:|---:|
| office chair | 0.6015 | 0.4652 | -13.63 |
| trash can | 0.4399 | 0.3359 | -10.40 |
| cabinet | 0.4347 | 0.3566 | -7.81 |
| sink | 0.4956 | 0.4269 | -6.87 |
| bag | 0.2594 | 0.2022 | -5.72 |
| table | 0.6450 | 0.6112 | -3.38 |
| chair | 0.7535 | 0.7197 | -3.38 |
| wall | 0.8276 | 0.8017 | -2.59 |

这解释了为什么 no-entropy 的 Novel/HM 能略高，但 allAcc 仍低。ScanNet++ 的大体量类和常见家具类仍在失血，尤其 `office chair / cabinet / table / chair / wall` 这些类对点数权重很敏感。即使 mIoU 接近 baseline，allAcc 仍会明显下降。

因此当前不能只看 Novel/HM 小涨。对 ScanNet++ 来说，allAcc 是一个很重要的健康信号：它暴露了方法是否在大面积 base 或高频区域制造了边界漂移。

## 3. 日志统计说明了什么

no-entropy 的训练统计均值如下：

| 指标 | 均值 | 解释 |
|---|---:|---|
| `rcpl_cqg_candidate_reject_ratio` | 0.9472 | CQG 拒掉约 94.7% 候选 |
| `rcpl_cqg_low_conf_reject_ratio` | 0.9314 | 低置信门是主要过滤来源 |
| `rcpl_cqg_low_margin_reject_ratio` | 0.7817 | margin 门也非常强 |
| `rcpl_cqg_risk_reject_ratio` | 0.8961 | 风险类绝大多数被拒 |
| `rcpl_candidate_size_on_baseline_ignore` | 0.0218 | baseline ignore 区域里只有约 2.18% 留下 candidate |
| `rcpl_added_singleton_ratio_on_baseline_ignore` | 0.0057 | 新增 hard/singleton 覆盖极低 |
| `rcpl_added_partial_ratio_on_baseline_ignore` | 0.0034 | 新增 partial 覆盖极低 |
| `rcpl_cqg_candidate_confidence_mean` | 0.3131 | 候选归一化置信均值偏低 |
| `rcpl_cqg_candidate_margin_mean` | 0.0464 | margin 接近阈值，区分度偏弱 |
| `baseline_kept_by_rcpl_ratio` | 1.0000 | baseline hard label 没有被覆盖 |
| `rcpl_ignore_ratio_on_baseline_ignore` | 0.9908 | baseline ignore 区域基本仍然 ignore |

这组统计很关键。它说明当前 CQG-v3A 并不是“干净地新增了很多高质量监督”，而是“几乎把新增监督关到很小”。这有两个后果：

1. 好处是避免了 point+entropy 那种大幅崩盘。
2. 坏处是新增监督覆盖太低，很难稳定带来大幅涨点。

换句话说，no-entropy 之所以健康，部分原因是它足够保守；但也正因为它太保守，它没有能力稳定超过 baseline。

## 4. 为什么 point+entropy 会显著更差

point+entropy 相对 no-entropy 下跌最大的不是单一小类，而是一批 ScanNet++ 关键家具/结构类：

| 类别 | point IoU | no-entropy IoU | no-entropy - point（百分点） |
|---|---:|---:|---:|
| keyboard | 0.1258 | 0.3288 | +20.30 |
| office chair | 0.3093 | 0.4652 | +15.59 |
| table | 0.4812 | 0.6112 | +13.00 |
| chair | 0.6098 | 0.7197 | +10.99 |
| ceiling lamp | 0.6617 | 0.7591 | +9.74 |
| monitor | 0.6252 | 0.7163 | +9.11 |
| window | 0.3689 | 0.4534 | +8.45 |
| windowsill | 0.0377 | 0.1196 | +8.19 |

这不是随机波动，而是 entropy 对错误候选的系统放大。ScanNet++ 中 `table/chair/office chair/cabinet/shelf/bag` 这类候选本来就容易互相混；只要 CQG 留下的候选存在偏差，entropy 会进一步把局部概率分布推尖，导致 shared backbone 和 classifier 边界偏移。

Risk-Gated v2 的经验也支持这个判断。v2 比 Entropy-lite 健康，是因为它对风险类收手；现在 no-entropy 比 point+entropy 健康，是因为它对 ScanNet++ 全局收手。两者指向同一个底层问题：

```text
ScanNet++ 当前不是缺少更强 regularization，而是缺少更可靠 candidate。
```

## 5. 当前方法的真实位置

当前几条路线可以重新排序：

1. `CQG-v3 point+entropy`：失败。候选过滤后仍被 entropy 放大错误。
2. `Risk-Gated v2`：比早期路线健康，但 ScanNet++ 仍低于 baseline。
3. `CQG-v3 no-entropy`：目前 ScanNet++ regis1 最健康的 RCPL 变体，Novel/HM 略高于 baseline，但 allAcc 没恢复。

因此，no-entropy 不是终点，而是一个诊断结论：

```text
ScanNet++ 可以接受轻量 partial/singleton 信号；
ScanNet++ 暂时不能接受当前质量水平下的 entropy sharpening；
CQG-v3A 点级过滤过严，新增监督覆盖太小；
真正需要的是 base reject / teacher agreement / region consistency，而不是继续扫 entropy 权重。
```

## 6. 对下一步训练的判断

当前正在训练：

```text
ScanNet200 CQG-v3 point regis1
```

这一步必须等结果出来，因为它回答另一个问题：

```text
CQG-v3 point+entropy 是否只在 ScanNet++ 上有问题，还是也会伤 ScanNet200？
```

同时，基于 no-entropy 的 ScanNet++ regis1 结果，下一步需要两个复验：

1. `ScanNet++ CQG-v3 no-entropy regis2`
   - 目的：确认 no-entropy 的 Novel/HM 小幅正信号是否可复现。
   - 判断：如果 regis2 仍然接近或超过 baseline HM，说明 no-entropy 比 v2 更值得保留。

2. `ScanNet200 CQG-v3 no-entropy regis1`
   - 目的：判断 ScanNet200 的涨点是否依赖 entropy。
   - 判断：如果 no-entropy 明显低于 Risk-Gated v2，说明 ScanNet200 需要 entropy，但 ScanNet++ 需要禁用或强门控 entropy。

我已经准备的下一步训练顺序是：

```text
等待当前 ScanNet200 CQG-v3 point regis1 完成；
然后运行 ScanNet++ CQG-v3 no-entropy regis2；
最后运行 ScanNet200 CQG-v3 no-entropy regis1。
```

这个顺序不打断当前训练，也不会让两个训练抢同一张 A40。

## 7. 阶段性结论

第一，`CQG-v3 point+entropy` 不适合直接扩展。ScanNet++ regis1 已经明确显示它会伤 Base/allAcc。

第二，`CQG-v3 no-entropy` 是当前 ScanNet++ 上更合理的轻量版本。它相对 baseline 的 mIoU 基本持平，Novel/HM 略高，mAcc 明显更高；相对 v2 和 point 版本则全面更健康。

第三，no-entropy 的 allAcc 仍低 `-2.23pp`，说明当前还不能宣布 ScanNet++ 转正。下一阶段不能只看 mIoU/HM，需要同时用 allAcc 和大类 IoU 约束方法。

第四，当前 CQG-v3A 的点级 gate 过于保守。日志显示 baseline ignore 区域中只有约 `2.18%` candidate 被保留，新增 singleton/partial 总覆盖很低。这种策略能止损，但很难成为大涨点来源。

第五，下一步应继续验证 no-entropy 的跨 regis 稳定性，同时等待 ScanNet200 point/no-entropy 两个对照。只有确认“ScanNet200 需要 entropy、ScanNet++ 不需要 entropy”之后，才值得实现数据集自适应的 entropy 策略。

