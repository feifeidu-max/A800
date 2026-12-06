# 原因分析9：HoP-Lite 最新实验结果、原因分析与下一步行动

生成时间：2026-05-11

本文承接 `原因分析7`、`原因分析8` 和 `行动路线1`。前面的完整 5-regis 结果已经说明：`RCPL lossfix beta0.1` 在 ScanNet200 上基本打平 baseline，Novel/mAcc 有小幅正信号，但 Base/allAcc 有代价；ScanNet++ 上当前 RCPL regis1 还低于 baseline。

这次新实验的目标不是继续小幅调 `beta / k_max / warmup`，而是验证 HoP3D 启发下的轻量改造：

1. 用 `BAR-lite` 做 base/novel 隔离和 base anchor。
2. 用 `Entropy-lite` 做高置信点的预测尖锐化和轻量类别均衡。
3. 全部复用已有 checkpoint，不从头训练 backbone，符合单卡 A40 的实验强度。

## 1. 实验状态

最新 HoP-Lite full 链已经完成：

```text
/mnt/sda1/feifei/FewShot/exp_chains/hop_lite_scannet200_regis1_full_20260511
```

链顺序：

```text
Entropy-lite full regis1 -> BAR-lite full regis1
```

状态：

| stage | 状态 | 最终 attempt | 最终 bs | checkpoint |
|---|---|---:|---:|---|
| `entropy_lite_full_regis1` | success | 1 | 12 | `gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_entropy_lite_full_regis1_from_lossfix_20260511_attempt01_bs12_chunk32768/model/regis1_model_last.pth` |
| `bar_lite_full_regis1` | success | 5 | 4 | `gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_bar_lite_full_regis1_from_lossfix_20260511_attempt05_bs4_chunk32768/model/regis1_model_last.pth` |

两者都使用 weight-only init：

```text
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_regis1_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth
```

clean backbone 仍然显式传入：

```text
./exp/scannet200/ptv3_bk/model/model_best.pth
```

BAR-lite full 的 supervisor 触发了完整恢复逻辑：先 `bs=12`，14:03 检测到 OOM 后 fallback 到 `bs=2`，随后因 GPU 上出现其他用户进程，经历 `bs=3/5/4` 的 rebatch，最终 `attempt05_bs4` 完成。这个结果可用，但要记住它存在 batch size 和中途恢复的额外噪声。

## 2. 最新结果总表

指标保持日志原始口径，即 `0-1` 小数；差值统一写成百分点。

### 2.1 旧主线参照

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| ScanNet200 baseline regis1 | 0.3777 | 0.6686 | 0.3001 | 0.4143 | 0.5200 | 0.8079 |
| ScanNet200 baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 |
| RCPL lossfix beta0.1 regis1 | 0.3849 | 0.6561 | 0.3126 | 0.4234 | 0.5437 | 0.7968 |
| RCPL lossfix beta0.1 5-regis avg | 0.3936 | 0.6724 | 0.3193 | 0.4329 | 0.5554 | 0.8062 |

这里最重要的参照是 `RCPL lossfix beta0.1 regis1`，因为本轮 HoP-Lite 都是从这个 checkpoint weight-only 初始化后继续训练。

### 2.2 HoP-Lite smoke/probe/full

| 实验 | 训练长度 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|---:|
| HoP-lite smoke, BAR+Entropy | 1 epoch | 0.3852 | 0.6560 | 0.3130 | 0.4238 | 0.5279 | 0.8053 |
| BAR-lite probe | 3 epoch | 0.3862 | 0.6730 | 0.3097 | 0.4242 | 0.5265 | 0.8138 |
| Entropy-lite probe | 3 epoch | 0.3878 | 0.6812 | 0.3096 | 0.4257 | 0.5271 | 0.8154 |
| Entropy-lite full | 20 epoch | 0.3962 | 0.6714 | 0.3228 | 0.4360 | 0.5473 | 0.8096 |
| BAR-lite full | 20 epoch | 0.3714 | 0.6585 | 0.2948 | 0.4073 | 0.5445 | 0.7799 |

### 2.3 相对 RCPL lossfix regis1 的差值

| 实验 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| HoP-lite smoke | +0.03 | -0.01 | +0.04 | +0.04 | -1.58 | +0.85 |
| BAR-lite probe | +0.13 | +1.69 | -0.29 | +0.08 | -1.72 | +1.70 |
| Entropy-lite probe | +0.29 | +2.51 | -0.30 | +0.23 | -1.66 | +1.86 |
| Entropy-lite full | +1.13 | +1.53 | +1.02 | +1.26 | +0.36 | +1.28 |
| BAR-lite full | -1.35 | +0.24 | -1.78 | -1.61 | +0.08 | -1.69 |

这张表给出本轮最核心的结论：

```text
Entropy-lite full 是明确正收益；
BAR-lite full 是明确负收益；
3-epoch probe 能筛出 Entropy 的正信号，但不能保证 BAR 这种结构性约束在长跑后仍然稳定。
```

### 2.4 和 baseline 的关系

Entropy-lite full 相对 baseline regis1：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| Entropy-lite full - baseline regis1（百分点） | +1.85 | +0.28 | +2.27 | +2.17 | +2.73 | +0.17 |

Entropy-lite full 相对 baseline 5-regis avg：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| Entropy-lite full - baseline 5-regis avg（百分点） | +0.31 | -0.76 | +0.59 | +0.40 | -0.12 | -0.29 |

第二个比较不是最终公平排名，因为一边是 regis1，一边是 5-regis 平均；但它有参考价值：Entropy-lite full 至少已经达到并略超过了 baseline 5-regis 平均的 mIoU/HM，而不是只超过较弱的 baseline regis1。

## 3. 结果解读

### 3.1 Entropy-lite full 是这一轮真正有价值的信号

Entropy-lite full 的最终结果：

```text
0.3962 / 0.6714 / 0.3228 / 0.4360 / 0.5473 / 0.8096
```

相对 `RCPL lossfix beta0.1 regis1`：

```text
mIoU +1.13，Base +1.53，Novel +1.02，HM +1.26，mAcc +0.36，allAcc +1.28 个百分点
```

这和之前 `lossfix beta0.1` 的模式不同。原来的 lossfix 主要是 Novel/mAcc 小涨、Base/allAcc 小跌；Entropy-lite full 则同时提高 Base、Novel、HM 和 allAcc。这说明它不是简单地把监督从 Base 挪到 Novel，而是在改善 logits 的标定和候选监督的使用方式。

从训练日志看，Entropy-lite 的附加项非常轻：

| 诊断项 | 典型值 |
|---|---:|
| `loss_entropy` | 约 0.0013 - 0.0015 |
| `rcpl_entropy_selected_ratio` | 约 0.005 - 0.006 |
| `partial_to_hard_ratio` | 约 0.006 - 0.008 |
| `rcpl_candidate_size_on_baseline_ignore` | 约 1.06 - 1.10 |
| `baseline_kept_by_rcpl_ratio` | 1.0000 |

这说明 Entropy-lite 没有明显增加 candidate 覆盖，也没有破坏 hard pseudo-label。它真正做的是：在少量高置信候选点上，让预测更尖锐，同时用轻量 marginal entropy 避免 novel 分布塌缩。这个方向和 HoP3D 里的 HOP-Ent 思路一致，但成本很低，适合当前单卡 A40 路线。

### 3.2 Entropy-lite 主要涨在哪些类

相对 `RCPL lossfix beta0.1 regis1`，Entropy-lite full 提升最大的类：

| 类别 | lossfix IoU | Entropy-full IoU | 差值 |
|---|---:|---:|---:|
| chair | 0.5904 | 0.7090 | +11.86 |
| keyboard | 0.0409 | 0.1463 | +10.54 |
| nightstand | 0.4844 | 0.5598 | +7.54 |
| stool | 0.2136 | 0.2873 | +7.37 |
| coffee table | 0.5350 | 0.6044 | +6.94 |
| ceiling | 0.7596 | 0.8290 | +6.94 |
| microwave | 0.2478 | 0.3119 | +6.41 |
| bookshelf | 0.4242 | 0.4774 | +5.32 |
| mirror | 0.0712 | 0.1192 | +4.80 |
| tv | 0.6452 | 0.6912 | +4.60 |
| pillow | 0.2748 | 0.3204 | +4.56 |
| monitor | 0.7384 | 0.7813 | +4.29 |

下降最大的类：

| 类别 | lossfix IoU | Entropy-full IoU | 差值 |
|---|---:|---:|---:|
| shower curtain | 0.4622 | 0.3223 | -13.99 |
| shower wall | 0.3396 | 0.2654 | -7.42 |
| toilet | 0.6000 | 0.5356 | -6.44 |
| bathtub | 0.7149 | 0.6532 | -6.17 |
| lamp | 0.4072 | 0.3720 | -3.52 |
| kitchen counter | 0.5064 | 0.4748 | -3.16 |
| door | 0.6823 | 0.6512 | -3.11 |
| towel | 0.0777 | 0.0470 | -3.07 |
| window | 0.6528 | 0.6224 | -3.04 |
| box | 0.1313 | 0.1033 | -2.80 |

这组类级变化很有信息量。Entropy-lite 不是均匀涨点，它主要修复了几类问题：

1. 对高频但原 lossfix 表现不稳的类，明显改善，例如 chair、ceiling、tv。
2. 对一些小物体和设备类有帮助，例如 keyboard、microwave、monitor。
3. 对结构清晰但容易被边界噪声影响的家具类有帮助，例如 nightstand、coffee table、bookshelf。

但 bathroom 相关类别明显受伤：shower curtain、shower wall、toilet、bathtub、towel 都下降。这提示下一步不能只看总指标，必须把 bathroom group 单独作为风险集监控。它们很可能共享强上下文，局部几何和相邻类别混淆也更重；entropy 让模型更自信时，可能会把原本应该保留不确定性的边界点过早压向错误类别。

### 3.3 BAR-lite full 为什么短跑好、长跑差

BAR-lite probe 3 epoch 的结果看起来还可以：

```text
0.3862 / 0.6730 / 0.3097 / 0.4242 / 0.5265 / 0.8138
```

它相对 lossfix 的主要变化是 Base 和 allAcc 回升，Novel 小降。这符合 BAR 的设计预期：用 base anchor / repulsion 限制 novel partial loss 对 base 的扰动。

但 BAR-lite full 最终变成：

```text
0.3714 / 0.6585 / 0.2948 / 0.4073 / 0.5445 / 0.7799
```

这不是小波动，而是整体回落。相对 lossfix：

```text
mIoU -1.35，Novel -1.78，HM -1.61，allAcc -1.69 个百分点
```

从类级看，BAR full 也不是完全无效。它提升了 chair、keyboard、mirror、coffee table、paper towel dispenser 等类：

| 类别 | lossfix IoU | BAR-full IoU | 差值 |
|---|---:|---:|---:|
| chair | 0.5904 | 0.7378 | +14.74 |
| keyboard | 0.0409 | 0.1815 | +14.06 |
| mirror | 0.0712 | 0.1621 | +9.09 |
| coffee table | 0.5350 | 0.6093 | +7.43 |
| microwave | 0.2478 | 0.3065 | +5.87 |
| shoe | 0.0843 | 0.1379 | +5.36 |
| paper towel dispenser | 0.2761 | 0.3286 | +5.25 |

但它伤到了一批权重更关键、语义更复杂的类别：

| 类别 | lossfix IoU | BAR-full IoU | 差值 |
|---|---:|---:|---:|
| shower wall | 0.3396 | 0.1873 | -15.23 |
| shower curtain | 0.4622 | 0.3301 | -13.21 |
| bathtub | 0.7149 | 0.5829 | -13.20 |
| bathroom vanity | 0.3598 | 0.2433 | -11.65 |
| tv | 0.6452 | 0.5347 | -11.05 |
| toilet | 0.6000 | 0.4952 | -10.48 |
| whiteboard | 0.4050 | 0.3004 | -10.46 |
| kitchen counter | 0.5064 | 0.4219 | -8.45 |
| plant | 0.3737 | 0.2918 | -8.19 |
| monitor | 0.7384 | 0.6668 | -7.16 |

这里有两个层面的原因。

第一，BAR 的假设过强。它把 base/novel 分离作为目标，但室内分割里很多 novel 类本来就需要借 base/context 的表示，例如 tv 和 monitor、cabinet 和 bathroom vanity、shower wall 和 wall/bathtub、kitchen counter 和 table/cabinet。强行拉开可能短期让 Base 更稳，长期则会损伤这些语义邻近类。

第二，BAR 只是几何/头部约束，不提供候选质量修正。训练日志里 `loss_bar` 只有约 0.0003，数值很小，但它持续 20 epoch 作用在模型几何上；同时它没有 Entropy-lite 那种置信度和类别分布校准。于是它能把某些类推开，却不能告诉模型该往哪里收敛。短跑 3 epoch 的正信号更像“轻微校正”，满跑 20 epoch 则变成“过度约束”。

此外，BAR full 有一个实验噪声：`bs=12` 后期 OOM，最终以 `bs=4` 完成，并且中间发生多次 rebatch。这个因素会影响训练动态，但不能把整体掉点完全归因给它。因为 BAR full 的类级下降模式和目标函数特性高度一致：受伤的多是需要语义邻近和上下文共享的类别。

## 4. 对 HoP3D 启发的重新判断

`行动路线1` 里把 HoP3D 的可借鉴点拆成三类：

1. base / novel 显式隔离。
2. prototype / classifier 去相关。
3. entropy 让 novel 预测更自信、更均衡。

这轮实验后，判断需要微调。

### 4.1 Entropy 是最适合当前系统的 HoP3D 启发

Entropy-lite 没有强行改变类别几何，也没有新增高风险伪标签。它只在模型已经比较有把握的点上调整分布形状。因此它和当前 RCPL 的 lossfix 版本兼容度最高。

当前 RCPL 的问题不是完全没有监督，而是候选监督太弱时没涨、太强时伤 Base。Entropy-lite 的好处是：它不显著改变 candidate set 覆盖率，但能让高置信点贡献更稳定。这个机制正好卡在“弱但有效”的位置。

### 4.2 BAR/repulsion 不能直接照搬成长期主目标

HoP3D 里 prototype 正交化有它的系统前提，但我们当前方法不是完整 HOP3D pipeline。我们没有完整的 hierarchical prototype 学习，也没有强区域级 teacher 去约束每个 novel 类应该如何远离 base。直接把 base/novel repulsion 加到已有 GFS-VL/RCPL 上，容易把本来应该共享的语义邻近关系也推开。

所以 BAR 不是完全不要，而是不能作为独立 full-run 主线。它更适合：

1. 降权重后作为短期正则；
2. 只在 Base 明显被伤时启用；
3. 和 Entropy 或 candidate quality gate 搭配；
4. 加中途验证，防止 3 epoch 正、20 epoch 负。

### 4.3 3-epoch probe 的价值和局限

这轮 probe 的排序是：

```text
Entropy probe > BAR probe > smoke ≈ lossfix
```

full 的排序是：

```text
Entropy full >> lossfix >> BAR full
```

所以 probe 有价值，它成功选出了 Entropy 这个方向；但它不能证明 BAR 能满跑。对训练目标类改造，要以后增加中途验证，例如 `eval_epoch=5/10/20` 或保存 epoch checkpoint 后离线评估。否则很容易把短期校正误判成长期收益。

## 5. 现在的阶段性结论

### 5.1 ScanNet200 上，Entropy-lite 是当前最强单点

当前最好的 ScanNet200 regis1 单点是 Entropy-lite full：

```text
mIoU 0.3962 / Base 0.6714 / Novel 0.3228 / HM 0.4360 / mAcc 0.5473 / allAcc 0.8096
```

它相对 lossfix regis1 是全指标正向；相对 baseline 5-regis 平均也已经在 mIoU/HM/Novel 上略高。这个结果比之前 `lossfix beta0.1 regis1` 更有说服力，因为它不再是“Novel 小涨、Base 小掉”的交换，而是更接近整体校准改善。

但还不能把它写成最终 5-regis 结论。它仍然只是 regis1，下一步必须检查跨 regis 稳定性。

### 5.2 BAR-lite full 暂时停止扩展

BAR-lite full 已经给出负信号，不建议继续直接跑 regis2-5。尤其不要把 BAR-only 作为下一条主链。它可以保留为诊断模块，但需要降权、缩短、加中途验证。

### 5.3 bathroom group 是新风险点

Entropy-lite full 虽然总指标好，但 shower curtain、shower wall、toilet、bathtub、towel 明显下降。这个风险和 ScanNet++ 之前 sink/cabinet/bag 掉点的现象类似：语义邻近、局部边界、场景上下文强依赖的类别，容易被过度自信或错误 candidate 拉偏。

下一阶段不应该只追总 mIoU，要建立一个固定的“伤害监控集”：

```text
ScanNet200: shower curtain, shower wall, toilet, bathtub, towel, kitchen counter, door
ScanNet++: sink, cabinet, bag, light switch, office chair, blinds
```

只要总 mIoU 上升但这些类大面积坍缩，就说明方法还不够稳。

## 6. 下一步行动路线

### 6.1 立即推进：Entropy-lite 扩到少量 regis

先不要直接上所有新方法。当前最值得做的是把 Entropy-lite full 作为候选主线，验证跨 regis 稳定性。

建议顺序：

| 优先级 | 实验 | 目的 |
|---:|---|---|
| 1 | ScanNet200 Entropy-lite full regis3 | 对照之前 RCPL lossfix regis3 是较强点，检验是否继续涨 |
| 2 | ScanNet200 Entropy-lite full regis5 | 对照 baseline regis5 很强，检验能否追上强 baseline |
| 3 | 如果 regis3/5 至少一个明显正向，再补 regis2/4 | 得到 5-regis 平均 |

判断标准：

| 条件 | 是否继续 |
|---|---|
| 平均 mIoU/HM 高于 RCPL lossfix 对应 regis，且 bathroom group 没有系统坍缩 | 继续补齐 5-regis |
| 只涨 mIoU，但 Base/allAcc 或 bathroom group 大跌 | 暂停，先做 gate |
| regis3/5 都不涨 | 不扩 5-regis，回到诊断 |

### 6.2 训练链改进：给新方法加中途验证

本轮 BAR 的教训很清楚：3 epoch 正信号不等于 20 epoch 正信号。后续新配置建议不要只 `eval_epoch=20`。

建议给新实验加：

```text
epoch = 20
eval_epoch = 5
```

或至少保留 epoch 5/10/20 的 checkpoint 并离线评估。这样能看到：

1. Entropy-lite 是持续变好，还是只在末期跳变；
2. BAR 是否在 5/10 epoch 已经开始掉；
3. 哪些类最早出现坍缩。

这会多花一点验证时间，但比满跑后才发现方向错更省。

### 6.3 ScanNet++：只迁移 Entropy，不迁移 BAR-only

ScanNet++ 之前的问题是 candidate set 更宽、partial supervision 相对 hard CE 更强。因此不能照搬 ScanNet200 的 full 配置。

建议先做轻量迁移：

| 实验 | 初始化 | 配置建议 | 训练长度 |
|---|---|---|---:|
| ScanNet++ Entropy smoke | ScanNet++ baseline 或当前 RCPL regis1 | `rcpl_beta_pl=0.03~0.05`, `cond=0.002`, `marginal=0.0005`, confidence gate 更高 | 1 epoch |
| ScanNet++ Entropy probe | 同上 | 同上 | 3 epoch |
| ScanNet++ Entropy full | 只在 probe 不掉时做 | 同上或微调 | 20 epoch |

不要先跑 BAR-only 到 ScanNet++。ScanNet++ 的 sink/cabinet/bag 已经说明语义邻近类更脆弱，BAR 的强隔离很可能进一步放大这个问题。

### 6.4 必须补 candidate quality 诊断

`candidate_precision_proxy_count` 仍然是 0。这意味着我们还没有真正回答：

```text
RCPL / Entropy 加强的 candidate 到底有多准？
```

下一步建议新增一个轻量离线诊断脚本或训练期统计：

| 诊断 | 用途 |
|---|---|
| singleton candidate 是否命中 GT | 判断 hard 补点是否可信 |
| partial candidate set 是否包含 GT | 判断 partial loss 是否是合理不确定性 |
| 每类 candidate size 分布 | 找出宽候选和掉点类的关系 |
| 每类新增 singleton/partial 数量 | 判断是否某些类被过度注入 |
| bathroom group / ScanNet++ risk group 单独统计 | 监控已知伤害类 |

这个诊断比继续盲调全局权重更重要。现在 Entropy-lite 已经给出正信号，下一步要做的是弄清楚它为什么帮到 chair/tv/monitor，又为什么伤到 shower/bathroom 类。

### 6.5 BAR 的后续处理

BAR-lite 不建议继续 full-run，但可以作为小消融保留：

| 实验 | 目的 |
|---|---|
| BAR-lite 5 epoch eval | 确认它是在 5 epoch 后开始掉，还是 full 过程被 OOM/rebatch 放大 |
| BAR low-weight, `beta_anchor=0.003`, `beta_rep=0.003` | 看是否只需要更弱的 base/novel 隔离 |
| Entropy + low BAR | 看 Entropy 的校准能否抵消 BAR 的过度分离 |
| class-aware BAR mask | 对语义邻近类禁用或弱化 repulsion |

优先级低于 Entropy 扩 regis 和 candidate 诊断。

## 7. 推荐的实际执行顺序

按单卡 A40 和当前训练强度，建议下一步这样走：

1. 固化 Entropy-lite 当前配置，保留为 `scannet200_entropy_lite_full_v1`。
2. 跑 ScanNet200 Entropy-lite regis3，`eval_epoch=5`。
3. 如果 regis3 正向，再跑 regis5。
4. 如果 regis3/regis5 都正向，再补 regis2/regis4，形成 5-regis 平均。
5. 并行补 candidate quality 诊断，重点输出 bathroom group。
6. ScanNet++ 只迁移 Entropy-lite 的低权重版本，先 smoke/probe，不直接 full。
7. BAR-only 暂停；只保留低权重 BAR 或 Entropy+low-BAR 的短消融。

## 8. 可以写进阶段性结论的话

当前最诚实、也最有利的结论是：

```text
在 lossfix RCPL 的基础上，轻量 Entropy regularization 给出了明确的单点正收益。
它在 ScanNet200 regis1 上同时提升 Base、Novel、HM 和 allAcc，
说明当前方法的瓶颈不只是伪标签数量，而是候选监督的置信度和分布标定。
```

同时需要保留边界：

```text
BAR-lite 的短跑正信号没有转化为 20-epoch 收益。
这说明 HoP3D 的 base/novel 几何隔离不能直接作为长期主目标照搬到当前 GFS-VL/RCPL 系统；
室内场景中很多 novel 类依赖 base/context 表示，过强 repulsion 会伤到语义邻近类。
```

下一阶段的核心不是再盲调 RCPL，而是：

```text
以 Entropy-lite 为当前主线，验证跨 regis 稳定性；
同时补 candidate quality 诊断和风险类监控，
再决定是否进入 ScanNet++ 或更结构化的 region-level pseudo-label bank。
```

