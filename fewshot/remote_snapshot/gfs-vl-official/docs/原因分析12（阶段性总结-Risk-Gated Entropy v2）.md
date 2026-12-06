# 原因分析12：阶段性总结 - Risk-Gated Entropy v2

生成时间：2026-05-13

本文承接 `原因分析1-11`，目标不是继续写下一步计划，而是把截至目前已经跑完、已经踩坑、已经修正的路线做一次阶段性归档。

当前最重要的新结果是：`Risk-Gated Entropy v2` 已经完成 ScanNet200 `regis1-5`，5-regis 平均达到目前这一轮方法里的最好结果。

```text
ScanNet200 Risk-Gated Entropy v2 5-regis avg:
mIoU 0.4020 / Base 0.6780 / Novel 0.3284 / HM 0.4425 / mAcc 0.5561 / allAcc 0.8149
```

相对最早完整 baseline，它的提升是：

```text
mIoU +0.89，Novel +1.15，HM +1.05，mAcc +0.76，allAcc +0.24 个百分点；
Base -0.10 个百分点，基本持平。
```

相对 Entropy-lite，它又小幅提高：

```text
mIoU +0.33，Novel +0.43，HM +0.39，mAcc +0.09 个百分点；
Base -0.05，allAcc -0.10，基本持平。
```

所以这版阶段性结论可以更准确地写成：

```text
lossfix 把 RCPL 从错误方向拉回；
Entropy-lite 第一次让 ScanNet200 5-regis 稳定超过 baseline；
Risk-Gated Entropy v2 在 Entropy-lite 基础上继续收回一部分高风险类失血，把 ScanNet200 5-regis 平均推进到当前最好。
```

但它仍然不是“大幅突破”。更像是一次扎实的、小幅但方向正确的修正：方法从“可用”走到“当前最好”，但底层仍然受限于点级 candidate quality。

截至本文生成时，ScanNet++ 的 `risk_gated_v2_regis1` 已完成；`risk_gated_v2_regis2` 仍在训练中。因此 ScanNet++ 本文只纳入已经完成的 regis1，不强行写 5-regis 结论。

## 1. 当前最新结果

### 1.1 ScanNet200 Risk-Gated Entropy v2

实验链：

```text
/mnt/sda1/feifei/FewShot/exp_chains/risk_gated_entropy_v2_full_20260512
```

已完成：

```text
ScanNet200 regis1 -> regis2 -> regis3 -> regis4 -> regis5
ScanNet++ regis1
```

ScanNet++ `regis2` 当前仍在训练，不纳入本文的最终比较。

ScanNet200 v2 完整结果如下：

| regis | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| regis1 | 0.4046 | 0.6776 | 0.3318 | 0.4455 | 0.5465 | 0.8196 |
| regis2 | 0.3902 | 0.6615 | 0.3179 | 0.4294 | 0.5590 | 0.8075 |
| regis3 | 0.4140 | 0.6945 | 0.3392 | 0.4558 | 0.5674 | 0.8225 |
| regis4 | 0.3973 | 0.6726 | 0.3238 | 0.4372 | 0.5507 | 0.8094 |
| regis5 | 0.4039 | 0.6837 | 0.3293 | 0.4445 | 0.5569 | 0.8155 |
| 5-regis avg | 0.4020 | 0.6780 | 0.3284 | 0.4425 | 0.5561 | 0.8149 |

### 1.2 与前几条主线的总表

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 |
| RCPL lossfix beta0.1 5-regis avg | 0.3936 | 0.6724 | 0.3193 | 0.4329 | 0.5554 | 0.8062 |
| Entropy-lite full 5-regis avg | 0.3987 | 0.6785 | 0.3241 | 0.4385 | 0.5552 | 0.8159 |
| Risk-Gated Entropy v2 5-regis avg | 0.4020 | 0.6780 | 0.3284 | 0.4425 | 0.5561 | 0.8149 |

差值统一写成百分点：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| lossfix - baseline | +0.05 | -0.66 | +0.24 | +0.09 | +0.69 | -0.63 |
| Entropy-lite - baseline | +0.56 | -0.05 | +0.72 | +0.65 | +0.67 | +0.34 |
| Risk-Gated v2 - baseline | +0.89 | -0.10 | +1.15 | +1.05 | +0.76 | +0.24 |
| Risk-Gated v2 - lossfix | +0.84 | +0.56 | +0.91 | +0.95 | +0.07 | +0.87 |
| Risk-Gated v2 - Entropy-lite | +0.33 | -0.05 | +0.43 | +0.39 | +0.09 | -0.10 |

这张表是本文最核心的数据。

它说明 Risk-Gated v2 的价值不是把方法彻底换了一条路，而是在 Entropy-lite 已经有效的基础上，把一部分高风险类的负迁移收回来。它的收益主要体现在 Novel 和 HM；Base 基本保持在 baseline / Entropy-lite 附近，没有出现早期 RCPL 那种明显伤 Base 的问题。

### 1.3 ScanNet++ regis1 当前结果

ScanNet++ 目前只纳入已完成的 `regis1`：

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| ScanNet++ baseline regis1 | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 |
| ScanNet++ RCPL lossfix regis1 | 0.3717 | 0.6106 | 0.2124 | 0.3151 | 0.4615 | 0.8262 |
| ScanNet++ Entropy-lite regis1 | 0.3657 | 0.6087 | 0.2037 | 0.3052 | 0.4630 | 0.8080 |
| ScanNet++ Risk-Gated v1 probe regis1 | 0.2723 | 0.4471 | 0.1558 | 0.2311 | 0.4041 | 0.7182 |
| ScanNet++ Risk-Gated v2 regis1 | 0.3725 | 0.6178 | 0.2089 | 0.3123 | 0.4808 | 0.8058 |

差值：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| v2 - baseline regis1 | -0.52 | -0.13 | -0.78 | -0.88 | +0.59 | -2.28 |
| v2 - lossfix regis1 | +0.08 | +0.72 | -0.35 | -0.28 | +1.93 | -2.04 |
| v2 - Entropy-lite regis1 | +0.68 | +0.91 | +0.52 | +0.71 | +1.78 | -0.22 |
| v2 - v1 probe regis1 | +10.02 | +17.07 | +5.31 | +8.12 | +7.67 | +8.76 |

ScanNet++ 的结论要分两层看：

1. v2 明显修复了 v1 probe 的灾难性下跌，说明 v1 的实现偏差确实是关键问题。
2. v2 仍没有超过 baseline，尤其 allAcc 仍明显低，说明 ScanNet++ 的 candidate 噪声和数据集敏感性还没有被真正解决。

因此，ScanNet++ 当前不能写成正收益结论，只能写成：

```text
Risk-Gated v2 避免了 v1 的崩盘，也比 Entropy-lite regis1 更健康；
但它还没有超过 ScanNet++ 原版 baseline。
```

## 2. 当前方法到底是什么

当前方法不是重新设计 backbone，也不是引入新的大 teacher。它仍然是 GFS-VL / RCPL 路线上的轻量改造。

### 2.1 底座：lossfix 后的增量 RCPL

核心原则仍然是：

```text
保留 baseline hard pseudo-label；
只在 baseline_target == -1 的 unknown 区域构造 novel candidate；
candidate_count == 1 时可变成 singleton；
2 <= candidate_count <= k_max 时进入 partial-label loss；
partial loss 按 partial/hard 比例缩放；
baseline_kept_by_rcpl_ratio 保持 1.0000。
```

这一步解决的是早期 RCPL 最大的坑：不能让新增 partial-label 分支覆盖 baseline 已经很强的 hard pseudo-label。

### 2.2 Entropy-lite：只做轻量校准

Entropy-lite 的作用是：

```text
对少量高置信 candidate 点降低条件熵；
用 marginal entropy 轻量防止 novel 类分布塌缩；
不扩大 candidate set；
不覆盖 baseline hard pseudo-label；
不启用 BAR。
```

它真正解决的问题不是“补更多伪标签”，而是“让已有比较可信的 candidate supervision 更会收敛”。

这也是为什么它在 ScanNet200 5-regis 上第一次稳定超过 baseline：它没有像早期 RCPL 那样强行改写监督目标，而是把新增信号控制在一个很小的范围里。

### 2.3 Risk-Gated Entropy v2：对高风险类收手

v2 在 Entropy-lite 上新增类组风险门控。

ScanNet200 风险类按真实模型/eval 顺序写入：

```text
desk, table, radiator, whiteboard, monitor, tv,
coffee table, office chair, nightstand,
kitchen cabinet, bathtub, bathroom vanity, shower wall, file cabinet
```

ScanNet++ 风险类为：

```text
table, cabinet, chair, office chair, blinds, shelf, sink, bag
```

v2 的关键规则：

```text
只使用 candidate-side risk，不使用 logit top1 risk；
风险类 cond entropy 权重乘 0.25，而不是完全关掉；
风险类 candidate confidence 门槛提高到 0.75；
风险类关闭 singleton entropy sharpening；
仍然保留 baseline hard pseudo-label。
```

这几个选择都很克制。它不是把风险类全部 ignore，也不是把 entropy 完全关掉，而是对容易混淆的类别少推一点、晚推一点、只在更高置信时推。

## 3. 为什么 v2 能比 Entropy-lite 再涨一点

Entropy-lite 的主要问题在 `原因分析10` 里已经很清楚：整体平均涨了，但 `coffee table/tv/radiator/file cabinet/shower wall/office chair` 等高风险类仍然被伤。

Risk-Gated v2 正好针对这些类做保护。相对 Entropy-lite，ScanNet200 5-regis 类级平均中，v2 收回最多的是：

| 类别 | Entropy-lite IoU | Risk-Gated v2 IoU | 差值（百分点） |
|---|---:|---:|---:|
| paper towel dispenser | 0.2462 | 0.3137 | +6.76 |
| coffee table | 0.4969 | 0.5601 | +6.32 |
| shower wall | 0.2777 | 0.3403 | +6.27 |
| toilet | 0.5705 | 0.6256 | +5.51 |
| shower curtain | 0.3824 | 0.4212 | +3.89 |
| bathtub | 0.6690 | 0.6993 | +3.03 |
| radiator | 0.1757 | 0.2057 | +3.00 |
| refrigerator | 0.6263 | 0.6536 | +2.74 |
| cabinet | 0.2939 | 0.3183 | +2.44 |
| tv | 0.6605 | 0.6806 | +2.02 |
| file cabinet | 0.1464 | 0.1613 | +1.49 |

这说明 v2 的风险门控没有白加。它确实回收了 `coffee table`、`shower wall`、`radiator`、`tv`、`file cabinet` 这批此前被 Entropy-lite 伤到的类别。

但代价也存在。相对 Entropy-lite，v2 下降较明显的是：

| 类别 | Entropy-lite IoU | Risk-Gated v2 IoU | 差值（百分点） |
|---|---:|---:|---:|
| armchair | 0.6195 | 0.5772 | -4.23 |
| whiteboard | 0.4684 | 0.4388 | -2.96 |
| shelf | 0.3695 | 0.3416 | -2.79 |
| curtain | 0.7284 | 0.7019 | -2.65 |
| computer tower | 0.2125 | 0.1866 | -2.59 |
| ceiling | 0.8219 | 0.7985 | -2.35 |
| desk | 0.6634 | 0.6428 | -2.06 |
| clothes | 0.1327 | 0.1181 | -1.46 |
| pillow | 0.3572 | 0.3434 | -1.38 |
| bathroom vanity | 0.3664 | 0.3527 | -1.37 |

所以 v2 的增益机制很清楚：

```text
它不是全类普涨；
它主要把 Entropy-lite 的高风险类失血收回来；
同时牺牲了一些原本由 Entropy-lite 受益或稳定的类；
净结果是 mIoU/HM/Novel 小幅继续上升。
```

这也解释了为什么 v2 的提升幅度不大。风险门控本质是“止血型改进”，不是新增语义信息源。它能减少错误锐化，但不能凭空让 candidate set 更准。

## 4. 前面几条路线的阶段复盘

### 4.1 原始 RCPL / early incremental：方向对，但监督构造太危险

最早的问题不是 RCPL 这个想法完全错，而是训练目标会破坏 baseline 原本很强的 hard pseudo-label。baseline 的 pseudo-label selection 和 adaptive infilling 已经能给出不少高置信 hard label；RCPL 如果覆盖这些 label，就等于把已有强监督换成不稳定弱监督。

这一阶段最重要的教训是：

```text
在 GFS-VL 这个强 baseline 上，任何新增模块都必须先证明“不伤 baseline hard pseudo-label”。
```

### 4.2 incremental beta0.3：保留 hard label 后，partial loss 又太重

后续改成增量式 RCPL 后，baseline hard label 已经能保住，但 beta0.3 仍明显掉点。原因是 partial-label 分支的归一化口径不对：partial 点很少，但 loss 在 partial 点集合内部取 mean，导致少量噪声点拥有过强梯度。

这一步的坑是：

```text
弱监督点少，不代表影响小；
如果归一化按弱监督点内部 mean，少量噪声点也能把 backbone 和 head 拉偏。
```

### 4.3 lossfix beta0.1：修对了，但只到“基本打平”

lossfix 做了两件关键事：

```text
partial loss 按 partial_point_count / hard_supervision_point_count 缩放；
rcpl_beta_pl 降到 0.1。
```

这让 RCPL 从明显负收益回到基本可用。ScanNet200 5-regis 平均：

```text
lossfix - baseline:
mIoU +0.05 / Novel +0.24 / HM +0.09 / mAcc +0.69 个百分点；
Base -0.66 / allAcc -0.63 个百分点。
```

这说明 lossfix 修的是“别把模型拉坏”，不是“强力涨点”。它给后续 Entropy-lite 留出了干净底座。

### 4.4 ScanNet++ 初期失败：同一套超参不是同一套强度

ScanNet++ 上 lossfix regis1 低于 baseline。这个现象一开始看像“方法迁移性差”，后来日志解释得更具体：

```text
ScanNet++ baseline hard pseudo-label 更少；
baseline ignore 区域更大；
candidate set 更宽；
partial_to_hard_ratio 更高；
同样 beta 在 ScanNet++ 上实际更强。
```

所以 ScanNet++ 不是简单“再调小一点 beta”就能解决。它暴露的是数据集级 candidate quality 问题：更多点进入弱监督区域，但这些点本来就更难、更混、更不稳定。

### 4.5 HoP/BAR-lite：3-epoch 看着有信号，full 反而掉

HoP3D 给了一个有价值的启发：base/novel 干扰和类别层级确实重要。但直接把 BAR-lite 放进当前系统，最后不是主线。

BAR-lite full 的结果是：

```text
mIoU 0.3714 / Base 0.6585 / Novel 0.2948 / HM 0.4073
```

相对 lossfix regis1 明显下降。它的问题在于：当前室内 3D 类别关系本来就高度耦合，`tv-monitor-whiteboard-picture`、`table-coffee table-desk`、`cabinet-file cabinet-bathroom vanity` 这些类别不适合被简单强行拉开。BAR 修改类别几何关系，破坏性比 Entropy 大。

这一阶段的教训是：

```text
HoP3D 的“层级/类组意识”值得借；
但强 BAR/强原型排斥不适合直接塞进当前 GFS-VL/RCPL。
```

### 4.6 Entropy-lite：第一条真正稳定超过 baseline 的主线

Entropy-lite full 在 ScanNet200 5-regis 上第一次稳定超过 baseline：

```text
Entropy-lite - baseline:
mIoU +0.56 / Novel +0.72 / HM +0.65 / allAcc +0.34 个百分点。
```

它的关键优势是“轻”：

```text
loss_entropy 约 0.0012-0.0016；
rcpl_entropy_selected_ratio 大多低于 1%；
baseline_kept_by_rcpl_ratio = 1.0000；
不启用 BAR；
不扩大 candidate set。
```

这说明当前系统需要的是校准，不是强行重塑类别几何。

但 Entropy-lite 的问题也明确：它仍然是全局同权，对高风险类没有保护。于是 `coffee table/tv/radiator/file cabinet/shower wall/office chair` 等类别仍然出现明显失血。

### 4.7 Risk-Gated v1 probe：思路没死，但实现踩了两个大坑

v1 probe 的结果很糟，尤其 ScanNet++ regis1：

```text
0.2723 / 0.4471 / 0.1558 / 0.2311 / 0.4041 / 0.7182
```

但这轮不能直接说明 risk-gated 思路失败，因为它有两个实现偏差：

1. ScanNet200 风险类 id 用了原始 `CLASS_LABELS_BASE_NOVEL` 索引，而训练/eval 实际顺序是 `CLASS_LABELS_BASE + remaining novel classes`，导致部分风险类错位。
2. v1 使用了 `candidate_risk_mask | logit_top1_risk_mask`。在 ScanNet++ 上，`table/chair/cabinet` 等大类会通过 top-1 logit 把大面积点都划进风险区域，导致 entropy 被过宽地关停或畸形降权。

这一步真正的教训是：

```text
risk gate 不能用错类别顺序；
risk gate 默认只能看 candidate-side risk；
不要轻易把 logit top1 risk 并进去。
```

### 4.8 Risk-Gated v2：当前最好的 ScanNet200 版本

v2 修正了 v1 的两个问题：

```text
ScanNet200 risk ids 改成真实 model/eval 顺序；
默认只使用 candidate-side risk；
risk_cond_scale 从 0 改为 0.25；
risk_min_candidate_confidence 提高到 0.75；
risk 类关闭 singleton entropy。
```

最终它在 ScanNet200 5-regis 上达到当前最好：

```text
Risk-Gated v2 - baseline:
mIoU +0.89 / Novel +1.15 / HM +1.05 个百分点。
```

它证明了一件很重要的事：类组风险控制确实有用。只是它的作用更像“减少全局 entropy 的误伤”，而不是打开新的性能上限。

## 5. 自动化与数据整理中踩过的坑

这一阶段除了方法本身，训练自动化也踩了不少实打实的坑。这些坑如果不记录，后面很容易把工程噪声误判成方法结论。

### 5.1 不能再只拿 regis1 和 baseline regis1 说涨点

最早 lossfix regis1 相对 baseline regis1 的确有：

```text
mIoU +0.72 / Novel +1.25 / HM +0.91 个百分点。
```

但完整 baseline 5-regis 跑完后，baseline 自己的均值变强了。公平结论必须用 5-regis 平均：

```text
lossfix 5-regis avg 只比 baseline 高 +0.05 mIoU / +0.09 HM。
```

这个口径坑很重要。单个 regis 的涨点可以作为探针，但不能当最终结论。

### 5.2 `test` batch size 必须固定为 1

GFS-VL 的 tester 要求 `test_loader.batch_size == 1`。之前如果让 `batch_size_test` 跟随训练 bs 变成 8/12，训练本身可能成功，但最后 precise evaluation 会直接失败。

现在自动脚本会强制：

```text
batch_size_val = 1
batch_size_test = 1
```

训练 batch 可以自动调整，但 eval/test 不跟随。

### 5.3 OOM fallback 要保命，不能逞强

当前自动训练规则已经固定：

```text
OOM -> bs=2；
recovery ladder: 2,4,6,8,10,12；
RCPL chunk: 32768 -> 16384 -> 8192 -> 4096 -> 2048 -> 1024；
GPU 空闲且有可 resume checkpoint 时，可以升回 12；
发现 lyf 等其他用户进程时，降到安全 bs=4。
```

这个规则的目标不是追求最快，而是保证长链能自己跑完。后面 Risk-Gated v2 里 regis1、regis4 都经历了多次 fallback/rebatch，最终仍能成功，就是这套监督脚本的价值。

### 5.4 epoch rebatch 曾经造成“同一 epoch 死循环”

之前出现过卡在同一个 epoch 反复重启的问题。根因是训练保存 checkpoint 的顺序是：

```text
先打印 Saving checkpoint to: xxx.pth；
实际先 torch.save 到 xxx.pth.tmp；
最后 os.replace(tmp, pth)。
```

监督脚本如果看到日志就立刻 SIGTERM，有可能杀在 `.pth.tmp -> .pth` 之间。结果是 `.pth` 没写出来，下次从旧 checkpoint 重来，同一个 epoch 反复跑。

现在已经加了防护：

```text
看到 Saving checkpoint to 后，先 wait_for_checkpoint_file；
确认 .pth 真出现后才 SIGTERM 做 rebatch；
如果 120s 还没出现，就 skip rebatch，继续当前训练。
```

这个修复非常关键，否则自动升 batch 会把训练稳定性变成隐藏变量。

### 5.5 chain_state 和 supervisor_state 不能盲信一个

这次整理时也再次看到：`chain_state.json` 可能还写着 running，某些 supervisor 已经 success；或者某个 supervisor 的 `final_checkpoint` 指向旧 checkpoint，但最后成功 attempt 的 `train.log` 已经有最终 Val result。

因此数据整理时必须按这个顺序确认：

```text
先看 supervisor_state 的 status；
再看最后 success attempt；
最终指标以最后 success attempt 的 train.log 里最后一条 Val result 为准；
5-regis 只用已经明确 success 的 stage；
正在训练的 stage 不混进平均值。
```

这次 ScanNet++ `risk_gated_v2_regis2` 仍在训练，因此本文不把它写进 ScanNet++ 结论。

### 5.6 probe 能筛方向，但不能替代 full-run

BAR-lite probe 曾有一点正信号，但 full-run 明显负收益。Risk-Gated v1 probe 在 ScanNet++ 又出现异常大跌，后来证明有实现偏差。

所以 probe 的定位应该是：

```text
发现明显崩盘；
暴露实现问题；
快速看方向；
但不能替代 20 epoch full-run 和 5-regis 平均。
```

## 6. 当前阶段的底层判断

### 6.1 当前最好方法仍然没有新增语义信息源

Risk-Gated Entropy v2 虽然当前最好，但它仍然只是在已有 GFS-VL/RCPL 信息上做更谨慎的使用：

```text
同一个 backbone；
同一个 VLM feature 来源；
同一个 support prototype；
同一个点级 candidate set；
没有引入区域一致性；
没有 teacher agreement；
没有新增外部标注。
```

因此它的上限天然有限。它能减少错误锐化，但不能让错误 candidate 自动变正确。

### 6.2 当前涨点来自“少犯错”，不是“更强发现 novel”

从结果看，v2 相对 Entropy-lite 的最大变化是收回高风险类失血，而不是某些 novel 类突然大幅跃升。

这说明当前方法的主收益机制是：

```text
对安全候选继续轻量 entropy；
对风险候选降低锐化强度；
减少 table/display/storage/bathroom 等类组的过度自信错误；
维持 baseline hard pseudo-label 不被破坏。
```

换句话说，当前方法更像稳定器，不像新信息源。

### 6.3 ScanNet200 和 ScanNet++ 的差异仍然成立

ScanNet200 的 v2 已经转正，而且是当前最好。ScanNet++ 的 v2 regis1 虽然明显好过 v1 和 Entropy-lite，但仍低于 baseline。

这说明之前对两个数据集差异的判断仍然成立：

```text
ScanNet200 candidate 噪声相对可控，轻量 entropy + risk gate 能转成净收益；
ScanNet++ baseline ignore 更大、candidate 更宽、家具/薄物体/小物体更容易混，点级 risk gate 只能缓解，不能根治。
```

ScanNet++ 当前最积极的信号是：v2 至少没有像 v1 那样崩盘，也比 Entropy-lite 更接近 baseline。但它还没有证明能超过 baseline。

## 7. 阶段性结论

这一阶段可以收束成几条明确结论。

第一，早期 RCPL 的主要问题已经不是谜题。先是 hard pseudo-label 被覆盖，后来是 partial loss 权重过重。lossfix 解决了这两个问题，让 RCPL 从明显负收益回到基本打平。

第二，Entropy-lite 是当前路线里第一个真正稳定有效的新增模块。它在 ScanNet200 5-regis 上超过 baseline，原因是它足够轻，只对少量高置信 candidate 做 logits calibration，而不是强行改写监督。

第三，BAR-lite 不适合作为当前主线。HoP3D 的层级思想有启发，但直接上强几何约束会伤害室内语义邻近类。

第四，Risk-Gated v1 probe 的崩盘主要是实现问题，不是风险门控思想本身失败。类别 id 错位和 top1-logit 风险并入，是这轮最值得记住的两个坑。

第五，Risk-Gated Entropy v2 是当前 ScanNet200 最好版本。它相对 baseline 提升 `+0.89` mIoU、`+1.15` Novel、`+1.05` HM；相对 Entropy-lite 又提升 `+0.33` mIoU、`+0.43` Novel、`+0.39` HM。

第六，v2 的增益本质是“类组止血”。它收回了 `coffee table`、`shower wall`、`radiator`、`tv`、`file cabinet` 等此前被 Entropy-lite 伤到的类别，但也牺牲了一些其他类，所以整体仍是小幅提升。

第七，ScanNet++ 还没有转正。v2 regis1 比 Entropy-lite 和 v1 probe 健康很多，但仍低于 baseline regis1，尤其 allAcc 仍差。这说明 ScanNet++ 的问题不是简单 entropy 风险门控就能完全解决。

第八，训练自动化本身已经成为实验可靠性的一部分。`batch_size_val/test=1`、OOM fallback、epoch checkpoint 等待、GPU 自动选择、人工 kill 不自动恢复，这些规则不是工程细节，而是保证实验结论可信的前提。

最后，当前阶段最稳妥的表述是：

```text
Risk-Gated Entropy v2 是当前 ScanNet200 上最好的轻量 RCPL 改造；
它证明了“Entropy-lite + 类组风险门控”比单纯 lossfix、BAR-lite、全局 Entropy-lite 都更健康；
但它仍然是点级 candidate 上的止血型改进，还不是突破 candidate quality 上限的新范式。
```

本文到这里停止，不展开下一步计划。
