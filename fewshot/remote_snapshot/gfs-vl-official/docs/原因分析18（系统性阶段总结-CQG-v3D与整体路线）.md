# 原因分析18：系统性阶段总结 - CQG-v3D 与整体路线

生成时间：2026-05-15

本文是当前阶段的总总结。它承接 `原因分析1-17`、`行动路线1`、`行动路线2` 与 `原因分析13` 的论文调研，整理这一轮从 RCPL lossfix、Entropy-lite、Risk-Gated Entropy、HoP/BAR-lite 到 CQG-v3 系列的完整改进路径。

本轮最新完成的是 `CQG-v3D base-soft-quota regis1` 双数据集实验。它不是完整 5-regis 结论，但它给出了一个重要信号：class quota 能缓解 v3C 的无约束 candidate 进入问题，尤其在 ScanNet++ 上第一次把 regis1 的 mIoU、Novel、HM 明显拉到 baseline 之上。

## 1. 当前最终结论

第一，完整 5-regis 口径下，当前最稳的已完成结果仍是：

```text
ScanNet200: CQG-v3 no-entropy 5-regis avg
ScanNet++ : baseline 5-regis avg 仍强于已完成的 CQG-v3 no-entropy 5-regis
```

第二，最新 `CQG-v3D base-soft-quota` 是目前最有希望继续推进的下一主线，但它只完成了 regis1：

```text
ScanNet200 regis1: mIoU/Novel/HM 继续超过 Risk-Gated v2 与 CQG no-entropy regis1；
ScanNet++ regis1 : mIoU/Novel/HM 第一次明显超过 baseline regis1；
共同问题       : Base/allAcc 仍低，说明 candidate 质量改善了，但 base 保护还不够。
```

第三，当前方法的核心瓶颈已经从“RCPL 会不会拉坏 baseline”转移到“如何让新增 candidate 既带来 Novel/HM，又不侵蚀 Base/allAcc”。这意味着继续小幅调 beta、全局 entropy 权重、confidence 阈值的收益会越来越小，后续应该围绕 candidate 质量、类级配额、region/teacher agreement 做结构性改进。

## 2. 最新 v3D 结果

### 2.1 ScanNet200 regis1

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 |
| Risk-Gated Entropy v2 regis1 | 0.4046 | 0.6776 | 0.3318 | 0.4455 | 0.5465 | 0.8196 |
| CQG-v3 no-entropy regis1 | 0.4022 | 0.6835 | 0.3272 | 0.4425 | 0.5453 | 0.8189 |
| CQG-v3B hard base-reject regis1 | 0.4044 | 0.6653 | 0.3348 | 0.4455 | 0.5539 | 0.8119 |
| CQG-v3C base-soft regis1 | 0.4035 | 0.6661 | 0.3334 | 0.4444 | 0.5485 | 0.8116 |
| CQG-v3D base-soft-quota regis1 | 0.4083 | 0.6665 | 0.3394 | 0.4498 | 0.5572 | 0.8085 |

差值，单位为百分点：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| v3D - Risk-Gated v2 regis1 | +0.37 | -1.11 | +0.76 | +0.43 | +1.07 | -1.11 |
| v3D - CQG no-entropy regis1 | +0.61 | -1.70 | +1.22 | +0.73 | +1.19 | -1.04 |
| v3D - v3C base-soft regis1 | +0.48 | +0.04 | +0.60 | +0.54 | +0.87 | -0.31 |
| v3D - baseline 5-regis avg | +1.52 | -1.25 | +2.25 | +1.78 | +0.87 | -0.40 |

ScanNet200 的 v3D 说明 quota 是有效补丁。相比 v3C，它没有继续牺牲 Base，反而略微回升，同时 Novel/HM 继续涨。这说明此前 v3C 的问题不是 base-soft 思路错，而是 candidate 进入缺少分布约束。

但 v3D 的 Base/allAcc 仍低于 no-entropy 与 Risk-Gated v2。也就是说，v3D 更像“Novel/HM 激进型”的候选版本，而 no-entropy 是“整体稳定型”的完整版本。没有 5-regis 前，不能把 v3D 宣布为 ScanNet200 当前最终最好结果。

### 2.2 ScanNet++ regis1

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline regis1 | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 |
| CQG-v3 no-entropy regis1 | 0.3770 | 0.6146 | 0.2186 | 0.3225 | 0.5097 | 0.8063 |
| CQG-v3B hard base-reject regis1 | 0.3679 | 0.6068 | 0.2087 | 0.3105 | 0.4694 | 0.8080 |
| CQG-v3C base-soft regis1 | 0.3736 | 0.5880 | 0.2308 | 0.3314 | 0.4909 | 0.8062 |
| CQG-v3D base-soft-quota regis1 | 0.3852 | 0.6016 | 0.2409 | 0.3441 | 0.5229 | 0.8142 |

差值，单位为百分点：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| v3D - baseline regis1 | +0.75 | -1.75 | +2.42 | +2.30 | +4.80 | -1.44 |
| v3D - CQG no-entropy regis1 | +0.82 | -1.30 | +2.23 | +2.16 | +1.32 | +0.79 |
| v3D - hard reject regis1 | +1.73 | -0.52 | +3.22 | +3.36 | +5.35 | +0.62 |
| v3D - v3C base-soft regis1 | +1.16 | +1.36 | +1.01 | +1.27 | +3.20 | +0.80 |

这是 ScanNet++ 目前最关键的一组结果。v3D 同时超过 no-entropy、hard reject、base-soft，并且相对 baseline regis1 的 mIoU、Novel、HM 都转正。它证明 ScanNet++ 不是完全不适合 RCPL/CQG，而是需要比 ScanNet200 更强的 candidate 分布控制。

但 Base/allAcc 仍低于 baseline。ScanNet++ 的 baseline hard pseudo-label 对高频 base 类和整体点准确率仍然很强；v3D 把更多 Novel 信号引进来了，却还没有完全避免对 base 区域的侵蚀。这也是后续优化的主矛盾。

## 3. 完整 5-regis 已完成结论

### 3.1 ScanNet200

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 |
| Entropy-lite full 5-regis avg | 0.3987 | 0.6785 | 0.3241 | 0.4385 | 0.5552 | 0.8159 |
| Risk-Gated Entropy v2 5-regis avg | 0.4020 | 0.6780 | 0.3284 | 0.4425 | 0.5561 | 0.8149 |
| CQG-v3 no-entropy 5-regis avg | 0.4049 | 0.6878 | 0.3294 | 0.4455 | 0.5545 | 0.8190 |

ScanNet200 的主线已经比较清楚：最早的 lossfix 只是止损；Entropy-lite 开始转正；Risk-Gated v2 收回高风险类失血；CQG-v3 no-entropy 用更干净的 candidate 替代 entropy 校准，得到当前最强 5-regis 平均。

这条线的底层逻辑是：ScanNet200 的 baseline 足够强，新增监督必须轻、准、少。只要不覆盖 baseline hard label，并且把 candidate 噪声压住，就可以稳定涨点。

### 3.2 ScanNet++

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline 5-regis avg | 0.3876 | 0.6219 | 0.2315 | 0.3372 | 0.4923 | 0.8264 |
| CQG-v3 no-entropy 5-regis avg | 0.3729 | 0.6085 | 0.2158 | 0.3184 | 0.4932 | 0.8029 |

ScanNet++ 的完整 5-regis 结果仍然提醒我们：单点 regis1 的好信号不能替代完整平均。no-entropy 在 regis1 几乎打平，但 5-regis 后明显低于 baseline，尤其 allAcc 掉得多。ScanNet++ 的难点不是“entropy 开不开”这一层，而是 candidate set 在家具、结构、小物体和语义近邻类上更容易系统性偏移。

v3D 的 regis1 好信号很重要，但它还需要完整 5-regis 才能证明稳定性。

## 4. 这一路改进做对了什么

### 4.1 先保 baseline hard label

早期 RCPL 的最大问题是可能覆盖 baseline hard pseudo-label。GFS-VL baseline 自身已经有 pseudo-label selection 和 adaptive infilling，很多点的 hard label 是强信号。RCPL 如果把这些点改成不稳定 partial label，就会把原本确定的监督变弱。

后续所有有效版本都遵守了一条底线：

```text
baseline hard pseudo-label 必须保留；
RCPL 只在 baseline ignore 区域增量补充；
新增信号宁可少，也不能直接污染已有强监督。
```

这条规则是整个路线从负收益回到可用的第一转折点。

### 4.2 lossfix 修正了 partial loss 的梯度尺度

lossfix 解决的是 partial 点太少却在 partial 集合内部取 mean 的问题。这个错误会让少量噪声 candidate 拥有过强梯度。修完以后，RCPL 不再明显拉坏模型，但提升仍然有限。

这说明 lossfix 的定位是“把方法救回来”，不是“真正制造大涨点”。

### 4.3 Entropy-lite 第一次证明轻量校准有效

Entropy-lite 的价值是把校准强度降下来，只对有限 candidate 做轻量 regularization，不再大规模强行锐化。它在 ScanNet200 5-regis 上第一次稳定超过 baseline。

但全局 entropy 仍会伤高风险类。`coffee table / tv / radiator / file cabinet / shower wall / office chair` 这类语义近邻或者形态易混类别，会被过度校准拖累。

### 4.4 Risk-Gated v2 证明了“类组止血”有效

Risk-Gated v2 针对高风险类收手，让 ScanNet200 在 Entropy-lite 之上继续小涨。它的本质不是创造新信息，而是减少错误校准造成的失血。

这也是它涨幅不大的原因：它解决的是“少犯错”，不是“找到更多正确监督”。

### 4.5 BAR/HoP-lite 没有成为当前主线

HoP 的思想给了启发，但直接轻量移植到当前 GFS-VL/RCPL 管线并不顺。BAR-lite 改类别关系的力度过大，对室内 3D 的近邻类关系不够友好。当前 baseline 已经很强，粗暴调整类间结构容易破坏已有判别边界。

这一路踩坑说明：当前阶段不是缺一个更强 regularizer，而是缺一个更可靠的 candidate quality gate。

### 4.6 CQG-v3 no-entropy 把重点从 entropy 转到 candidate 质量

CQG-v3 no-entropy 的结果非常关键。ScanNet200 5-regis 上，它超过 Risk-Gated v2；ScanNet++ 上，它虽然没有超过 baseline，但明显比 point+entropy 健康。

这说明在当前 candidate 覆盖已经很少的情况下，继续对少量不确定点做 entropy sharpening，可能是在放大残余错误。更合理的是先提升 candidate 质量，再决定是否需要校准。

### 4.7 hard reject 和 soft reject 暴露了 base-conflict 的正确处理方式

v3B hard reject 证明：直接删除 base-conflict candidate 会误杀 Novel，尤其 ScanNet++ 会掉得很明显。

v3C soft reject 证明：base-conflict 不能简单删，软化它能保留 Novel/HM，但 Base/allAcc 会被侵蚀。

v3D soft quota 则进一步证明：base-conflict 的处理需要数量约束。也就是说，问题不是某个点该不该进，而是某类 candidate 在一个 scene/region 内进得是否过量。

## 5. 当前底层原因判断

### 5.1 为什么 ScanNet200 已经能涨，但涨幅有限

ScanNet200 baseline 已经不弱，而且 5-regis baseline 平均比最早单 regis 对比更稳。新增方法的空间天然有限。

当前有效增益主要来自：

```text
保住 baseline hard label；
在 ignore 区域添加少量高质量 candidate；
降低 entropy/partial 的错误放大；
对风险类做门控或配额。
```

这类方法更像“精修监督分布”，不是换 backbone 或引入强 teacher，所以涨幅不会突然很大。ScanNet200 上能稳定拿到 `+1pp` 左右 mIoU / HM，已经说明路线有效，但继续靠阈值微调很难再大幅增长。

### 5.2 为什么 ScanNet++ 之前一直轻微掉点

ScanNet++ 的问题更重：

```text
baseline ignore 区域更大；
家具、结构、小物体边界更混；
table/chair/office chair/cabinet/shelf/sink 等类更容易产生高置信错 candidate；
allAcc 对 base/high-frequency 类更敏感；
点级 confidence/margin 不足以判断候选是否真的可靠。
```

因此，ScanNet++ 上单纯 lossfix、Entropy-lite、Risk-Gated v2、CQG no-entropy 都只能缓解问题，不能彻底转正。v3D 之所以出现突破，是因为它第一次把问题从点级阈值提升到了类级数量控制。

### 5.3 为什么 v3D 是当前最值得继续的方向

v3D 相比 v3C 的核心变化是 class quota。它不是把 candidate 变硬，也不是把 entropy 打开，而是在保留 Novel 覆盖的同时限制某些类过量进入。

这正好对应当前瓶颈：

```text
hard reject: 太少，Novel 被误杀；
soft reject: 太多，Base 被侵蚀；
soft quota : 保留软信号，但限制过量进入。
```

ScanNet++ regis1 的结果说明这条路确实抓到了问题。下一步若要继续做，应优先验证 v3D 的 5-regis 稳定性，而不是回到大范围阈值搜索。

## 6. 阶段性方法排名

### 6.1 完整 5-regis 可信排名

ScanNet200：

```text
1. CQG-v3 no-entropy 5-regis avg
2. Risk-Gated Entropy v2 5-regis avg
3. Entropy-lite full 5-regis avg
4. baseline 5-regis avg
5. lossfix / 早期 RCPL 仅小幅或不稳定
```

ScanNet++：

```text
1. baseline 5-regis avg
2. CQG-v3 no-entropy 5-regis avg
```

这里没有把 v3D 放进 5-regis 排名，因为它只完成 regis1。

### 6.2 regis1 探针趋势

ScanNet200 regis1：

```text
v3D base-soft-quota 的 mIoU/Novel/HM 最强；
no-entropy 的 Base/allAcc 更稳；
Risk-Gated v2 仍是强参考点。
```

ScanNet++ regis1：

```text
v3D base-soft-quota 是目前最强探针；
它第一次让 mIoU/Novel/HM 明显超过 baseline；
但 Base/allAcc 仍未恢复到 baseline。
```

## 7. 下一步行动规划

本节只规划，不启动训练。

### 7.1 P0：冻结当前可写结论

当前可以作为阶段性稳定结论写进后续论文/报告的是：

```text
ScanNet200: CQG-v3 no-entropy 5-regis avg 是当前最强轻量改造；
ScanNet++ : CQG-v3 no-entropy 未超过 baseline，说明该数据集需要更强 candidate quality control；
v3D       : regis1 强信号，证明 class quota 是值得扩展的方向，但还不是完整结论。
```

### 7.2 P1：如果继续实验，优先补 v3D 5-regis

后续若恢复训练，第一优先级不是再做新名字，而是补齐：

```text
ScanNet200 CQG-v3D base-soft-quota regis1-5
ScanNet++  CQG-v3D base-soft-quota regis1-5
```

验收口径必须用 5-regis 平均：

```text
ScanNet200: 是否超过 CQG-v3 no-entropy 5-regis avg；
ScanNet++ : 是否超过 baseline 5-regis avg，至少 mIoU/HM/Novel 转正且 allAcc 不再大幅掉。
```

如果 v3D 5-regis 不能稳定，说明 class quota 只是 regis1 偶然或 split-sensitive，不应继续围绕 quota 小调。

### 7.3 P2：ScanNet++ 的真正下一层是 region/teacher agreement

如果 v3D 5-regis 仍伤 Base/allAcc，下一步应回到 `原因分析13` 的系统路线：

```text
teacher agreement cache；
region/superpoint consistency；
base evidence protection；
class-balanced candidate budget；
对 table/chair/office chair/cabinet/shelf/sink 等类做单独风险追踪。
```

关键不是让阈值更严，而是让 candidate 进入训练前多一个“区域一致性”或“教师一致性”的外部证据。ScanNet++ 的错误往往是成片发生的，单点 confidence/margin 无法识别这种结构性偏移。

### 7.4 P3：工程与复现实验规则

继续保持以下规则：

```text
所有最终结论只看 5-regis 平均；
单 regis 只作为探针，不作为最终涨点；
所有差值统一写百分点；
保留 baseline hard pseudo-label 不被覆盖；
test/val batch size 固定为 1；
自动训练允许 OOM fallback，但 checkpoint 必须写完后再 epoch rebatch；
长链训练用统一 chain_status 或负载均衡调度器，避免多条链状态互相覆盖。
```

## 8. 数据来源

最新 v3D 结果：

```text
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_base_soft_quota_regis1_from_lossfix_gpu0bs4_resume_20260514_attempt03_bs3_chunk32768/train.log
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_base_soft_quota_regis1_from_baseline_gpu0bs4_resume_20260514_attempt13_bs4_chunk32768/train.log
exp_chains/cqg_v3_base_soft_quota_gpu0_bs4_resume_20260514/chain_state.json
```

阶段报告：

```text
gfs-vl-official/docs/原因分析12（阶段性总结-Risk-Gated Entropy v2）.md
gfs-vl-official/docs/原因分析13（全网论文调研-Candidate Quality Gate v3）.md
gfs-vl-official/docs/原因分析15（CQG-v3完整实验总结与v3B下一步）.md
gfs-vl-official/docs/原因分析16（CQG-v3B-hard-reject总结与v3C-soft下一步）.md
gfs-vl-official/docs/原因分析17（CQG-v3C-soft总结与v3D-quota小规模路线）.md
```

## 9. 一句话总结

这一阶段最大的收获不是某一次单点涨幅，而是把问题定位清楚了：当前路线的上限不在 loss 权重，也不在继续加 entropy，而在 candidate 质量控制。ScanNet200 已经证明“干净的少量新增监督”可以稳定涨点；ScanNet++ 的 v3D regis1 则第一次证明，只要把 candidate 从点级过滤推进到类级分布约束，这条路仍然有继续变强的空间。
