# 原因分析13：全网论文调研 - Candidate Quality Gate v3

生成时间：2026-05-13

本文承接 `原因分析12`。上一阶段已经证明 `Risk-Gated Entropy v2` 在 ScanNet200 上是当前最好轻量改造，但它在 ScanNet++ 上仍没有超过 baseline。本文的目标不是继续总结已经跑完的路线，而是把论文调研结果转成一条更有希望带来实质涨点的新路线。

本文使用了 `paper-search-usage`、`arxiv-search` 和 `deep-research` 的流程。实际执行中，`paper-search` MCP 聚合检索发生 120s 超时，后续切换到 `arxiv-search` 脚本与网页/论文页面检索；`arxiv-search` 原脚本存在 `main()` 不打印返回值的问题，因此通过导入 `query_arxiv()` 并显式打印结果完成检索。

## Executive Summary

当前最关键的判断是：`Risk-Gated Entropy v2` 已经把“错误锐化”压低了一部分，但它仍然没有解决 `candidate set` 本身的质量问题。ScanNet200 v2 5-regis 平均达到 `mIoU 0.4020 / Base 0.6780 / Novel 0.3284 / HM 0.4425`，相对 baseline 提升 `+0.89 mIoU / +1.15 Novel / +1.05 HM`；但 ScanNet++ regis1 仍低于 baseline，regis2 当前也低于对应 baseline，说明 ScanNet++ 的候选噪声不是风险类降权就能根治 [1][2]。

论文调研给出的方向非常集中。GFS-VL 原文的强收益来自 `pseudo-label selection + adaptive infilling + novel-base mix`，也就是先提高伪标签质量，再训练 segmentor；你当前的 RCPL/entropy 系列主要是在已有 candidate 上做 partial-label 和轻量 logits calibration，并没有引入新的质量闭环 [3]。PLOVIS 这类新近 3D 伪标签方法直接把“两阶段伪标签过滤 + 类均衡 memory bank”作为抗噪核心 [4]。Superpoint-guided semi-supervised segmentation 与 SSPC-Net 则把 superpoint/graph/region 作为伪标签传播和一致性约束的单位，而不是在孤立点上判断监督是否可信 [5][6]。OpenScene、RegionPLC、OpenMask3D、Open3DIS、Segment3D 等开放词表 3D 方法也共同指向一个经验：开放词表语义判断最好附着在区域、mask 或 instance 上，纯点级 confidence 容易误判边界与小物体 [7][8][9][10][11]。

因此，下一步不建议继续扫全局 `cond_entropy_weight`、`marginal_entropy_weight` 或 `beta`。更值得做的是 `Candidate Quality Gate v3`：在 `target_calibrate_rcpl()` 生成 `candidate_mask` 后、进入 singleton/partial/entropy 前，增加候选置信、候选 margin、base reject、类均衡、region consistency 和 checkpoint agreement。它的目标不是扩大监督覆盖，而是把 ScanNet++ 中最容易伤人的 `table/chair/cabinet/shelf/bag` 等候选先过滤掉或降权，让留下来的 candidate 真正更像可靠监督。

本文的推荐优先级是：

```text
P0: 先补诊断，不再盲跑 full-chain。
P1: Candidate Quality Gate v3：两阶段过滤 + base reject + class-balanced quota。
P2: Region Consistency Gate v1：用 instance/voxel-connected component/superpoint 约束点级 candidate。
P3: Checkpoint Agreement Teacher v1：复用 baseline/lossfix/v2 checkpoint 做离线一致性筛选。
P4: 外部 2D/3D dual-path pseudo-label cache：只作为 ScanNet++ 的高成本上限路线。
```

## 1. 当前瓶颈重新定位

`原因分析12` 的关键结论是，Risk-Gated Entropy v2 是止血型改进。它在 ScanNet200 上把 Entropy-lite 伤到的一批风险类收回来，例如 `coffee table`、`shower wall`、`radiator`、`tv`、`file cabinet`，最终把 ScanNet200 5-regis 平均推到当前最好 [1]。但它并没有让 novel 类大面积跃升，也没有新增语义来源 [1]。

截至本文写作时，本地链条已经比 `原因分析12` 更新：ScanNet++ v2 regis2 已完成，regis3 正在训练。当前可确认的 ScanNet++ 结果如下：

| regis | 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---|---:|---:|---:|---:|---:|---:|
| regis1 | baseline | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 |
| regis1 | Risk-Gated v2 | 0.3725 | 0.6178 | 0.2089 | 0.3123 | 0.4808 | 0.8058 |
| regis2 | baseline | 0.3848 | 0.6161 | 0.2306 | 0.3356 | 0.4908 | 0.8273 |
| regis2 | Risk-Gated v2 | 0.3748 | 0.5916 | 0.2302 | 0.3315 | 0.5010 | 0.8034 |

regis2 的信号比 regis1 更清楚：v2 的 Novel 基本贴近 baseline，但 Base 和 allAcc 明显掉。也就是说，当前 ScanNet++ 问题不只是“novel 没涨起来”，而是新增弱监督仍在扰动 base/novel 边界。风险门控保护了部分 novel 混淆，但没有阻止错误 candidate 通过 shared backbone 和 logits competition 影响大面积 base 类 [1][2]。

这也解释了为什么继续调全局权重的收益会很小。当前代码里，RCPL 的核心入口是 `target_calibrate_rcpl()`，它先调用 GFS-VL 原始 `pseudo_label_selection()`，再在 `cur_label == -1` 的区域对所有 novel prototype 计算相似度并生成 `candidate_mask` [2]。后续 singleton 会直接变成 hard target，2 到 `k_max` 的候选进入 partial loss，Entropy-lite/v2 再在少量 candidate 上做条件熵和 marginal entropy [2]。这个路径的瓶颈不是“训练还不够用力”，而是“进入 loss 前的候选质量没有被充分证明”。

## 2. GFS-VL 原文给出的反向提醒

GFS-VL 原文把 3D VLM 的知识定义成“dense but noisy”，把 few-shot support 定义成“accurate yet sparse”，核心设计就是用 support prototype 过滤低质量 VLM 预测，再用 adaptive infilling 补全被过滤后的 unknown 区域 [3]。在 ScanNet200 的消融表里，直接用 raw pseudo-label 的 5-shot 结果是 `mIoU-N 22.30 / HM 33.28`；加 Pseudo-label Selection 后到 `26.51 / 38.35`；再加 Adaptive Infilling 后到 `28.03 / 39.39`；完整加 Novel-Base Mix 后到 `31.81 / 43.22` [3]。

这组消融对当前路线很重要。GFS-VL 的大收益不是来自“对任意 candidate 更自信”，而是来自“先过滤，再补全，再保留上下文”。而当前 RCPL/Entropy 系列在 lossfix 之后基本遵守了不覆盖 baseline hard pseudo-label 的原则，但新增模块仍然主要在点级候选上工作。Risk-Gated v2 只是告诉某些高风险类“少推一点”，不是告诉系统“哪些候选是真的更可靠”。

因此，下一步应该回到 GFS-VL 原文的大方向：质量优先。不同的是，我们不需要推翻已有系统，而是在现有 `candidate_mask` 前后加更细的质量判定。

## 3. 论文调研主线一：PLOVIS 式两阶段过滤

PLOVIS 是 2026 年的 3D 点云数据高效语义分割方法，它用 open-vocabulary image segmentation 生成 3D 伪标签，并明确把“two-stage filtering of pseudo labels + class-balanced memory bank”作为处理伪标签噪声和类不平衡的核心 [4]。它的任务设置和 GFS-VL 不完全一样，但机制非常贴近 ScanNet++ 的瓶颈：伪标签不是一次阈值筛完就能用，必须先去掉低置信，再去掉“看起来高置信但很可能错”的标签，同时避免训练被少数高频类主导 [4]。

迁移到当前项目，可以做成 `Candidate Quality Gate v3`：

```text
Stage 0: 保留现有 PS / AI / RCPL candidate 构造。
Stage 1: 低置信过滤，只保留 candidate_confidence、prototype similarity、top1-top2 margin 足够高的点。
Stage 2: 错误过滤，引入 base reject、risk group reject、class quota、checkpoint agreement。
Memory bank: 记录每类被选中 candidate 的数量、平均置信、平均 margin，抑制 table/chair/cabinet 等过量候选。
```

这里最关键的是 Stage 2。ScanNet++ 上很多错误不是低置信错误，而是 `table/chair/cabinet/shelf/bag` 这类高频或易混类的高置信错误。单纯提高 `rcpl_entropy_min_candidate_confidence` 会丢掉一部分好点，但不一定挡住高置信错点。PLOVIS 的启发是把“低置信”和“可能错误”拆成两道门。

具体到当前代码，`candidate_weight.max(dim=1)` 可以作为候选置信，`similarities.topk(2)` 可以给出 top1-top2 margin，`candidate_count` 已经有。需要新增的是：

```text
candidate_margin = top1_similarity - top2_similarity
base_reject_margin = base_top1_logit - novel_top1_logit
class_selected_count / class_selected_ratio
risk_group_selected_ratio
```

若某点满足 `base_reject_margin > 0` 且 baseline hard/old checkpoint 都倾向 base，则不要让它进入 novel singleton 或 entropy。若某一 novel 类在本 batch/epoch 中候选占比远超均值，尤其是 ScanNet++ 的 `table/chair/cabinet/shelf`，则对该类 candidate 降权或提高 margin 门槛。

## 4. 论文调研主线二：superpoint/region 比点级 candidate 更可靠

Superpoint-guided semi-supervised 3D segmentation 在训练中先生成 superpoint，再用 superpoint 约束伪标签优化、边界特征和特征一致性 [5]。SSPC-Net 也先把点云划分成 superpoint graph，再做动态标签传播和 superpoint dropout，以减少少量标注/伪标签带来的噪声 [6]。这些方法的共同点是：伪标签传播和筛选不应该只看单点，应该让一个局部区域内部形成相对一致的语义证据。

开放词表 3D 方法也支持这个判断。OpenScene 通过 2D/3D 特征对齐获得开放词表 3D 表征 [7]；RegionPLC 直接把 region-level point-language contrastive learning 作为核心 [8]；OpenMask3D、Open3DIS 和 Segment3D 都把 mask、2D mask guidance 或 class-agnostic 3D segments 作为语义附着单位 [9][10][11]。这说明在开放词表和弱监督场景里，区域结构往往比点级 logits 更稳。

当前仓库里 GFS 数据集默认没有把 `instance` 带入 `ScanNet200Dataset_GFS` 和 `ScanNetPPDataset_GFS` 的 `VALID_ASSETS`，训练输入里已有的 `mask` 主要是 Novel-Base Mix 的原始点/插入点标记，不是 region id [2]。所以 region gate 需要新增一个轻量来源：

```text
方案 A：把 instance 作为诊断字段带入 GFS train pipeline，仅用于 region gate，不参与 GT 监督。
方案 B：离线生成 voxel-connected components：按 grid_coord 邻接、颜色/normal 相似度、candidate top1 一致性做小组件。
方案 C：接入 superpoint 预处理，保存 region_id.npy，训练时按 region 聚合 candidate。
```

第一版最建议用方案 B，因为它不需要依赖额外模型。只要能把点划成局部连通区域，就能计算：

```text
region_top1_purity = 区域内 candidate top1 众数比例
region_avg_candidate_count = 区域内 candidate_count 平均值
region_risk_ratio = 区域内风险类 candidate 占比
region_entropy_conflict = 区域内 entropy 选中点类别分散度
```

进入 partial/entropy 的条件从“点自己置信”改成“点自己置信 + 所在区域也一致”。这对 ScanNet++ 尤其重要，因为 `bag/shelf/blinds/window frame` 这类薄物体和小物体常常出现局部碎片化；点级 confidence 容易把边界点推成大类，region gate 至少可以阻止边界噪声被 sharpen。

## 5. 论文调研主线三：teacher agreement 比单 checkpoint confidence 更安全

U2PL 的核心思想是不要把 unreliable pseudo-label 简单丢掉，而是把可靠和不可靠伪标签分层使用 [12]。CPS 用两个网络互相生成 pseudo-label，降低单模型确认偏差 [13]。ST++ 则强调 self-training 的关键在于样本选择，而不是把所有伪标签同等加入训练 [14]。

当前项目没有必要训练双网络。你已经有 baseline、lossfix、Entropy-lite、Risk-Gated v2，以及不同 regis 的 checkpoint。它们虽然不是完全独立 teacher，但足以构成低成本 agreement signal。

推荐做一个离线缓存：

```text
teacher_0 = baseline checkpoint
teacher_1 = lossfix checkpoint
teacher_2 = current Risk-Gated v2 checkpoint

对训练/val scene 缓存：
top1 label, top1 prob, top2 margin, base/novel margin, entropy
```

训练时只需要读缓存，给 candidate 一个 agreement 分数：

```text
agreement = 多 checkpoint top1 是否一致
candidate_hit = teacher top1 是否落在 RCPL candidate set 内
base_conflict = 多 teacher 是否强烈认为该点是 base
```

如果 `agreement` 高且 `candidate_hit` 为真，可以允许更强 partial/entropy；如果 teacher 一致认为是 base，而 RCPL 给了 novel candidate，就降权或 ignore；如果 teacher 之间互相冲突，则只保留 baseline hard CE，不加 entropy sharpening。

这条路线对 ScanNet++ 的收益潜力比继续调 entropy 更大。regis2 已经说明 v2 的 Novel 没怎么差，但 Base/allAcc 掉得明显。teacher agreement 能直接保护 base/novel 边界，而不仅是保护若干风险 novel 类。

## 6. 论文调研主线四：base reject 比强 BAR 更适合当前系统

Geometric Words、COSeg、Multimodality Helps Few-shot 3D Point Cloud Semantic Segmentation 等 few-shot 3D 工作都在强调 support-query 关系、几何结构、跨模态线索对 few-shot 类别判别的重要性 [15][16][17]。但在当前实验里，BAR-lite 这类直接改类别几何的做法已经被 full-run 否定：室内类别天然相近，强行把 `table/desk/coffee table`、`tv/monitor/whiteboard`、`cabinet/file cabinet/bathroom vanity` 拉开，容易伤害本来需要共享上下文的类别 [1]。

所以更合适的做法不是强 BAR，而是轻量 base reject。base reject 不要求改变 prototype 几何，只在候选进入 novel supervision 前问一个问题：

```text
这个点是否已经被 base head / baseline teacher 稳定解释？
```

如果答案是是，就不要把它放进 novel partial 或 entropy。它更像伪标签过滤，不是类别几何重塑。对 ScanNet++ 来说，这比 BAR 更直接，因为当前 regis2 的主要问题是 Base/allAcc 下降，而不是 Novel 完全没有信号。

可以用三个信号实现 base reject：

```text
base_top1_prob > 0.6 且 novel_top1_prob < base_top1_prob
baseline_teacher_top1 为 base 且 top2 margin > 0.1
当前点所在 region 的 base majority > 0.6
```

满足其中两条时，RCPL candidate 不直接使用；若只满足一条，则 candidate_weight 乘 0.25，并禁止 singleton 变 hard。

## 7. 不建议优先做的路线

第一，不建议继续扩大 candidate set。ScanNet++ 的问题已经不是 candidate 覆盖不足，而是候选太宽、边界太乱、base 被扰动。扩大 `k_max` 或降低 threshold 只会把更多不确定点送进 partial loss。

第二，不建议继续只扫全局 entropy 参数。Risk-Gated v2 已经证明类组保护有用，但也证明收益上限有限。全局参数只能在安全类涨和风险类掉之间折中，无法让候选本身变准。

第三，不建议把 `logit_top1_risk` 重新并入 risk gate。v1 probe 已经踩过这个坑，ScanNet++ 的大类会把过大区域划进风险区，使 entropy gate 变得过宽。

第四，不建议把 BAR 作为下一主线。HoP/GW/CAPL 的层级和关系思想可以借，但当前系统最需要的是伪标签质量过滤，不是强制重塑类别几何。

第五，不建议马上引入完整 2D foundation pipeline 做大规模重标注。Open3DIS、Dual-Path Integration、OpenMask3D 这类方法有启发，但第一阶段最好只把它们作为离线 teacher/cache 的上限路线 [9][10][18]。否则工程变量会压过方法判断。

## 8. 推荐实现：Candidate Quality Gate v3

`Candidate Quality Gate v3` 可以直接接在当前 `target_calibrate_rcpl()` 里。推荐顺序如下：

```text
1. 保持现有 prediction = pseudo_label_selection(...)
2. 保持 current_prototypes / updated_prototypes
3. 计算 similarities
4. 构造 local_candidate
5. 新增 quality gate，对 local_candidate 进一步过滤/降权
6. 再写入 candidate_mask / candidate_weight
7. singleton、partial、entropy 使用过滤后的结果
```

第一版只做点级，不上 region：

| 模块 | 信号 | ScanNet++ 默认建议 |
|---|---|---|
| candidate confidence | `candidate_weight.max` 或 `softmax(-nonconformity/temp).max` | normal `>=0.65`，risk `>=0.78` |
| candidate margin | `top1_sim - top2_sim` | normal `>=0.04`，risk `>=0.08` |
| candidate count | `candidate_count` | ScanNet++ 优先 `k_max=2` |
| base reject | base/novel logit margin + baseline teacher | 满足强 base 则 ignore，弱 base 则 weight x0.25 |
| class quota | batch/epoch class selected ratio | 风险类超过均值 2 倍则提高 margin |
| singleton safety | singleton hard 转换 | risk/base-conflict 点不转 hard |

这版的目标不是一次大涨，而是让 ScanNet++ 先不伤 Base/allAcc。成功标准建议写得硬一点：

```text
ScanNet++ regis1/regis2:
allAcc 相对 baseline 不低于 -0.5；
Base 相对 baseline 不低于 -0.5；
Novel 至少不低于 baseline，最好 +0.5 以上；
HM 至少不低于 baseline，最好 +0.5 以上。
```

如果这版能让 ScanNet++ allAcc 从当前 `-2.28/-2.39` 的量级收回到 `-0.5` 附近，即使 Novel 只小涨，也说明方向比 v2 更健康。

## 9. 推荐实现：Region Consistency Gate v1

Region gate 的第一版不建议做复杂。先实现离线 region id：

```text
输入：coord, grid_coord, color, normal
构图：6-neighbor 或半径邻接
断边：空间距离过大、normal 夹角过大、candidate top1 不一致
输出：region_id
```

训练时对每个 region 统计：

```text
region_candidate_majority_class
region_candidate_majority_ratio
region_avg_candidate_count
region_base_teacher_ratio
region_risk_ratio
```

然后把点级 candidate gate 改成：

```text
if region_majority_ratio < 0.55:
    禁止 entropy，partial weight x0.25 或 ignore
elif region_base_teacher_ratio > 0.6:
    base reject
elif region_risk_ratio 高且 region_avg_candidate_count > 1.5:
    risk 类只保留 top1 margin 足够的点
else:
    正常使用
```

这一版的价值在于解释性很强。它能回答：ScanNet++ 掉点是否集中在 region 内候选冲突高的点？如果是，那 region gate 就是当前最该做的模块。

## 10. 推荐实现：Checkpoint Agreement Teacher v1

Checkpoint agreement 可以先作为无训练诊断工具。对 baseline、lossfix、v2 checkpoint 跑一遍 val/train split，保存：

```text
scene_name.npy:
  pred_top1
  pred_prob
  pred_margin
  base_novel_margin
```

再写一个诊断表：

```text
by class:
  candidate_count
  singleton_count
  partial_count
  agreement_rate
  teacher_base_conflict_rate
  selected_entropy_ratio
  final IoU delta
```

如果某类满足：

```text
IoU delta < -3pp
teacher_base_conflict_rate 高
selected_entropy_ratio 高
candidate_count 高
```

那它不是“需要更多 entropy”，而是“需要更强过滤”。这对 `bag/shelf/table/chair/cabinet` 尤其重要。

训练版则很简单：读 cache 后生成 `agreement_weight`，乘到 `candidate_weight` 或 entropy selected mask 上：

```text
agreement_weight = 1.0   if teacher agree and candidate hit
agreement_weight = 0.25  if teacher conflict
agreement_weight = 0.0   if strong base conflict
```

这样不会破坏现有 loss 结构，也不会引入新的大模型。

## 11. 建议实验顺序

第一步，暂停继续发明新 entropy 变体，先做无训练诊断。用 ScanNet++ regis1/regis2 的 baseline 和 v2 checkpoint，统计 candidate quality by class。尤其看：

```text
table, cabinet, chair, office chair, blinds, shelf, sink, bag
```

第二步，跑 `Candidate Quality Gate v3-point` 的 regis1/regis2 probe。这里 probe 不要只看 3 epoch 的趋势，至少要跑到 full 20 epoch 的单 regis，因为 ScanNet++ 的 Base/allAcc 变化常常到后期才显出来。

第三步，如果 point gate 能收回 allAcc，再上 `Region Consistency Gate v1`。region gate 的重点是解释掉点来源，不要一开始把规则做得太复杂。

第四步，再考虑外部 2D/3D teacher cache。PLOVIS、Open3DIS、Dual-Path Integration 的完整思路都可能提高上限，但工程成本更高，适合作为 ScanNet++ 专项增强，而不是下一步第一优先级 [4][10][18]。

建议最小实验矩阵：

| 实验 | 改动 | 目的 |
|---|---|---|
| diag_v2 | 不训练，只统计 v2 candidate by class/region | 找出 ScanNet++ 真正噪声来源 |
| cqg_v3_point | confidence + margin + base reject + class quota | 验证能否收回 Base/allAcc |
| cqg_v3_no_entropy | 关闭 cond entropy，只保留过滤后的 partial/marginal | 判断问题是否仍由 entropy 造成 |
| cqg_v3_region | 加 region consistency | 验证区域门控能否保护 bag/shelf/blinds |
| cqg_v3_teacher | 加 checkpoint agreement | 验证离线 teacher 是否比单模型 confidence 更有效 |

## 12. 本文结论

当前实验的瓶颈已经从“RCPL 实现是否正确”变成“candidate quality 是否可信”。lossfix 解决了 hard pseudo-label 被覆盖和 partial loss 过强；Entropy-lite 让 ScanNet200 第一次稳定超过 baseline；Risk-Gated v2 又收回一部分高风险类失血。但这些都还是在同一个点级 candidate set 上做更谨慎的使用。

论文调研给出的共同答案是：伪标签方法要涨得更明显，必须先提高伪标签筛选质量。PLOVIS 提醒我们做两阶段过滤和类均衡；superpoint/SSPC-Net 提醒我们用区域约束；OpenScene/RegionPLC/OpenMask3D/Open3DIS/Segment3D 提醒我们开放词表语义最好附着在 region/mask/instance 上；U2PL/CPS/ST++ 提醒我们不可靠伪标签要分层使用和交叉验证 [4][5][6][7][8][9][10][11][12][13][14]。

所以下一阶段最值得押的是：

```text
Candidate Quality Gate v3
= two-stage candidate filtering
+ base reject
+ class-balanced quota
+ region consistency
+ checkpoint agreement
```

它和当前方法兼容，不需要换 backbone，不需要重训 VLM，也不需要立刻引入复杂外部 teacher。它直接针对 ScanNet++ 当前最痛的地方：candidate 宽、base 被扰动、allAcc 掉、风险类高置信误伤。若它能先把 ScanNet++ 的 allAcc/Base 失血收回来，再让 Novel 小幅超过 baseline，才有希望把当前路线从“止血型小涨”推到“质量闭环型实质涨点”。

## Bibliography

[1] Local report (2026). "原因分析12：阶段性总结 - Risk-Gated Entropy v2". `/mnt/sda1/feifei/FewShot/gfs-vl-official/docs/原因分析12（阶段性总结-Risk-Gated Entropy v2）.md`

[2] Local code/logs (2026). `gfs-vl-rcpl-incremental-exp/pointcept/engines/train.py`; `exp_chains/risk_gated_entropy_v2_full_20260512`; ScanNet++ regis1/regis2 train logs.

[3] An et al. (2025). "Generalized Few-shot 3D Point Cloud Segmentation with Vision-Language Model". arXiv:2503.16282. https://arxiv.org/abs/2503.16282

[4] Furuya (2026). "Data-Efficient Semantic Segmentation of 3D Point Clouds via Open-Vocabulary Image Segmentation-based Pseudo-Labeling". arXiv:2604.11007. https://arxiv.org/abs/2604.11007

[5] Yang et al. (2021). "Superpoint-guided Semi-supervised Semantic Segmentation of 3D Point Clouds". arXiv:2107.03601. https://arxiv.org/abs/2107.03601

[6] Cheng et al. (2021). "SSPC-Net: Semi-supervised Semantic 3D Point Cloud Segmentation Network". arXiv:2104.07861. https://arxiv.org/abs/2104.07861

[7] Peng et al. (2023). "OpenScene: 3D Scene Understanding with Open Vocabularies". CVPR / arXiv:2211.15654. https://arxiv.org/abs/2211.15654

[8] Yang et al. (2024). "RegionPLC: Regional Point-Language Contrastive Learning for Open-World 3D Scene Understanding". CVPR / arXiv:2304.00962. https://arxiv.org/abs/2304.00962

[9] Takmaz et al. (2023). "OpenMask3D: Open-Vocabulary 3D Instance Segmentation". NeurIPS / arXiv:2306.13631. https://arxiv.org/abs/2306.13631

[10] Nguyen et al. (2023). "Open3DIS: Open-Vocabulary 3D Instance Segmentation with 2D Mask Guidance". arXiv:2312.10671. https://arxiv.org/abs/2312.10671

[11] Huang et al. (2023). "Segment3D: Learning Fine-Grained Class-Agnostic 3D Segmentation without Manual Labels". arXiv:2312.17232. https://arxiv.org/abs/2312.17232

[12] Wang et al. (2022). "Semi-Supervised Semantic Segmentation Using Unreliable Pseudo-Labels". CVPR / arXiv:2203.03884. https://arxiv.org/abs/2203.03884

[13] Chen et al. (2021). "Semi-Supervised Semantic Segmentation with Cross Pseudo Supervision". CVPR / arXiv:2106.01226. https://arxiv.org/abs/2106.01226

[14] Yang et al. (2021). "ST++: Make Self-training Work Better for Semi-supervised Semantic Segmentation". arXiv:2106.05095. https://arxiv.org/abs/2106.05095

[15] Xu et al. (2023). "Generalized Few-Shot Point Cloud Segmentation via Geometric Words". ICCV / arXiv:2309.11222. https://arxiv.org/abs/2309.11222

[16] An et al. (2024). "Rethinking Few-shot 3D Point Cloud Semantic Segmentation". CVPR. https://openaccess.thecvf.com/content/CVPR2024/html/An_Rethinking_Few-shot_3D_Point_Cloud_Semantic_Segmentation_CVPR_2024_paper.html

[17] An et al. (2025). "Multimodality Helps Few-shot 3D Point Cloud Semantic Segmentation". ICLR / arXiv:2410.22489. https://arxiv.org/abs/2410.22489

[18] Ton et al. (2024). "Zero-Shot Dual-Path Integration Framework for Open-Vocabulary 3D Instance Segmentation". arXiv:2408.08591. https://arxiv.org/abs/2408.08591

## Methodology Appendix

本轮调研先阅读本地 `原因分析12`、GFS-VL PDF 和当前 `train.py` 实现，确认现有方法的真实瓶颈在 `candidate_mask` 进入 singleton/partial/entropy 前缺少质量闭环。随后使用 `paper-search-usage` 尝试多源论文检索；聚合 MCP 检索超时后，按用户要求切换到 `arxiv-search`，并补充网页/论文页检索。检索关键词覆盖 generalized few-shot 3D point cloud segmentation、open-vocabulary 3D semantic segmentation、pseudo-label filtering、superpoint semi-supervised segmentation、cross pseudo supervision、self-training sample selection、open-vocabulary 3D instance segmentation。

本文没有把外部论文结果当作可直接复现的涨点，而是抽取可迁移机制，并逐一对齐当前项目的代码接口：`pseudo_label_selection()`、`target_calibrate_rcpl()`、`candidate_mask`、`candidate_weight`、`partial_point_mask`、`rcpl_entropy_regularization()`。所有推荐都以“不换 backbone、不重训 VLM、不扩大工程变量”为第一约束。
