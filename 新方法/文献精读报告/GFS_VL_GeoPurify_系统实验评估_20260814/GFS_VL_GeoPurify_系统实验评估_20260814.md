# GFS-VL / GeoPurify 系统实验评估报告

> 研究对象：当前服务器 a800 的 fewshot 实验链路（GFS-VL → Adapter/UCGRA → GeoPurify/PAP-C → v7/v8）  
> 评估日期：2026-08-14  
> 数据范围：ScanNet200、regis1、服务器原始 JSON/NPZ/runtime log，以及本地 2026-08-11 至 2026-08-14 实验报告  
> 报告目的：判定瓶颈归因是否成立，评估 GeoPurify 的机制适配性，解释当前收益与代价，并给出可预注册、可证伪的下一轮实验

本文把证据分为三类：**FACT** 表示服务器原始文件或可重算的数值直接支持；**INFERENCE** 表示由多个事实综合出的机制判断；**UNKNOWN** 表示当前数据尚不能回答、必须用后续反事实实验回答的问题。所有百分比均注明分母，避免把不同阶段的数字直接比较。

## Executive Summary

**总判定：方向有价值，但当前机制归因需要改写。**

1. 当前实验已经证明：AI 产生的 class-wrong 错类是重要的直接污染源。P0 的 AI-Novel 已知点为 7,942,480，其中 exact correct 4,054,746、class-wrong 1,482,786、B2N false positive 2,404,948。入口非精确率为 48.95%，但 B2N 最终保持正确 Base 标签；在真正进入 hard-Novel 的已知点中，噪声率是 1,482,786 / 5,537,532 = **26.78%**。因此“学生收到 48.5% AI 噪声”是错误表述，正确表述应是“AI-Novel 入口包含 48.95% 非精确分支，其中有效 hard-Novel 错标率为 26.78%”。
2. AI adaptive infilling 的风险高于总体平均，但它不是全部噪声：实际 infill 子集为 1,550,439 点，其中 860,791 点 class-wrong、689,648 点正确；它贡献了全体 class-wrong 的 58.1%，其内部错误率为 55.52%。其余 class-wrong 来自 raw/PS 等上游分支。AI 是已验证污染源，但尚未证明是 GFS-VL 的全局主瓶颈。
3. 可部署几何信号目前不能给出正确语义类别。P0 中 geo_ai_agree 对 class-wrong 的 AUROC 仅 0.6243，raw cosine 0.5482；combined 0.7304，而 VLM novel probability 为 0.8168。geo_gt_agree 的 0.9997 使用邻居 GT 标签，是 oracle，证明空间标签自相关，不证明纯几何能纠正语义。
4. Route B 的负结果否定的是 raw-PTv3 cosine、K=8、低锐化、1–3 轮的简化实现，不是完整 GeoPurify。原论文使用 Sonata teacher 蒸馏 Student Affinity、K=96、温度 0.05、名义 T=18，并且任务是连续多视图特征的碎片化净化，不是离散 AI 标签纠错。机制上，当前 97% 以上以连贯区域形式存在的错类与 GeoPurify 的主假设不匹配。
5. 当前最可靠的正结果来自 v7 的 VLM-confidence selective infilling/abstention。v7b 在 5 个配对 seed 上的 HM 增量为 +0.0041、+0.0023、+0.0070、+0.0087、+0.0033，均值 +0.00508，配对 t(4)=4.2445，双侧 p=0.01322，95% CI [0.00176, 0.00840]。但该结果在看到前三个正向 seed 后追加两个 seed，属于探索性证据；regis 仍固定为 regis1，不能外推到 support-set 泛化。
6. 下一条主线应从“几何平滑 AI 标签”改为“Region-Calibrated Selective Infill”：用独立区域语义教师打破同源错误，用 class-conditional risk control 决定 hard、partial candidate 或 abstain，用几何只做边界/区域一致性和可信 anchor 传播。完整 GeoPurify 可保留为碎片化噪声的受控支线，而不应继续作为当前主瓶颈的唯一解释。

## Introduction

### 研究问题

本报告回答五个相互独立的问题：

1. 当前 GFS-VL → UCGRA/Adapter → AI infill → student 训练链路是否在正确的问题上优化？
2. AI adaptive infilling 是否是全局性能瓶颈，还是只是一类高风险局部污染？
3. GeoPurify 的几何净化假设是否与当前错误形态匹配？
4. v7/v8 的收益来自几何净化、置信度拒绝、hard participation，还是训练过程中的其他变化？
5. 下一轮怎样设计实验，才能把“相关性改善”升级为“瓶颈因果证据”？

### 结论矩阵

| 命题 | 当前证据 | 判定 | 证据等级 |
|---|---|---|---|
| AI adaptive infilling 会造成可观污染 | infill 内部 class-wrong 55.52%，贡献总 class-wrong 的 58.1% | 成立，但只证明重要污染源 | FACT |
| AI 是全局最大瓶颈 | 没有 AI-off、oracle correction、matched random-drop 的反事实阶梯 | 尚未证实 | UNKNOWN |
| 纯几何可以恢复错误语义类别 | 可部署 geo_ai_agree AUROC 0.6243；PAP-C 修正率约 2.23% | 不支持 | FACT |
| GeoPurify 高层思想完全错误 | 本地 route B 不是忠实复现，且完整方法面向另一种噪声 | 不能这样判定 | INFERENCE |
| v7 置信门控降低下游风险 | 冻结审计净收益 +107,227；v8 HM 五个 seed 全正 | 探索性成立 | FACT |
| hard participation 是主要增益来源 | v7a gate-only 前三 seed +0.0040，v7b +0.0045，增量约 +0.0005 | gate 是主要来源 | INFERENCE |

### 最终路线判断

研究路线的“先做链路审计，再定位污染，再用选择性机制抑制污染”是正确的；错误在于把 GeoPurify 的连续特征净化机制直接当作离散语义错标纠正器，并在缺少反事实时过早把 AI 命名为全局瓶颈。当前应该保留两条分工明确的支线：

- **主线**：独立语义源 + 区域级风险校准 + selective infill/partial loss；
- **辅助线**：忠实复现 GeoPurify，仅在碎片、边界和跨视角不连续子集上检验收益。

## Methodology

### 数据和可复核文件

服务器根目录为 /duqifei/duqifei/fewshot。关键原始证据如下：

| 证据 | 文件 |
|---|---|
| P0 诊断 | gfs-vl-rcpl-incremental-exp/exp/scannet200/geopurify_p0_heldout_full_k5_regis1_20260812_run1/geopurify_p0_diagnosis.json |
| P1 PAP-C 网格 | gfs-vl-rcpl-incremental-exp/exp/scannet200/geopurify_p1_capture.../geopurify_p1_arbitrator_gates.json |
| P1 噪声构成 | 同目录 geopurify_p1_noise_composition_diagnosis.json |
| Route B | gfs-vl-rcpl-incremental-exp/exp/scannet200/geopurify_routeB_strong_full.../geopurify_p0_diagnosis.json |
| v7b runtime | geopurify_v7b.../adapter_fusion_runtime_report.json |
| v8 配对结果 | geopurify_v8... 目录中的 final_test 及本地配对统计报告 |

本地对照文件位于 D:\Ai\a800\新方法\文献精读报告，包括 P0 诊断、P1/P3、Route B、v7、v8 以及 GeoPurify v1–v3 适配方案。服务器原始 JSON 优先于本地报告中的叙述；如两者不一致，以可重算的原始 JSON 和 manifest 为准。

### 指标口径

对最终被标记为 Novel 的已知点，定义：

\[
P_{\mathrm{entry}}=
\frac{N_{\mathrm{exact}}}
{N_{\mathrm{exact}}+N_{\mathrm{classwrong}}+N_{\mathrm{B2N}}}.
\]

这是 AI-Novel 入口精度，包含把真实 Base 点误送入 Novel 分支的 B2N。若 B2N 的最终 target 保持正确 Base 标签，则它不是 hard-Novel 训练噪声，需单独报告：

\[
P_{\mathrm{hard}}=
\frac{N_{\mathrm{exact}}}
{N_{\mathrm{exact}}+N_{\mathrm{classwrong}}},
\qquad
\eta_{\mathrm{hard}}=1-P_{\mathrm{hard}}.
\]

membership recall 衡量真实 Novel 是否仍被送入 Novel 候选：

\[
R_{\mathrm{member}}=
\frac{N_{\mathrm{Novel\;GT}\cap\mathrm{Novel\;candidate}}}
{N_{\mathrm{Novel\;GT}}}.
\]

最终学生指标仍以 Base、Novel 和 harmonic mean 为主：

\[
\mathrm{HM}=\frac{2\cdot\mathrm{Base}\cdot\mathrm{Novel}}
{\mathrm{Base}+\mathrm{Novel}}.
\]

指标必须同时给出点级、组件级和 scene 级结果。数百万相邻点并非独立样本，AUROC 和显著性检验不能把每个点当成互相独立的观测。

### 比较边界

本报告不把不同协议的数字强行合并：

- 历史 5-shot AI-off HM 约 0.3983 使用旧版协议，不能直接与当前 UCGRA-v3、regis1、full20 的 HM 比较；它只能说明 AI 覆盖对旧链路有价值，不能证明关闭 AI 会在当前协议下变差。
- Route B JSON 报告 n_batches_captured=311，而 baseline 为 312；在 scene-id、点数和 checksum 对账完成前，Route B 的百分点变化不能作严格结论。
- v7/v8 固定 support registration regis1，五个 seed 反映优化随机性，不反映 support-set 和 registration 泛化。
- v8 是同一验证数据上的方案选择和终点评估，且 floor、17 个豁免类、v7a/v7b 变体都看过相同验证反馈，当前 p 值不能视为严格 confirmatory。

## Main Analysis

### P0：入口错误不等于有效训练噪声

#### 原始计数与重算

| 类别 | 点数 | 占 AI-Novel 已知点 | 进入 hard-Novel 的含义 |
|---|---:|---:|---|
| exact correct | 4,054,746 | 51.0514% | 正确 Novel 标签 |
| class-wrong | 1,482,786 | 18.6691% | 错误 Novel 类别，直接污染 hard loss |
| B2N false positive | 2,404,948 | 30.2796% | 原始路径误送 Novel，但最终保持 Base 标签 |
| 合计 | 7,942,480 | 100% | 入口 cohort |

因此：

\[
P_{\mathrm{entry}}=4,054,746/7,942,480=51.0514\%,
\]

\[
P_{\mathrm{hard}}=
4,054,746/(4,054,746+1,482,786)=73.22\%,
\]

\[
\eta_{\mathrm{hard}}=
1,482,786/5,537,532=26.78\%.
\]

**FACT：** 48.95% 是入口非精确率，不是学生实际收到的 hard-Novel 错类比例。B2N 的 2,404,948 点在最终 target 中保持正确 Base 标签，应该作为 coverage/路由问题，而不是与 class-wrong 合并成 AI 语义噪声。

#### adaptive infilling 的局部风险

v7 冻结审计记录了实际 AI 补全子集：

| infill 子集 | 点数 | class-wrong | exact correct | 子集错误率 |
|---|---:|---:|---:|---:|
| AI infill | 1,550,439 | 860,791 | 689,648 | 55.52% |

这 860,791 点占全部 class-wrong 的 58.1%，说明 adaptive infilling 的确是富集错误的高风险操作；但它只覆盖 1,550,439 点，且剩余 621,995 个 class-wrong 来自 raw/PS 等其他分支。更严谨的结论是：

> AI infilling 是高风险、可干预的污染源，并且对 class-wrong 有主要贡献；但当前证据不足以把它提升为整个 GFS-VL 的唯一或最大瓶颈。

### P0：什么信号真的能分辨错误

冻结 P0 诊断中的 AUROC 如下：

| 信号 | correct vs class-wrong AUROC | 解释 |
|---|---:|---|
| geo_ai_agree | 0.6243 | 邻居是否同意 AI 标签，区分力弱 |
| raw_cos_mean | 0.5482 | 原始几何特征相似度接近随机 |
| self_sup | 0.5452 | 自监督分数单独不足 |
| combined | 0.7304 | 多个可部署特征组合后有增益 |
| vlm_novel_prob | 0.8168 | 当前最强的非 oracle 信号 |
| geo_gt_agree | 0.9997 | 使用 GT 邻居标签的 oracle，不可部署 |

对 correct vs B2N，energy 0.7626、combined 0.7621；geo_gt_* 约 0.9995 仍是 GT oracle。该排序直接支持 v7 的置信门控，也反驳“几何一致性单独足以纠错”的强叙事。

**循环解释风险：** geo_gt_agree 使用邻居 GT 标签计算 agreement，答案本身已经进入特征；0.9997 只能说明 GT 空间邻域具有强自相关，不能说明无标签几何能够推断正确语义。把它解读为“几何信号近乎完美，只差干净标签源”会高估 GeoPurify 的可部署能力。

### P1/P3：PAP-C 仲裁器没有击穿主错误

P1 枚举 625 个配置，并在同一评估数据上筛选和报告。n_passing=0，最佳配置 precision 52.36%、recall 72.50%，class-wrong correction 2.23%，94.48% class-wrong 仍未纠正，B2N revert 7.49%，misfilter 1.8%。正确型变体只把 exact precision 从 51.05% 推至约 51.29%，recall 从 73.22% 推至约 73.31%。

噪声构成诊断给出：

- class-wrong 的 VLM novel probability 中位数 0.1005，84.88% 小于 0.3；
- correct 的均值约 0.5152，class-wrong 均值约 0.1727；
- B2N 中 orig_target=GT(base) 为 100%；
- class-wrong 中 orig_target=novel_wrong 为 100%；
- energy 均值：correct -5.2713，class-wrong -5.0455，B2N -7.146。

这说明当前系统有一个可用的 confidence-risk frontier：低 VLM 置信度的 AI infill 确实更危险。但 PAP-C 只用邻域标签一致性作为仲裁，不能凭几何把一个连续区域的错误语义改成正确类，因此只能修正少量边界或局部不一致。

### Route B：负结果的正确解释

Route B strong 的结果是 precision 51.0514% → 50.9825%，下降 0.069 个百分点；class-wrong 1,482,786 → 1,509,460；membership recall 0.9026 → 0.9097；B2N 基本不变。它支持“当前简化平滑不适配主错误”的结论，但不支持“GeoPurify 整类方法已经被否定”。

本地 route B 与 GeoPurify 原论文的关键差异：

| 维度 | GeoPurify 原论文 | 本地 Route B strong |
|---|---|---|
| 亲和来源 | Sonata/PTv3 teacher 蒸馏 Student Affinity Network | base-supervised PTv3 raw cosine |
| 输入 | 512D VLM 特征加 RGB/normal 等辅助特征 | 主要使用 raw PTv3 cosine |
| 邻居数 | K=96 | K=8 |
| 权重 | softmax(cos/0.05)，强锐化 | exp(0.1 cos) 加空间项，权重比很弱 |
| 传播 | 名义 T=18 | 1–3 轮 |
| 下游处理 | 连续特征净化后再与文本分类 | 查询与区域 prototype 同时平滑 |

对 cosine ∈ [-1,1]，本地 exp(0.1 cos) 最大权重比仅 e^0.2≈1.22；原版 softmax(cos/0.05) 的锐化强度完全不同。因此当前负结果严格只能否定这条简化实现。

更重要的是，GeoPurify 的目标是多视图 2D VLM 特征投影到 3D 后的碎片、边界破碎和表面内不连续。它的核心假设是：正确语义种子已经存在，只需用几何亲和把连续特征聚合起来。当前 GFS-VL 的主要错误却是 97% 以上形成空间连贯的整体错类，邻居投票会稳定地投回同一个错误类。局部平滑在此不是纠错器，而可能是错误放大器。

原论文自己的失败案例也指出：当初始 2D backbone 产生 fundamental semantic error 时，几何净化通常无法纠正该误分类。故 GeoPurify 对本项目的适配结论是：**对碎片/边界子集部分适配，对连贯语义错类主瓶颈不适配。**

### v7：有效的是选择性拒绝

v7 使用 floor=0.08，并设置 17 个 class exemption。离线冻结审计结果：

| 量 | 结果 |
|---|---:|
| 删除 class-wrong | 176,558，占全局 class-wrong 11.91% |
| 误删 correct | 69,331，占 correct 1.71% |
| 净减少错误标签 | +107,227 |
| blocked 点中错误占比 | 71.80% |
| block AI infill 比例 | 15.86% |
| membership recall | 0.9026 → 0.8625，下降 4.01pp |
| known hard precision 重算 | 约 73.22% → 75.32% |

门控的基本动作可写为：

\[
g_i=\mathbf{1}\{\text{AI-infill}_i=1,\ s_i\ge \tau_{c(i)}\},
\]

其中 s_i 是 VLM novel probability，低于 floor 的点不再硬补全。它没有创造新的语义标签，而是减少高风险 hard loss。因而名称应是 VLM-confidence selective infilling/abstention，而不是 GeoPurify 成功。

v7a gate-only 与 v7b gate+Hard Participation 的前三个配对 seed：

| 变体 | mean ΔB | mean ΔN | mean ΔHM |
|---|---:|---:|---:|
| v7a gate-only | +0.0014 | +0.0040 | +0.0040 |
| v7b gate+HP | +0.0011 | +0.0047 | +0.0045 |

Hard Participation 的边际增益约 +0.0005，且其 runtime 显示 gate 会改变 candidate、rescue、partial loss mass。不能把 v7b 终点增益完全解释成“标签精度因果”，应把它拆成 gate、loss routing 和 coverage 三个因素。

17 个豁免类是用同一验证数据的 GT 选择的，存在 calibration/evaluation leakage。它们可以作为探索性结果保留，但下一轮必须在独立 calibration split 上确定，不允许使用最终评估 GT。

### v8：稳定但小幅的探索性收益

五个配对 seed 的完整结果：

| seed | baseline HM | v7b HM | ΔHM |
|---|---:|---:|---:|
| 5032528 | 0.4445 | 0.4486 | +0.0041 |
| 20260812 | 0.4437 | 0.4460 | +0.0023 |
| 5032529 | 0.4283 | 0.4353 | +0.0070 |
| 5032530 | 0.4326 | 0.4413 | +0.0087 |
| 5032531 | 0.4260 | 0.4293 | +0.0033 |

均值 baseline HM=0.43502，v7b HM=0.44010，平均 ΔHM=+0.00508，配对 SD=0.002676，Cohen paired dz=1.898。双侧 t 检验 p=0.01322，单侧 p=0.00661；Wilcoxon exact 单侧 p=0.03125。Novel 平均增益 +0.00506，Base 平均增益 +0.00222；Base 双侧 p=0.0769，95% CI 跨 0，因此不能写成 Base 显著提升。

这是一项有价值的机制线索，但不是确认性结论，原因有四点：

1. 先观察前三个正向 seed，再追加两个 seed，属于 data-dependent continuation/optional stopping；
2. floor、豁免类和 v7a/v7b 选择都已经看过相同验证反馈；
3. regis 固定为 regis1，五个 seed 只刻画优化随机性；
4. “21/45 类稳定增益”和排除 plant/radiator/tv 后的 9/41 统计存在计数疑点，且类级中位数不等价于每个 seed 的 Novel/HM 配对效应。

因此 v8 的严谨表述应是：

> 在固定 regis1、探索性选择过参数的条件下，v7b 在五个配对训练 seed 上呈现稳定的小幅正向 HM 变化，平均 +0.51 个百分点；该结果支持继续做独立确认，不足以宣称已完成普适性验证。

## Synthesis

### AI 是否真的是 GFS-VL 的瓶颈？

需要把“瓶颈”拆成三个层次：

1. **污染源**：是否制造了错误监督？答案是，是。AI infill 内部错误率 55.52%，class-wrong 对 hard loss 有实质贡献。
2. **最大可恢复源**：如果 oracle 修正该组件，学生 HM 是否获得全链路最大增益？未知。当前没有 AI-off、oracle-correct classwrong、oracle-drop、随机覆盖匹配和 noise dose-response。
3. **系统主瓶颈**：是否比 raw/PS 错误、支持集覆盖、student optimization、类别不平衡更重要？未知。v8 只证明拒绝低置信 infill 有 +0.51pp，而不是证明 AI 解释了全部剩余误差。

一个更稳健的因果归因指标是 oracle gain ratio：

\[
\mathrm{AGR}_k=
\frac{M(\mathrm{do}(\text{component }k\text{ oracle-correct}))-M(\mathrm{baseline})}
{M(\mathrm{all\;oracle})-M(\mathrm{baseline})},
\]

其中 M 为 HM 或 Novel。只有当 AI 的 AGR 在预先定义的置信区间内最大，且相对 raw/PS、routing 和 coverage 组件有可重复优势，才能称它为主瓶颈。

当前最合理的判定是：**AI 是重要且可干预的局部瓶颈，不是已经证实的全局瓶颈。** 这比“AI 噪声 48.5%，所以 AI 是主瓶颈”更准确，也更能指导下一轮实验。

### GeoPurify 是否适配？

高层思想“利用 3D 几何降低投影噪声”是正确方向，但任务级适配性只有部分成立：

- 适配部分：边界碎片、跨视角不一致、同一物体表面特征不连续；
- 不适配部分：整块连贯区域被 VLM 赋予错误 novel 类，几何没有语义 unary；
- 风险：AI-only 图传播的 pairwise 项会强化错误一致性；
- 证据：PAP-C class-wrong correction 2.23%，Route B precision 下降，geo_ai_agree AUROC 0.6243。

因此 geometry 应被降级为 **结构先验和传播约束**，不能单独承担 **语义纠错**。几何的价值应通过噪声拓扑分层评估，而不是只看总体 precision：

\[
\text{Noise topology}\in
\{\text{fragmented},\text{boundary},\text{coherent-component},\text{thin-class}\}.
\]

### 当前真正解决了什么？

当前已解决：

- 用冻结审计把入口错误拆成 exact、class-wrong 和 B2N；
- 发现 VLM confidence 比纯几何 agreement 更能预测 class-wrong；
- 用 floor gate 选择性拒绝低置信 infill；
- 通过 matched seed 修正固定 baseline 造成的统计误判；
- 证明 v7b 有稳定但小幅的探索性 HM 增益。

当前尚未解决：

- 连贯区域的语义错类纠正；
- AI、raw/PS、support prototype 和 student loss routing 的因果贡献分解；
- 阈值在新场景、新 registration、新 seed 上的校准；
- 基于独立语义源的区域级判断；
- 细长、小样本类别的 worst-case 风险。

### 隐藏问题清单

1. **分母混用**：入口 precision、hard precision、membership recall 和最终 HM 在既有报告中交叉出现，容易制造“48.5% 训练噪声”的错误结论。
2. **同源证据闭环**：VLM、prototype 和部分区域特征可能共享 CLIP/2D backbone；两个模型一致不等于独立正确。
3. **GT oracle 混入**：geo_gt_agree、17 类 exemption 和部分配置选择使用了评估 GT，不能作为部署性能。
4. **样本身份风险**：Route B 311 vs 312 batch 的 manifest 差异可能造成伪增益或伪下降。
5. **点级显著性膨胀**：相邻点高度相关，点数巨大不代表有效样本量巨大；应以 scene/component/episode 为统计单位。
6. **可选停止**：v8 的追加 seed 和单侧方向检验会低估真实不确定性。
7. **覆盖率代价**：v7 precision 上升同时 membership recall 下降 4.01pp；如果 downstream loss 对稀有 Novel 类敏感，单点 precision 不能代表总体收益。
8. **学生端混淆**：v7b 改变 candidate/rescue/partial loss mass；teacher 净化、coverage 和 student routing 未被完全隔离。
9. **高方差类别**：plant、radiator、tv 的 seed SD 较大，分别约 0.096、0.080、0.052；整体 HM 增益可能被少数类别随机性调制。
10. **Route B 忠实性不足**：当前负结果不能作为完整 GeoPurify 的复现结论。

## Related Methods

### 顶会/高质量方法与本项目缺口的映射

| 方法 | 主要贡献 | 对本项目的直接启发 | 不能直接解决的部分 |
|---|---|---|---|
| GFS-VL，CVPR 2025 [1] | prototype-guided pseudo-label selection 与 adaptive infilling | 明确现有 AI 补全链路和 Novel/Base mix | 同一 VLM 同时筛选和补全，难以纠正同源语义错误 |
| GeoPurify，ICLR 2026 [2] | Sonata 蒸馏 affinity、geometry-guided pooling | 可处理碎片、边界和连续特征破碎 | 不能凭几何创造缺失语义；不等同伪标签过滤 |
| RegionPLC，CVPR 2024 [3] | 多 2D foundation model 的区域描述和 3D-aware fusion | 提供独立区域级 unary | 区域聚合可能吞掉薄小类，且要验证与现有 VLM 的误差相关性 |
| Open3DIS，CVPR 2024 [4] | 多帧 2D instance mask 聚合成 3D 区域 | 对连贯错类提供物体/区域教师 | stuff 类和实例到语义映射仍有风险，需要 RGB、位姿和 2D 模型 |
| OpenScene，CVPR 2023 [5] | 图像、文本和稠密 3D 特征共嵌入 | 作为第二教师或 disagreement 信号 | 若共用 CLIP 特征，错误可能高度相关 |
| Geometric Words，ICCV 2023 [6] | 共享 geometric words/prototypes | 提供形状 unary，避免只做邻居平滑 | 几何相似类和薄小类仍难区分 |
| CorrMatch，CVPR 2024 [7] | 相关矩阵提取 shape 并做高置信区域传播 | 只从独立干净种子传播 | AI-only 种子会把整块错类扩散 |
| UniMatch，CVPR 2023 [8] | weak/strong consistency 与 feature perturbation | 改善学生端未标记点利用率 | teacher 稳定地错时会强化错误 |
| LaserMix，CVPR 2023 [9] | 3D 扰动混合和一致性约束 | 可改造成 superpoint/instance mixing | 主要改善 student absorption，不提供正确语义 |
| ST++，CVPR 2022 [10] | checkpoint stability 选择可靠样本 | 引入跨 epoch/seed 稳定性风险特征 | 稳定错误仍会通过，必须和独立教师联用 |
| UNICON，CVPR 2022 [11] | JS divergence、类均衡 clean selection 和双网络 | 替代全局 floor 与人工豁免 | 原方法面向样本级随机噪声，本项目需改为 region 级 |
| Conformal Risk Control，2022/2025 版本 [12] | 有限样本风险控制和 coverage-risk 权衡 | 以 scene/episode 为单位确定 class-conditional 阈值 | 点相关、稀有类会使阈值保守，需分层校准 |

### 方法选择原则

下一轮方法必须满足三条：

1. 至少一个语义 unary 与当前 AI/prototype 不是同源；
2. 所有 threshold、class exemption 和传播 seed 都在独立 calibration 数据上确定；
3. uncertainty 必须有第三种动作 partial/abstain，不能在 hard 与直接丢弃之间二选一。

## Recommendations

### 推荐架构：Region-Calibrated Selective Infill

将一个点 i 所在的 superpoint 或 connected component 作为基本决策单位 r。对每个区域提取：

- 当前 VLM/prototype 的类别分布、novel probability、margin 和 entropy；
- 独立区域教师的类别分布，例如 Open3DIS/RegionPLC，或 geometric-word teacher；
- 区域内部几何一致性、边界距离、点数、法向/颜色稳定性；
- 多视角或多 checkpoint 的 temporal stability；
- AI 与独立教师的 disagreement；
- support episode 和 scene 的校准分层信息。

定义 class-conditional coverage 与 risk：

\[
C_c(\tau)=
\frac{\sum_i\mathbf{1}[y_i^{AI}=c,\ s_i\ge\tau]}
{\sum_i\mathbf{1}[y_i^{AI}=c]},
\qquad
R_c(\tau)=
\frac{\sum_i\mathbf{1}[s_i\ge\tau]\ell_i}
{\sum_i\mathbf{1}[s_i\ge\tau]}.
\]

其中 \ell_i 可以是 hard-label error、class-wrong loss、区域不一致损失或 FNR/FDR。阈值由 calibration scene 选择，使每一类的风险上界不超过预先规定的 \alpha_c，而不是手调一个全局 floor。

动作策略：

- **hard**：AI 与独立教师同意，区域风险低，稳定性足够；
- **partial candidate**：候选集合 C_i 由两路分布联合构造，但不强行选单一类；
- **abstain**：风险或 disagreement 超过上限，保留几何/无标签一致性训练，不进入 hard loss。

partial label loss 可写为：

\[
\mathcal{L}^{\mathrm{partial}}_i
=-\log\sum_{c\in C_i}q_{ic}p_\theta(c\mid x_i),
\]

其中 q_ic 是教师融合后的软权重。图传播只从独立教师一致的 clean anchors 开始：

\[
F^{t+1}=\alpha S F^t+(1-\alpha)Y_{\mathrm{anchor}},
\]

而不是从所有 AI-only labels 初始化。总训练目标可分解为：

\[
\mathcal{L}=
\mathcal{L}_{\mathrm{hard}}
\lambda_p\mathcal{L}_{\mathrm{partial}}
\lambda_u\mathcal{L}_{\mathrm{consistency}}
\lambda_g\mathcal{L}_{\mathrm{geometry}}.
\]

核心判据不是“平滑后邻居更一致”，而是独立教师是否在 AI 出错时提供互补信息：

\[
\rho_{\mathrm{err}}=
\mathrm{Corr}\left(
\mathbf{1}[\hat y^{AI}\ne y],
\mathbf{1}[\hat y^{R}\ne y]
\mid \text{scene,class}
\right).
\]

若 \rho_err 很高，第二教师只是重复错误；只有 conditional error correlation 低且 \(P(\hat y^R=y\mid \hat y^{AI}\ne y)\) 足够高，才值得进入 full training。

### 下一步实验矩阵

#### E0：数据与协议修复

在任何新训练前完成：

1. 固化 scene IDs、support IDs、registration 文件、checkpoint SHA256、pseudo-label cache hash；
2. 对 Route B 做 311/312 scene-id、点数、checksum 对账；
3. 将 calibration、validation 和 final test 三分离；
4. 固定三种分母：entry precision、effective hard precision、final student loss mass；
5. 统计单位采用 scene/component/episode，点级只作为诊断；
6. floor、class threshold 和 exemption 不再读取最终评估 GT；
7. 保存每个点的 source branch、hard/partial/abstain action 和 loss weight。

E0 的通过条件是：同一 seed、同一 checkpoint、同一 cache 在 baseline 重跑时 checksum 一致；否则所有后续百分点结果只作为诊断，不作方法结论。

#### E1：因果瓶颈阶梯

先在固定 regis1 做离线冻结审计，再做预先指定的新 seed full20。条件：

| 条件 | 干预 | 目的 |
|---|---|---|
| B0 | 当前 baseline | 主对照 |
| B1 | AI-off，仅保留原始可用监督 | 测量当前协议的 AI 总价值 |
| B2 | v7a gate-only | 测量置信拒绝的独立贡献 |
| B3 | v7b gate+HP | 测量 routing/partial loss 的边际贡献 |
| B4 | matched random-drop | 删除与 v7 相同数量、相同类别/scene 分布的点 | 排除“任何删点都有效” |
| B5 | oracle-drop classwrong | 只删除真实 class-wrong，保留全部正确点 | 分离错误监督收益与正确监督损失 |
| B6 | oracle-correct classwrong | 用 GT 替换 class-wrong | 测量语义纠错上限 |
| B7 | oracle-correct raw/PS | 单独修正上游 raw/PS | 比较 AI 与上游来源的相对瓶颈 |

再加入 class-wrong correction dose-response：0%、25%、50%、75%、100%。在同一 pseudo-label cache 上改变 correction 比例，拟合 HM 与 hard noise 的响应曲线。建议用 5 个预先固定的新 seed 做 B0、B1、B2、B4、B5、B6；B3 已有探索性结果但仍需同口径复跑；B7 可先做离线或 3 seed 诊断。

AI 被定义为全局主瓶颈的预注册规则：

- AI oracle 的 HM AGR 最大，且其 95% CI 下界高于 raw/PS 和 routing 的上界；
- AI oracle 可解释 all-oracle gap 的比例至少 0.40；
- matched random-drop 不复现 v7 的主要收益；
- AI-off 的损失不能只由 coverage 下降解释。

若上述任一条件不成立，路线应改为多源噪声和 coverage-risk 优化，而不是继续扩大 AI gate。

#### E2：独立确认统计

在方案冻结后，使用 regis2–regis5，每个 registration 至少 3 个预先固定 training seed，baseline 与 candidate 必须配对，共至少 12 对；资源允许时扩展到 20 对。层级模型：

\[
\Delta_{rs}=\mu+u_r+\epsilon_{rs},\qquad
u_r\sim\mathcal{N}(0,\tau^2),\quad
\epsilon_{rs}\sim\mathcal{N}(0,\sigma^2),
\]

其中 r 是 registration，s 是 seed。主指标为 HM，Novel 为次指标，Base 设非劣阈值 -0.002。报告双侧 95% CI、paired permutation/Wilcoxon 和层级估计，不再用看到结果后的单侧追加 seed。当前观察到 paired SD=0.002676、目标最小效果 δ=0.003 时，简单正态近似需约 7 对才能达到 80% power；考虑 registration 异质性，建议至少 10–12 对。

#### E3：忠实 GeoPurify 支线

这是机制边界实验，不是当前主线：

1. 使用 Sonata/PTv3 teacher 蒸馏 Student Affinity Network；
2. 复现 K=96、temperature=0.05，传播 T={1,6,18}；
3. 仅在连续 VLM 特征净化后分类，不把离散 AI label 直接平滑；
4. 按 fragmented、boundary、coherent-component、thin-class 分层评估；
5. 设置 AI-only KNN propagation 负对照和 independent-anchor propagation 正对照；
6. 检查论文正文/代码中的学习率、负样本数量、epoch 和传播次数差异，并在报告中固定实际配置。

继续投入的条件是：fragmented/boundary 子集显著改善，coherent-component 不恶化，thin-class worst-case 不下降，且 downstream HM 在新 seed 上达到至少 +0.003。若只提高邻居一致性而不提高语义 precision，应停止把它称为标签净化。

#### E4：RCSI 离线消融到 full training

先不训练学生，使用固定 pseudo-label cache 比较：

| 变体 | 增加因素 | 必报指标 |
|---|---|---|
| U0 | 当前 v7 score | precision、recall、coverage |
| U1 | superpoint/component aggregation | 组件错误率、边界错误率 |
| U2 | independent region teacher | teacher disagreement、conditional correction |
| U3 | class-conditional CRC | risk-coverage、每类风险上界 |
| U4 | clean-anchor graph propagation | 碎片/连贯错误分层 |
| U5 | partial candidate loss | 候选集大小、loss mass、稀有类召回 |

只有离线 U 变体在 calibration-to-test 上通过风险、coverage 和 thin-class 门槛，才进入 full20。full20 主实验至少包括 current v7b、RCSI-hard-only、RCSI-hard+partial、RCSI-abstain-only 四个臂，均使用 paired baseline。

### 建议执行顺序与决策闸门

| 阶段 | 产出 | 继续条件 |
|---|---|---|
| E0 | manifest/checksum/分母审计 | 对账无差异 |
| E1-offline | oracle gap、risk-coverage、noise topology | 找到可恢复组件 |
| E1-full | AI 与 raw/PS 的配对因果比较 | 主瓶颈判定规则可计算 |
| E2 | 新 registration 独立确认 | HM CI、Base 非劣、无明显 worst-class 回归 |
| E3 | 忠实 GeoPurify 分层结果 | 只对匹配噪声拓扑保留 |
| E4 | RCSI 方案冻结与 full training | 预注册主效应达到最小实用阈值 |

## Claims-Evidence Table

| Claim | Evidence | Status | Remaining test |
|---|---|---|---|
| AI-Novel 入口非精确率为 48.95% | P0 原始计数 7,942,480、4,054,746、1,482,786、2,404,948 | FACT | 固定报告口径 |
| hard-Novel 已知标签噪声率为 26.78% | exact/(exact+classwrong) 重算 | FACT | 对齐未知/已知 GT 分母 |
| adaptive infilling 是高风险操作 | infill 1,550,439；class-wrong 860,791 | FACT | E1 matched random-drop |
| AI 是全局最大瓶颈 | 当前无 oracle 阶梯 | UNKNOWN | E1 B0–B7 |
| geo_ai_agree 可纠正语义错类 | AUROC 0.6243、PAP-C correction 2.23% | 不支持 | 忠实 GeoPurify 分层复现 |
| geo_gt_agree 证明几何近乎完美 | 使用 GT 邻居标签 | 不成立 | 删除 oracle 特征重测 |
| Route B 否定完整 GeoPurify | 本地实现与论文差异大 | 不成立 | E3 忠实复现 |
| v7 gate 有下游收益 | v8 5 paired seeds，mean ΔHM +0.00508 | 探索性 FACT | E2 新 registration confirm |
| v7b 的主要增益来自 Hard Participation | v7a +0.0040，v7b +0.0045，边际小 | INFERENCE | 完整 2×2 gate/HP factorial |
| 独立区域教师值得引入 | 文献机制与连贯错类缺口匹配 | INFERENCE | 先测 conditional error correlation |

## Counterevidence Register

报告不隐藏以下反证：

1. v8 五个 seed 的方向全部为正，说明 v7 不是单次随机涨落；但选择性追加 seed 使 p 值偏乐观。
2. AI-off 历史 HM 较低，说明不能简单删除 AI；这支持“风险校准”而非“完全关闭 AI”。
3. geo_gt_agree 接近完美，说明空间邻域确实有强自相关；但这不提供无标签语义答案。
4. Route B 只否定简化实现；若完整 GeoPurify 在 fragmented 子集上有收益，报告中的主线结论需要保留该辅助分支。
5. v7 precision 上升同时 recall 下降；如果 Novel 类长尾和 coverage 是主要目标，过强 abstention 可能损害另一指标。
6. v7b 改变了 loss routing；若最终目标是学生性能而非 teacher precision，routing 变化本身可能是有益机制，不能只看 pseudo-label 审计。

## Limitations

### 数据局限

当前分析依赖 regis1 和现有 ScanNet200 held-out 评估，未完成 regis2–5 的独立确认，也没有在第二数据集上验证。服务器原始目录中存在 311/312 batch manifest 风险，必须先完成 scene-level 对账。

### 统计局限

五个 seed 的配对 t/Wilcoxon 适合探索性稳定性检查，不足以估计跨 registration 方差；类级 21/45 的稳定性统计没有经过多重比较校正，也没有提供每类的有效 scene 数。

### 机制局限

没有运行完整的 AI-off、oracle correction 和 random-drop 阶梯，因此“AI 是主瓶颈”的结论不能由 v7 的正效应推出。没有独立区域语义教师，无法判断 geometry 失败是因为模型实现不充分，还是因为缺少正确 unary。

### 复现局限

GeoPurify 原论文存在正文和代码的学习率、负样本、epoch、传播次数表述差异；本地 Route B 又有 K、teacher、权重和输入差异。任何复现结果必须记录实际 commit、配置和输出 checksum。

## Methodology Appendix

### GeoPurify 原论文公式和适配边界

GeoPurify 的对比蒸馏损失可写为：

\[
\mathcal{L}_{\mathrm{NCE}}
=-\mathbb{E}_{p_a}
\log
\frac{\exp(\mathrm{sim}(g_a,g_p)/\tau)}
{\exp(\mathrm{sim}(g_a,g_p)/\tau)
+\sum_{k=1}^{K_n}\exp(\mathrm{sim}(g_a,g_{n_k})/\tau)}.
\]

亲和传播为：

\[
A_{ij}=
\frac{\exp(\alpha\ \mathrm{sim}(g_i,g_j))}
{\sum_{k\in\mathcal{N}(i)}
\exp(\alpha\ \mathrm{sim}(g_i,g_k))},
\qquad
F^{(t+1)}=AF^{(t)}.
\]

论文名义参数为 K=96、T=18，论文公式把 α=0.05 写成 cosine 的乘数；官方代码实际使用 softmax(20 cosine)，即把 0.05 当作温度。报告中不能把论文 Table 4 的 ScanNetV2 +4.9 mIoU 直接解释成 AI pseudo-label noise reduction：它比较的是 X-Decoder 连续特征 50.2 → 完整 GeoPurify 55.1，且 LSeg 仅 +2.6、Matterport3D +2.7，picture 类还下降 1.7。

### 统计和报告最小规范

每个候选方法至少输出：

- entry precision、effective hard precision、class-wrong rate、B2N rate；
- coverage/membership recall 和 risk-coverage curve；
- scene/component 级 bootstrap 或层级模型；
- Base、Novel、HM，及 95% CI；
- 45 个 Novel 类的方向、scene 数、最差类变化；
- source branch、hard/partial/abstain action、loss mass；
- calibration split、threshold、seed、registration、checkpoint/cache hash。

### 服务器原始证据定位

为便于复核，建议在服务器保留以下 manifest：

    evidence_manifest_20260814.json
    p0_diagnosis.json
    p1_arbitrator_gates.json
    p1_noise_composition_diagnosis.json
    routeB_p0_diagnosis.json
    v7b_adapter_fusion_runtime_report.json
    v8_paired_seed_table.csv

manifest 每行至少包含 scene_id、registration_id、support_hash、checkpoint_sha256、pseudo_label_hash、n_points、source_branch、action 和 final_target_checksum。

## Bibliography

[1] An et al. (2025). "Generalized Few-shot 3D Point Cloud Segmentation with Vision-Language Model". CVPR 2025. - https://arxiv.org/abs/2503.16282

[2] Dou et al. (2026). "GeoPurify: A Data-Efficient Geometric Distillation Framework for Open-Vocabulary 3D Segmentation". ICLR 2026. - https://arxiv.org/abs/2510.02186v2

[3] Yang et al. (2024). "RegionPLC: Regional Point-Language Contrastive Learning for Open-World 3D Scene Understanding". CVPR 2024. - https://arxiv.org/abs/2304.00962

[4] Nguyen et al. (2024). "Open3DIS: Open-Vocabulary 3D Instance Segmentation with 2D Mask Guidance". CVPR 2024. - https://arxiv.org/abs/2312.10671

[5] Peng et al. (2023). "OpenScene: 3D Scene Understanding with Open Vocabularies". CVPR 2023. - https://arxiv.org/abs/2211.15654

[6] Xu et al. (2023). "Generalized Few-Shot Point Cloud Segmentation Via Geometric Words". ICCV 2023. - https://arxiv.org/abs/2309.11222

[7] Sun et al. (2024). "CorrMatch: Label Propagation via Correlation Matching for Semi-Supervised Semantic Segmentation". CVPR 2024. - https://arxiv.org/abs/2306.04300

[8] Yang et al. (2023). "Revisiting Weak-to-Strong Consistency in Semi-Supervised Semantic Segmentation". CVPR 2023. - https://arxiv.org/abs/2208.09910

[9] Kong et al. (2023). "LaserMix for Semi-Supervised LiDAR Semantic Segmentation". CVPR 2023. - https://arxiv.org/abs/2207.00026

[10] Yang et al. (2022). "ST++: Make Self-training Work Better for Semi-supervised Semantic Segmentation". CVPR 2022. - https://arxiv.org/abs/2106.05095

[11] Karim et al. (2022). "UNICON: Combating Label Noise Through Uniform Selection and Contrastive Learning". CVPR 2022. - https://arxiv.org/abs/2203.14542

[12] Angelopoulos et al. (2022, updated 2025). "Conformal Risk Control". arXiv preprint. - https://arxiv.org/abs/2208.02814
