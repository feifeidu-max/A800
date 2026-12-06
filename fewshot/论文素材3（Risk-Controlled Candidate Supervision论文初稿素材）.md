# 论文素材3：Risk-Controlled Candidate Supervision 论文初稿素材

生成时间：2026-05-22

本文是新的论文写作素材，面向“现在开始写论文”的场景。它不是实验流水账，而是把当前方法包装成一个完整、可解释、可答辩的方法框架。

推荐论文方法名：

```text
Risk-Controlled Candidate Supervision (RCCS)
```

备选名：

```text
Candidate Quality-Gated Partial Labeling (CQG-PL)
Base-Preserving Risk-Gated Candidate Supervision
```

## 0. 必须先区分：RCPL 与当前方法 RCCS 不是一回事

当前方法不能再简单叫 RCPL。更准确的关系是：

```text
RCPL = candidate proposal / partial-label learning primitive
RCCS = supervision routing and risk-control framework built on top of RCPL candidates
```

也就是说，RCPL 解决的是：

```text
如何从 support prototype 和 VLM feature 中构造 novel candidate set；
如何用 partial-label loss 训练不确定 novel candidate。
```

而当前方法 RCCS 解决的是：

```text
哪些 candidate 可以进入 hard-label 通道；
哪些 candidate 只能进入 partial-label 通道；
哪些 candidate 应该被 block 或 ignore；
如何避免 novel candidate 破坏 strong baseline 的 base evidence。
```

论文中建议这样划分模块：

| 名称 | 角色 | 解决的问题 | 是否是最终方法主体 |
|---|---|---|---|
| GFS-VL baseline | strong pseudo-label baseline | 提供原始 base/novel hard pseudo-label 与 ignore 区域 | 对照基线 |
| RCPL candidate proposal | 候选生成基元 | 用风险校准构造 novel candidate set，并定义 partial-label loss | 被 RCCS 调用 |
| RCCS guard | 候选监督路由 | 阻止 base-conflicting novel singleton 进入 hard-label loss | 当前主方法核心 |
| RCCS soft retention | 证据感知弱保留 | 多源证据一致时，把高风险点转为低权重 partial supervision | 候选增强模块 |

一句话边界：

```text
RCPL decides what novel classes are plausible; RCCS decides how much supervision we should trust and through which loss channel it should enter training.
```

因此论文里不要把最终方法写成“RCPL 改进版”或“RCPL++”。更稳妥的写法是：

```text
We use RCPL as a candidate proposal mechanism and propose RCCS to control the risk of candidate supervision.
```

## 1. 摘要式方法概括

英文可写：

```text
We propose Risk-Controlled Candidate Supervision (RCCS), a base-preserving supervision-routing framework for generalized few-shot 3D semantic segmentation. Unlike RCPL, which mainly constructs risk-calibrated novel candidate sets and trains them with partial-label loss, RCCS focuses on controlling how those candidates enter the training objective. It preserves reliable baseline pseudo labels, applies candidate supervision only to ignored regions, and blocks high-risk base-conflicting novel singletons from becoming hard labels. Furthermore, when multiple evidence sources agree, RCCS recovers a narrow subset of blocked candidates as low-weight partial-label supervision. This design turns unreliable hard pseudo labels into calibrated weak supervision and improves the novel/base trade-off without introducing additional model parameters.
```

中文解释：

```text
我们提出的不是 RCPL 本身，也不是一个简单 trick，而是一个候选监督治理框架：RCPL 负责提出 novel candidate，RCCS 负责决定这些 candidate 是否可信、进入 hard loss 还是 partial loss、是否需要被 block。RCCS 保留 baseline 的可靠 hard label，只在 ignore 区域补 novel candidate；高风险 singleton 不进 hard label；有多源证据支持的高风险点则以低权重 partial label 进入训练。
```

## 2. Introduction 可以讲的故事

### 2.1 背景矛盾

GFS-VL 等方法借助 3D VLM 和 few-shot support prototype，为 unknown/background 区域生成 novel 类伪标签。这类方法的核心难点不是没有监督信号，而是监督信号的可靠性不均衡：

```text
base 类：训练中已有较强监督，baseline pseudo-label 往往较可靠；
novel 类：依赖少量 support 和 VLM 相似度，伪标签更不稳定；
unknown 区域：可能同时接近多个 novel 类，也可能其实是 base 类边界或上下文区域。
```

如果对 unknown 区域直接选择 top-1 novel pseudo-label，则会产生一个不对称风险：

```text
正确 novel label 可以提升 novel IoU；
错误 novel label 会被 cross-entropy 当作确定真值，污染 base/novel 边界。
```

### 2.2 关键观察

论文中可以把当前实验发现提炼为三个观察：

```text
Observation 1: Simply replacing hard pseudo labels with partial labels is insufficient, because the candidate set itself can contain systematic false positives.

Observation 2: The most harmful noise pattern is not a broad uncertain candidate set, but a base-conflicting novel singleton: the baseline has strong base evidence while the candidate generator produces a single novel class.

Observation 3: Some blocked singletons still carry useful novel evidence. If dynamic, static, and teacher evidence agree, they should not be discarded; instead, they should enter training as low-weight partial labels.
```

中文解释：

```text
观察一：partial-label 不是天然安全，候选集错了照样有害。
观察二：最危险的是 base-conflict singleton，因为它会直接变成 hard novel label。
观察三：不能粗暴丢掉所有高风险点；有多源证据的点应以弱监督方式保留。
```

### 2.3 贡献写法

英文贡献建议：

```text
1. We identify candidate supervision noise, especially base-conflicting novel singletons, as a critical bottleneck in generalized few-shot 3D segmentation with VLM-based pseudo labels.

2. We propose RCCS, a base-preserving risk-controlled supervision-routing framework that uses RCPL-style candidate sets as proposals but explicitly controls whether each candidate enters hard-label, partial-label, or ignore supervision.

3. We introduce a candidate quality gate and an evidence-aware soft retention mechanism, preventing high-risk candidates from being over-committed while still exploiting useful weak novel evidence.

4. We provide extensive split-level analysis on ScanNet200 and ScanNet++, showing that candidate quality control is more important than increasing candidate coverage.
```

如果只写三点贡献，可以合并第 2/3 点。

## 3. Method 结构

推荐 Method 分四节：

```text
3.1 Baseline-Preserving Candidate Supervision
3.2 Risk-Calibrated Novel Candidate Construction
3.3 Candidate Quality Gate
3.4 Evidence-Aware Soft Retention and Training Objective
```

### 3.1 Baseline-Preserving Candidate Supervision

要强调：我们不替换 strong baseline，而是在 baseline 之外增量补充。

给定 baseline target：

```text
y_i^base in {base classes, novel classes, ignore}
```

我们保留所有非 ignore 的 baseline pseudo-label：

```text
\tilde{y}_i = y_i^base, if y_i^base != ignore
```

只对 baseline ignore 区域构造 novel candidate：

```text
C_i = Candidate(x_i), if y_i^base = ignore
```

这可以写成一个很重要的设计原则：

```text
Unlike methods that overwrite pseudo labels, RCCS treats novel candidate supervision as an incremental signal over ignored regions. This avoids degrading the strong base decision boundary learned by the baseline.
```

### 3.2 Risk-Calibrated Novel Candidate Construction

这一节可以明确写成“RCPL-style candidate proposal”，作为 RCCS 的候选生成基元，而不是最终方法本身。

support prototype：

```text
p_c = mean feature of support points for novel class c
```

nonconformity score：

```text
s_c(x_i) = 1 - cos(f_i, p_c) + lambda max_{c' != c} cos(f_i, p_{c'})
```

support-calibrated threshold：

```text
q_c = Quantile({s_c(x): x in support of class c}, 1 - alpha)
```

candidate set：

```text
C_i = {c | s_c(x_i) <= q_c}
```

候选集合解释：

```text
If |C_i| = 0, the point remains ignored.
If |C_i| = 1, it can be converted into a singleton pseudo-label unless blocked by the quality gate.
If 2 <= |C_i| <= K, it is trained with partial-label loss.
If |C_i| > K, it is too ambiguous and is ignored.
```

这里可以强调：候选集只覆盖 novel 类，不重新给 base 类生成 candidate。

### 3.3 Candidate Quality Gate

这一节是避免“简单增量”的关键。要把 v3J 写成原则，而不是版本号。

定义 base-conflict：

```text
A point is base-conflicting if the teacher/baseline assigns strong probability to a base class while the novel candidate generator proposes novel supervision.
```

主 gate：

```text
if base-conflict and |C_i| = 1:
    block singleton-to-hard conversion
```

论文解释：

```text
Singleton candidates are normally treated as confident pseudo labels. However, when a singleton novel candidate conflicts with strong base evidence, converting it into a hard label is risky. RCCS therefore blocks this conversion and prevents such points from entering the hard-label loss.
```

这一点可以用公式写：

```text
m_i = 1[base_conflict_i and |C_i| = 1]
L_hard is applied only if m_i = 0
```

### 3.4 Evidence-Aware Soft Retention

这一节写 v3U，但不要叫 v3U。

动机：

```text
Blocking all base-conflicting singletons is conservative but may discard useful novel evidence. We therefore recover only a narrow subset of blocked points when independent evidence sources agree.
```

保留条件：

```text
1. Dynamic candidate is a singleton.
2. The point is base-conflicting and would be blocked.
3. Static candidate set is partial: 2 <= |C_i^static| <= K.
4. Static candidate set contains the dynamic singleton label.
5. Teacher novel top-2 prediction contains the dynamic singleton label.
```

操作：

```text
C_i = C_i^static
w_i = 0.35
```

解释：

```text
The point is not trusted enough to become a hard pseudo label, but it is informative enough to contribute weak partial supervision.
```

partial-label loss：

```text
L_partial(i) = -log sum_{c in C_i} p_i(c)
```

总损失：

```text
L = L_hard + beta * sum_i w_i L_partial(i)
```

其中 blocked high-risk singleton 不进入 `L_hard`，soft-retained point 进入低权重 `L_partial`。

## 4. 方法伪代码

可以放到论文或 appendix：

```text
Algorithm: Risk-Controlled Candidate Supervision

Input:
  baseline pseudo target y_base
  point features f
  novel prototypes P
  teacher probabilities p_teacher

For each point i:
  if y_base_i is not ignore:
      keep y_base_i as hard target
      continue

  Construct dynamic novel candidate set C_dyn using calibrated thresholds.
  Construct static candidate set C_static for evidence checking.

  if |C_dyn| = 0 or |C_dyn| > K:
      ignore point i
      continue

  if |C_dyn| = 1:
      c = the only class in C_dyn
      if base_conflict(i):
          if C_static is partial and c in C_static and teacher top-2 contains c:
              use C_static as partial label with low weight
          else:
              ignore/block hard conversion
      else:
          use c as hard pseudo-label

  if 2 <= |C_dyn| <= K:
      use C_dyn as partial label

Optimize:
  L = L_hard + beta * L_partial
```

这个伪代码能把方法讲清楚，也能自然解释 v3J/v3U 的关系。

## 5. 实验叙事

### 5.1 不要把实验写成版本号堆叠

论文里不要写：

```text
We tried v3J, then v3U, then v3AM...
```

要写：

```text
We evaluate the proposed framework in two stages. First, we validate the base-conflict guard, which serves as the conservative main variant. Second, we evaluate the evidence-aware soft retention module, which tests whether useful candidate evidence can be recovered without committing to hard labels.
```

### 5.2 当前可写的结果

ScanNet200 v3J full5：

| 实验 | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| v3AG | 0.3990 | 0.6720 | 0.3262 | 0.4391 |
| v3AI | 0.4024 | 0.6818 | 0.3280 | 0.4428 |
| paper | 0.3923 | 0.6757 | 0.3167 | 0.4312 |

ScanNet++ v3J 证据：

| 实验 | split | mIoU | Base | Novel | HM |
|---|---|---:|---:|---:|---:|
| v3AG | full5 mean | 0.3787 | 0.6101 | 0.2245 | 0.3279 |
| v3AK | lowtail mean | 0.3757 | 0.6074 | 0.2211 | 0.3241 |
| paper | full5 mean | 0.3702 | 0.6005 | 0.2166 | 0.3182 |

v3U / soft retention 证据：

| 实验 | 数据集 | split | mIoU | Base | Novel | HM |
|---|---|---|---:|---:|---:|---:|
| v3AL | ScanNet200 | regis1 | 0.3943 | 0.6593 | 0.3237 | 0.4342 |
| v3AL | ScanNet++ | regis1 | 0.3846 | 0.6272 | 0.2229 | 0.3289 |
| v3AM | ScanNet200 | regis1/4/5 mean | 0.4066 | 0.6825 | 0.3329 | 0.4475 |
| v3AM | ScanNet++ | regis1/4/5 mean | 0.3762 | 0.6098 | 0.2204 | 0.3236 |

可写结论：

```text
On ScanNet200, soft retention consistently improves the low-tail split group, suggesting that some blocked candidates contain useful novel evidence.

On ScanNet++, the average remains above the paper baseline, but the split-level variance is higher. This indicates that candidate quality, rather than candidate quantity, is the dominant factor.
```

### 5.3 v3AN 如何写

v3AN 还在跑，当前只能写成 ongoing validation：

```text
We further conduct a paired full-split evaluation where the conservative guard and the soft-retention variant are run under the same initialization and resource setting on both ScanNet200 and ScanNet++. This paired evaluation is designed to separate true method gains from split-level variance.
```

等 v3AN 完成后更新：

```text
如果 v3U full5 双数据集优于 v3J：主方法写 guard + soft retention。
如果 v3U 只在 ScanNet200 优于 v3J：主方法写 guard，soft retention 写 refinement/ablation。
如果 v3U 不优于 v3J：主方法保留 guard，soft retention 写成机制分析。
```

## 6. Discussion 可以讲什么

### 6.1 Candidate quality beats candidate quantity

核心句：

```text
Our experiments show that increasing candidate coverage is not sufficient. The decisive factor is whether candidate supervision enters the correct training channel: reliable points should become hard labels, ambiguous points should remain partial labels, and base-conflicting singletons should not be over-committed.
```

### 6.2 为什么 ScanNet++ 更难

可写：

```text
ScanNet++ has finer-grained object categories and more boundary-sensitive labels. As a result, candidate sets are larger and partial supervision has a stronger influence. This makes ScanNet++ more sensitive to candidate noise, especially for small objects, thin structures, and context-dependent classes.
```

结合当前统计：

```text
ScanNet200 v3AM partial_to_hard_ratio: about 0.0067-0.0111
ScanNet++ v3AM partial_to_hard_ratio: about 0.0196-0.0347
```

说明 ScanNet++ 的 partial 干预更强，所以更容易波动。

### 6.3 诚实但不削弱贡献的写法

不要回避 ScanNet++ 方差。可以写：

```text
The split-level variance on ScanNet++ suggests that risk-controlled candidate supervision should be evaluated not only by average scores but also by worst-split behavior. This motivates our paired full-split evaluation and highlights an important limitation of VLM-based pseudo-labeling: candidate errors are dataset-dependent and cannot be solved by a single global threshold.
```

这会显得研究更成熟，而不是硬吹。

## 7. 可以直接写进论文的中文方法说明

如果现在写中文初稿，可以这样写：

```text
本文提出一种风险控制的候选监督框架，用于广义 few-shot 3D 语义分割中的 novel 类伪标签学习。与直接覆盖原始伪标签不同，我们首先保留基线方法产生的高置信 hard pseudo-label，仅在基线忽略区域引入 novel 类候选监督。对于每个未知点，我们根据 support prototype 构造风险校准的 novel candidate set，并根据候选规模选择忽略、hard singleton 或 partial-label supervision。

进一步地，我们发现最危险的错误来源是 base-conflicting singleton，即教师模型或基线预测对 base 类具有强证据，但候选生成器却产生单一 novel 类候选。该类样本若直接转换为 hard pseudo-label，会破坏已有 base 决策边界并放大 novel 噪声。为此，我们提出 candidate quality gate，阻止这类 singleton 进入 hard-label loss。

然而，并非所有被阻止的 singleton 都是无效噪声。若动态候选、静态候选和 teacher top-2 novel prediction 同时支持该 novel 类，我们将其恢复为低权重 partial-label supervision，而不是 hard pseudo-label。这种 evidence-aware soft retention 将高风险监督从强监督通道转移到弱监督通道，在保留 useful novel evidence 的同时降低错误伪标签的破坏性。
```

## 8. 当前论文主线建议

当前最稳妥主线：

```text
主方法：Risk-Controlled Candidate Supervision with base-conflict singleton guard。
增强模块：Evidence-aware soft retention。
核心 claim：质量门控比候选数量更重要；高风险候选应进入弱监督通道，而不是 hard-label 通道。
```

如果 v3AN 最终显示 v3U 全面优于 v3J，则主方法升级为：

```text
RCCS = RCPL candidate proposal + base-conflict guard + evidence-aware soft retention
```

如果 v3AN 显示 v3U 不稳定，则论文仍然成立：

```text
RCCS-main = RCPL candidate proposal + base-conflict guard
soft retention = optional refinement / diagnostic ablation
```

这就是当前最安全、最不像“增量实验”的包装方式。

## 9. 后续需要补的论文素材

v3AN 完成后，应追加：

```text
1. Paired full5 table: v3J vs v3U on ScanNet200 and ScanNet++。
2. Per-split mean/std/worst split table。
3. 类别级差异图：soft retention 帮助了哪些类，伤害了哪些类。
4. 训练统计表：candidate_size、partial_to_hard_ratio、base-conflict singleton ratio、soft-retain ratio。
5. 消融表：baseline, RCPL, CQG/v3J, CQG+soft-retain/v3U。
```

最终论文应该围绕一句话展开：

```text
In few-shot 3D open-vocabulary segmentation, the main challenge is not generating more novel pseudo labels, but controlling how uncertain candidate supervision enters the training objective.
```
