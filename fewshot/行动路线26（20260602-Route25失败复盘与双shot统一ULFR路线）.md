# 行动路线26（20260602-Route25失败复盘与双shot统一ULFR路线）

生成时间：2026-06-02  
定位：这是 Route25 P1 失败后的动态调整版。目标不变：后续方法必须对 1-shot 和 5-shot 通用；但主路线从训练侧 MER-SG-lite 全池降权，切回统一 label-free action selection / replay。  
方法名建议：

```text
ULFR
Unified Label-Free Recovery Router
中文：统一无标签恢复路由器
```

---

## 0. 一句话结论

Route25 P1 已经触发停止线，`MER-SG-lite` 不允许继续扩到 k5/full5。

下一步最值得做的不是继续调 `rcpl_mer_sg_entropy_max` 或 `rcpl_mer_sg_downweight`，而是把 Route23/Route25 P0 已经共同支持的三联恢复信号：

```text
novel mass down
entropy down
margin up
```

从训练侧“点级 partial 抑制器”，改成一个同时应用在 k1/k5 的 label-free candidate/action selector。

也就是说：

```text
停止：MER-SG-lite as training-time global partial downweight
转向：ULFR as unified label-free selector over candidate families
```

---

## 1. Route25 P1 的停止判断

### 1.1 结果表

按本轮 P1 的 regis1 停止线口径：

| shot | dataset | MER-SG-lite HM | baseline HM | current strong ref HM | 判断 |
|---:|---|---:|---:|---:|---|
| 1 | ScanNet200 | 0.3562 | 0.4096 | 0.4124 | 明显失败 |
| 1 | ScanNet++ | 0.2430 | 0.2876 | 0.2906 | 明显失败 |

远端 summary 对应：

```text
scannet200 k1 mer_sg_lite regis1:
  mIoU=0.3270 Base=0.6101 Novel=0.2515 HM=0.3562

scannetpp k1 mer_sg_lite regis1:
  mIoU=0.3114 Base=0.5439 Novel=0.1565 HM=0.2430
```

结论：

```text
Route25-P2 / k5 / full5 不再执行。
MER-SG-lite 不能作为当前双 shot 通用训练侧方法继续推进。
```

### 1.2 日志机制

从训练日志聚合得到：

| dataset | evaluable ratio on baseline-ignore | accept ratio | downweight ratio | entropy mean | margin mean | base conflict ratio | partial weight mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | 0.0477 | 0.0000 | 1.0000 | 0.9885 | 0.0308 | 0.2368 | 0.3500 |
| ScanNet++ | 0.1429 | 0.0000 | 1.0000 | 0.9711 | 0.0506 | 0.4142 | 0.3500 |

这说明 P1 不是“小范围误杀”，而是：

```text
所有可评估 partial 都没有通过 accept；
所有可评估 partial 都被乘上 0.35；
1-shot 本来就稀疏的 novel 学习信号被整体抽弱。
```

尤其 ScanNet++ 的可评估 partial 覆盖更高，base-conflict 也更高；全池低权重会把本来可能有用的 novel partial 一起压掉，所以 Novel/HM 明显下滑。

---

## 2. 从原文系统架构解释为什么失败

GFS-VL 的注册链路可以拆成：

```text
3D VLM raw pseudo-labels
-> prototype-guided pseudo-label selection, PS
-> adaptive infilling, AI
-> novel-base mix, NB-Mix
-> RCPL partial / singleton candidate
-> hard CE + partial loss
-> base+novel joint inference
```

Route25 试图在 `target_calibrate_rcpl()` 中用 entropy/margin/base-conflict 去调整 partial loss weight。代码落点本身合理，因为这里已经有：

```text
candidate_mask
candidate_weight
candidate_count
base_conflict
partial_point_mask
partial_loss_weight
```

但 P1 的具体实现有一个致命问题：

```text
quality_good =
  entropy <= 0.70
  and margin >= 0.01
  and no base_conflict

如果 quality_good 为 false：
  partial weight = 0.35
```

在 1-shot 下，candidate entropy 本来就高，support prototype 方差也大，base-conflict 更容易出现。于是规则没有形成“分层监督”，而是退化成：

```text
所有可评估 partial = 弱监督
```

这与 Route23R 的机制发现相反。Route23R 的有效点不是简单“少学 novel”，而是：

```text
收缩错误 novel mass；
降低 novel 内部 entropy；
提高剩余 novel 决策 margin。
```

MER-SG-lite 只做了“弱化 partial”，没有做到“把坏 partial 与好 partial 分开”。因此失败是实现形态失败，不是 MER 三联信号本身失败。

---

## 3. Route25 失败后仍然保留的有效信息

### 3.1 1-shot：Route23R 已验证三联信号

Route23R strong-recovery replay：

| method | ScanNet200 HM | ScanNet++ HM |
|---|---:|---:|
| Route21-P6 | 0.4033 | 0.2837 |
| Route23R | 0.4038 | 0.2965 |

Route23R 只在候选相对 original fgtight 同时满足：

```text
delta_novel_mass < -0.02
delta_entropy < -0.03
delta_abs_margin > 0.01
```

才切到 `expand125_bgcap1`。它在 8 个非 regis1 点上选中 3 个，全是正收益：

| dataset | split | gain |
|---|---|---:|
| ScanNet200 | regis5 | +0.0028 |
| ScanNet++ | regis3 | +0.0616 |
| ScanNet++ | regis4 | +0.0024 |

同数随机对照中，8 选 3 的实际组合是最高组合，随机达到概率约 1.79%。  
注意：该收益高度依赖 ScanNet++ regis3，去掉后剩余收益只有 +0.0052，所以它不能被包装成已经强泛化，但它给出了方向。

### 3.2 5-shot：Route25 P0 也支持同一方向

Route25 P0 的 k5 `v3U vs v3J` 诊断显示，严格三联信号在 10 个 split 中选中 4 个：

```text
delta_novel_mass < 0
delta_entropy < 0
delta_abs_margin > 0
```

这 4 个点全是正收益：

| dataset | split | dHM | 三联信号 |
|---|---|---:|---|
| ScanNet200 | regis1 | +0.0115 | pass |
| ScanNet200 | regis5 | +0.0084 | pass |
| ScanNet++ | regis2 | +0.0104 | pass |
| ScanNet++ | regis4 | +0.0237 | pass |

未通过三联信号的负点包括：

| dataset | split | dHM | 主要异常 |
|---|---|---:|---|
| ScanNet200 | regis2 | -0.0159 | mass up, entropy up, margin down |
| ScanNet200 | regis3 | -0.0094 | mass up, entropy up, margin down |
| ScanNet++ | regis3 | -0.0239 | mass up, entropy up, margin down |

4 选 4 的实际收益总量约 +0.0540，同数随机达到或超过该收益的概率约 1.43%。  
这说明同一套恢复信号不只解释 1-shot，也能解释 5-shot 中 action 是否该被接收。

关键转向：

```text
三联信号适合做 action/candidate 选择；
当前还不适合直接做训练点级全池降权。
```

---

## 4. 新方法定义：ULFR

### 4.1 方法位置

ULFR 不修改训练损失，不直接删 partial，不写 shot-specific 分支。

它做的是：

```text
给定同一个候选动作池；
对每个 candidate/action 计算 label-free recovery features；
用同一套规则选择 action；
若没有 action 通过，则回退到当前安全 reference。
```

对 1-shot 和 5-shot 的差异只来自自然输入：

```text
support 数量不同；
support reliability 统计不同；
candidate diagnostics 不同；
action pool 中可用 checkpoint 不同。
```

但部署规则不写：

```text
if shot == 1:
if shot == 5:
```

### 4.2 统一输入特征

核心特征：

| feature | 方向 | 解释 |
|---|---|---|
| `delta_novel_mass` | 越低越好 | novel 外溢是否被收缩 |
| `delta_entropy` | 越低越好 | novel 内部混乱是否下降 |
| `delta_abs_margin` | 越高越好 | 剩余决策是否更干净 |
| `high_conf_base_flip_ratio` | 越低越好 | 是否把高置信 base 错推成 novel |
| `base_to_novel_ratio` | 越低越好 | base -> novel 的大规模翻转风险 |
| `novel_to_base_ratio` | 不能过高 | 是否把真实 novel 过度压回 base |
| `disagreement_ratio` | 越低越好 | reference/candidate 决策差异是否过大 |
| `low_margin_change_ratio` | 越低越好 | 是否制造更多低 margin 点 |
| `support_reliability` | 越高越好 | 由 support margin/dispersion/point count/prototype agreement 得到 |

允许用 support labels，因为 few-shot support 是训练输入；不允许用 query/test labels、HM/IoU、dataset id、split id。

### 4.3 统一选择规则草案

先用显式规则，不上学习器：

```text
recovery_score =
    + a * (-delta_novel_mass)
    + b * (-delta_entropy)
    + c * delta_abs_margin
    - d * high_conf_base_flip_ratio
    - e * base_to_novel_ratio
    - f * disagreement_ratio
    + g * support_reliability
```

候选通过条件：

```text
primary pass:
  delta_novel_mass < mass_th
  delta_entropy < entropy_th
  delta_abs_margin > margin_th

soft pass:
  recovery_score > score_th
  and high_conf_base_flip_ratio < flip_th
  and base_to_novel_ratio < b2n_th
```

回退规则：

```text
如果没有候选通过：
  选择当前 shot 自然 reference 对应的 action family。
```

这里的 reference 不是方法分支，而是 action pool 中的默认安全 action：

```text
k1 pool 中的 reference: Route21-P6 / BSSR family
k5 pool 中的 reference: family-collapse LFER current selected action
```

ULFR 的方法本体仍然是同一套 feature、score、veto 和 fallback 语义。

---

## 5. 与历史坑位的关系

### 5.1 不再走的路线

| 坑位 | 证据 | Route26 处理 |
|---|---|---|
| fixed `expand125_bgcap1` | Route23 P2/P3 强正强负并存 | 只能作为 action pool 候选，不能固定替换 |
| eval-only novel bias | 负点微修，正点受伤 | 不继续 |
| QAPS | ScanNet200 近零，ScanNet++ 负 | 不继续 |
| SAFA/support-only | support-only 1-shot 不稳 | support 只做 reliability，不单独决策 |
| AI off | ScanNet200 明显崩 | 不关 AI |
| static/teacher hard gate | 历史 ScanNet++ 敏感 | 只做 veto，不做大面积 hard reject |
| MER-SG-lite 全池降权 | P1 accept=0, downweight=1 | 停止 P2/k5/full5 |

### 5.2 当前保留的主线

| 主线 | 作用 |
|---|---|
| Route21-P6 | 1-shot 安全 reference |
| Route23R | 1-shot strong-recovery 证据，不作为最终固定分支 |
| family-collapse LFER | 5-shot 安全 reference |
| Route25 P0 k5 triad | 证明三联信号对 5-shot action selection 也有解释力 |
| RCPL/MER 日志 | 继续做 stats-only 诊断，不再直接全池降权 |

---

## 6. 新实验流程

### P0：Route25 收束记录与数据冻结

目标：把 Route25 P1 失败记录固化，避免后续误扩。

输出：

```text
logs/route26_ulfr_p0/
  route25_p1_failure_manifest.txt
  route25_mer_sg_lite_ratio_summary.csv
  route23_k1_recovery_signal_table.csv
  route25_k5_triadsignal_table.csv
```

必须写入：

```text
MER-SG-lite HM:
  scannet200 k1 regis1 = 0.3562
  scannetpp  k1 regis1 = 0.2430

MER-SG-lite train ratios:
  accept_ratio = 0.0000
  downweight_ratio = 1.0000

decision:
  no Route25-P2
  no k5 expansion
  no full5 expansion
```

P0 不训练。

### P1：ULFR 统一 replay，不训练

目标：在已有 k1/k5 候选结果上，用同一套 label-free 规则 replay action selection。

k1 输入：

```text
Route21-P6 / BSSR reference
original fgtight
tight_bgcap
balanced expand125_bgcap1
context_preserve expand125_bgcap15
Route23 P2/P3 diagnostics
```

k5 输入：

```text
family-collapse LFER current action table
v3U vs v3J pair diagnostics
CW / BudgetCW / guard / v3U / v3J existing diagnostics if available
Route25 P0 k5 diagnostic csv
```

输出：

```text
logs/route26_ulfr_p1_replay/
  route26_ulfr_replay_k1.csv
  route26_ulfr_replay_k5.csv
  route26_ulfr_feature_ablation.csv
  route26_ulfr_random_control.csv
  summary_route26_ulfr_p1_replay.txt
```

通过线：

```text
1-shot:
  ScanNet200 mean HM >= Route23R 0.4038
  ScanNet++  mean HM >= Route23R 0.2965

5-shot:
  ScanNet200 mean HM >= family-collapse LFER 0.4469
  ScanNet++  mean HM >= family-collapse LFER 0.3274

且：
  两个 shot 都必须有正向 mean delta；
  任一 dataset 不得低于 reference 超过 0.001；
  gain 不能只来自单个大 split；
  same-count random control 必须明显下降；
  drop mass / drop entropy / drop margin 任一项后应退化。
```

如果 P1 只能做到 no-harm，但不能让 1-shot 和 5-shot 都有正向 mean delta：

```text
停止 full5；
只保留为机制分析，不作为用户目标的下一阶段主方法。
```

### P2：补齐缺失诊断，不训练或只跑 eval-diagnostic

只有 P1 replay 通过才进入。

目标：补齐 selector 需要的 label-free feature，不补训练结果。

优先补：

```text
k1:
  Route23 中未覆盖的 candidate-vs-reference diagnostics
  low-query budget stress diagnostics
  high-conf base flip / low-margin change / disagreement stats

k5:
  family-collapse LFER action pool 的同口径 diagnostics
  v3U/v3J 以外 action family 的 pair diagnostics
  k5 low-tail split diagnostics
```

通过线：

```text
补齐诊断后，ULFR-P1 的选择不反转；
低预算诊断下 selected action 不大幅变化；
permutation / random same-count 仍明显弱于 actual。
```

### P3：最小候选补训

只有 P1/P2 都通过，并且发现 action pool 有明确缺口时才训练。

限制：

```text
candidate_count <= 2
先 regis1 smoke
再 mini subset
最后 full5
```

候选原则：

```text
不训练 MER-SG-lite；
不做全池 partial downweight；
不固定替换 expand125_bgcap1；
只补 ULFR replay 指向的 action family 缺口。
```

建议 mini subset：

```text
k1:
  scannet200 regis5  # Route23R 正点
  scannetpp  regis3  # Route23R 大正点
  scannetpp  regis5  # bgcap 负点 no-harm
  scannet200 regis2  # bgcap 负点 no-harm

k5:
  scannet200 regis2/regis3  # v3U 负点
  scannet200 regis5         # v3U 正点
  scannetpp  regis3         # v3U 强负点
  scannetpp  regis4         # v3U 正点
```

P3 通过线：

```text
k1 mini subset mean >= Route23R subset - 0.001
k5 mini subset mean >= family-collapse subset - 0.001
新增候选被 ULFR 选择时，不能造成 ScanNet++ Novel/HM 明显下降
```

### P4：双 shot full confirmation

只有 P3 通过后才跑。

运行：

```text
shot = 1 and 5
dataset = ScanNet200 and ScanNet++
split = regis1..5
method = ULFR selector
candidate_count <= 2 new candidates plus existing pool
```

最终目标：

| shot | dataset | reference | 普通通过 | 强通过 |
|---:|---|---:|---:|---:|
| 1 | ScanNet200 | Route23R 0.4038 | >= 0.4038 | >= 0.4050 |
| 1 | ScanNet++ | Route23R 0.2965 | >= 0.2965 | >= 0.2980 |
| 5 | ScanNet200 | LFER 0.4469 | >= 0.4469 | >= 0.4480 |
| 5 | ScanNet++ | LFER 0.3274 | >= 0.3274 | >= 0.3290 |

用户目标是 1-shot 和 5-shot 都涨点，因此最终论文主表口径至少应满足：

```text
四个 shot-dataset mean 全部不低于 reference；
1-shot mean delta > 0；
5-shot mean delta > 0。
```

---

## 7. 负控与审计

ULFR 必须输出 manifest：

```text
uses_shot_specific_branch = false
uses_dataset_identity = false
uses_split_identity = false
uses_validation_or_test_labels = false
uses_iou_or_hm_for_deployed_rule = false
same_feature_formula_for_k1_k5 = true
```

负控：

```text
random same-count action selection
feature permutation
drop delta_novel_mass
drop delta_entropy
drop delta_abs_margin
drop high_conf_base_flip_ratio
leave-one-selected split
leave-one-dataset-family stress
low-query diagnostic budget stress
```

特别要检查：

```text
1-shot 不能只靠 ScanNet++ regis3；
5-shot 不能只靠 ScanNet++ regis4；
strict triad 与 recovery_score 的选择不能互相矛盾；
如果加入 support_reliability，不能退化成 support_negative_count 的硬分支。
```

---

## 8. 训练侧后备路线

训练侧不是完全放弃，但必须降级为后备，而且要换底座和验证方式。

只有 ULFR replay 证明某一类风险稳定存在，但 action pool 无法覆盖时，才允许训练侧再进场。

条件：

```text
base must be stronger:
  ai095 + NB-Mix / Route21-P6 级别底座

mode must start as:
  stats_only
  or risk_only logging

forbidden:
  downweight all evaluable partial
  accept_ratio = 0 while apply soft_weight
  full-pool 0.35 partial suppression
```

训练侧小验证通过线：

```text
accept_ratio > 0
downweight_ratio < 0.8
partial_weight_mean not collapsed to 0.35
Novel/HM regis1 not below reference by > 0.001
```

如果再次出现：

```text
accept_ratio = 0
downweight_ratio = 1
```

立即停止，不进入 k5/full5。

---

## 9. 当前最推荐的下一步

马上执行：

```text
Route26-P0:
  固化 Route25 P1 failure manifest
  汇总 Route23 k1 triad 与 Route25 k5 triad

Route26-P1:
  用统一 ULFR 规则 replay k1/k5 existing candidate pool
  不训练
```

不要马上执行：

```text
Route25-P2
k5 MER-SG-lite
full5 MER-SG-lite
新的 NB-Mix 大网格
新的 PS/AI 阈值大网格
```

核心判断：

```text
MER 三联信号是有价值的；
MER-SG-lite 的训练侧全池降权形态失败；
下一步应把三联信号作为统一 label-free action selector，
先在已有 1-shot/5-shot 结果上证明同时涨点，再决定是否补训。
```

