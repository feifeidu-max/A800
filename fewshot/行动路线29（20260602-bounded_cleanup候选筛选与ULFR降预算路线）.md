# 行动路线29（20260602-bounded_cleanup候选筛选与ULFR降预算路线）

生成时间：2026-06-02  
依据：

```text
原因分析55（Route28解析头失败与候选筛选降预算复盘）.md
tmp/route28_current/summary_route28_current.txt
tmp/route28_current/route28_p3_proxy_audit_summary.csv
tmp/route28_current/route28_p3_screening_replay_summary.csv
tmp/route26_current/summary_route26_p2p4_ulfr.txt
```

定位：Route28 的 AHR zero-BP direct deployment 已经被否定，不再作为 HM 主线；但 `bounded_cleanup` proxy 在候选筛选上表现稳定，值得升级为一个统一的训练预算优化工具。Route29 的目标是把它接到 ULFR 主线，用同一套 label-free screening 规则同时服务 1-shot 和 5-shot，在不牺牲 ULFR-v1 HM 的前提下减少候选 full BP 训练数量。

建议方法名：

```text
BCS-ULFR
Bounded-Cleanup Screening for Unified Label-Free Recovery
中文：有界清理候选筛选的统一无标签恢复路由
```

---

## 0. 一句话结论

当前决策：

```text
终止：AHR zero-BP direct head deployment
保留：bounded_cleanup top2 candidate screening
主线：ULFR-v1 继续作为 HM 方法
支线：BCS-ULFR 作为候选训练预算优化工具
```

不要再跑：

```text
P2 AHR 1epoch / 3epoch
P4 direct AHR full5
zero-BP analytic head direct deployment
```

下一步只做：

```text
bounded_cleanup candidate-screening protocol integration
```

它的目标不是直接涨 HM，而是：

```text
在候选池变大时，先用 label-free proxy 保留 top2 / pass candidates，
减少 full BP 候选训练数量，
再让 full BP + ULFR 在少数候选里做最终选择。
```

---

## 1. Route28 失败与保留结果

### 1.1 AHR direct deployment 失败

| action | shot | dataset | split | HM | ref HM | delta | Base | Novel | 判断 |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| proto | 1 | ScanNet200 | regis1 | 0.0773 | 0.4096 | -0.3323 | 0.2981 | 0.0444 | 崩塌 |
| ridge_anchor | 1 | ScanNet200 | regis1 | 0.0000 | 0.4096 | -0.4096 | 0.6197 | 0.0000 | novel 全灭 |
| ridge_anchor | 1 | ScanNet++ | regis1 | 0.0016 | 0.2876 | -0.2860 | 0.6209 | 0.0008 | novel 几乎全灭 |

support 诊断：

```text
reference support acc mean = 0.7478
proto support acc mean     = 0.6873，但 query HM = 0.0773
ridge support acc mean     = 0.00015
```

机制判断：

```text
proto 是 support overfit：
  support 上仍有一定可分性，但 query 分布完全泛化失败。

ridge_anchor 与 GFS-VL head/logit geometry 不兼容：
  support 上都无法对齐，novel 近乎归零。
```

结论：

```text
解析头不能直接替代 20 epoch BP；
AHR direct 不进入 5-shot / full5；
不把 AHR direct 写入主方法。
```

### 1.2 bounded_cleanup screening 有保留价值

`bounded_cleanup` 规则：

```text
delta_novel_mass < 0
delta_entropy < 0
delta_abs_margin > 0
delta_novel_mass >= -0.10
delta_entropy >= -0.20
base_to_novel_ratio < 0.08
high_conf_base_flip_ratio < 0.05
```

k1 regis1 候选池 replay：

| dataset | shortlist | selected | selected delta | best | 命中 best |
|---|---|---|---:|---|---|
| ScanNet200 | fgtight / expand125_bgcap2 | expand125_bgcap2 | +0.0019 | expand125_bgcap2 | 是 |
| ScanNet++ | fgtight / expand1375_bgcap2 | expand1375_bgcap2 | +0.0268 | expand1375_bgcap2 | 是 |

汇总：

```text
selected = 2/2
mean selected delta HM = +0.01435
top2_contains_best = 1.000
training_reduction_keep_top2 = 0.800
```

k5 trained-pair 外部审计：

| scope | keep rate | decision accuracy | mean deployed delta | training reduction |
|---|---:|---:|---:|---:|
| k5 trained pair gate | 0.500 | 1.000 | +0.00575 | 0.500 |
| k5 all splits audit | 0.375 | 0.875 | +0.00531 | 0.625 |

对照：

```text
dual_shape_gate:
  keep_rate = 0.875
  decision_accuracy = 0.625
  training_reduction = 0.125
```

因此当前保留的是 `bounded_cleanup`，不是更宽松的 `dual_shape_gate`。

---

## 2. 与 ULFR-v1 的关系

当前 HM 主线仍然是 ULFR-v1。这里必须区分两套口径：

### 2.1 对齐用户确认的最强 ULFR 总结果

这组数用于对外说明“当前 ULFR 相对原文/原流程 baseline 的整体位置”：

| shot | dataset | 原文/原流程 baseline | 当前 ULFR | 提升 |
|---|---|---:|---:|---:|
| 1-shot | ScanNet200 | 0.4011 | 0.4042 | +0.0031 |
| 1-shot | ScanNet++ | 0.2726 | 0.3005 | +0.0279 |
| 5-shot | ScanNet200 | 0.4312 | 0.4472 | +0.0160 |
| 5-shot | ScanNet++ | 0.3182 | 0.3274 | +0.0094 |

这个表是当前 ULFR 最强结果的展示口径，后续汇报、阶段总结和新实验对齐时优先引用这一组 baseline 与 final HM。

### 2.2 严格 replay 归因口径

下面这组数用于内部判断 ULFR-v1 replay 相对“当前强参考”的新增贡献，不能和上面的总提升混用：

| shot | dataset | 当前强参考 HM | ULFR-v1 HM | replay delta |
|---:|---|---:|---:|---:|
| 1 | ScanNet200 | 0.4038 | 0.4042 | +0.0004 |
| 1 | ScanNet++ | 0.2965 | 0.3005 | +0.0040 |
| 5 | ScanNet200 | 0.4469 | 0.4472 | +0.0003 |
| 5 | ScanNet++ | 0.3274 | 0.3274 | +0.0000 |

BCS-ULFR 不替代 ULFR，而是放在 ULFR 前面：

```text
large candidate pool
-> bounded_cleanup top2 / pass screening
-> full BP only on shortlisted candidates
-> ULFR-v1 final action selection
```

这条路线的贡献口径是：

```text
保留最终 ULFR HM；
减少 full BP 候选训练数；
避免训练明显高风险候选。
```

它不是：

```text
用 AHR 直接生成 final checkpoint；
用 proxy score 直接替代 test/eval；
用 HM feedback 筛候选。
```

---

## 3. 方法定义：BCS-ULFR

### 3.1 输入

对任意 candidate action，计算同一套 label-free diagnostics：

| feature | 方向 | 用途 |
|---|---|---|
| `delta_novel_mass` | < 0 且不过小 | 清理 novel 外溢 |
| `delta_entropy` | < 0 且不过小 | 降低 novel 内部混乱 |
| `delta_abs_margin` | > 0 | 提高决策可分性 |
| `base_to_novel_ratio` | < 0.08 | 控制 base 被推成 novel |
| `high_conf_base_flip_ratio` | < 0.05 | 保护高置信 base |
| `disagreement_ratio` | 越低越好 | 控制 action 扰动 |
| `intervention_size` | 适中 | 避免过强清理 |

不允许输入：

```text
dataset id
split id
HM / IoU
query label / test label
oracle best action
```

### 3.2 screening rule

候选通过条件：

```text
bounded_cleanup_pass =
    delta_novel_mass < 0
    and delta_entropy < 0
    and delta_abs_margin > 0
    and delta_novel_mass >= -0.10
    and delta_entropy >= -0.20
    and base_to_novel_ratio < 0.08
    and high_conf_base_flip_ratio < 0.05
```

排序分数：

```text
screen_score =
    - delta_novel_mass
    - delta_entropy
    + delta_abs_margin
    - base_to_novel_ratio
    - high_conf_base_flip_ratio
    - 0.25 * disagreement_ratio
```

输出：

```text
若 pass 候选数 >= 2:
  keep top2 by screen_score

若 pass 候选数 == 1:
  keep pass candidate + current reference

若 pass 候选数 == 0:
  do not train new candidate; fallback to current reference
```

### 3.3 与 `core_action` 的关系

screening 阶段必须继承 Route26 的 `core_action`：

```text
reject diagnostic ablations:
  disabled_ai
  block_ablation
  original_fgtight

reject non-deployable raw fgtight:
  candidate endswith _fgtight
  and no expand/bgcap/bounded geometry
```

原因：

```text
P1 strict triad 已经证明，非核心 ablation 会制造假的 recovery signal。
```

---

## 4. Route29 实验流程

### P0：冻结 Route28 negative + screening 包

目标：把 AHR direct failure 与 bounded_cleanup screening 整理成可复用包。

输出：

```text
logs/route29_bcs_ulfr_p0_freeze/
  route29_ahr_direct_failure_table.csv
  route29_bounded_cleanup_screening_summary.csv
  route29_bcs_rule_manifest.txt
  route29_current_decision.txt
```

必须写入：

```text
AHR direct:
  proto ScanNet200 HM = 0.0773
  ridge_anchor ScanNet200 HM = 0.0000
  ridge_anchor ScanNet++ HM = 0.0016

decision:
  no AHR direct P2
  no AHR direct P4/full5
  keep bounded_cleanup screening only
```

P0 不训练。

### P1：retrospective screening 扩展审计，不训练

目标：把 bounded_cleanup 从当前小候选池扩展到所有已有可诊断候选，验证它不是只在 regis1 两个点上有效。

输入：

```text
Route23 k1:
  regis1 family diag
  P2/P3 pair diag
  expand125_bgcap1 / bgcap15 / bgcap2 / expand1375_bgcap2

Route25/26 k5:
  v3U vs v3J
  LFER current actions
  CW / BudgetCW / guard if diagnostics available

历史候选:
  Route13 / Route17 / Route21 / Route22 已有 pair diagnostics
```

输出：

```text
logs/route29_bcs_ulfr_p1_retro/
  route29_bcs_all_candidate_diag.csv
  route29_bcs_topk_audit.csv
  route29_bcs_decision_accuracy.csv
  route29_bcs_screening_replay_summary.txt
```

通过线：

```text
1-shot:
  top2_contains_best >= 0.80
  mean_selected_delta >= 0
  training_reduction_keep_top2 >= 0.60

5-shot:
  decision_accuracy >= 0.80
  mean_deployed_delta >= 0
  training_reduction_keep_only_pass >= 0.50
```

失败处理：

```text
如果 P1 只在 regis1 成立，BCS 只能写成 exploratory budget tool；
不作为正式流程接入 ULFR。
```

### P2：prospective screening protocol，不训练

目标：定义“以后遇到新候选池时如何先筛再训”的协议，避免 replay 后验化。

协议：

```text
1. 先只生成 candidate config，不训练；
2. 对每个 candidate 运行 label-free diagnostic pass；
3. 用 BCS rule 筛出 top2 或 pass set；
4. 只训练 screened candidates；
5. 训练完成后由 ULFR-v1 final router 选择；
6. 记录被筛掉候选是否后来被 oracle 证明漏掉。
```

输出：

```text
logs/route29_bcs_ulfr_p2_protocol/
  route29_bcs_prospective_protocol.md
  route29_bcs_manifest_template.json
  route29_bcs_candidate_screen_template.csv
```

通过线：

```text
protocol 中不能出现 dataset/split/HM 决策；
screening rule 与 Route28 P3 完全同构；
训练前后日志能追踪每个被筛掉候选。
```

P2 不训练。

### P3：小规模 prospective 验证

只有当确实出现“原本准备训练的大候选池”时才进入。不要为了验证筛选器而人为制造大网格。

候选池要求：

```text
candidate_count >= 6
same candidate family can apply to k1 and k5
all candidates have label-free diagnostics
not AHR direct
not MER-SG-lite
not disabled_ai / block_ablation
```

运行：

```text
shot = 1 and 5
dataset = ScanNet200 and ScanNet++
split = regis1 only

before screening:
  candidate_count >= 6

after screening:
  train top2 or pass candidates only
```

通过线：

```text
training_reduction >= 0.60
ULFR after screened training >= current reference - 0.001
screened top2 contains the eventual best trained candidate in at least 3/4 shot-dataset cases
no 5-shot ScanNet++ degradation
```

失败处理：

```text
如果 top2 漏掉 eventual best，分析是否是:
  proxy feature missing
  candidate diagnostic budget too low
  candidate family out of distribution

但不要立刻放宽到 dual_shape_gate；
dual_shape_gate 已经证明 keep 太多、accuracy 太低。
```

### P4：full5 screened-training 确认

只有 P3 通过才跑。

目标：证明 BCS-ULFR 能在 full5 上保留最终 HM，同时减少训练。

运行：

```text
shot = 1 and 5
dataset = ScanNet200 and ScanNet++
split = regis1..5
screening = bounded_cleanup top2/pass
final router = ULFR-v1
```

通过线：

| shot | dataset | current ULFR-v1 | screened full5 通过 |
|---:|---|---:|---:|
| 1 | ScanNet200 | 0.4042 | >= 0.4042 - 0.001 |
| 1 | ScanNet++ | 0.3005 | >= 0.3005 - 0.001 |
| 5 | ScanNet200 | 0.4472 | >= 0.4472 - 0.001 |
| 5 | ScanNet++ | 0.3274 | >= 0.3274 - 0.001 |

效率线：

```text
candidate_train_reduction >= 0.50
GPU-hour reduction >= 0.50 if wall-clock can be measured
```

强通过：

```text
candidate_train_reduction >= 0.60
final HM >= current ULFR-v1 on all four shot-dataset means
```

---

## 5. 停止线

任一情况触发就停：

```text
BCS 需要 HM/IoU feedback 才能筛对；
BCS 需要 dataset id / split id 才能筛对；
top2_contains_best < 0.80 on retrospective audit；
prospective P3 漏掉关键 best candidate；
screened training 后 HM 低于 ULFR-v1 超过 0.001；
candidate_train_reduction < 0.50；
为了提高 recall 放宽成 dual_shape_gate，导致 keep_rate 过高；
重新尝试 AHR direct deployment；
重新尝试 MER-SG-lite 全池 partial downweight。
```

---

## 6. 当前推荐执行顺序

立即做：

```text
P0 freeze Route28 negative + BCS summary
P1 retrospective screening 扩展审计
P2 prospective screening protocol
```

暂时不做：

```text
任何 AHR direct 训练或 full5
任何 1epoch/3epoch AHR head-only
任何新 NB-Mix 大网格
任何为了筛选器而人为制造的大候选池
```

只有在未来确实需要训练大候选池时，才进入 P3/P4。

---

## 7. 论文/汇报口径

### 7.1 AHR negative

建议写成 limitation 或 appendix negative result：

```text
Analytic head replacement was unstable for dense 3D few-shot segmentation.
Support-derived closed-form heads did not preserve the base-novel logit geometry,
leading to severe novel collapse. Therefore, we do not deploy analytic heads directly.
```

### 7.2 BCS-ULFR efficiency contribution

建议写成效率支线：

```text
Although analytic heads cannot replace dense fine-tuning, the same label-free
diagnostics are effective for candidate screening. The bounded-cleanup rule
keeps candidates that reduce uncertain novel mass without excessive base-to-novel
leakage, allowing expensive full training to focus on a small shortlist.
```

中文口径：

```text
解析头不能直接替代训练，但 label-free recovery proxy 可以提前筛掉高风险候选；
最终 HM 仍由 full BP + ULFR 保证，BCS 负责减少需要训练的候选数。
```

---

## 8. 当前最终判断

```text
HM 主方法：
  ULFR-v1

效率工具：
  BCS-ULFR bounded_cleanup screening

失败路线：
  AHR zero-BP direct
  MER-SG-lite training-time all-partial downweight
```

下一阶段的核心不是继续追一个“无训练直接部署”的捷径，而是建立一个稳健的候选训练预算管理流程：

```text
先 label-free 筛；
再少量 full BP；
最后 ULFR 选。
```
