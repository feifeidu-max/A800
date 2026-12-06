# 行动路线25（20260601-1shot与5shot统一MER-SG方法路线）

生成时间：2026-06-01  
定位：这是 Route24 的执行收紧版。用户明确要求后续实验方法必须对 1-shot 和 5-shot 都通用，因此本路线不再设计 shot-specific 分支，不再把“1-shot 走 Route21-P6、5-shot 走 frozen LFER”当作新方法本身。

---

## 0. 核心约束

下一轮实验必须满足：

```text
同一个训练侧机制；
同一套配置语义；
同一套无标签质量信号；
k=1 和 k=5 都启用；
不写 if shot == 1 / if shot >= 5 的方法分支；
不使用 dataset id / split id / HM / IoU / query label / test label 做决策。
```

允许存在的差异只有：

```text
support 数量自然改变 prototype 稳定性；
support 统计量自然改变 margin / entropy / agreement；
同一套公式在 k=1 和 k=5 上给出不同强度。
```

因此，后续主方法不应叫“Route21-P6 + 5-shot LFER”。  
新的候选方法应是：

```text
MER-SG
Mass-Entropy-Margin Recovery Supervision Gate
```

中文：

```text
基于质量恢复信号的统一伪标签监督修复门控
```

---

## 1. 为什么必须从 router 改到训练监督

Route23 的结果很强地提示：

```text
有效恢复点:
  novel mass 下降
  entropy 下降
  margin 上升

无效或负收益点:
  novel mass 上升或不降
  entropy 上升或不降
  margin 下降
```

这不是 1-shot 独有的后处理现象，而是 GFS-VL 训练链路里的通用质量问题：

```text
3D VLM raw pseudo-labels dense but noisy
-> PS 过滤
-> AI 补全
-> NB-Mix 注入 support context
-> hard CE / partial loss 放大监督
```

1-shot 和 5-shot 都会经过这条链路。区别只是：

```text
1-shot:
  support prototype 方差更大，错误更容易外溢。

5-shot:
  support prototype 更稳，但 dense partial / AI fill / NB-Mix context 仍可能带来边界噪声和 base-conflict。
```

所以通用方法应该插在：

```text
PS/AI/RCPL candidate 生成之后，
hard label / partial loss 生效之前。
```

不要再只做 checkpoint-level router，也不要再只在 k=1 上做候选替换。

---

## 2. 统一方法定义

### 2.1 输入

MER-SG 对 k=1 和 k=5 使用完全相同的输入：

| 信号 | 来源 | 作用 |
|---|---|---|
| dynamic prototype candidate | AI/RCPL 当前 pseudo context | 给出 query/scene 自适应候选 |
| static support prototype candidate | few-shot support prototypes | 给出 support 侧约束 |
| teacher/base logits | 3D VLM 或 base head logits | 识别 high-conf base conflict |
| candidate set size | RCPL candidate matrix | 区分 singleton / partial / over-expanded |
| candidate entropy | candidate distribution | 判断 novel 内部混乱 |
| candidate margin | top1-top2 similarity/prob gap | 判断决策干净程度 |
| novel mass proxy | baseline-ignore 区域 novel 覆盖 | 判断 novel 是否外溢 |
| agreement | dynamic/static/teacher top-k | 判断候选归因是否稳定 |

### 2.2 输出

对每个候选点或候选区域，统一决定监督强度：

```text
hard label:
  高 margin、低 entropy、低 base conflict、agreement 足够。

partial label:
  中等 margin/entropy，无明显 base conflict。

soft-downweight partial:
  entropy 偏高或 margin 偏低，但仍可能有 novel 信息。

ignore:
  high-conf base conflict；
  novel mass 外溢且 entropy 升高；
  dynamic/static/teacher 严重冲突；
  candidate over-expanded。
```

这套输出对 k=1 和 k=5 完全一致。

### 2.3 统一公式

建议先用显式规则，不引入学习器：

```text
quality_score =
    + w_margin    * norm(margin)
    - w_entropy   * norm(entropy)
    - w_base      * base_conflict
    - w_mass      * mass_expansion_risk
    + w_agreement * agreement
```

监督映射：

```text
if quality_score >= hard_threshold:
    hard or high-weight partial
elif quality_score >= partial_threshold:
    normal partial
elif quality_score >= weak_threshold:
    downweighted partial
else:
    ignore
```

关键要求：

```text
hard_threshold / partial_threshold / weak_threshold 同时用于 k1 和 k5；
不根据 shot 手写不同阈值；
但 quality_score 中的 support reliability 会随 K 自然变化。
```

### 2.4 support reliability 不能写成 shot rule

不要写：

```python
if shot == 1:
    threshold = high
else:
    threshold = low
```

要写：

```python
support_reliability = f(
    support_margin_mean,
    support_margin_dispersion,
    support_points_min,
    support_proto_agreement
)

effective_threshold = base_threshold + reliability_adjustment(support_reliability)
```

这样 k=1 与 k=5 的差异来自 support statistics，而不是人工分支。

---

## 3. 与现有结果的关系

### 3.1 Route21-P6 与 Route23R 不再作为方法分支

它们只作为 1-shot baseline：

| baseline | 用途 |
|---|---|
| Route21-P6 | 1-shot 安全下界 |
| Route23R | 1-shot 当前强恢复参考 |

MER-SG 必须在 k=1 上和它们比较，但方法内部不能写：

```text
if shot == 1: use Route23R
```

### 3.2 5-shot LFER 不再作为方法分支

它只作为 5-shot baseline：

| baseline | 用途 |
|---|---|
| family-collapse LFER | 5-shot 当前安全下界，ScanNet200 0.4469 / ScanNet++ 0.3274 |

MER-SG 必须在 k=5 上和它比较，但方法内部不能写：

```text
if shot == 5: use frozen LFER
```

如果最后要组合进论文，可写成：

```text
MER-SG is a unified supervision-calibration module evaluated under both 1-shot and 5-shot.
For comparison, we report Route21/Route23R in 1-shot and LFER in 5-shot as prior best baselines.
```

---

## 4. 从原文机制出发的优化点

### 4.1 PS：不继续扫阈值，改为候选质量分层

原文 PS 用 support prototype 过滤 3D VLM 噪声。历史结果说明单纯调 `ps_thresh` 不够，甚至会带来数据集分裂。

MER-SG 对 PS 的处理：

```text
保留 PS 阈值默认；
记录 PS kept ratio、per-class kept count、kept entropy；
如果某类 PS seed 很少但 AI fill 很多，降低 AI/partial 强度；
如果 PS seed 稳定且 entropy 低，允许更强监督。
```

### 4.2 AI：控制 fill 外溢，而不是关闭 AI

Route21/22 已经证明 `aioff` 在 ScanNet200 上伤害巨大，所以不能关闭 AI。

MER-SG 对 AI 的处理：

```text
AI fill 不是全部 hard；
AI fill 相对 PS seed 过大时触发 downweight；
AI fill 后 novel mass 上升且 entropy 上升时，转 partial 或 ignore；
AI fill 后 margin 上升且 entropy 下降时，保留或增强。
```

建议特征：

```text
ai_fill_ratio = ai_filled_points / max(ps_kept_points, 1)
ai_class_coverage_ratio
ai_entropy
ai_margin
```

### 4.3 NB-Mix：不固定 tight/context，而是把 context 风险变成监督权重

Route22/23 证明固定 NB-Mix 参数不能通吃：

```text
ScanNet200 有时喜欢 tight/bgcap；
ScanNet++ 有时喜欢 context-preserve；
但 direct expand125_bgcap1 会强正强负并存。
```

MER-SG 不再把 NB-Mix 作为固定替换，而是：

```text
保持 NB-Mix 生成多样性；
对 mixed patch 中的 background/context 点降低监督强度；
foreground high-margin 点保留强监督；
context 点只有在 agreement 高、entropy 低时进入 partial。
```

这样同一机制可用于 k=1 和 k=5。

### 4.4 RCPL partial：避免直接 boost/downweight 全池

历史坑点是 partial 池混杂：

```text
真 novel；
边界点；
base-conflict 点；
novel 内部混淆点。
```

所以 MER-SG 只做局部质量调权：

```text
不是全局 partial_weight = 0.35 或 1.0；
而是每个点/区域按 mass-entropy-margin-agreement 决定 weight。
```

---

## 5. 实验路线

### P0：统一诊断表，不训练

目标：证明同一组 MER 特征在 k1 与 k5 都有解释力。

输入：

```text
k1:
  Route21-P6 / Route23R / Route22-23 candidate diagnostics

k5:
  family-collapse LFER candidates / v3U / CW / BudgetCW / guard diagnostics
```

输出：

```text
logs/route25_mer_unified_p0/
  route25_k1_mer_diag.csv
  route25_k5_mer_diag.csv
  route25_unified_feature_ablation.csv
  summary_route25_p0_unified_mer_signal.txt
```

通过线：

```text
同一组 feature direction 在 k1 和 k5 上都不反向；
mass/entropy/margin 联合优于单特征；
不需要 dataset id / split id；
随机同数负控下降。
```

失败处理：

```text
如果 MER 信号只解释 k1，不解释 k5，则不能作为双shot通用方法继续；
只能退回 Route24 的“1-shot 方法 + 5-shot baseline”叙事，但这不满足本轮目标。
```

### P1：统一 MER-SG regis1 smoke

先做一个最小实现候选，不要三四个方向一起发散。

候选名：

```text
MER-SG-lite
```

配置原则：

```text
rcpl_mer_sg_enable = True
rcpl_mer_apply_mode = "soft_weight"
rcpl_mer_hard_threshold = shared
rcpl_mer_partial_threshold = shared
rcpl_mer_weak_threshold = shared
rcpl_mer_downweight = 0.35
rcpl_mer_require_teacher_top2_for_hard = True
rcpl_mer_ai_fill_ratio_cap = shared
```

运行：

```text
shot = 1, 5
dataset = ScanNet200, ScanNet++
split = regis1
GPU = 6/7
bs = 12
```

对照：

| shot | baseline |
|---:|---|
| 1 | Route21-P6, Route23R |
| 5 | family-collapse LFER |

通过线：

```text
k1 ScanNet200 regis1 >= Route21-P6/Route23R regis1 - 0.001
k1 ScanNet++  regis1 >= Route21-P6/Route23R regis1 - 0.001
k5 ScanNet200 regis1 >= family-collapse regis1 - 0.001
k5 ScanNet++  regis1 >= family-collapse regis1 - 0.001

且至少两个条件为正向:
  k1 任一数据集涨；
  k5 任一数据集涨；
  accepted entropy 下降；
  accepted margin 上升；
  high-conf base flip 不上升。
```

注意：P1 不要求立刻四个点全涨，但不能明显伤任一 shot/dataset。

### P2：统一 MER-SG 小扩展

只有 P1 不伤害才进入。

运行 split：

| shot | dataset | split | 目的 |
---:|---|---|---|
| 1 | ScanNet200 | regis5 | Route23R 正点，验证恢复 |
| 1 | ScanNet++ | regis3 | Route23R 大点，验证不是偶然 |
| 1 | ScanNet++ | regis5 | direct bgcap 负点，验证 no-harm |
| 5 | ScanNet200 | regis3/regis5 | 检查 5-shot 低尾或争议点 |
| 5 | ScanNet++ | regis3/regis5 | 检查 ScanNet++ partial 敏感点 |

通过线：

```text
k1 subset mean >= Route23R subset - 0.001
k5 subset mean >= family-collapse subset - 0.001
不能只靠 k1 ScanNet++ regis3 单点贡献；
不能通过大面积删除 partial 获益；
ScanNet++ Novel/HM 不得明显下降。
```

### P3：统一 full5 confirmation

只有 P2 通过后跑：

```text
shot = 1 and 5
dataset = ScanNet200 and ScanNet++
split = regis1..5
candidate = MER-SG-lite only, or最多再加一个MER-SG-balanced
```

目标：

| shot | dataset | baseline | 普通通过 | 强通过 |
|---:|---|---:|---:|---:|
| 1 | ScanNet200 | Route23R 0.4038 | >= 0.4038 | >= 0.4050 |
| 1 | ScanNet++ | Route23R 0.2965 | >= 0.2965 | >= 0.2980 |
| 5 | ScanNet200 | LFER 0.4469 | >= 0.4469 | >= 0.4480 |
| 5 | ScanNet++ | LFER 0.3274 | >= 0.3274 | >= 0.3290 |

如果只在一个 shot 上涨，另一个 shot 持平：

```text
可继续作为统一方法候选，但论文表述要保守：
  unified no-harm plus gain on one support regime.
```

如果一个 shot 涨、另一个 shot 明显跌：

```text
不满足用户目标，停止。
```

### P4：统一方法审计

必须输出：

```text
uses_shot_specific_branch = false
uses_dataset_identity = false
uses_split_identity = false
uses_validation_or_test_labels = false
uses_iou_or_hm_for_training_decision = false
same_config_for_k1_k5 = true
```

负控：

```text
permute MER feature
drop mass
drop entropy
drop margin
random same-count accepted/downweighted points
support-stat noise stress
low-query diagnostic budget stress
```

---

## 6. 实现建议

### 6.1 第一版只改一个位置

优先改：

```text
pointcept/engines/train.py
target_calibrate_rcpl()
```

理由：

```text
这里已经有 local_candidate、candidate_weight、partial/singleton、base_conflict、teacher agreement、region stats；
MER-SG 可以作为一层 candidate_weight / partial_loss_weight 调整；
不用重写 dataset 或 VLM。
```

### 6.2 第一版避免 dataset NB-Mix 改动

先不要同时改 NB-Mix patch 生成。原因：

```text
Route22/23 已经证明 NB-Mix 参数会产生强分裂；
第一版 MER-SG 应先证明监督门控本身对 k1/k5 都无伤或涨点；
若同时改 NB-Mix，很难归因。
```

NB-Mix 相关只记录统计：

```text
foreground/context ratio
mixed_patch_candidate_entropy
mixed_patch_base_conflict
```

### 6.3 第一版只 soft，不 hard

不要大面积 ignore：

```text
ScanNet++ 对 partial 删除极敏感；
历史 v3M / static hard gate 已经踩坑；
先用 soft_weight 降权，hard reject 只给 high-conf base conflict。
```

---

## 7. 停止线

任何一条触发就停：

```text
需要写 if shot == 1 才能涨；
需要 k1/k5 两套阈值；
k5 低于 family-collapse LFER 超过 0.001；
k1 低于 Route21-P6 或 Route23R 明显超过 0.001；
ScanNet++ Novel/HM 明显下降；
收益只来自一个 split；
负控不下降；
MER-SG 主要靠删除 partial 而不是质量分层。
```

---

## 8. 最终建议

下一步不要把实验写成：

```text
1-shot: Route23R
5-shot: frozen LFER
```

这不是用户想要的通用方法。  
下一步应该写成：

```text
Unified MER-SG:
  a shot-agnostic training-time supervision calibration module
  applied identically to k=1 and k=5.
```

它用同一套 mass / entropy / margin / agreement 信号，统一控制 PS/AI/RCPL 产生的候选监督强度。  
如果它成功，才是真正意义上“1-shot 和 5-shot 都能涨点”的方法。
