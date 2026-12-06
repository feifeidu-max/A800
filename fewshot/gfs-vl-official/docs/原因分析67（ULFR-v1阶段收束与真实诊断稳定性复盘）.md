# 原因分析67（ULFR-v1阶段收束与真实诊断稳定性复盘）

生成时间：2026-06-02

本文件总结行动路线26这一阶段围绕 ULFR-v1 的 replay、真实 b12 诊断确认和最终收束判断。用户已要求直接结束实验，因此本阶段不再继续追加 P2-P4、ULFR-v2 或新的 GPU 任务。远程 GPU6/GPU7 当前无有效训练/评估负载，只有一个历史 smoke 日志 tail 命令残留，不属于正在运行的实验。

---

## 1. 先把数据口径说清楚

当前最容易混淆的是两套 reference：

1. **原文 / 原流程 baseline**  
   用来说明整体背景，即我们的方法相对 GFS-VL 原始结果是否站得住。

2. **当前强参考 reference**  
   用来判断 ULFR-v1 这个新 route 是否真的比当前已有最优流程更好。这个才是方法有效性的严格口径。

因此，用户表格中的这一组：

| shot | dataset | 原文 / 原流程 baseline | 当前 ULFR | 提升 |
|---|---|---:|---:|---:|
| 1-shot | ScanNet200 | 0.4011 | 0.4042 | +0.0031 |
| 1-shot | ScanNet++ | 0.2726 | 0.3005 | +0.0279 |
| 5-shot | ScanNet200 | 0.4312 | 0.4472 | +0.0160 |
| 5-shot | ScanNet++ | 0.3182 | 0.3274 | +0.0092 |

来源是：

```text
1-shot 原流程 baseline:
tmp/route23_current/route21_p6_final_means.csv

ScanNet200 baseline_HM = 0.4011
ScanNet++  baseline_HM = 0.27256

5-shot paper baseline:
agent.md

ScanNet200 paper HM = 0.4312
ScanNet++  paper HM = 0.3182

ULFR-v1 offline replay:
tmp/route26_current/route26_p4_final_ulfr_summary.csv

1-shot ScanNet200 HM = 0.4042
1-shot ScanNet++  HM = 0.30052
5-shot ScanNet200 HM = 0.44718
5-shot ScanNet++  HM = 0.3274
```

这组数可以作为“相对原文 / 原流程的背景展示”，但不能作为 ULFR-v1 的主贡献判断。原因是里面混入了前面路线已经带来的收益，例如 5-shot 的 0.4472/0.3274 本来就是当前 LFER / family-collapse 强流程附近的结果，不是 ULFR-v1 新增出来的全部收益。

真正应该采用的严格口径是：

| shot | dataset | 当前强参考 | ULFR-v1 replay | replay 增益 |
|---|---|---:|---:|---:|
| 1-shot | ScanNet200 | 0.4038 | 0.4042 | +0.0004 |
| 1-shot | ScanNet++ | 0.2965 | 0.3005 | +0.0040 |
| 5-shot | ScanNet200 | 0.4469 | 0.4472 | +0.0003 |
| 5-shot | ScanNet++ | 0.3274 | 0.3274 | +0.0000 |

来源：

```text
tmp/route26_current/summary_route26_p2p4_ulfr.txt
tmp/route26_current/route26_p4_final_ulfr_summary.csv
```

结论：**如果问“ULFR-v1 是否比当前已有最强方案更好”，必须以 +0.0004 / +0.0040 / +0.0003 / +0.0000 这组为准。原文 baseline 只能放在论文背景或总体提升表里，不能当作 ULFR-v1 的严格增益。**

---

## 2. 本阶段实验总体结论

本阶段不是一个可以直接进入论文主结果的成功方法，而是一次很有价值的机制排查：

```text
ULFR-v1 offline replay 有正向信号：
1-shot ScanNet200 +0.0004
1-shot ScanNet++  +0.0040
5-shot ScanNet200 +0.0003
5-shot ScanNet++  +0.0000

但真实 b12 regis1 诊断确认暴露出关键失败：
1-shot ScanNet200 regis1 选错候选，HM 从参考 0.4117 掉到 0.3976，下降 -0.0141。
```

因此，本阶段应收束为：

```text
ULFR-v1 不能作为当前可部署的最终方法。
它证明了 1-shot candidate recovery 中存在可挖信号，但当前 max recovery_score chooser 不稳定。
5-shot 主线仍应保留为当前 LFER / family-collapse 结果；1-shot 暂时只能作为 stress test 或后续方法动机，不能强报为已经稳定涨点。
```

---

## 3. P1 到 P4 的结果复盘

### 3.1 P1 strict triad 失败

P1 使用更严格的 triad 条件，结果如下：

| policy | shot | dataset | HM | reference | delta |
|---|---:|---|---:|---:|---:|
| p1_strict_triad | 1 | ScanNet200 | 0.3935 | 0.4038 | -0.0103 |
| p1_strict_triad | 1 | ScanNet++ | 0.2961 | 0.2965 | -0.0004 |
| p1_strict_triad | 5 | ScanNet200 | 0.4472 | 0.4469 | +0.0003 |
| p1_strict_triad | 5 | ScanNet++ | 0.3274 | 0.3274 | +0.0000 |

失败点非常明确：1-shot ScanNet200 被 strict triad 带到坏的恢复动作，说明 1-shot 的诊断不能只看“novel mass 降低、entropy 降低、margin 增强”这一组三元信号。对 1-shot 来说，这组三元信号可能只是 base 变得更强、novel 证据被进一步压掉，而不是有效恢复。

### 3.2 P2/P4 bounded recovery replay 有正向信号

最终 replay 采用的 ULFR-v1 规则是：

```text
core_action
and delta_novel_mass < 0
and delta_entropy < 0
and delta_abs_margin > 0
and delta_novel_mass >= -0.10
and delta_entropy >= -0.20
and high_conf_base_flip_ratio < 0.05
and base_to_novel_ratio < 0.08
chooser = max recovery_score
```

full5 replay 结果：

| shot | dataset | HM | 当前强参考 | delta | selected |
|---:|---|---:|---:|---:|---:|
| 1 | ScanNet200 | 0.4042 | 0.4038 | +0.0004 | 3/5 |
| 1 | ScanNet++ | 0.3005 | 0.2965 | +0.0040 | 3/5 |
| 5 | ScanNet200 | 0.4472 | 0.4469 | +0.0003 | 2/5 |
| 5 | ScanNet++ | 0.3274 | 0.3274 | +0.0000 | 2/5 |

这个 replay 说明 ULFR-v1 的方向不是完全无效。特别是 1-shot ScanNet++ 的候选恢复空间确实存在，regis1 和 regis3 等 split 能被恢复动作抬起来。

随机对照也支持 replay 不是纯随机碰巧：

| shot | actual selected | actual delta sum | random mean delta sum | p_random_ge_actual |
|---:|---:|---:|---:|---:|
| 1 | 6 | +0.0888 | -0.0031 | 0.0001 |
| 5 | 4 | +0.0000 | -0.0293 | 0.02195 |

但注意：随机对照只能说明规则在旧 replay 表上有结构性信号，不能证明真实部署时稳定。后面的 b12 confirmation 正是为了检查这一点。

---

## 4. 真实 b12 regis1 确认结果

真实诊断任务已经完成，且此前 smoke 失败时暴露了环境坑，后续用正确 python 环境重跑后确认有真实 GPU 负载。最终 b12 确认结果来自：

```text
tmp/route26_confirm/route26_ulfr_regis1_confirm_b12_20260602_run1/local_apply/route26_confirmed_regis1_replay.csv
```

结果如下：

| shot | dataset | split | selected | HM | reference | reference_HM | delta |
|---:|---|---|---|---:|---|---:|---:|
| 1 | ScanNet200 | regis1 | expand15_bgcap15 | 0.3976 | BaseCW_0p50 | 0.4117 | -0.0141 |
| 1 | ScanNet++ | regis1 | expand1375_bgcap2 | 0.3144 | UPR-NBMix | 0.2942 | +0.0202 |
| 5 | ScanNet200 | regis1 | v3U_vs_v3J | 0.4444 | v3U | 0.4444 | +0.0000 |
| 5 | ScanNet++ | regis1 | BudgetCW_top2 | 0.3381 | BudgetCW_top2 | 0.3381 | +0.0000 |

这个结果非常关键：

```text
ScanNet++ 1-shot regis1 的恢复判断仍然正确。
5-shot 两个数据集都没有伤害。
但 ScanNet200 1-shot regis1 发生了严重错选。
```

所以 ULFR-v1 不能继续包装为“1-shot 和 5-shot 通用涨点方法”。它最多可以说是：在 replay 上有正向候选选择信号，但真实 low-query 诊断下存在 near-tie instability。

---

## 5. 关键失败原因：max recovery_score 在近似并列候选上不稳定

ScanNet200 1-shot regis1 的两个关键候选是：

| candidate | replay/old HM | old score | true/new score | true 选择结果 |
|---|---:|---:|---:|---|
| expand125_bgcap2 | 0.4136 | 0.2975126 | 0.2948643 | 没被选中 |
| expand15_bgcap15 | 0.3976 | 0.2950628 | 0.2969117 | 被选中 |

在旧 replay 诊断里，好候选 `expand125_bgcap2` 的 score 比坏候选高约 `0.00245`；在真实 b12 重新诊断里，坏候选 `expand15_bgcap15` 反而比好候选高约 `0.00205`。也就是说，两个候选本来就处在非常近的分数带内，b12 诊断的微小波动足以翻转选择。

score 的定义是：

```text
recovery_score =
  - delta_novel_mass
  - delta_entropy
  + delta_abs_margin
  - high_conf_base_flip_ratio
  - base_to_novel_ratio
  - 0.25 * disagreement_ratio
```

这个 score 的直觉是选择“适度降低 novel mass / entropy、增大 margin、同时不制造 base-to-novel 风险”的候选。但在 1-shot ScanNet200 上，这个 score 暴露了两个问题：

1. **它过度奖励 conservative cleanup**  
   `expand15_bgcap15` 更强地压低 novel mass，并且 base_to_novel_ratio 更低，于是 score 看起来更好。但 HM 结果说明它实际上伤了 novel/base 平衡。

2. **它缺少 near-tie 稳定机制**  
   两个候选 score 只差 0.002 量级时，不能继续用 `max score` 做硬选择。此时应该有 tie-zone、低 intervention 优先、family 优先或 fallback 机制。

3. **1-shot support 证据太稀疏**  
   1-shot 的 support mask 本身方差大，query b12 又只是低成本 unlabeled 近似诊断。对于 5-shot 这种 support 证据更充分的场景，router 更容易稳定；但 1-shot 的微动作排序会被诊断噪声明显影响。

4. **context_preserve family 不是天然安全**  
   名字像是保守保护上下文，但在当前候选池里，`expand15_bgcap15` 的 intervention size 更大，真实 HM 反而下降。这说明 family 名称不能直接等价于风险等级，必须由诊断稳定性和最终 audit 验证。

---

## 6. 当前方法是否有效

结论要分层：

### 6.1 对 5-shot 主线：有效，继续保留

5-shot 的主线仍然是当前最强可写进论文的结果：

```text
ScanNet200:
LFER exact HM = 0.4472
LFER family-collapse HM = 0.4469
paper baseline HM = 0.4312

ScanNet++:
LFER exact HM = 0.3274
LFER family-collapse HM = 0.3274
paper baseline HM = 0.3182
```

这一路线的关键是 family-level routing，不依赖 1-shot 中这类细粒度 NB-Mix expansion 候选的微分数排序。当前 route26 的失败不推翻 5-shot LFER 主线。

### 6.2 对 ULFR-v1 1-shot 扩展：暂时无效

ULFR-v1 在 old replay 上看起来能涨：

```text
1-shot ScanNet200 +0.0004
1-shot ScanNet++  +0.0040
```

但真实 b12 regis1 确认中：

```text
ScanNet200 regis1 -0.0141
ScanNet++  regis1 +0.0202
```

这说明它不是稳定通用方法，而是“一个数据集 / split 上有强恢复，另一个数据集 / split 上有严重错选”。按当前研究纪律，不能进入 full5 扩展，也不能写成稳定 1-shot 方法。

### 6.3 对论文表达：1-shot 应该作为 stress test / limitation

如果论文需要解释 1-shot，不建议强说 ULFR-v1 已经解决 1-shot。更稳妥的故事是：

```text
LFER 的主 operating point 是 5-shot。
1-shot 是低支持证据压力测试。
固定的 5-shot-style label-free rule 在 1-shot 上会遇到 support sparsity 和 near-tie routing instability。
这反而证明我们没有使用 oracle / per-split tuning：一旦不稳定，真实确认会暴露失败。
```

这套说法比硬报 +0.0004/+0.0040 更安全，因为当前真实诊断已经证明 replay 结论不能直接作为最终 deployable 结论。

---

## 7. 最终采用哪组数据

最终建议如下：

| 用途 | 应采用的数据 | 是否作为主结论 |
|---|---|---|
| 说明相对原文 baseline 的整体位置 | 0.4042/0.3005/0.4472/0.3274 对比 0.4011/0.2726/0.4312/0.3182 | 只能作背景，不作 ULFR-v1 严格贡献 |
| 判断 ULFR-v1 replay 是否有增益 | +0.0004/+0.0040/+0.0003/+0.0000 | 可作为 offline replay 现象 |
| 判断 ULFR-v1 是否可部署 | 真实 b12 regis1：ScanNet200 -0.0141，ScanNet++ +0.0202，5-shot 不伤 | 作为最终收束依据 |
| 论文主方法结果 | 5-shot LFER exact / family-collapse：ScanNet200 0.4472/0.4469，ScanNet++ 0.3274/0.3274 | 是 |

所以，本阶段“以哪个数据为准”的答案是：

```text
严格判断 ULFR-v1：以当前强参考和真实 b12 confirmation 为准。
论文主线：以 5-shot LFER exact / family-collapse 为准。
原文 baseline：只用于说明整体相对 GFS-VL 的背景提升。
```

---

## 8. 后续如果重启，应怎么改

虽然本阶段已经结束实验，但如果以后重新打开 1-shot 通用方案，不能再沿用当前 `max recovery_score`。优先方向应是：

### 8.1 加 tie-zone，不做近似并列硬选

当 top-1 与 top-2 recovery_score 差距小于阈值，例如 `0.003` 或 `0.005`，不要直接选 top-1。可以改为：

```text
score gap < epsilon:
    优先选择 lower intervention_size
    或优先选择 tight_bgcap family
    或 fallback 到当前强参考
```

这个规则可以直接避免本次 ScanNet200 regis1 的失败：`expand125_bgcap2` 和 `expand15_bgcap15` 是典型 near-tie，但后者 intervention 更激进，应该被降权。

### 8.2 从 micro-action router 退回 family-level router

5-shot 成功的关键之一是 family-collapse：不是在一堆微动作里挑最优 scale/topK，而是在机制家族之间做选择。1-shot 如果也要通用，应尽量减少微动作自由度，先判断：

```text
safe reference
tight_bgcap recovery
budgeted / bounded recovery
```

而不是在 `expand125_bgcap2`、`expand15_bgcap15`、`expand1375_bgcap2` 等微动作里直接按 score 排序。

### 8.3 加 consistency check

把 b12 query batches 拆成两个或三个子集，候选必须在多个子集上稳定通过 triad / bounded / risk，而不是只在总体均值上赢。这样可以把“平均值微弱领先但不稳定”的候选挡掉。

### 8.4 低 support 可靠性下保守 fallback

不建议写死 shot id 分支，但可以使用 support 诊断本身产生 reliability：

```text
support_margin_mean 低
support_negative_count 高
候选 score gap 小
query diagnostics 不一致
```

这些条件出现时，说明 1-shot 支持证据不足，应 fallback 到当前强参考，而不是强行恢复。

---

## 9. 本阶段最终结论

本阶段应正式停止在 ULFR-v1 上继续投入。原因不是完全没有信号，而是信号还没有转化为可部署的稳定规则：

```text
1. offline replay 显示 ULFR-v1 方向存在候选恢复信号；
2. 真实 b12 regis1 确认暴露出 ScanNet200 1-shot 严重错选；
3. 错选根因是 max recovery_score 在 near-tie 候选上不稳定；
4. 当前 5-shot LFER 主线不受该失败推翻，仍是论文主结果；
5. 1-shot 暂时应作为 support sparsity / low-query routing instability 的 stress test 和 limitation，而不是主贡献。
```

一句话判断：

```text
ULFR-v1 是有价值的负结果：它帮我们定位了 1-shot 通用化的真正瓶颈，不是候选池没有好动作，而是 label-free chooser 在低证据、近似并列候选上的稳定性不足。
```

