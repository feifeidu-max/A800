# GFS-VL UCGRA v3：Target Pair Bridge 问题诊断与解决方案

日期：2026-08-09  
适用实验：ScanNet200 5-shot `regis1`  
前置方案：`GFS_VL_UCGRA_V3_RISK_CALIBRATED_SELF_SUPPORT_SOLUTION_20260809.md`

## 1. 当前问题与实验证据

正式 Adapter support fit 已完成，参数量为 5,808。2-batch-per-rank frozen smoke 覆盖 32 个场景、1,038,921 个点，得到：

| 指标 | 结果 |
|---|---:|
| raw pre-PS benefit/harm | 4.6503 |
| PS 后 benefit/harm | 8.8718 |
| AI 后 benefit/harm | 6.8367 |
| raw Novel membership recall | 0.606132 -> 0.609800 |
| AI Novel exact recall | 0.583552 -> 0.591800 |
| Base-to-Novel FP increase | 0.000194 |
| hard target changes | 0 |
| candidate-count-1 violations | 0 |
| existing partial-set supported mass ratio | 0.105988 |
| accepted Base-to-Novel points | 1,960 |
| target bridge evidence points | 171 |
| target bridge merge points | 0 |
| newly created bridge partial-loss mass | 0 |

Adapter 的预测增益已经通过 PS/AI，但 Base-to-Novel evidence 没有进入新的 student partial supervision。当前 bridge 只允许在已有 candidate count >= 2 时执行 `2 -> 3` 或原集合内重加权；这 171 个 target-bridge evidence 点没有可扩展的已有 partial set，因此全部被丢弃。

这不是 Adapter 分类质量问题，而是 Adapter 输出到 RCPL student loss 的接口断点。

## 2. 解决原则

本修复采用 Open-V/BAM 的 Base-vs-Novel arbitration 思想，并遵循 partial-label learning 的集合监督原则：当可靠 residual 只证明“original best-Base 与 original best-Novel 之间应更偏向 Novel”，student 不应接收单一 Novel hard label，而应接收一个保留二元不确定性的候选集合。

修复必须满足：

1. 不修改 original PS、AI 的内部特征、prototype 或阈值逻辑。
2. 不把 `-1` 当作背景负样本。
3. 不将 adapted Novel 预测直接写成 hard target。
4. 不允许 candidate count `0 -> 1`。
5. 新候选身份只能来自 original VLM best-Base 和 best-Novel。
6. 只有通过已校准 Base-to-Novel promotion gate 的点可以创建 pair bridge。
7. PTv3 Base head 只提供 membership 风险证据，不能提供 Novel 类身份。
8. hard target、hard checksum 和原 candidate 必须保持 preserve-first。

## 3. Target Pair Bridge

### 3.1 候选对

对满足全部 target-bridge 条件、且原 RCPL candidate count 为 0 的点，构造：

```text
c_B = argmax original VLM Base logits
c_N = argmax original VLM Novel logits
pair_candidate_set = {c_B, c_N}
```

其中 `c_N` 必须同时等于 Adapter 的 accepted proposal 和 adapted PS/AI target。若不一致则拒绝 bridge。

### 3.2 启用条件

```text
baseline hard target == -1
original VLM global top-1 is Base
Adapter promotion gate == true
adapted PS/AI target changed from original PS/AI target
adapted target == accepted best-Novel proposal
adapted target is adapted-logit top-1
calibrated pair score >= tau_promote
Base conformal p-value <= 0.10
original candidate count == 0
resulting candidate count == 2
```

query GT、`origin_segment`、最终 student prediction 和 adapted self-training output 均不得参与上述 gate。

### 3.3 Partial loss 权重

新 pair point 使用已有 `adapter_fusion_rescue_weight=0.10` 作为 point-level partial-loss weight。若 weighted RCPL candidate weights 可用，则先给予 Base/Novel 两个候选正质量，再给 Novel 候选增加有界偏置：

```text
initial weights: Base=1.0, Novel=1.0
target bridge increment: Novel += 0.20
accepted proposal increment: Novel += 0.20
normalize over {Base, Novel}
```

因此典型归一化权重约为：

```text
Base=0.4167, Novel=0.5833
```

它表达“更偏向 Novel，但仍保留 Base 竞争者”，不会退化为伪 hard label。

### 3.4 与现有路径的关系

| 原 candidate count | 行为 |
|---:|---|
| 0 | 仅对严格 accepted Base-to-Novel evidence 执行 `0 -> 2` pair bridge |
| 1 | 保持不变，禁止 reopen singleton |
| 2 | 保留现有 target bridge，可在 `rcpl_k_max` 内 `2 -> 3` 或原集合重加权 |
| 3 | 只允许原集合内重加权，不超过 `rcpl_k_max=3` |

普通 proposal rescue 仍保持关闭。新路径由独立配置 `adapter_fusion_target_pair_bridge_enable=True` 控制，只在 UCGRA v3 配置启用，不改变历史 v1/v2/v2g 行为。

## 4. 代码修改范围

只修改：

```text
pointcept/engines/novel_adapter_v3u_fusion_trainer.py
configs/scannet200/novel_adapter_ucgra_v3_k5_regis1.py
```

新增运行时诊断：

```text
target_pair_bridge_evidence_points
target_pair_bridge_merge_points
target_pair_bridge_partial_loss_mass
target_pair_bridge_enabled
target_pair_bridge_candidate_added
```

审计 trainer 继续复用同一个 production helper，不复制独立 bridge 实现。

## 5. 验证顺序

1. 本地和远端 `py_compile`。
2. 远端严格 Adapter unit smoke，确认参数量仍为 5,808。
3. 新 tag 运行 2-batch-per-rank frozen smoke。
4. 检查 hard target/checksum、candidate count 和 pair bridge diagnostics。
5. 运行完整 312-scene frozen audit。
6. 仅当完整审计全部通过时启动 `full20`。

完整审计门槛：

```text
correspondence alignment                 = 100%
query GT leakage                         = 0
hard target/checksum changes             = 0
candidate-count-1 violations             = 0
raw Novel membership delta               > 0
raw benefit/harm                         >= 1.5
post-AI benefit/harm                     >= 1.2
Base-to-Novel FP increase                <= 0.0015
accepted Base-to-Novel set               > 0
target pair bridge merge points          > 0
target pair bridge partial-loss mass     > 0
adapter-supported partial mass ratio     >= 0.05
```

## 6. 停止与回滚条件

出现任一情况即不启动 `full20`：

1. pair bridge 使用 query GT 或 `origin_segment`。
2. hard target 或 checksum 发生变化。
3. candidate count 变成 1 或超过 `rcpl_k_max`。
4. bridge 中的 Base/Novel 身份不是 original VLM 的 pair。
5. Base FP increase 超过 0.0015。
6. 完整 frozen audit 的 raw 或 AI benefit/harm 未达门槛。
7. bridge mass 仍为 0。

该修复的目标不是人为增加 partial-loss mass，而是把已证明有效且风险受控的 Base-vs-Novel evidence，以保留不确定性的二元集合形式送入 student。
