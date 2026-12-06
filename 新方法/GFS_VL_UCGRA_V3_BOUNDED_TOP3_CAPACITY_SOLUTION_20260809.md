# GFS-VL UCGRA v3：Bounded Top-3 Capacity Projection 解决方案

日期：2026-08-09  
适用实验：ScanNet200 5-shot `regis1`  
前置文档：

- `GFS_VL_UCGRA_V3_RISK_CALIBRATED_SELF_SUPPORT_SOLUTION_20260809.md`
- `GFS_VL_UCGRA_V3_TARGET_PAIR_BRIDGE_FIX_20260809.md`
- `GFS_VL_V3U_ADAPTER_BOTTLENECK_OPTIMIZATION_ROUTE_V4_20260805.md`

## 1. 实测瓶颈

UCGRA v3 frozen smoke 共覆盖 32 个场景、1,038,921 个点。Adapter 的预测质量和风险门槛已经通过，但 membership evidence 到 student partial loss 的容量分布为：

```text
target pair bridge evidence = 171
candidate count 0           = 0
candidate count 1           = 0
candidate count 2           = 0
candidate count 3           = 1
candidate count >3          = 170
```

其中唯一 count=3 点已产生 `target_bridge_partial_loss_mass=1`；其余 170 点因为 `rcpl_k_max=3` 被原 RCPL 标为 `too_many_mask`，最终保持 ignore。

因此问题不是 pair bridge 没有可靠 evidence，而是绝大多数 evidence 位于超容量 candidate set。直接增大全局 `rcpl_k_max` 会同时激活大量与 Adapter 无关的 >3 candidate 点；直接写入 Novel hard target则破坏 partial-label 语义。这两种做法均不采用。

## 2. 文献与已有设计对应

本修复采用 partial-label learning 中的 candidate disambiguation 思想，并复用仓库 V4 方案已经定义的 `bounded top-3 reducer`：

```text
union = original candidates + Adapter proposal
keep  = top 3 by calibrated candidate weight
```

当前 v3 进一步收紧：第一版不允许 Adapter proposal 替换原集合外的身份。只有 Adapter target 已经属于 original RCPL candidate set，并且它本来就在 original candidate weight 的 top-3 内，才允许把 >3 集合投影到 top-3。

这使 Adapter 只负责“是否启用一个原本被容量规则丢弃的高质量 partial set”，而不负责凭空创造类别。

## 3. Bounded Top-3 Capacity Projection

### 3.1 必须同时满足的条件

```text
baseline hard target == -1
original candidate count > rcpl_k_max
rcpl_k_max == 3
UCGRA calibrated Base-to-Novel promotion gate == true
original VLM global top-1 is Base
adapted PS/AI target == original VLM best-Novel
adapted PS/AI target == accepted Adapter proposal
adapted target already exists in original candidate set
candidate_weight is available
adapted target is already in original candidate-weight top-3
```

所有条件只使用 frozen model 输出、原 RCPL candidate/weight 和 support-calibrated gate。query GT、`origin_segment`、student prediction 和 adapted training history均不得进入 production gate。

### 3.2 投影规则

```text
rank original candidates by original RCPL candidate_weight
keep exactly the original top-3 candidates
do not add a new class identity
do not change any hard target
mark this point as a valid partial point
set point-level partial loss weight to 0.10
renormalize candidate weights on the retained top-3
add bounded +0.20 target-bridge preference
add bounded +0.20 accepted-proposal preference
renormalize again
```

若 Adapter target 不在原集合或不在原 top-3，则保持原 >3 candidate set 和 ignore 状态，不执行替换。

### 3.3 与 cardinality 规则的关系

| 原 candidate count | 行为 |
|---:|---|
| 0 | 仅允许严格 Base/Novel pair 的 `0 -> 2`，当前 smoke 无此类点 |
| 1 | 保留原 singleton hard 语义，禁止重开 |
| 2 | 保留现有 partial set，可做受限重加权 |
| 3 | 保留现有 partial set，可做受限重加权 |
| >3 | 仅对本方案严格 evidence 执行 original-weight top-3 capacity projection |

投影后不存在 count=1 partial，也不存在 count>3 partial。

## 4. 与 Preserve-First 的边界

该路径会删除 original >3 set 中低权重候选，因此不再宣称 candidate topology 完全 preserve-first。它保留的是更强的安全边界：

1. hard target 与 checksum 完全不变；
2. 所有保留身份都来自 original RCPL candidate set；
3. Adapter target 必须已经在 original weight top-3；
4. 全局 `rcpl_k_max` 不变；
5. 非 Adapter evidence 点完全不受影响；
6. singleton 不受影响；
7. audit 必须明确报告 removed entries 和 GT candidate reachability。

## 5. 新增审计字段

Production/runtime：

```text
target_pair_capacity_projection_points
target_pair_capacity_projection_removed_entries
target_pair_capacity_projection_partial_loss_mass
target_pair_capacity_projection_enabled
candidate_count_before_hist
candidate_count_after_hist
hard_target_changes
hard_checksum_delta
candidate_count1_partial_violations
```

Frozen audit only：

```text
capacity_projection_known_novel_points
capacity_projection_gt_in_before
capacity_projection_gt_in_after
capacity_projection_gt_hit_lost
capacity_projection_gt_hit_gained
capacity_projection_known_base_points
capacity_projection_unknown_points
```

GT 字段只用于离线质量审计，不参与投影 gate 或 full training forward。

## 6. 验证顺序

1. 本地与远端 `py_compile`。
2. 远端 Adapter unit smoke，参数量必须仍为 5,808。
3. 新 tag 运行 2-batch-per-rank frozen smoke。
4. 对比投影前后 raw/PS/AI 指标，预测路径应保持不变。
5. 检查 hard checksum、candidate histogram、removed entries 和 partial mass。
6. 检查已知 Novel 的 candidate reachability，不允许出现无法解释的大幅下降。
7. 运行完整 312-scene frozen audit。
8. 仅在完整门槛全部通过后启动 `full20`。

## 7. Full20 门槛

```text
point/origin alignment                           = 100%
query GT leakage                                 = 0
hard target/checksum changes                     = 0
candidate-count-1 violations                     = 0
raw Novel membership delta                       > 0
raw benefit/harm                                 >= 1.5
post-AI benefit/harm                             >= 1.2
Base-to-Novel FP increase                        <= 0.0015
accepted Base-to-Novel set                       > 0
membership target-bridge partial mass            > 0
capacity projection points                       > 0
capacity projection partial-loss mass            > 0
adapter-supported partial mass ratio             >= 0.05
capacity projection GT-hit loss rate             <= 0.01
```

最后一项只用于 frozen audit gate，不进入 production decision。

## 8. 回滚条件

出现任一情况即关闭 `adapter_fusion_target_capacity_projection_enable`，不启动 `full20`：

1. hard target 或 checksum 变化；
2. singleton 被改写；
3. 产生 count=1 或 count>3 partial；
4. Adapter target 不在 original candidate set/top-3 仍被保留；
5. 非 evidence 点 candidate set 变化；
6. projection GT-hit loss rate 超过 1%；
7. Base FP、raw benefit/harm 或 AI benefit/harm 未达门槛；
8. projection partial-loss mass 仍为 0。

该修复的目的，是在不扩大全局 RCPL 容量、不写入 Novel hard label的前提下，让已通过独立风险校准的 Base-to-Novel evidence 激活原本因候选过多而被丢弃的高权重 partial supervision。
