# GFS-VL UCGRA v4：可信扩散门控（Trusted Propagation Gate, TPG）解决方案

> 日期：2026-08-10
> 数据集与协议：ScanNet200，5-shot，`regis1`，复用 strict V3U baseline（0.6768/0.3309/0.4037/0.4445）
> 前置文档：
> - `GFS_VL_UCGRA_V3_RISK_CALIBRATED_SELF_SUPPORT_SOLUTION_20260809.md`
> - `GFS_VL_UCGRA_V3_TARGET_PAIR_BRIDGE_FIX_20260809.md`
> - `GFS_VL_UCGRA_V3_BOUNDED_TOP3_CAPACITY_SOLUTION_20260809.md`
> 文档状态：实现前锁定版；smoke 验证方向后，full frozen audit 前必须按本文档第 6 节重新校准阈值
> 硬件约束：所有训练、伪标签生成与评估仅使用物理 GPU `4,5,6,7`

## 0. 决策摘要（一句话）

v3 的 Adapter 在 pre-PS 阶段产生了真实正收益（Novel membership +0.17pp、修对:修错 1.49:1），但 v3u 流水线的 AI 阶段按**原始 VLM 特征**把 Adapter 按**几何**修正的答案扩散给邻居，错答案被放大（AI flips 42 万点，修对:修错 0.58:1），导致 post-AI benefit/harm=0.578 远低于 1.2 门槛，full20 被 frozen gate 卡死。

本轮不增加 rank、不重训任何模型、不改 PS/AI 内部逻辑，只在 Adapter 修正进入 PS/AI 之前加一道**可信扩散门控**：

> 证据够硬的修正点才允许带着新答案进入 PS/AI（允许 AI 扩散）；证据不够硬的修正点，其 delta 逐位置零（adapted logits 与 original logits 完全相等），PS/AI 与 AI 扩散对它们完全按原流程处理，等同于"退回原来的模式、不用 adapter"。

## 1. 当前事实与失败机制（v3 frozen audit 实测）

| 环节 | 实际数字 | 修对:修错 | 判定 |
|---|---:|---:|---|
| Adapter pre-PS | flips 71,183 | 20,110/13,465 = **1.4935** | 正收益（差 1.5 门槛 0.0065） |
| PS 后 | flips 66,090 | 19,313/6,934 = **2.785** | 正收益 |
| AI 后 | flips 420,525 | 39,208/67,812 = **0.5782** | **严重负收益** |
| AI 后 Novel membership | 0.9121 -> 0.9076（-0.45pp） | - | 被 AI 抵消成负 |

根因：AI 的补全扩散使用**原始 VLM point feature** 与 prototype 的 cosine 相似度。Adapter 按 PTv3 几何证据修正的答案，在 VLM 特征空间中往往仍"像 Base"（尤其 Base->Novel promotion 点），AI 拿到这些新答案后把错误类别扩散给 VLM 特征相似的邻居，错误被放大约 6 倍（71,183 -> 420,525）。

## 2. 方法边界与不变量

1. Novel-Base Mix、原始 PS、原始 AI、最终 PTv3 student 微调流程保持不变。
2. Adapter 插入点仍固定为 frozen VLM original logits 产生后、PS 前。
3. PS/AI 内部仍使用原始 VLM `all_feats` 与原始 support prototype；门控只改变"哪些修正点进入 PS/AI"。
4. hard target、hard checksum、candidate-count-1 不变量不变。
5. 门控证据全部来自冻结模型输出与 support-derived buffer，不读取 query GT、`origin_segment`、PS/AI 输出或 adapted training history。
6. 门控阈值只从 support leave-one-shot/region-out 校准（第 6 节），smoke 阶段允许使用固定保守阈值验证数据流与方向，但不得用 val GT 调阈值。
7. `-1` 仍只作为 ignore。
8. 门控默认关闭（`adapter_fusion_trusted_gate_enable=False`），v3 行为逐位不变；仅在 TPG 配置中显式打开。

## 3. 可信扩散门控（TPG）实现

### 3.1 插入位置

`pointcept/engines/novel_adapter_v3u_fusion_trainer.py::_attach_adapter_view`

当前：

```python
adapted_logits = original_logits + model_novel_delta + model_boundary_delta
```

改为：

```python
raw_delta = model_novel_delta + model_boundary_delta
if trusted_gate_enable:
    raw_delta = raw_delta * trusted_gate[:, None].float()
adapted_logits = original_logits + raw_delta
```

`trusted_gate=True` 的点保留修正；`False` 的点 delta 乘 0，adapted logits 与 original 逐位相等。门控之后的所有计算（adapted_prediction、adapted_view、PS/AI side view、bridge）自动使用门控后的 logits，无需其他改动。

### 3.2 门控证据（全部复用 v3 已输出字段，不新增计算）

对每个"被 Adapter 改变了预测"的点 i（`changed = pre_gate_pred != original_raw_prediction`）：

| 证据 | v3 输出字段 | 用途 |
|---|---|---|
| 邻居一致性 | `local_candidate_agreement` | KNN 邻居同意新答案的比例；直接预测扩散是否安全 |
| 类可靠度 | `self_support_reliability` | 该类自支持原型可靠度 |
| 修正后置信边际 | 门控前 adapted top-1/top-2 margin | 修正强度 |
| Base OOD p-value | `base_conformal_pvalue` | 仅对 Base->Novel 修正点检查（越小越像 Novel） |

### 3.3 门控公式（保守版第一版）

```python
changed = (pre_gate_pred != original_raw_prediction)
trusted = (local_agreement >= tau_agree)
        & (self_support_reliability >= tau_reliab)
        & (pre_gate_margin >= tau_margin)
        & (~is_base_to_novel | (base_pvalue <= tau_base))
trusted_gate = (~changed) | trusted     # 未改变的点永远放行
```

固定保守阈值（smoke 用，full audit 前必须改为 support 校准）：

```python
tau_agree  = 0.75    # KNN 邻居 75% 同意
tau_reliab = 0.00    # 第一版放开，看 agree 单独效果
tau_margin = 0.00    # 第一版放开
tau_base   = 0.10    # Base->Novel 点必须通过 conformal Base OOD gate
```

### 3.4 新增配置项（默认关闭，保持 v3 行为）

```python
adapter_fusion_trusted_gate_enable        = False
adapter_fusion_trusted_gate_agree         = 0.75
adapter_fusion_trusted_gate_reliab        = 0.00
adapter_fusion_trusted_gate_margin        = 0.00
adapter_fusion_trusted_gate_base_pvalue   = 0.10
```

### 3.5 新增审计统计（fusion_step_stats 与 audit report）

```python
trusted_gate_points                 # 被门控检查的修正点数
trusted_gate_accepted_points        # 通过门控、保留修正的点数
trusted_gate_rejected_points        # 被门控退回 original 的点数
trusted_gate_rejected_ratio         # 退回比例
trusted_gate_accepted_ratio         # 保留比例
trusted_gate_pre_ps_membership_delta # 门控后 pre-PS membership 变化（诊断）
```

## 4. 预期效果与代价

| 指标 | v3 实测 | TPG 预期 |
|---|---:|---:|
| AI 阶段 flips | 420,525 | 大幅下降（只扩散可信修正） |
| AI 后修对:修错 | 0.5782 | >= 1.2（目标：AI 只扩散可信修正） |
| pre-PS membership 增益 | +0.17pp | 下降至 +0.05~+0.12pp（部分正确修正被挡） |
| post-AI membership 增益 | -0.45pp | 预期转正（full20 gate 关键） |

第一版保守门控允许以牺牲部分 pre-PS 增益为代价换取 post-AI 达标；后续可在 support 校准的 benefit/harm 约束下放宽阈值找回增益。

## 5. 验证顺序

1. `py_compile` + 静态检查：门控默认关闭时 v3 行为逐位不变。
2. 2-batch-per-rank frozen smoke（32 scenes）：检查 hard target/checksum 不变、门控统计合理、pre-PS/PS/AI 指标方向。
3. smoke 通过方向判断：
   - post-AI benefit/harm 相对 v3 明显提升（目标先看是否 >1.0）：继续 full audit；
   - post-AI benefit/harm 无改善或 pre-PS 增益被完全吃掉：退回 v3，检查门控证据/阈值。
4. 312-scene full frozen audit：按 v3 门槛全部复检。
5. 全部门槛通过后，唯一一次 matched full20。

full20 硬门槛（与 v3 一致）：

```text
point/origin alignment              = 100%
query GT leakage                    = 0
hard target/checksum changes        = 0
candidate-count-1 violations        = 0
raw Novel membership delta          > 0
raw benefit/harm                    >= 1.5
post-AI benefit/harm                >= 1.2
Base-to-Novel FP increase           <= 0.0015
accepted Base-to-Novel set          > 0
adapter bridge partial-loss mass    > 0
adapter-supported partial mass ratio >= 0.05
```

## 6. 阈值校准（full audit 前必须完成，smoke 用固定值）

smoke 阶段使用第 3.3 节固定保守阈值验证数据流与方向。正式 full audit 前，在 support 上 leave-one-shot/region-out 校准：

1. 用留出的 region/shot 内已知类别点，统计不同阈值组合下"通过门控的修正点"的 benefit/harm；
2. 选择满足 `benefit/harm >= 1.5`（保守目标 2.0）且放行覆盖最大的阈值组合；
3. 找不到安全阈值组合时：`trusted_gate` 全为 False（等于 v3 门控全关），frozen audit 记为方法失败，不允许放宽约束。

## 7. 代码修改清单

| 文件 | 修改 |
|---|---|
| `pointcept/engines/novel_adapter_v3u_fusion_trainer.py` | `_attach_adapter_view` 内实现门控（默认关闭）+ 门控统计 |
| `configs/scannet200/novel_adapter_ucgra_v3_k5_regis1.py` | 新增 5 个 `adapter_fusion_trusted_gate_*` 配置项（默认关闭） |
| `configs/scannet200/novel_adapter_ucgra_v3_heldout_val_audit_tpg_20260810.py` | 新 audit 配置：`trusted_gate_enable=True` + 固定保守阈值 |
| `tools/run_ucgra_v3_tpg_frozen_audit_20260810.sh` | 新 audit launcher（复用 v3 协议，锁定 GPU 4,5,6,7） |

v3 文件与结果不覆盖，TPG 使用新 tag。

## 8. 回滚条件

出现任一情况即关闭门控并退回 v3 结论：

1. hard target / checksum 变化；
2. candidate-count-1 violation > 0；
3. post-AI benefit/harm 仍 < 1.0（门控没有改善 AI 阶段）；
4. pre-PS membership 增益被完全吃掉（<= 0）；
5. Base FP 增量 > 0.0015；
6. 门控使用 query GT / origin_segment 参与阈值选择。

## 9. 预定运行命令

```powershell
$repo = "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp"
$adapter = "$repo/exp/scannet200/ucgra_v3_rcssa_support_full_k5_regis1_20260809_run1/novel_class_adapter_ucgra_v3_last.pth"

# smoke（2 batch/rank）
$tag = "ucgra_v3_tpg_val_frozen_smoke_k5_regis1_20260810_run1"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=4,5,6,7 NUM_GPUS=4 ADAPTER_CHECKPOINT=$adapter AUDIT_MAX_BATCHES=2 bash tools/run_ucgra_v3_tpg_frozen_audit_20260810.sh"

# full audit（阈值经 support 校准后）
$tag = "ucgra_v3_tpg_val_frozen_full_k5_regis1_20260810_run1"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=4,5,6,7 NUM_GPUS=4 ADAPTER_CHECKPOINT=$adapter AUDIT_MAX_BATCHES=-1 bash tools/run_ucgra_v3_tpg_frozen_audit_20260810.sh"
```

## 10. 实施前签核清单

- [x] 门控默认关闭，v3 行为逐位不变。
- [x] 门控证据全部来自冻结模型输出，无 GT 泄漏。
- [x] 门控只控制进入 PS/AI 的 logits，不改 PS/AI 内部逻辑。
- [x] hard target / checksum / count-1 不变量不变。
- [x] smoke 用固定保守阈值，full audit 前 support 校准。
- [x] 新 tag / 新配置 / 新脚本，不覆盖 v3 结果。
