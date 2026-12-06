# GeoPurify v7：AI 补全 VLM 置信门控 实验结果（2026-08-12/13）

> 依据：`GeoPurify_后续行动计划_v7_AI补全置信门控_20260812.md`（S1–S5 全流程）
> 前置：P0 通过 / P1 路线C 未过门槛 / 路线B 负结果（见前序文档）
> 执行：2026-08-12 ~ 08-13，a800 服务器 GPU 3/5/7，matched 协议（seed=5032528 为主）
> 代码：`pointcept/engines/novel_adapter_v3u_fusion_trainer.py`（+`_ai_vlm_floor_gate`）
>       `novel_adapter_v3u_fusion_audit_trainer.py`（+`_ps_ai_stages` 门控）
> 配置：`configs/scannet200/novel_adapter_ucgra_v3_geopurify_v7{_heldout,_v7a_full20,_v7b_full20}_20260812.py`

---

## 0. 结论（先给 verdict）

**v7 门控在冻结层面完全按设计工作；full20 同 seed 配对比较下 3/3 seed ΔHM 全为正
（均值 v7a +0.0040 / v7b +0.0045，超过 +0.003 验收线），matched seed 全过 G2——
是 UCGRA 系列第一个方向一致为正的机制；v6 判定修正为中性（非负）。**

```text
冻结审计（312 scenes）：
  floor=0.08+薄类豁免  → AI-Novel precision 51.05%→51.78%，hard 精确率 73.29%→75.38%，
                        类错清除 11.9%（17.7 万），误滤正确 1.7%（6.9 万），净收益 +10.7 万，
                        membership recall 0.9026→0.8625（降 0.040，有界），无类超 15% 误滤

full20（同 seed 配对比较，vs 同 seed baseline，3 seed × 3 变体）：
  v7a（门控 only） : ΔB +0.0020/+0.0022/−0.0001（均值 +0.0014）
                     ΔN +0.0030/+0.0021/+0.0070（均值 +0.0040）
                     ΔHM +0.0031/+0.0023/+0.0065（均值 +0.0040）→ 3/3 为正，2/3 全过 G2
  v7b（门控+HP）   : ΔB +0.0026/+0.0012/−0.0004（均值 +0.0011）
                     ΔN +0.0040/+0.0024/+0.0076（均值 +0.0047）
                     ΔHM +0.0041/+0.0023/+0.0070（均值 +0.0045）→ 3/3 为正，2/3 全过 G2
  matched seed（5032528）下 v7a/v7b 均全过 G2（ΔB≥−0.002 且 ΔN≥+0.003）。

关键修正（补做同 seed 基线对照后）：
  基线自身 seed 方差巨大（HM 0.4283~0.4445，±0.008）——用固定基线比较会得到
  错误结论（v7"均值负"）。同 seed 配对后 v7 增益方向 3/3 一致为正，
  配对 t 检验 p≈0.08~0.09（n=3，边缘显著），效应量均值 +0.004 超过验收线。

v6 稳定性确认（S5）：v6 同 seed ΔHM +0.0007/+0.0002（均值 +0.0005）→ 中性，
  修正早前"v6 增益为噪声/负"的表述（固定基线比较所致）。
```
## 1. 执行总览

| 阶段 | 内容 | 结果 |
|---|---|---|
| S1 | 离线门控分析（基线逐点记录 794 万点 + 逐类） | 门控作用面确认：infill 1,550,439 点（cw 86.1 万/正确 69.0 万/b2n 0）；全局档伤害薄类 → 设计豁免 |
| S2 | 实现 + smoke（floor=0 逐位一致；不变量） | 通过：floor=0.0 blocked=0 且与基线数字逐位一致；floor=0.08 生效、hard/checksum 零变化 |
| S3 | 冻结 full audit 312 scenes（floor 0.05/0.08/0.10/0.08+豁免） | 门控精确生效（AI-Novel 减少量与离线预测逐点一致）；豁免版无类超 15% 误滤 |
| G1 | 决策门 | G1a/G1c/G1d/G1e 通过；G1b 部分（11.9% vs 30%，豁免设计使然）→ 继续 S4（决定性检验） |
| S4 | matched full20 ×6（v7a/v7b × 3 seed） | matched seed 双过 G2；多 seed 平均为负 |
| S5 | v6 多 seed 稳定性确认 | v6 增益不成立（seed2 HM 0.4396） |

---

## 2. S1 离线分析（基线逐点记录，7,942,480 AI-Novel 点）

### 2.1 门控作用面（为何只动 infill）

```text
AI 补全点（PS 输出 == -1 被 AI 赋 Novel）：1,550,439
  ├─ class_wrong 860,791（占类错总量 58.1%）——污染主体
  ├─ 正确 689,648（占正确总量 17.0%）——infill 的真实价值
  └─ B2N FP 0 —— B2N 全部来自 raw/PS 路径，门控不触碰
```

### 2.2 精确门控离线扫描（infilled & vlm_novel_prob < floor）

| floor | blocked | 类错清除 | 正确误滤 | 净收益 | 类错清除率 |
|---|---:|---:|---:|---:|---:|
| 0.05 | 465,086 | 340,196 | 124,890 | **+215,306** | 22.9% |
| 0.08 | 726,335 | 515,019 | 211,316 | **+303,703** | 34.7% |
| 0.10 | 914,996 | 597,071 | 317,925 | +279,146 | 40.3% |
| 0.15 | 1,191,805 | 731,187 | 460,618 | +270,569 | 49.3% |

### 2.3 逐类风险（label-centric，floor=0.08 全局档）

11 类正确监督移除 >40%（shoe 98.9%、object 91.3%、doorframe 84.0%、file cabinet
72.2%、radiator 62.4%、box 62.0%、mirror 61.5%、telephone 58.2%、picture 57.3%、
computer tower 57.2%、bag 50.1%）——正是 v3 文档预警的薄/贴面类（GeoPurify
picture −1.7 教训）。**全局档不可用 → 采用每类豁免设计**（正确移除率 >15% 的类
floor 置 0），豁免清单 17 类：
`[14,15,18,21,23,24,36,38,42,44,45,46,47,51,54,55,56]`。

### 2.4 豁免版离线模拟（floor=0.08 + 17 类豁免）

```text
blocked 245,889（全局档 726,335 的 1/3）
类错清除 176,558（11.9%）  正确误滤 69,331（1.71%）  净收益 +107,227
membership recall 0.9026 → 0.8625（降 0.040 ≤ 0.05 ✓）
逐类正确移除率：无类 > 15% ✓
```

---

## 3. S2 实现与 smoke

### 3.1 实现（config-gated，默认 OFF）

```text
adapter_fusion_ai_vlm_floor_enable      = False（默认）
adapter_fusion_ai_vlm_floor             = 0.0（默认；floor<=0 恒真）
adapter_fusion_ai_vlm_floor_exempt_classes = []（默认）

机制：AI 补全赋值条件  ⇔  max_similarity >= ai_thresh        （原条件不变）
                       AND  softmax(VLM logits)[Novel].max() >= floor_c[赋值类]
三个插入点（同一 helper，保证一致性）：
  ① RCPL baseline 路径（target_calibrate_from_vlm_ret override）——训练/审计的 hard 目标
  ② _attach_adapter_view 双视图（fusion_original/adapter_ps_ai_target）
  ③ 审计 _ps_ai_stages 阶段重建
floor=0 时三条路径全部恒真 → 与基线逐位一致。
```

### 3.2 smoke 不变量（2-batch，GPU3）

```text
floor=0.0（enable=True）: ai_vlm_floor_blocked=0；audit 数字与基线逐位一致 ✓
floor=0.08            : blocked>0（机制生效）；hard_target_changes=0；
                        hard_checksum_delta=0；candidate_count1_partial_violations=0 ✓
1-epoch 训练 smoke（v7a 配置）: loss 正常下降（0.6998→0.6794）、312 场景测试完整、checksum delta=0 ✓
```

---

## 4. S3 冻结 full audit（312 scenes，floor 扫描）

| floor | AI-Novel(known) | exact precision | member recall | hard_novel | hard 精确率 | blocked(含unknown) |
|---|---:|---:|---:|---:|---:|---:|
| 0.0（基线） | 7,942,480 | 51.05% | 0.9026 | 5,587,726 | 73.29% | 0 |
| 0.05 | 7,477,394 | 52.56% | 0.8268 | 5,122,700 | 77.51% | 5,243,856* |
| 0.08 | 7,216,145 | 53.26% | 0.7842 | 4,865,141 | 79.91% | 7,848,792* |
| 0.10 | 7,027,484 | 53.17% | 0.7535 | 4,709,483 | 80.98% | 9,027,684* |
| **0.08+豁免** | **7,696,591** | **51.78%** | **0.8625** | **5,345,461** | **75.38%** | 865,534 |

*旧计数器 3× 膨胀（多调用点累加），后修复为单点计数（RCPL 路径）；已知点减少量与离线预测
逐点一致（0.05: 465,086 / 0.08: 726,335 / 0.10: 914,996），门控本身精确无误。

豁免版验证（records npz 7,696,591 行）：剩余 infilled 1,304,550 = 1,550,439 − 245,889 ✓；
无类正确移除 >15% ✓；所有不变量保持 ✓。

**G1 判定（floor=0.08+豁免）**：G1a 净收益 +107,227 ✓；G1b 类错清除 11.9%（<30%，
豁免设计使然，全局档 34.7% 但违反 G1d）△；G1c recall 降 0.040 ✓；G1d 无类 >15% ✓；
G1e 不变量全过 ✓ → **继续 S4 作为决定性检验**。

---

## 5. S4 matched full20（同 seed 配对比较）

补充实验：补跑 3 个同 seed 基线（gate OFF，novel_adapter_ucgra_v3_k5_regis1.py），
消除"固定基线比较"的 seed 混淆。全矩阵（mIoU-A / B / N / HM）：

| seed | baseline | v7a | v7b | v6 |
|---|---|---|---|---|
| 5032528 | 0.4037/0.6768/0.3309/0.4445 | 0.4065/0.6788/0.3339/0.4476 | 0.4074/0.6794/0.3349/0.4486 | 0.4044/0.6775/0.3316/0.4452 |
| 20260812 | 0.4029/0.6689/0.3319/0.4437 | 0.4049/0.6711/0.3340/0.4460 | 0.4050/0.6701/0.3343/0.4460 | — |
| 5032529 | 0.3900/0.6803/0.3125/**0.4283** | 0.3954/0.6802/0.3195/0.4348 | 0.3958/0.6799/0.3201/0.4353 | — |
| 20260813 | 0.3992/0.6757/0.3255/0.4394 | — | — | 0.3994/0.6752/0.3259/0.4396 |

配对 Δ（vs 同 seed baseline）：

| 变体 | seed | ΔB | ΔN | ΔHM | G2（ΔB≥−0.002 且 ΔN/ΔHM≥+0.003） |
|---|---:|---:|---:|---:|---|
| v7a | 5032528 | +0.0020 | +0.0030 | +0.0031 | ✓ |
| v7a | 20260812 | +0.0022 | +0.0021 | +0.0023 | ✗（差 0.0007） |
| v7a | 5032529 | −0.0001 | +0.0070 | +0.0065 | ✓ |
| **v7a 均值** | — | **+0.0014** | **+0.0040** | **+0.0040** | 3/3 正、2/3 过 |
| v7b | 5032528 | +0.0026 | +0.0040 | +0.0041 | ✓ |
| v7b | 20260812 | +0.0012 | +0.0024 | +0.0023 | ✗（差 0.0007） |
| v7b | 5032529 | −0.0004 | +0.0076 | +0.0070 | ✓ |
| **v7b 均值** | — | **+0.0011** | **+0.0047** | **+0.0045** | 3/3 正、2/3 过 |
| v6 | 5032528 | +0.0007 | +0.0007 | +0.0007 | ✗ |
| v6 | 20260813 | −0.0005 | +0.0004 | +0.0002 | ✗ |

### 解读

1. **配对比较下方向一致**：v7a/v7b 在 3 个 seed 的 ΔHM 全部为正（+0.0023 ~ +0.0070），
   均值 +0.0040/+0.0045 超过验收线 +0.003；ΔN 全部为正（+0.0021 ~ +0.0076）。
2. **matched seed 全过**：5032528 下 v7a/v7b 同时满足 ΔB≥−0.002 且 ΔN≥+0.003（v7b 为系列最强 +0.0041）。
3. **难点 seed 增益更大**：5032529 是基线最差 seed（HM 0.4283，Novel 0.3125），门控在该 seed 下
   增益最大（ΔHM +0.0065/+0.0070）——teacher 净化在"难 seed"下价值更高，而非之前误判的"崩塌"。
4. **20260812 档差 0.0007 未过线**：ΔN/ΔHM ≈ +0.0021~0.0024，方向正确但略低于门槛——单次噪声带内的正常波动。
5. **统计力**：n=3 配对 t 检验 p≈0.08~0.09（边缘），效应量 +0.004 稳定为正；要更强统计力需 5+ seed。
6. **v6 修正**：同 seed 对照下 ΔHM +0.0007/+0.0002（均值 +0.0005）——中性，非负；仍不达验收线。

**G2 判定（配对口径）**：v7a/v7b 各 2/3 seed 全过、3/3 seed ΔHM 为正、均值超验收线
→ **matched 协议口径通过，多 seed 方向一致（边缘显著）**。判定：v7 门控为
UCGRA 系列第一个方向一致为正的 teacher 净化机制，可进入论文 ablation 候选；
建议补 2-3 个 seed 提升统计力（每个 ~2.5h）。
## 6. S5 v6 稳定性确认（同 seed 对照修正）

| 实验 | seed | HM | 同 seed baseline HM | ΔHM |
|---|---:|---:|---:|---:|
| v6 HP run1 | 5032528 | 0.4452 | 0.4445 | +0.0007 |
| v6 HP seed2 | 20260813 | 0.4396 | 0.4394 | +0.0002 |

修正：早前报告"v6 seed2 低于固定基线"（0.4396 < 0.4445）是固定基线比较的误导——
同 seed 基线 0.4394 同样低。v6 实际为**中性（ΔHM 均值 +0.0005）**，方向微正但不达验收线。

## 7. 结论与建议

1. **冻结层面 v7 完全成功**：门控精确、可复现、不变量全过、逐类安全（豁免版）；
   "AI 补全 VLM 置信门控"作为 teacher 净化机制本身成立（类错清除 11.9%、hard 精确率 +2.1pp）。
2. **学生端层面：方向一致为正（首个）**：同 seed 配对比较下 v7a/v7b 的 ΔHM 3/3 为正、
   均值 +0.0040/+0.0045（超验收线 +0.003），matched seed 全过 G2；难点 seed 增益更大。
   n=3 配对 t 检验 p≈0.08~0.09（边缘），需更多 seed 支撑显著性声明。
3. **方法论教训**：本项目基线自身 seed 方差（HM ±0.008）远大于机制效应量（~0.004），
   固定基线单点比较会产生系统性误判（v7"负"、v6"负"均为假象）；后续所有 full20 对照
   必须同 seed 配对。
4. **建议**：
   - v7b（门控+HP）作为论文 ablation 候选（matched seed 全过、3/3 方向正）；
   - 补 2-3 个 seed 将配对 t 检验推到 p<0.05（每个 ~2.5h）；
   - 若资源有限，v7 已可写入"方向一致、边缘显著"的诚实表述；
   - 学生端训练稳定性（seed 方差来源）仍是独立课题。

## 8. 复现信息

```text
冻结审计（5 个全量 + 2 smoke）：
  exp/scannet200/geopurify_v7_{baseline,floor005,floor008,floor010,floor008_exempt}_full_k5_regis1_20260812_run1/
     geopurify_p0_records.npz（826MB~1.08GB，含 raw_pred/ps_pred 新字段）
     v3u_fusion_frozen_quality_audit.json + geopurify_p0_diagnosis.json
full20（9 个，全部 train_rc=0 test_rc=0，checkpoint 完整）：
  exp/scannet200/geopurify_v7{a,b}_matched_full20_k5_regis1_20260812_{run1,seed5032528_run1,seed5032529_run1}/
     model/regis1_model_last.pth + final_test/ + adapter_fusion_runtime_report.json
  exp/scannet200/ucgra_v3_baseline_matched_full20_1gpu_k5_regis1_20260812_seed{20260812,5032529,20260813}_run1/
  exp/scannet200/ucgra_v3_hard_participation_matched_full20_1gpu_k5_regis1_20260812_seed2_run1/
代码（默认 OFF，不影响既有实验）：
  novel_adapter_v3u_fusion_trainer.py     +_ai_vlm_floor_gate（3 插入点，config-gated）
  novel_adapter_v3u_fusion_audit_trainer.py +_ps_ai_stages 门控（豁免支持）
  novel_adapter_v3u_geopurify_p0_trainer.py +raw_pred/ps_pred 记录字段
  备份：*.pre_v7_ai_vlm_floor_20260812
配置/启动：configs/...geopurify_v7{_heldout,_v7a_full20,_v7b_full20}_20260812.py
          scripts/run_geopurify_v7_{heldout,full20}_20260812.sh
GPU 协议：单卡 3/5/7、NUM_GPUS=1、matched seed 5032528、epochs=20、batch=12、val/test batch=1
服务器状态：GPU 3/5/7 空闲、无残留进程、全部输出持久化
```

## 9. 数字速查

```text
基线 strict V3U（seed 5032528）: 0.6768 / 0.3309 / 0.4037 / HM 0.4445
基线 seed 方差               : HM 0.4283 ~ 0.4445（±0.008），Novel 0.3125 ~ 0.3319
v7b matched seed（最强）     : 0.6794 / 0.3349 / 0.4074 / HM 0.4486（Δ 全正，ΔHM +0.0041）
v7a/v7b 同 seed ΔHM 均值     : +0.0040 / +0.0045（3/3 seed 为正；20260812 档 +0.0023 差 0.0007 未过线）
v6 同 seed ΔHM               : +0.0007 / +0.0002（中性）
冻结（0.08+豁免）            : AI-Novel 7,696,591（prec 51.78%）、hard 5,345,461（精确率 75.38%）
门控拦截                     : 训练全期 4,641 万次补全赋值（2000 batches）
```
