# GFS-VL UCGRA v4 TPG 实验交接文档（HANDOFF）

> 交接日期：2026-08-10
> 交接人：前任实验执行者 → 接手人
> 任务：UCGRA v4 可信扩散门控（Trusted Propagation Gate, TPG）—— 解决 v3 的 AI 阶段错误放大问题，最终目标：通过 full20 gate，跑出比 strict V3U baseline（0.6768/0.3309/0.4037/0.4445）更高的最终 HM。
> 前置锁定方案：`D:\Ai\a800\新方法\GFS_VL_UCGRA_V4_TRUSTED_PROPAGATION_GATE_SOLUTION_20260810.md`（必须先读）

---

## 0. 一句话交接

> v3 Adapter 在 pre-PS 有真实正收益（Novel +0.17pp），但 v3u 的 AI 阶段按 VLM 特征扩散 Adapter 按几何改的答案，把错误放大成 post-AI benefit/harm=0.578（门槛 1.2），full20 被卡。v4 在 AI 前加了一道"可信扩散门控"：证据够硬的修正才允许进 AI 扩散，不够硬的退回原始 VLM 答案。**代码已实现、smoke 已通过（不变量全守住）、全量 312-scene audit 正在跑**，接手人负责看结果 → 判断方向 → 必要时校准阈值 → 跑 full20。

---

## 1. 背景：为什么会有 v4（必读）

### 1.1 实验基线（不可重训、不可换）

```text
strict V3U baseline（ScanNet200 5-shot regis1）:
mIoU-B=0.6768  mIoU-N=0.3309  mIoU-A=0.4037  HM=0.4445
```

### 1.2 v3 失败机制（312-scene full frozen audit 实测）

| 环节 | 修对:修错 | 判定 |
|---|---:|---|
| Adapter pre-PS（flips 71,183） | 20,110/13,465 = **1.4935** | 正收益（差 1.5 门槛 0.0065） |
| PS 后（flips 66,090） | 2.785 | 正收益 |
| AI 后（flips 420,525） | 39,208/67,812 = **0.5782** | **严重负收益，卡死 full20** |

根因：AI 补全用**原始 VLM 点特征**判断"谁和谁像"，Adapter 按 **PTv3 几何**修正的答案在 VLM 特征空间里仍"像 Base"，AI 把错误类别扩散放大（71,183 → 420,525 点，约 6 倍）。v2g 只做 Novel top-2 内换类所以 AI 安全但无用；v3 启用了 Base→Novel promotion 所以 pre-PS 有效但 AI 反噬。

### 1.3 v3 的完整 frozen gate 结果（对照用）

| Gate | 要求 | v3 实测 | 判定 |
|---|---:|---:|---|
| hard target / checksum / count-1 | 0 | 0/0/0 | ✅ |
| raw Novel membership Δ | >0 | +0.17pp | ✅ |
| raw benefit/harm | ≥1.5 | 1.4935 | ❌ 差 0.0065 |
| **post-AI benefit/harm** | **≥1.2** | **0.5782** | ❌❌ 严重 |
| Base→Novel FP 增量 | ≤0.0015 | 0.0004 | ✅ |
| bridge partial mass | >0 | 229.4 | ✅ |
| adapter partial mass ratio | ≥0.05 | 0.108 | ✅ |

---

## 2. v4 TPG 方案要点（详细见锁定版 md）

机制：Adapter 修完答案后，在进入 PS/AI 前加门控——

```text
证据够硬（邻居同意、类可靠、修正置信、Base-OOD）→ 保留修正 → 允许 AI 扩散
证据不够硬 → delta 乘 0（adapted logits 与 original 逐位相等）→ AI 按原流程，等于退回"不用 adapter"
```

代码实现（已落地）：

```python
# pointcept/engines/novel_adapter_v3u_fusion_trainer.py::_attach_adapter_view
if bool(getattr(self.cfg, "adapter_fusion_trusted_gate_enable", False)):
    trusted_gate = self._compute_trusted_gate(
        original_logits, model_novel_delta, model_boundary_delta, output
    )
    model_novel_delta = model_novel_delta * trusted_gate[:, None].float()
    model_boundary_delta = model_boundary_delta * trusted_gate[:, None].float()
adapted_logits = original_logits + model_novel_delta + model_boundary_delta
```

门控条件（`_compute_trusted_gate`，全部用冻结模型输出，**不读 GT**）：

```python
trusted = (local_candidate_agreement >= tau_agree)          # KNN 邻居同意率
        & (self_support_reliability >= tau_reliab)          # 类可靠度
        & (pre_gate_margin >= tau_margin)                   # 修正后置信边际
        & (~is_base_to_novel | (base_pvalue <= tau_base))   # Base→Novel 点过 Base-OOD
trusted_gate = (~changed) | trusted                          # 没改的点永远放行
```

---

## 3. 已完成的实现（全部落地，勿覆盖）

### 3.1 远程代码（`/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp`）

| 文件 | 改动 |
|---|---|
| `pointcept/engines/novel_adapter_v3u_fusion_trainer.py` | ① `_attach_adapter_view` 中门控应用（默认关闭）② 新增 `_compute_trusted_gate` 方法 ③ `fusion_step_stats` 新增 `trusted_gate_points/accepted/rejected` 统计 |
| `configs/scannet200/novel_adapter_ucgra_v3_k5_regis1.py` | 尾部新增 5 个 `adapter_fusion_trusted_gate_*` 配置项（**默认 False**，v3 行为逐位不变） |
| `configs/scannet200/novel_adapter_ucgra_v3_heldout_val_audit_tpg_20260810.py` | **新** audit 配置：`trusted_gate_enable=True` + 固定保守阈值 |
| `tools/run_ucgra_v3_tpg_frozen_audit_20260810.sh` | **新** launcher：锁定 GPU 4,5,6,7、拒绝复用 tag、复用 v3 协议 |

### 3.2 门控固定阈值（smoke/full 阶段用，full audit 后需按 §6 校准）

```python
adapter_fusion_trusted_gate_agree   = 0.75   # 第一版太松（smoke 只拒绝 1.9%）
adapter_fusion_trusted_gate_reliab  = 0.00   # 放开
adapter_fusion_trusted_gate_margin  = 0.00   # 放开
adapter_fusion_trusted_gate_base_pvalue = 0.10
```

### 3.3 使用的 checkpoint（已固定）

```text
Adapter: exp/scannet200/ucgra_v3_rcssa_support_full_k5_regis1_20260809_run1/novel_class_adapter_ucgra_v3_last.pth
PTv3 geometry: /duqifei/duqifei/fewshot/exp/scannet200/ptv3_bk/model/model_best.pth
```

### 3.4 本地方案文档

```text
D:\Ai\a800\新方法\GFS_VL_UCGRA_V4_TRUSTED_PROPAGATION_GATE_SOLUTION_20260810.md
D:\Ai\a800\新方法\GFS_VL_UCGRA_V3_RISK_CALIBRATED_SELF_SUPPORT_SOLUTION_20260809.md  （v3 前情）
```

---

## 4. smoke 验证结果（已完成，32 scenes）

```text
tag: ucgra_v3_tpg_val_frozen_smoke_k5_regis1_20260810_run1
```

| 检查项 | 结果 |
|---|---|
| hard target changes | 0 ✅ |
| hard checksum delta | 0 ✅ |
| candidate count-1 violations | 0 ✅ |
| 门控统计 | 检查 2,723 修正点 → 放行 2,670 / **退回 53**（退回点 flips 确实减少，数据流正确） |
| pre-PS benefit/harm | 4.66（vs v3 4.65，门控后略升） |
| AI benefit/harm | 6.77（smoke 子集本身 AI 为正，无法暴露 full 的 AI 亏损） |

**smoke 结论**：实现正确、不变量守住、数据流正确。但 **32 场景子集看不到门控对 AI 阶段的修复效果**（子集 AI 本就是正的），必须看全量结果。

---

## 5. 当前进行中：全量 312-scene audit（接手人第一件事）

### 5.1 运行中的任务

```text
tag: ucgra_v3_tpg_val_frozen_full_k5_regis1_20260810_run1
mode: ucgra_v3_tpg_frozen_audit, audit_max_batches=-1, CUDA_VISIBLE_DEVICES=4,5,6,7
launcher_pid: 2038910, train pid: 2038914（2026-08-10 02:47 启动）
状态：running，四卡均有活动（4: ~6.3GB/47%, 5: ~9.6GB/48%, 6: ~4GB/56%, 7: ~4.2GB/51%）
```

### 5.2 监控命令（只读，不得重复启动同 tag）

```powershell
# 查看 done 状态（0=成功，2=失败）
ssh a800 "cat /duqifei/duqifei/fewshot/logs/ucgra_v3_tpg_val_frozen_full_k5_regis1_20260810_run1/done_*.status"

# 查看日志尾部
ssh a800 "tail -n 40 /duqifei/duqifei/fewshot/logs/ucgra_v3_tpg_val_frozen_full_k5_regis1_20260810_run1/ucgra_v3_tpg_val_frozen_full_k5_regis1_20260810_run1.audit.out"

# 查看 GPU（只允许 4,5,6,7）
ssh a800 "nvidia-smi -i 4,5,6,7 --query-gpu=index,memory.used,utilization.gpu --format=csv"

# 确认进程
ssh a800 "ps -ef | grep ucgra_v3_tpg_val_frozen_full | grep -v grep"
```

### 5.3 结果产出路径

```text
报告: exp/scannet200/ucgra_v3_tpg_val_frozen_full_k5_regis1_20260810_run1/v3u_fusion_frozen_quality_audit.json
摘要: logs/ucgra_v3_tpg_val_frozen_full_k5_regis1_20260810_run1/summary_*.txt
```

### 5.4 看结果的判断清单（接手人必做）

拉取 JSON 后对比 **v3 full capacity 结果**（对照文件：`exp/scannet200/ucgra_v3_rcssa_val_frozen_full_capacity_k5_regis1_20260809_run1/v3u_fusion_frozen_quality_audit.json`），重点看：

| 指标 | v3 full 实测 | TPG full 应看 |
|---|---:|---:|
| `trusted_gate_points` / `accepted` / `rejected` | - | 拒绝率是否显著（>5%？） |
| raw pre-PS benefit/harm | 1.4935 | 是否仍 ≥1.0（门控会牺牲一部分） |
| **AI 后 benefit/harm** | **0.5782** | **是否明显上升（目标 ≥1.2）** |
| AI 后 Novel membership Δ | **-0.45pp** | **是否转正或接近 0** |
| hard target / checksum | 0/0 | 必须仍为 0/0 |
| bridge partial mass | 229.4 | 是否仍 >0 |

---

## 6. 决策树（基于 full audit 结果）

### 情况 A：AI benefit/harm ≥ 1.2 且 AI 后 membership Δ 转正
→ 门控方向正确、强度足够。**直接进入 §7 full20 门槛复检**，全部通过后启动 matched full20。

### 情况 B：AI benefit/harm 明显上升但 <1.2，pre-PS 增益损失不大
→ 方向正确、强度不够。**收紧门控**（任选其一或组合）：
- `agree` 0.75 → 0.85 / 0.90（邻居一致性是最高杠杆证据）；
- 打开 `reliab`（如 0.3）或 `margin`（如 0.02）；
- 用 §6.1 的 support 校准方法选阈值，而不是盲试。
→ 用新 tag 重跑 full audit。

### 情况 C：AI benefit/harm 几乎没变化（门控拒绝率仍很低）
→ 说明当前证据组合区分不了对错，或 AI 的 harm 点根本不满足"被门控检查"（比如 harm 来自 AI 自己生成的扩散，而非 Adapter 修正点）。**先做诊断**：
- 检查 `trusted_gate_rejected_points` 分布（是否集中在某些类/场景）；
- 分析 AI 阶段 harm 点是否都是"Adapter 修正点"（若是 AI 自行扩散的 harm，门控查不到它——需要另想办法，见 §8 备选方向）。

### 情况 D：AI benefit/harm 无改善且 pre-PS 增益被大量吃掉
→ 门控拒绝的大多是正确修正。**放宽门控**（agree 降到 0.6 或关掉某个子条件）或回到 v3 结论。不要硬跑 full20。

### 6.1 阈值校准方法（正式做法，勿用 val GT）

在 support 上 leave-one-shot/region-out 校准（与 promotion threshold 同协议）：
1. 留出一个 shot/region，用其余 region 拟合，在留出的 region 上统计不同阈值下"通过门控的修正点"的 benefit/harm；
2. 选择满足 `benefit/harm ≥ 1.5`（保守目标 2.0）且放行覆盖最大的阈值组合；
3. 找不到安全阈值 → `trusted_gate` 全 False（= 门控全关），记为方法失败，**不允许放宽约束掩盖**。

---

## 7. full20 启动条件（只允许全部通过后启动一次）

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

启动命令（在 TPG full audit 全部通过后）：

```powershell
$tag = "ucgra_v3_tpg_matched_full20_k5_regis1_20260810_run1"
ssh a800 "cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp && TAG=$tag CUDA_DEVICES=4,5,6,7 NUM_GPUS=4 EPOCHS=20 ADAPTER_CHECKPOINT=<TPG full audit 用的 adapter> ALLOW_FULL20_AFTER_FROZEN_GATE=1 bash tools/run_ucgra_v3_full20_20260809.sh"
```

> 注意：目前 `tools/run_ucgra_v3_full20_20260809.sh` 引用的是 v3 配置（gate 默认关）。**启动 full20 前需要确认 full20 配置也打开了 `adapter_fusion_trusted_gate_enable=True`**（新建 full20 配置或确认脚本传入），否则 full20 跑的是 v3 行为。这是接手人必须检查的点。

最终对比表（填表目标）：

```text
strict V3U baseline: 0.6768 / 0.3309 / 0.4037 / HM 0.4445
TPG full20:          mIoU-B=?, mIoU-N=?, mIoU-A=?, HM=?
接受标准: ΔmIoU-B >= -0.002 且 (ΔmIoU-N >= +0.003 或 ΔHM >= +0.003)
```

---

## 8. 备选方向（若门控本身无效，勿继续加码）

如果情况 C/D 出现，说明问题不在"是否扩散"，而在 **AI 用 VLM 特征扩散的本质**。备选方向（都需先写方案 md 再实现）：

1. **AI 输入隔离**：Adapter 修正点不进 AI 的 scene prototype 池（AI 补全时不用修正点做锚点），只保留 pre-PS 的 Novel mask 影响；
2. **AI 后置校验**：AI 补全的区域再用 PTv3 几何证据二次校验，不一致的撤销；
3. **promotion 收紧 + 保留 Novel 内换类**：回退 Base→Novel 的激进程度，只保留 v2g 已证明安全的 Novel top-2 内修正（牺牲 membership 增益换 AI 安全）。

---

## 9. 协议红线（全程必须遵守）

1. **只用物理 GPU 4,5,6,7**，禁止 GPU 0-3，禁止动其他用户进程（GPU5 上有其他用户 ~5.5GB 进程，勿碰）；
2. **不重训 baseline**，不换 support seed / split / batch size / 评估脚本后比较；
3. **不把 `-1` 当背景负样本**；
4. **门控/阈值不使用 val GT、origin_segment、PS/AI 输出、adapted 训练历史**；
5. **不修改 PS/AI 内部逻辑**（v3u 的 PS/AI 特征空间和阈值不变）；
6. **hard target / hard checksum / count-1 不变量必须为 0**；
7. **每个新实验用新 tag**，不覆盖既有结果（v2g/v3 的负结果保留作 provenance）；
8. **每次改代码后 py_compile + 新 tag smoke**，smoke 通过才跑 full；
9. 长任务用 `wait_remote_experiment.py` 或小时级等待，禁止短轮询刷屏、禁止同 tag 重复启动；
10. 结论口径：frozen 伪标签指标 ≠ 最终分割 mIoU；只有 matched full20 的 final_test 才算最终结果。

---

## 10. 关键路径速查

```text
远程仓库: /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp
日志根:   /duqifei/duqifei/fewshot/logs/
本地文档: D:\Ai\a800\新方法\

v3 full 对照报告（gate OFF）:
exp/scannet200/ucgra_v3_rcssa_val_frozen_full_capacity_k5_regis1_20260809_run1/v3u_fusion_frozen_quality_audit.json

TPG full（进行中）:
exp/scannet200/ucgra_v3_tpg_val_frozen_full_k5_regis1_20260810_run1/v3u_fusion_frozen_quality_audit.json

TPG smoke（已完成）:
exp/scannet200/ucgra_v3_tpg_val_frozen_smoke_k5_regis1_20260810_run1/v3u_fusion_frozen_quality_audit.json

关键脚本:
tools/run_ucgra_v3_tpg_frozen_audit_20260810.sh   （TPG audit）
tools/run_ucgra_v3_frozen_audit_20260809.sh       （v3 audit 原始）
tools/run_ucgra_v3_full20_20260809.sh             （full20，需确认 TPG 开关）

关键配置:
configs/scannet200/novel_adapter_ucgra_v3_heldout_val_audit_tpg_20260810.py
configs/scannet200/novel_adapter_ucgra_v3_k5_regis1.py
```

## 11. 接手人第一天行动清单

- [ ] 确认 `ucgra_v3_tpg_val_frozen_full_k5_regis1_20260810_run1` 完成（done=0），拉取 audit JSON；
- [ ] 按 §5.4 清单对比 v3 full 结果，判断属于情况 A/B/C/D；
- [ ] 把判断结果和数字记入新的实验记录 md（放在 `D:\Ai\a800\新方法\`，命名带日期）；
- [ ] 情况 A → 检查 full20 配置的 TPG 开关 → 启动 matched full20；
- [ ] 情况 B → 按 §6.1 做 support 校准阈值 → 新 tag 重跑 full audit；
- [ ] 情况 C/D → 写诊断 md → 选 §8 备选方向，先锁定方案再实现。
