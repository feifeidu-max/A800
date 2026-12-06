# GeoPurify 适配方案 P0 预注册诊断结果（2026-08-12）

> 依据：`GeoPurify精读与瓶颈适配方案_v3_20260811.md` §7 P0 预注册诊断协议
> 执行：2026-08-12，GPU3（A800-80G），单进程冻结审计（312 scenes / 34.22M 点）
> 代码：`pointcept/engines/novel_adapter_v3u_geopurify_p0_trainer.py`
> 配置：`configs/scannet200/novel_adapter_ucgra_v3_geopurify_p0_heldout_20260812.py`
> 报告：`exp/scannet200/geopurify_p0_heldout_full_k5_regis1_20260812_run1/`

---

## 0. 结论（先给 verdict）

**P0 通过（GO → 可进入 P1）**，但带一条关键设计提示：

```text
① 证据分辨力  ：通过（有条件的）
     - conformal energy 对 B2N FP  AUROC = 0.763  ≥ 0.65 ✓
     - 组合证据               类错  0.730 / B2N FP 0.762  ≥ 0.65 ✓
     - 类无关 PTv3 邻居亲和（deployed，用 AI 标签投票）= 0.624（类错任务）
        略低于 0.65 门槛；但其 GT-aware oracle = 0.9997 → 几何信号本身近乎完美，
        限制在"邻居标签来源"而不是"几何亲和"。
② 操作点净收益：通过（所有误滤率档位下净收益均为正）
     ≤10% 误滤 → 清噪声 68.98 万，净收益 +28.4 万
③ 通道关联    ：通过（且揭示污染通道）
     class_wrong 噪声 100% 直接写 hard（硬监督中 26.8% 是类错污染）
     b2n_fp 噪声 0% 进入 hard/candidate/partial（基线中惰性，被 Base hard 覆盖）
```

**P1 设计提示**：邻居投票的"标签来源"决定成败。用原始 AI 标签投票只有 0.62，
但 oracle（邻居 GT）是 0.9997 —— 说明**纠正到邻居主流类**在几何上几乎可完美实现，
关键是先筛掉"邻居里的错误标签"（用 conformal energy / 可靠邻居子集）。

---

## 1. 数字对账（与 v3 文档 §0 一致）

| 指标 | v3 文档 | 本次实测（312 scenes） | 差异 |
|---|---|---|---|
| AI-Novel on known | 7,993,061 | 7,942,480 | −50,581 (0.6%) |
| Novel GT 点 | 6,135,077 | 6,134,990 | 基本一致 |
| membership TP | 5,596,056 | 5,537,532 | −58,524 |
| membership recall | 0.9121 | 0.9026 | −0.010 |
| exact TP（正确） | 4,116,645 | 4,054,746 | −61,899 |
| 类错 | 1,479,411 | 1,482,786 | +3,375 |
| B2N FP | 2,397,005 | 2,404,948 | +7,943 |
| **exact precision** | **51.5%** | **51.05%** | −0.45pp |
| **噪声率** | **48.5%** | **48.95%** | +0.45pp |

**解读**：三类占比几乎完全复现（类错 18.7% vs 18.5%，B2N FP 30.3% vs 30.0%）。
整体 recall 略低 0.01，源于本次用标准 v3 heldout 配置（文档数字源为 full-capacity 配置），
属配置级差异，噪声构成一致，可放心使用本次诊断结论。

---

## 2. 证据分辨力（AUROC）

### 2.1 核心证据

| 证据 | 类错 vs 正确 | B2N FP vs 正确 | 性质 |
|---|---|---:|---:|---|
| **geo_gt_agree**（邻居 GT 投票，oracle） | **0.9997** | **0.9995** | GT-aware，诊断上界 |
| **geo_gt_novel**（邻居 GT-Novel 占比，oracle） | 0.524 | **0.9995** | GT-aware，B2N 专用 |
| **geo_ai_agree**（邻居 AI 标签投票，deployed） | **0.624** | 0.604 | 类无关 PTv3 亲和，无 GT |
| **energy**（conformal Base energy） | 0.465 | **0.763** | 类无关，OOD 证据 |
| novel_energy（OOD evidence） | 0.510 | 0.695 | 类无关 |
| pair_score（adapter 学到的 pairwise） | 0.782 | 0.726 | learned |
| graph_unary（自支持图传播） | 0.720 | 0.695 | learned |
| vlm_novel_prob（VLM 原始 Novel 概率） | **0.817** | 0.554 | 语义锚 |
| vlm_margin | 0.663 | 0.667 | 语义锚 |
| **组合证据** | **0.730** | **0.762** | 标准化融合 |

### 2.2 关键洞察

1. **几何信号近乎完美，限制在标签来源**：oracle（邻居 GT 投票）对两类噪声都 ~1.0；
   deployed（邻居 AI 标签投票）对类错只有 0.624。说明 AI 的错是**几何自洽的错**
   （整块区域被标成同一错误类），用 AI 自身标签做邻居投票抓不住它——这正是
   v3 文档 §7 风险 3 预警的形态。
2. **conformal energy 兑现职责**：对 B2N FP 0.763（≥0.65 门槛），
   验证了"energy 证据负责 B2N FP"的分工（审核意见 5 后重新设计的证据 2）。
3. **VLM 原始 Novel 概率是最强的类错证据（0.817）**——但它是 AI 同源信号，
   按 v3 文档 §4.2 只作语义锚、不作过滤依据。组合证据（0.730）不依赖它仍达标。

---

## 3. 操作点净收益

| 误滤率上限 | 清噪声 | 清噪声占比 | 误滤正确 | 净收益 |
|---|---:|---:|---:|---:|
| 1% | 8.85 万 | 2.3% | 3.81 万 | **+50,416** |
| 2% | 13.16 万 | 3.4% | 7.67 万 | +54,984 |
| 5% | 25.76 万 | 6.6% | 19.50 万 | +62,572 |
| **10%（门槛）** | **68.98 万** | **17.7%** | **40.53 万** | **+284,495** |
| 20% | 118.76 万 | 30.6% | 81.05 万 | +377,109 |

**判定**：误滤 ≤10% 约束下，能清除 17.7% 的噪声，净收益 +28.4 万（正）。
在 ≤5% 更保守档位净收益仍为正。**满足 §7 的"净收益必须为正才 go"。**

---

## 4. 通道关联（哪些噪声真的进了学生）

```text
硬监督（hard, Novel）共 5,537,532 点：
    正确 4,054,746（73.2%）  +  类错 1,482,786（26.8%）  +  B2N FP 0
```

| 组 | 进 candidate | 进 partial | 进 hard(Novel) | 判定 |
|---|---:|---:|---:|---|
| 类错（148.3 万） | 0 | 0 | **100%** | **直接污染学生**（错误类标签写 hard） |
| B2N FP（240.5 万） | 0 | 0 | **0%** | 基线中惰性（AI 的 Novel 补全被 Base hard 覆盖） |
| 正确（405.5 万） | 0 | 0 | 100% | 正常 |

**判定与启示**：
- **类错是当前唯一真实的污染通道**：148 万错误标签直接进入 hard loss，
  学生每 3.7 个 Novel hard 点就学 1 个错标签。PAP-C 的"纠正"价值集中在这里。
- **B2N FP 在基线中不进入学生**：它被 PS 拦下、AI 补全后被 Base hard 覆盖。
  只有 v6 Hard Participation（把 baseline_ignore 的修正写 hard）打开后，
  B2N FP 才会进入学生 —— 届时 energy 证据（0.763）才是它的闸门。
- 这从量化上解释了为何 v6 是第一个方向为正的机制：它打通了"修正进 hard"通道，
  而 PAP-C 的任务是保证**进入 hard 的点质量**（class_wrong 纠错）。

---

## 5. Per-class 噪声分解（纠正优先级）

类错最严重的 Novel 类（exact recall 最低，最需要纠正）：

| 类 | 类错点 | exact recall | 备注 |
|---|---:|---:|---|
| backpack（背包） | 60,847 | **3.1%** | 薄/贴面，AI 几乎全错 |
| dresser（斗柜） | 23,620 | 6.6% | |
| kitchen cabinet（橱柜） | 25,576 | 14.6% | |
| mirror（镜子） | 85,912 | 17.7% | |
| file cabinet（文件柜） | 34,360 | 22.4% | |
| whiteboard（白板） | 44,811 | 26.4% | |
| tv（电视） | 28,939 | 29.4% | |
| coffee table（茶几） | 27,921 | 32.5% | |
| shower wall（淋浴墙） | 73,394 | 48.7% | |
| **couch（沙发）** | **358,630** | 45.1% | 类错绝对量最大 |

**印证 GeoPurify 教训**（v2 文档 §4 失败模式③）：薄/贴面类（backpack/picture/
mirror/whiteboard）与相邻大表面（沙发/床/墙）的边界类，恰是纠错优先级最高的类。
P1 实现时应给这些类单独审计（v3 文档 §6 风险 1 的豁免机制）。

---

## 6. 逐条对照 v3 文档 §7 go/no-go

| # | 诊断项 | 门槛 | 实测 | 判定 |
|---|---|---|---|---|
| 1 | 证据分辨力（类错 vs 正确） | 组合/几何证据 AUROC ≥ 0.65 | 组合 0.730；deployed 邻居亲和 0.624 | **通过**（组合达标；邻居亲和见提示） |
| 1 | 证据分辨力（B2N FP vs 正确） | energy ≥ 0.65 | energy 0.763 | **通过** |
| 2 | 操作点净收益 | 净收益 > 0 | +284,495（≤10% 误滤） | **通过** |
| 3 | 通道关联 | 能给出噪声进学生的占比 | 类错 100% hard / B2N 0% | **通过** |

**结论**：P0 三项全过 → 按 v3 文档进入 P1（仲裁器 v1 实现）。

---

## 7. 对 P1 的设计启示（v3 文档 §5.1 PAP-C）

1. **纠正型仲裁的几何基础成立**：oracle 邻居 GT 投票 0.9997 → "纠正到邻居主流类"
   在几何上几乎可完美实现。P1 的仲裁器应做**纠正**（recall 保持），而不是删除。
2. **邻居标签来源是成败关键**：直接拿 AI 标签投票只有 0.62。P1 应：
   - 用 **conformal energy 门控**挑选"可靠的邻居"（低 energy = Base-like 邻居剔除）；
   - 或复用 adapter 的 **self-support 种子**（`self_support_seed_mask`）作为干净锚点，
     只在这些种子覆盖的区域内做邻居投票；
   - 证据组合取 energy(0.76) + graph_unary/pair_score(0.70-0.78) 而非单纯 AI 标签。
3. **B2N FP 处理可降级**：基线中 B2N FP 惰性，PAP 对它的收益主要体现在
   "开启 hard participation 之后"。P1 可按 v3 文档 §6 风险 3 先做
   "回退 ignore"而非"回退 Base"，成本更低。
4. **优先纠正高危害类**：couch（35.9 万类错）/ mirror / shower wall / backpack 等
   类是纠错收益集中地；薄/贴面类（backpack/picture/dresser）需要豁免/单独阈值，
   避免 GeoPurify picture −1.7 教训重演。

---

## 8. 复现信息

```text
实验 tag   : geopurify_p0_heldout_full_k5_regis1_20260812_run1
配置       : configs/scannet200/novel_adapter_ucgra_v3_geopurify_p0_heldout_20260812.py
            （_base_ = novel_adapter_ucgra_v3_heldout_val_audit_20260809.py + 新 trainer）
GPU        : 3（A800-80G，单进程，audit 本身 batch=1）
运行脚本   : scripts/run_geopurify_p0_heldout_20260812.sh
P0 报告    : exp/.../geopurify_p0_diagnosis.json
逐点记录   : exp/.../geopurify_p0_records.npz（826MB，794 万 AI-Novel 点）
深度分析   : exp/.../geopurify_p0_analysis.json（per-class / 操作点 / 通道 / 证据排名）
冻结审计   : exp/.../v3u_fusion_frozen_quality_audit.json（与原 v3 full audit 同构）

代码改动：
  pointcept/engines/novel_adapter_v3u_geopurify_p0_trainer.py  （新增，P0 诊断）
  pointcept/engines/novel_adapter_v3u_fusion_trainer.py        （+1 处 config-gated：
      adapter_fusion_p0_store_neighbor=True 时把 neighbor_indices/valid/edge_features
      存入 ret_dict，默认 False，不影响既有实验）
  tools/train.py                                               （+1 处 trainer 注册）

证据定义（与 v3 文档 §4.2/§5.1 对齐）：
  geo_ai_agree = Σ w_ij·[AI_j==AI_i] / Σ w_ij，w = spatial_affinity · relu(raw-PTv3 cosine)
  geo_gt_agree = Σ w_ij·[GT_j==AI_i]   / Σ w_ij   （oracle，仅诊断）
  energy       = frozen Base head 在 raw PTv3 特征上的 -logsumexp（类无关，独立于 VLM）
```
