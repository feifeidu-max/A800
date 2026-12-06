# GeoPurify 精读报告与瓶颈适配方案（v3 修订版，回应外部审核）

> 报告日期：2026-08-11（v3）
> 前置版本：v1（初版）、v2（自审修订）；本版按外部审核意见逐条修正
> 精读论文：GeoPurify: A Data-Efficient Geometric Distillation Framework for Open-Vocabulary 3D Segmentation（ICLR 2026，arXiv:2510.02186）

---

## 0. 审核意见逐条回应与修订记录

| # | 审核意见 | 严重度 | 本版处理 |
|---|---|---|---|
| 1 | 核心噪声量级算错：5,596,056 是 membership TP，不是"所有被判 Novel 的点"；正确口径为 exact precision 51.5%、噪声率 48.5% | 严重 | **§4 全部重写**，互斥计数对账（见下） |
| 2 | "每 3 点 1 错""33%""打五折 49.3%"无效推断（recall 补集 ≠ 预测错误率；exact recall 与学生 mIoU 不可比） | 严重 | 全部删除，不再使用任何此类推断 |
| 3 | "第一瓶颈"与项目结论冲突（项目：修正到不了学生，通道 0.1%） | 中 | **§6.0 方案定位重写**：PAP 与 Hard Participation 配套，净化"即将进入学生监督的点"，不再声称是"教师侧百万点改造" |
| 4 | 路线 A（标签过滤）不是 GeoPurify；GeoPurify 的 +4.9 不能作为 A 的预期 | 高 | **§5.4 路线重排**：主推路线 C（净化+纠正），A 降为辅助且明确其与 recall 门槛矛盾 |
| 5 | 三视角投票不独立（A 与 AI 同源、B/C 同源自共享空间）；learned scorer 比 raw PTv3 affinity 掉 0.16 AUC | 高 | **§6.2 证据重设计**：主证据改为类无关 PTv3 原始几何亲和 + conformal energy；明确不再用 learned 共享空间分数做过滤 |
| 6 | 路线 A 与验收门槛矛盾：删类错点 → membership recall 必降，P5 却要求不降 | 严重 | **§6.1 验收门槛重写**：目标改为"纠正类错保 recall + 清 B2N FP 提 precision"，纠正型设计而非删除型 |
| 7 | P0 要读 GT 与"不读 GT"红线冲突 | 中 | **§8 P0 预注册协议**：明确诊断可用 GT 评估（与 frozen audit 同性质），阈值选择只用 support/held-out；补充操作点净收益要求 |
| 8 | 风险表误滤量级低估约 5 倍（正确点总数 411.7 万） | 中 | **§7 修正**：误滤基数 = 4,116,645，10% 误滤 ≈ 41.2 万点 |

### 数字对账（v3 采用，全部来自 v3 full audit JSON 实测）

```text
Novel GT 点: 6,135,077      Base GT 点: 21,503,784
AI 阶段（original_ai）:
  membership TP（Novel GT 中被判 Novel）: 5,596,056   → recall 0.9121
  其中 exact TP（类正确）: 4,116,645                  → exact recall 0.6710
  类错（TP 但类不对）: 1,479,411
  B2N FP（Base GT 中被判 Novel）: 2,397,005           → FP rate 0.1115
  known 上被判 Novel 总点数: 7,993,061
  → exact precision = 4,116,645 / 7,993,061 = 51.5%
  → 噪声率 = 48.5%（类错 18.5% + B2N FP 30.0%）
```

**关键纠正**：v1/v2 把 membership TP（5,596,056）误当"所有被判 Novel 的点"，漏算了 B2N FP 部分，噪声率被低估为 33%；实际被判 Novel 的点里**近一半是错的（48.5%）**——瓶颈比原先认为的更严重，但净化难度也更高（B2N FP 占 30%，几何上可能自洽）。

---

## 1. 论文信息卡

```mermaid
flowchart TD
    A1["2D VLM：语义丰富<br/>无 3D 几何概念"] --> P["投影到 3D 后<br/>语义丰富但几何不一致<br/>→ 噪声/碎片化"]
    A2["3D 几何模型：结构可靠<br/>无开放词表语义"] --> P
    P --> B1["阶段1（训练）几何对比蒸馏<br/>从 3D SSL teacher 学点间亲和性<br/>（20 场景，~1.5% 数据，无语义标签）"]
    P --> B2["阶段2（推理）几何引导池化<br/>F(t+1)=A·F(t) 迭代 T=18<br/>净化噪声特征"]
    B1 --> B2
    B2 --> R["ScanNetV2: 50.2 → 55.1 mIoU (+4.9)"]
```

**要点**：净化对象是**连续特征**（净化后仍要分类），因此有**纠正能力**——这是它与"标签过滤"的本质区别（审核意见 4）。

## 2. 原文核心方法（保留 v2 已核实内容，浓缩）

### 2.1 阶段 1：几何对比蒸馏

```mermaid
flowchart LR
    IN["输入 518 维/点<br/>= 512 维 VLM 语义 + 6 维几何(RGB+法线)"] --> S["学生 Affinity Predictor<br/>稀疏 3D CNN → 128 维几何嵌入"]
    T["冻结 teacher：Sonata<br/>（PTv3 架构，自监督）"] -.->|"InfoNCE 蒸馏亲和性"| S
    S --> O["学到的：'哪些点在几何上同属一个面/物体'"]
```

- 正样本 = 全场景特征最相似点；负样本 = 48 macro（全局）+ 16 micro（空间邻居中特征最不像，**对边界区分关键**，去掉掉 1.6 mIoU）
- 学关系结构而非复制特征（对比损失而非 L2 回归）
- 20→50 场景性能平台期 → 瓶颈在 VLM 语义质量，不在几何数据量

### 2.2 阶段 2：几何引导池化（推理）

```mermaid
flowchart LR
    E["几何嵌入 g_i"] --> AF["亲和矩阵<br/>A_ij = exp(α·sim(g_i,g_j))/Σ...<br/>KNN=96, α=0.05"]
    F0["噪声语义特征 F(0)"] --> IT["F(t+1)=A·F(t)<br/>T=18 步"]
    AF --> IT
    IT --> FP["净化特征 F'（语义+几何一致）<br/>之后才做分类"]
```

**本质**：几何感知的图滤波——高亲和邻居特征互相平均去噪；T=1 不足（52.3）、T=18 最优（55.1）、T=36 过平滑。

### 2.3 硬数字与局限（与 arXiv 原文核对无误）

| 项目 | 值 | 备注 |
|---|---|---|
| 净化增益 | 50.2 → 55.1 mIoU（+4.9） | 同一 VLM/数据，只差净化 |
| 超参 | T=18, α=0.05, K=96, τ=0.07, 4096 锚点, 64 负样本, 50 epochs | 正文 lr=1e-3 与附录表 1e-4 矛盾，以代码为准 |
| 失败模式 | 过平滑；薄/贴面类受损（picture −1.7）；继承 2D 语义错误无法纠正 | 对我们：净化是"修正器"不是"换脑" |
| teacher 差异 | Sonata 是**自监督** PTv3（无类别偏置） | 我们只有 Base-pretrained（有监督）PTv3，有 Base 偏置 |

---

## 3. 瓶颈量化（v3 正确口径，替代 v1/v2 全部错误数字）

```mermaid
flowchart TD
    AI["AI 补全输出（known 上被判 Novel）<br/>7,993,061 点"] --> A["正确 4,116,645<br/>51.5%"]
    AI --> B["类错 1,479,411<br/>18.5%<br/>（Novel GT 点，类不对）"]
    AI --> C["B2N FP 2,397,005<br/>30.0%<br/>（Base GT 点被判 Novel）"]
    B --> N["噪声合计 3,876,416<br/>48.5%"]
    C --> N
```

**精确语义**（避免再犯口径错误）：
- 5,596,056 = **Novel GT 中被判 Novel 的点数**（membership TP），不是"所有被判 Novel 的点"；
- 67.1% = **exact recall**（正确 Novel 点 / 全部 Novel GT），不是预测集内的占比；
- 73.6% = 4,116,645/5,596,056（Novel 预测内部的 exact 比例）；
- **51.5% = exact precision**（正确 / 全部 Novel 预测含 B2N FP），噪声率 48.5%。

**噪声构成**：类错 18.5%（AI 新产生，纠正可挽回）+ B2N FP 30.0%（raw 阶段已有 11.15% FP rate，AI 继承且放大，回退可清除）。

## 4. 文献匹配（修正版）

### 4.1 与 GeoPurify 的匹配判断（诚实版）

```mermaid
flowchart TD
    GP["GeoPurify 机制：<br/>净化连续特征（可纠正）"] --> Q{"我们抄哪个？"}
    Q -->|"路线 C：净化证据后重新仲裁/补全<br/>（保留纠正能力）"| C["是 GeoPurify 适配 ✓<br/>但需解决 teacher 差异 + 仲裁设计"]
    Q -->|"路线 A：离散标签过滤<br/>（只能删不能纠）"| A["不是 GeoPurify<br/>是伪标签去噪<br/>+4.9 不能作为其预期依据 ✗"]
    Q -->|"路线 B：AI 前净化 VLM 特征<br/>（改 AI 输入）"| B["最贴近原文<br/>但违反'不动 PS/AI'不变量<br/>需重开协议讨论"]
```

**结论（采纳审核意见）**：主推 **路线 C**；A 仅作为 C 的前置诊断辅助（"如果连删除都不值得做，纠正更无从谈起"），其收益预期**不得引用 GeoPurify 的 +4.9**。

### 4.2 证据独立性修正（采纳审核意见 5）

- 视角 A（VLM raw top-1）与 AI **同源**（AI 就是用 VLM 特征+prototype 补的），不构成独立证据；
- v3 learned 共享空间分数**不宜作过滤证据**：项目已有证据显示 learned scorer 在完整验证上比 raw PTv3 affinity 掉 0.16 AUC（D2 分析），可能重复 AI 的错误信号；
- **独立证据候选**（重新设计）：
  1. **类无关 PTv3 原始几何亲和**（不经过 VLM 对齐的 raw PTv3 特征邻居一致性）——独立于 VLM 语义；
  2. **conformal Base energy/p-value**（v3 已有，OOD 证据）——针对 B2N FP；
  3. VLM raw logits（仅作语义锚，不作过滤依据）。
- ST++ 的 checkpoint 稳定性未迁移，其"多源一致性"思想以"独立证据组合"形式保留，不声称三视角独立。

---

## 5. 方案设计（v3：PAP-C 纠正式净化）

### 5.0 定位修正（采纳审核意见 3）

```mermaid
flowchart LR
    AI["AI 输出"] --> PAP["PAP-C 净化（本方案）<br/>净化对象：<br/>即将进入候选构造的 AI Novel 点"]
    PAP --> RT["V3U/RCPL 候选路由"]
    RT --> HP["Hard Participation<br/>打通通道（解决 0.1% 问题）"]
    HP --> ST["学生训练"]
    PAP -.->|"配套：先保证入口干净<br/>再谈通道吞吐"| HP
```

**不再声称**"教师侧百万点改造是主要矛盾"；**明确**：通道吞吐（0.1%）是 HP 的职责，PAP-C 的职责是**保证进入通道/写 hard 的点质量**——两者在同一位置（候选构造处）先后工作。若 HP 未打开通道，PAP 单独无意义；若通道打开而入口脏，HP 会把噪声写进 hard——PAP 正是为后者兜底。

### 5.1 核心机制：纠正式仲裁（不是删除）

```mermaid
flowchart TD
    IN["AI 判为 Novel 的点 i（7,993,061 个 known 预测）"] --> EV["构造纠正证据（全部冻结、support 校准）"]
    EV --> E1["证据1：类无关 PTv3 几何亲和<br/>邻居主流标签投票（raw PTv3 特征）"]
    EV --> E2["证据2：conformal Base energy<br/>（B2N FP 的 OOD 检测）"]
    EV --> E3["证据3：VLM raw top-2（语义锚，<br/>仅限候选身份，不作过滤）"]
    E1 --> ARB["仲裁器（规则式 v1，<br/>support 校准阈值）"]
    E2 --> ARB
    E3 --> ARB
    ARB -->|"标签与几何邻居一致"| KEEP["保持 AI 标签"]
    ARB -->|"类错（邻居主流是另一 Novel 类<br/>且证据强）"| COR["纠正为邻居主流类<br/>→ recall 保持，precision 上升"]
    ARB -->|"B2N FP（energy 高，<br/>几何支持 Base）"| RB["回退 Base 判断<br/>→ 清除 FP"]
    ARB -->|"证据冲突/不足"| RI["回退 ignore<br/>（低权重，不写 hard）"]
```

**与验收门槛的一致性**：类错点被**纠正**（不是删除）→ Novel membership recall 保持；B2N FP 被**回退 Base** → precision 上升。删除型设计（路线 A）与 recall 门槛的矛盾被消除。

### 5.2 与 GeoPurify 机制的对位

| GeoPurify | PAP-C | 说明 |
|---|---|---|
| 亲和矩阵 A（几何嵌入） | PTv3 raw 几何特征 KNN 亲和 | 类无关、独立于 VLM |
| F(t+1)=A·F(t) 特征传播 | **邻居标签投票/仲裁证据聚合**（T=1，防过平滑） | 不传播特征（保 PS/AI 不变量），传播的是"证据" |
| 净化后重新分类 | 仲裁器重新分配（保持/纠正/回退） | 保留纠正能力 = GeoPurify 的灵魂 |
| 自监督 teacher | Base-pretrained PTv3（有偏置风险） | §7 风险 2，P0 验证偏置影响 |

### 5.3 验证流程（P0–P6，同 v2 结构，验收门槛重写）

```mermaid
flowchart TD
    P0["P0：预注册诊断（§8）<br/>support/held-out 上验证证据分辨力<br/>+ 操作点净收益"] -->|"go"| P1["P1：实现仲裁器 v1（规则式）<br/>新配置开关，默认 False"]
    P1 --> P2["P2：2-batch smoke<br/>不变量：hard/checksum/count-1 = 0"]
    P2 --> P3["P3：312-scene full audit<br/>按正确口径报告：<br/>exact precision 51.5% → ?<br/>噪声率 48.5% → ?<br/>类错纠正率 / B2N 回退率<br/>误滤正确率 ≤ 10%"]
    P3 --> G{"门槛：<br/>exact precision 显著上升<br/>exact recall 不下降<br/>误滤 ≤ 10%<br/>B2N FP 下降<br/>+ 原 11 项 full20 gate"}
    G -->|"通过"| P6["P6：matched full20<br/>接受：ΔB≥-0.002 且<br/>(ΔN≥+0.003 或 ΔHM≥+0.003)"]
    G -->|"失败"| R["复盘：证据分辨力？<br/>纠正率不足？<br/>→ 升级仲裁器（学习式）<br/>或路线 B（重开协议）"]
```

**验收门槛修正**（v3）：不再要求"净化后 membership/exact 不下降"作为模糊指标，改为：
1. **exact precision 显著上升**（目标 51.5% → ≥60%，对应噪声率降到 40% 以下）；
2. **exact recall 不下降**（纠正型设计的核心承诺）；
3. 误滤正确率 ≤ 10%（基数为 411.7 万，10% ≈ 41.2 万点——审核修正量级）；
4. B2N FP 率下降（energy 证据的职责）；
5. 原 11 项 full20 gate 全部保持。

---

## 6. 风险表（v3 修正）

| # | 风险 | 等级 | 缓解 |
|---|---|---|---|
| 1 | 误滤正确点（基数 **411.7 万**，10% ≈ 41.2 万，v2 低估约 5 倍） | 高 | P0 操作点净收益预检；τ 保守；薄/贴面类豁免（GeoPurify picture −1.7 教训） |
| 2 | Base-pretrained PTv3 有类别偏置（GeoPurify 用自监督规避） | 中 | 用类无关度量（亲和/邻居一致性）而非绝对匹配；P0 专门验证偏置影响；必要时用 NB-Mix 无标注部分微调 affinity（仿 20 场景） |
| 3 | B2N FP 几何自洽部分（整块 Base 区域被标 Novel）滤不掉 | 中 | 依赖 energy 证据（P0 验证其分辨力）；若仍不足，B2N 处理降级为"回退 ignore"而非"回退 Base" |
| 4 | 通道未打通时 PAP 单独无意义 | 中 | 与 Hard Participation 配套验证（先 HP 后 PAP，或同 run 分开关）；报告必须给出"净化点进入学生 loss 的占比" |
| 5 | 仲裁器规则式版本表达力不足 | 低 | 预留学习式升级路径（small scorer，support 训练） |
| 6 | 学生端吸收率仍是上界（HOP3D 教训） | 高 | 诚实定位：PAP 是必要不充分；若净化后 mIoU 仍不足，另立学生端课题 |

---

## 7. P0 预注册诊断协议（v3 新增，回应审核意见 7）

**性质**：与 frozen audit 同性质的**诊断**（允许用 known GT 评估证据质量），**不是**参数选择（阈值选择只允许用 support/held-out）。

```text
输入：冻结模型输出（PTv3 raw 特征、conformal energy、VLM logits、AI 标签）
样本：support（few-shot GT，用于校准） + held-out（独立场景，用于评估）
诊断内容（全部输出到报告）：
  1. 证据分辨力（对"类错 vs 正确"、"B2N FP vs 正确"分别）：
     - 类无关 PTv3 邻居亲和 AUROC
     - conformal energy AUROC
     - 组合证据 AUROC
  2. 操作点净收益（不只 AUROC）：
     - 在"误滤正确率 ≤ 10%"约束下，能滤掉/纠正多少噪声？
     - 净收益 = 清除噪声 - 误滤正确，必须为正才 go
  3. 通道关联：被判定为噪声的点中，实际进入学生 partial/hard loss 的占比
     （如果接近 0，PAP 与通道脱节，需重新定位）
go/no-go：以上 1+2+3 全部达标才进入 P1；任何一项不达标 → 停止或换证据。
```

---

## 8. 结论

1. **瓶颈真实且更严重**：AI Novel 预测的噪声率 48.5%（类错 18.5% + B2N FP 30.0%），v1/v2 低估为 33%；
2. **只有路线 C（纠正式净化）才是 GeoPurify 适配**，且必须用**类无关 PTv3 几何亲和 + conformal energy** 做证据（learned 共享空间分数不可用，已有 0.16 AUC 下降证据）；
3. **PAP 与 Hard Participation 是配套关系**（入口质量 + 通道吞吐），单独任何一方都不充分；
4. 立即行动：**只做 P0 预注册诊断**（support/held-out 上验证证据分辨力 + 操作点净收益 + 通道关联），不过关不实现 P1/P2。

## 9. 参考文献

1. Dou, W., Zhang, X., Bin, Y., Liu, J., Peng, B., Wang, G., Yang, Y., Shen, H.T. GeoPurify: A Data-Efficient Geometric Distillation Framework for Open-Vocabulary 3D Segmentation. ICLR 2026. arXiv:2510.02186
2. Yang, L., Zhuo, W., Qi, L., Shi, Y., Gao, Y. ST++: Make Self-training Work Better for Semi-supervised Semantic Segmentation. CVPR 2022. arXiv:2106.05095
3. An, Z. et al. Generalized Few-shot 3D Point Cloud Segmentation with Vision-Language Model (GFS-VL). CVPR 2025. arXiv:2503.16282
4. Wu, X. et al. Sonata: Self-supervised Learning of Reliable Point Representations. CVPR 2025.
