
## 1. 研究背景：原始 GFS-VL 与它的问题

> 本章逻辑：**发现问题**——GFS-VL 框架天生的三个病（脱节/自由度过大/上限锁死），这是后面所有方法的动机。

### 1.1 GFS-VL 流程

```mermaid
flowchart TD
    S1["Base 类预训练 PTv3"] --> S2["Novel-Base Mix<br/>（few-shot Novel 样本混入 Base 场景）"]
    S2 --> S3["冻结 3D VLM<br/>生成稠密逐点预测"]
    S3 --> S4["PS 伪标签选择<br/>（VLM 特征空间）"]
    S4 --> S5["AI 自适应补全<br/>（VLM 特征 + prototype 余弦）"]
    S5 --> S6["PTv3 学生微调"]
    S6 --> S7["测试：mIoU-B / mIoU-N / HM"]
```

**这段流程用大白话讲，就是一个"老师出题、批改、学生抄作业"的过程：**

1. **Base 类预训练 PTv3（学生先打地基）**：学生模型 PTv3 先在"常见类"（Base 类，比如墙、地板、门、窗这些数据集里大量存在的类）上训练一遍，把点云几何的基本功练好——它这时候已经是个"形状专家"，但还不会认新词。

2. **Novel-Base Mix（把新东西混进旧场景）**：新类（Novel 类，只给 5 个示例的"没见过"的类）样本太少，没法单独训练。所以把这几小块新类样本"拼"进旧场景里，制造出"旧场景 + 新物体"的混合场景——就像给老师出一套带陌生单词的阅读理解题。

3. **冻结 3D VLM（老师出场认词）**：一个知识面很广、认识很多类别名称的模型（VLM）给场景里**每个点**猜一个类别，输出"原始预测"。它叫"冻结"是因为它不参与训练、只会照自己的知识出答案——它的问题是：认识词，但不认识这个数据集的形状（对新类经常猜错）。

4. **PS 伪标签选择（批改：筛掉不可靠的答案）**：老师出的答案不能全信。PS 用几个示例样本提炼出"标准答案特征"（prototype），把老师的预测和它对比——太不像的就丢掉，只保留比较可靠的预测当"作业答案"。

5. **AI 自适应补全（批改：把空白处补上）**：场景里还有很多点老师没给答案（或者答案被 PS 丢了）。AI 就按"这个点长得像谁"（VLM 特征和标准答案特征的相似度）把这些空白点补上类别——但它用的是 VLM 的"语言感觉"来判断像不像，不看几何形状，所以补出来的答案里混了不少错的（这正是后面要解决的核心问题）。

6. **PTv3 学生微调（学生抄作业）**：学生拿到 PS/AI 加工后的"作业答案"（伪标签），在这个混合场景上继续训练，学会把新类的形状和语义对应起来。

7. **测试（期末考试）**：在没见过的场景上考试，分别报 Base 类、Novel 类、全部类的 mIoU，以及两者的调和平均 HM——HM 是最终的主指标，它同时要求"旧类不忘"和"新类会认"。

### 1.2 原始问题（为什么要做adapter）

1. **结构性脱节**：PTv3（形状专家）与 VLM（语义专家）只在末端相连（VLM 出离散标签 → PTv3 被动学），PTv3 的几何知识在伪标签生成阶段完全用不上；
2. **VLM 开放词表自由度过大**：Novel 类只给 5 个示例，VLM 对当前数据集的形状"睁眼瞎"——Novel exact recall 仅 54.8%，45% 的 Novel 点认错或漏掉；
3. **伪标签质量锁死学生上限**：上游错 → 下游必错。

### 1.3 关键概念：候选监督（partial label）

GFS-VL 改进的一个核心思路：老师拿不准时，不写死答案，而是给"可能是这几个类"的候选集合，学生几个都学着点（partial 监督），只有确定时才给单一 hard 标签。这个思路贯穿 V3U 与 Hard Participation。

---

## 2. 方法体系（三层改进）

> 本章逻辑：**提出方法**——针对 §1 的三个病，我们开了三副药：V3U（学生怎么学）、Adapter（教师怎么判）、Hard Participation（答案怎么送）。

### 2.1 V3U：优化"学生怎么学"

```mermaid
flowchart TD
    T1["GFS-VL 伪标签"] --> T2["RCPL 候选构造"]
    T2 --> T3["候选类别集合"]
    T3 --> T4{"候选是否可靠？"}
    T4 -->|"可靠"| T5["Hard 监督"]
    T4 -->|"不确定"| T6["Partial 监督（低权重）"]
    T5 --> T7["PTv3 微调"]
    T6 --> T7
```

要点：
- 保留 GFS-VL 教师流程，只改学生端接收方式；
- 静态 partial 软保留：被动态机制判成单一候选、但静态支持集"部分支持"的点，**不封杀、不硬写，降成低权重 partial**（weight 0.35）；
- 效果：ScanNet++ 最差 split HM 0.2908→0.3013，五 split 方差 0.0207→0.0125；ScanNet200 高于论文基线且更稳。

### 2.2 Adapter：优化"教师怎么判"

```mermaid
flowchart LR
    G1["冻结 PTv3 几何特征"] --> G2["rank-8 投影"]
    V1["冻结 VLM 点特征"] --> V2["rank-8 投影"]
    G2 --> G3["共享 64 维空间<br/>（few-shot 对齐）"]
    V2 --> G3
    G3 --> G4["几何与 Novel prototype 匹配"]
    G4 --> G6["adapter_delta_logits"]
    VLM["VLM original logits"] --> G7["adapted = original + α·delta<br/>（有界零和残差）"]
    G6 --> G7
    G7 --> G8["进入 PS / AI"]
```

要点：
- **跨模态对齐**：PTv3 逐点几何特征 ↔ VLM 语言对齐特征，用同一份 few-shot GT 池化的 prototype 对齐到共享空间（同类 cosine 0.99，对齐成功）；
- **LoRA-like 低秩约束**：rank=8，总参数 5,704~5,808，只允许小幅稳定修正；
- **不变量**：类别身份永远来自原始 VLM top-k，PTv3 只决定"是否修、修多少"；PS/AI 内部特征空间不动。

### 2.3 融合：Adapter 只改 PS 前 logits

```mermaid
flowchart LR
    M1["Novel-Base Mix"] --> M2["冻结 PTv3"]
    M1 --> M3["冻结 VLM"]
    M2 --> M4["Adapter"]
    M3 --> M4
    M4 --> M5["adapted logits"]
    M5 --> M6["原 PS（不动）"]
    M6 --> M7["原 AI（不动）"]
    M7 --> M8["V3U/RCPL 候选路由"]
    M8 --> M9["学生微调"]
```

### 2.4 Hard Participation：打通训练通道（当前最优）

```mermaid
flowchart LR
    M8["V3U/RCPL 候选路由"] --> HP["Hard Participation<br/>高置信修正直接写 hard 监督"]
    HP --> M9["学生微调"]
    M9 --> R["测试 HM"]
```

**动机**：教师侧改对了但学生收不到（通道 0.1%）——把高置信修正从 partial 窄通道"提升"为直接 hard。

### 2.5 当前最优结果

| 实验 | mIoU-B | mIoU-N | mIoU-A | HM | 说明 |
|---|---:|---:|---:|---:|---|
| strict V3U baseline | 0.6768 | 0.3309 | 0.4037 | **0.4445** | 不重训 |
| v3 fusion full20 | 0.6767 | 0.3310 | 0.4038 | 0.4445 | adapter 修正未送达 |
| **Hard Participation full20** | **0.6775** | **0.3316** | **0.4044** | **0.4452** | 首次四项一致为正 |

---

## 3. 瓶颈全景（三环节，全部有实测数据）

> 本章逻辑：**新发现**——第一轮药效不足（§3.0 转变逻辑），复盘出三个真实瓶颈，并做出“转向瓶颈①”的决策。

### 3.0 方法转变的逻辑：从 Adapter 到三瓶颈（为什么现在做 PAP-C）

**这条研究路径不是一开始就规划好的，而是被实验数据一步一步“逼”出来的：**

```mermaid
flowchart TD
    A["出发点：Adapter<br/>跨模态对齐<br/>（PTv3 几何 ↔ VLM 语言，<br/>few-shot 低秩修正）"] --> B["发现 1：修对的点太少<br/>净正确修正 21.6k<br/>vs 漏检 277 万（0.78%）"]
    A --> C["发现 2：修对了也送不到学生<br/>通道吞吐仅 0.1%<br/>最终 HM 只涨 +0.0007"]
    B --> D["复盘 GFS-VL 全链路<br/>重新定位瓶颈"]
    C --> D
    D --> E1["瓶颈① AI 噪声<br/>（最大：噪声率 48.5%<br/>adapter 完全没碰）"]
    D --> E2["瓶颈② 学生蒸馏损耗<br/>（伪标签→学生打对折<br/>SOTA HOP3D 已在做）"]
    D --> E3["瓶颈③ raw 漏检<br/>（adapter 所在位置<br/>量级小、作用有限）"]
    E1 --> F["转向瓶颈①<br/>参考 GeoPurify（ICLR 2026）<br/>设计 PAP-C 纠正式净化"]
    E2 -.->|"避开与 SOTA 正面重复"| F
    E3 -.->|"adapter 经验仍可复用<br/>（共享空间/KNN/energy）"| F
```

**转变的四个节点：**

**① 出发点：跨模态对齐。** 最初设计 Adapter 的初心是让 PTv3 的几何知识与 VLM 的语义判断“接通”——用 few-shot 样本在共享空间对齐两种模态，再做低秩残差修正。这一步本身成功了：同类 prototype 对齐 cosine 0.99，跨模态对齐是真实可学的。

**② 两个发现推翻假设。** 深入审计后发现两件事：一是 **Adapter 修对的点太少了**——净正确修正只有 21.6k，相对 raw 漏检的 277 万 Novel 点只覆盖 0.78%，即使全部生效也只是千分级修补；二是 **修对了也送不到学生**——训练通道吞吐只有 0.1%，最终 HM 只涨了 +0.0007（可视为零）。结论：不是 Adapter 没学会，而是它在整条链路上的作用位置和量级决定了它只能小修小补。

**③ 复盘 GFS-VL 全链路，定位三瓶颈。** 按数据把整条伪标签生产链拆开，得到三个独立瓶颈（详见 §3.1–3.3）：AI 噪声（入口脏）、学生蒸馏损耗（吸收差）、raw 漏检（源头不准）。

**④ 判断与转向。** 三个瓶颈的“归属”决定了我们的行动：

| 瓶颈 | 谁在做 | 我们的处境 | 结论 |
|---|---|---|---|
| ② 学生蒸馏损耗 | **HOP3D（当前 SOTA，ICME 2026）已在做**：梯度正交防遗忘 + 正交原型 + 熵正则，Novel +3.2pp | 正面做是与 SOTA 重复贡献 | **不做（另立远期课题需差异化）** |
| ③ raw 漏检 | **我们的 Adapter 在这里** | 量级小（21.6k vs 277 万），且修正会被 AI 覆盖/反噬 | **承认作用有限，经验复用** |
| ① AI 噪声 | **没人做**：HOP3D 不碰伪标签，我们此前也没碰 | 最大（噪声率 48.5%）、有现成资产（PTv3 几何、energy、KNN）、有文献先例（GeoPurify 净化 +4.9 mIoU） | **转向这里，设计 PAP-C** |

**一句话总结转变逻辑**：Adapter 证明了“跨模态对齐可学”（技术成立），但数据显示它作用在第三瓶颈且量级太小；学生端被 SOTA 占据；于是唯一没人做、量级最大、我们最有积累的战场就是 **AI 噪声净化**——这正是 PAP-C 方案要解决的问题（§5）。


### 3.1 教师侧输出质量：AI 补全的噪声（入口脏）

**正确口径**（v3 full audit，312 scenes，经外部审核修正）：

```mermaid
flowchart TD
    AI["AI 阶段被判为 Novel 的点（known 上）<br/>7,993,061"] --> A["类正确 4,116,645<br/>51.5%"]
    AI --> B["类错 1,479,411<br/>18.5%<br/>（Novel GT 点，类不对）"]
    AI --> C["Base→Novel 误判 2,397,005<br/>30.0%<br/>（Base GT 点被判 Novel）"]
```

- **exact precision = 51.5%，噪声率 = 48.5%**——AI 判的 Novel 里近一半是错的；
- 类错（18.5%）是 AI 新产生的，**纠正可挽回**；B2N FP（30.0%）在 raw 阶段就有（FP rate 11.15%），AI 继承并放大，**回退可清除**。

### 3.2 训练通道吞吐：修正到不了学生（通道窄）

```
教师侧 AI 后净正确修正 +21.6k
  → 约 10% 进入 candidate/partial
  → partial loss 占比约 3%
  → 学生实际只收到约 0.1%
  → 最终 mIoU 几乎不变
```

**这是项目此前确立的核心结论**："不是 teacher 不够好，而是修正到不了学生"。

### 3.3 学生吸收率：伪标签到学生打对折（吸收差）

HOP3D（ICME 2026，同为 GFS-VL 改进）证明：**学生端改造可带来 Novel +3.2pp**（它用梯度正交防 Base 遗忘 + 正交原型 + 熵正则，完全不碰伪标签）——学生端是上界最大的环节，但需要另立课题做差异化贡献。

### 3.4 三环节关系图

```mermaid
flowchart LR
    Q["教师侧质量<br/>AI 噪声 48.5%"] -->|"入口脏"| C["通道吞吐<br/>0.1%"] -->|"通道窄"| S["学生吸收<br/>~50%"] -->|"上界"| F["最终 mIoU-N/HM"]
    P["PAP-C 纠正式净化<br/>（本轮主线）"] -.-> Q
    HP["Hard Participation<br/>（已验证 +0.0007）"] -.-> C
    HO["HOP3D 式学生端<br/>（另立课题）"] -.-> S
```

**结论**：三个瓶颈是串联的——任何一环不解决，最终 HM 都上不去。当前策略：**先解决入口（PAP-C）+ 已部分解决通道（HP）**，学生端作为远期课题。

---

## 4. 文献适配：GeoPurify（ICLR 2026）精读

> 本章逻辑：**找方法依据**——为瓶颈①寻找对口文献，GeoPurify 证明“几何净化噪声输出”是可行且有 +4.9 mIoU 先例的战场。

### 4.1 为什么选它

GeoPurify 解决的问题与我们同构：**语义判断缺几何约束 → 输出噪声**。它用 3D 几何先验净化 VLM 噪声输出，消融证明**纯净化 = +4.9 mIoU**。

### 4.2 核心方法

```mermaid
flowchart TD
    subgraph "阶段1：几何对比蒸馏（训练，20 场景，无语义标签）"
        IN["518 维/点输入<br/>= VLM 语义 512 维 + 几何(RGB+法线) 6 维"] --> S["学生 Affinity Predictor<br/>稀疏 3D CNN → 128 维嵌入"]
        T["冻结 teacher：Sonata<br/>（自监督 PTv3）"] -.->|"InfoNCE 蒸馏<br/>正样本：最相似点<br/>负样本：48 macro + 16 micro"| S
    end
    subgraph "阶段2：几何引导池化（推理净化）"
        S --> A["亲和矩阵 A<br/>KNN=96, α=0.05"]
        F0["噪声语义特征"] --> IT["F(t+1)=A·F(t)<br/>T=18 步"]
        A --> IT
        IT --> FP["净化特征（再分类）"]
    end
```

**关键点**：
- 净化对象是**连续特征**（净化后仍分类）→ 有**纠正能力**；
- 学"点间几何亲和性"而非复制特征（InfoNCE 而非 L2 回归）；
- micro 负样本对边界关键（去掉掉 1.6 mIoU）；
- 20→50 场景平台期 → 瓶颈在 VLM 语义质量；
- 失败模式：过平滑（T 大）、薄/贴面类受损（picture −1.7）、继承语义错误不可纠。

### 4.3 关键数字（与 arXiv 原文核对）

| 项目 | 值 |
|---|---|
| 净化增益 | ScanNetV2 50.2→55.1（+4.9）；MP3D 37.5→40.2（+2.7） |
| 超参 | T=18, α=0.05, K=96, τ=0.07, 4096 锚点, 64 负样本/锚点, 50 epochs |
| 注意 | 正文 lr=1e-3 与附录表 1e-4 矛盾，复现以代码为准 |

---

## 5. 瓶颈适配方案：PAP-C 纠正式净化

> 本章逻辑：**提出新方法**——把 GeoPurify 机制适配到我们的场景（路线 C 而非 A/B），设计 PAP-C 纠正式仲裁器。

### 5.1 适配对照（诚实版：只有路线 C 才是 GeoPurify 适配）

| 路线 | 机制 | 是否是 GeoPurify | 采用 |
|---|---|---|---|
| A 标签过滤 | 离散层面删除噪声点 | ✗（只能删不能纠，且删类错点会降 membership recall） | 仅作 P0 辅助 |
| **C 净化+纠正** | 净化证据后**重新仲裁**（保持/纠正/回退） | ✓（保留纠正能力） | **主推** |
| B AI 前净化特征 | 最贴近原文 | ✓ | 违反"不动 PS/AI"不变量，暂不采用 |

### 5.2 PAP-C 设计

```mermaid
flowchart TD
    IN["AI 判为 Novel 的点 i"] --> EV["纠正证据（全部冻结、support 校准）"]
    EV --> E1["证据1：类无关 PTv3 原始几何亲和<br/>邻居主流标签投票<br/>（独立于 VLM，<br/>不用 learned 共享空间分数）"]
    EV --> E2["证据2：conformal Base energy<br/>（OOD 检测，针对 B2N FP）"]
    EV --> E3["证据3：VLM raw top-2<br/>（仅作语义锚）"]
    E1 --> ARB["仲裁器（规则式 v1）"]
    E2 --> ARB
    E3 --> ARB
    ARB -->|"与几何邻居一致"| KEEP["保持 AI 标签"]
    ARB -->|"类错且证据强"| COR["纠正为邻居主流类<br/>→ recall 保持、precision 升"]
    ARB -->|"energy 高（B2N FP）"| RB["回退 Base 判断<br/>→ 清除 FP"]
    ARB -->|"证据冲突"| RI["回退 ignore（低权重）"]
```

**验收门槛**（与审核修正一致）：
1. exact precision 51.5% → 目标 ≥60%（噪声率 48.5% → ≤40%）；
2. **exact recall 不下降**（纠正型设计的核心承诺）；
3. 误滤正确率 ≤10%（基数 411.7 万，≈41.2 万点）；
4. B2N FP 率下降；
5. 原 11 项 full20 gate 全部保持。

### 5.3 与 Hard Participation 的配套

```mermaid
flowchart LR
    AI["AI 输出"] --> PAP["PAP-C 净化<br/>（入口质检）"]
    PAP --> RT["候选路由"]
    RT --> HP["Hard Participation<br/>（通道吞吐）"]
    HP --> ST["学生"]
```

分工：**HP 解决"送不送得进去"（0.1%），PAP-C 解决"送进去的是不是干净的"（48.5% 噪声）**——HP 已跑通（+0.0007），PAP-C 是它打开通道后的必然配套。

### 5.4 验证流程

```mermaid
flowchart TD
    P0["P0 预注册诊断（下一步）<br/>support/held-out 上验证：<br/>① 证据分辨力 AUROC<br/>② 操作点净收益（误滤≤10% 下滤掉多少）<br/>③ 噪声点进学生 loss 的占比"] -->|"三项全过"| P1["P1 实现仲裁器 v1（规则式）"]
    P1 --> P2["P2 smoke（不变量检查）"]
    P2 --> P3["P3 312-scene full audit<br/>（正确口径报告）"]
    P3 -->|"门槛全过"| P6["P6 matched full20<br/>接受：ΔB≥-0.002 且<br/>(ΔN≥+0.003 或 ΔHM≥+0.003)"]
    P3 -->|"失败"| R["复盘：换证据 / 升级学习式仲裁器"]
```

---

## 6. 总体路线图

> 本章逻辑：**怎么实施**——近期（P0 诊断 + HP 复验）→ 中期（PAP-C + full20）→ 远期（学生端 + 多 seed）。

```mermaid
flowchart LR
    subgraph "近期（本周）"
        A1["P0 预注册诊断<br/>（support/held-out，纯离线）"]
        A2["Hard Participation 复验<br/>（多 seed，HM≥0.4450）"]
    end
    subgraph "中期（2-3 周）"
        B1["PAP-C 实现 + smoke + full audit"]
        B2["与 HP 配套验证<br/>（净化点进入 loss 占比）"]
        B3["matched full20"]
    end
    subgraph "远期"
        C1["学生端课题（HOP3D 差异化）<br/>+ regis2-5 多 seed 扩展"]
        C2["论文：伪标签净化贡献<br/>+ 口径正确的消融"]
    end
    A1 --> B1
    A2 --> B2
    B3 --> C1
    B1 --> B3
    C1 --> C2
```

### 关键行动清单

- [ ] **P0 诊断**：类无关 PTv3 亲和 + conformal energy 对"类错 vs 正确"、"B2N FP vs 正确"的 AUROC；操作点净收益；通道关联（只读，不改代码）
- [ ] P1 实现：PAP-C 仲裁器 v1（规则式，新配置默认 False）
- [ ] P2-P3 验证：smoke → full audit（正确口径报告）
- [ ] P6 full20：与 strict baseline 对比，接受标准固定
- [ ] 全过程中：只用 GPU 4,5,6,7；不重训 baseline；不变量（hard/checksum/count-1）=0；新 tag 不覆盖旧结果；阈值只用 support 校准

---

## 7. 附录

### 7.1 关键数字速查

| 指标 | 数值 | 口径 |
|---|---|---|
| AI 阶段被判 Novel 点数（known） | 7,993,061 | 预测集 |
| exact precision | 51.5% | 正确/预测集 |
| 噪声率 | 48.5%（类错 18.5% + B2N FP 30.0%） | 预测集 |
| membership recall / exact recall | 91.2% / 67.1% | Novel GT 为分母 |
| 教师侧净正确修正 | +21.6k | AI 后 benefit−harm |
| 学生收到占比 | 0.1% | 通道吞吐 |
| 当前最优 HM | 0.4452（B 0.6775 / N 0.3316 / A 0.4044） | Hard Participation full20 |

### 7.2 文件索引

| 文件 | 内容 |
|---|---|
| `GFS_VL_WORK_SUMMARY_FLOWCHART_20260810.md` | 方法体系流程图版 |
| `文献精读报告/GeoPurify精读与瓶颈适配方案_v3_20260811.md` | GeoPurify 精读 + PAP-C 方案（v3，含审核修正） |
| `文献精读报告/GeoPurify精读与瓶颈适配方案_v2_20260811.md` | 上一版（自审修订） |
| `GFS_VL_PAP_SOLUTION_LITERATURE_20260811.md` | 文献调研初稿 |
| `GFS_VL_UCGRA_V4_TRUSTED_PROPAGATION_GATE_SOLUTION_20260810.md` | v4 TPG 门控方案 |
| `GFS_VL_UCGRA_V4_TPG_HANDOFF_20260810.md` | 交接文档 |
| `GFS_VL_UCGRA_V3_RISK_CALIBRATED_SELF_SUPPORT_SOLUTION_20260809.md` | v3 RCSSA 方案 |

### 7.3 参考文献

1. An, Z. et al. Generalized Few-shot 3D Point Cloud Segmentation with Vision-Language Model (GFS-VL). CVPR 2025. arXiv:2503.16282
2. Dou, W., Zhang, X., Bin, Y., Liu, J., Peng, B., Wang, G., Yang, Y., Shen, H.T. GeoPurify: A Data-Efficient Geometric Distillation Framework for Open-Vocabulary 3D Segmentation. ICLR 2026. arXiv:2510.02186
3. Yang, L., Zhuo, W., Qi, L., Shi, Y., Gao, Y. ST++: Make Self-training Work Better for Semi-supervised Semantic Segmentation. CVPR 2022. arXiv:2106.05095
4. Zhao, Y. et al. HOP3D: Learning Hierarchical Orthogonal Prototypes for Generalized Few-Shot 3D Point Cloud Segmentation. ICME 2026.
5. Wu, X. et al. Sonata: Self-supervised Learning of Reliable Point Representations. CVPR 2025.
