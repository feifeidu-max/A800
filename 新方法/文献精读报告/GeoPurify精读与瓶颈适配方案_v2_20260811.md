# GeoPurify 论文精读报告与瓶颈适配方案（v2 修订版）

> 报告日期：2026-08-11（v2 修订）
> 精读论文：**GeoPurify: A Data-Efficient Geometric Distillation Framework for Open-Vocabulary 3D Segmentation**
> 作者：Weijia Dou, Xu Zhang, Yi Bin, Jian Liu, Bo Peng, Guoqing Wang, Yang Yang, Heng Tao Shen（同济大学 / 天津大学 / 电子科技大学）
> 会议：ICLR 2026（已录用） | arXiv:2510.02186 | 代码：github.com/tj12323/GeoPurify
> 精读范围：官方 PDF 全文 22 页（正文 5 节 + 附录 A–E），逐段核对

---

## 0. 修订说明（自审记录）

本版相对 v1 的重要修正（先交代，避免误导）：

| # | v1 的问题 | 修正 |
|---|---|---|
| 1 | 把 GeoPurify 的净化理解为"标签过滤" | GeoPurify 净化的是**连续特征**（F(t+1)=A·F(t)），之后才做分类；"特征净化"有纠正能力，"标签过滤"只能删除——两者能力不同，方案必须明确路线（见 §5.4） |
| 2 | 说学生网络学"类无关几何先验"，未提其输入 | 学生网络输入是 **518 维 = 512 维 VLM 语义特征 + 6 维几何属性（RGB+法线）**——它学的是"语义引导下的几何亲和"，并非纯几何（附录 A.1） |
| 3 | 未标注论文内部矛盾 | 正文写 lr=1×10⁻³，附录超参表（Table 7）写 1e-4，**论文自身不一致**，复现须以官方代码为准 |
| 4 | 未讨论 teacher 与我们的差异 | GeoPurify 的 teacher（Sonata）是**自监督** PTv3（无类别偏置）；我们只有 **Base-pretrained（有监督）PTv3**，含 Base 类偏置，用作几何先验有风险（§5.3、§7 风险表） |
| 5 | "+4.9 mIoU 可期待"过于乐观 | GeoPurify 基线（直接聚合 2D 特征，50.2）质量极低、净化空间巨大；我们 AI 已把 membership 从 0.65 提到 0.91，噪声形态不同（类错为主 vs 碎片化为主）。**提升量无法先验估计，必须 P0 实测** |
| 6 | 未区分 B2N FP 的来源 | B2N FP 在 raw 阶段就是 11.15%，AI 只是继承（FP 率不变）。147.9 万"类错"是 AI 新产生的，239.7 万 B2N FP 大部分需要 energy 类证据处理，不是邻居一致性都能滤的 |
| 7 | 未讨论净化与 TPG / Hard Participation 的组合 | 三者是同一净化管线的不同环节，应组合设计（§7.0） |
| 8 | 流程图太少 | 本版全文以 mermaid 流程图为主 |

---

## 1. 论文信息卡

```mermaid
flowchart TD
    subgraph "问题背景"
        A1["2D VLM 有丰富语义<br/>但无 3D 几何概念"]
        A2["3D 几何模型有结构<br/>但无开放词表语义"]
        A1 --> P["投影到 3D 后<br/>语义丰富但几何不一致<br/>→ 噪声/碎片化预测"]
        A2 --> P
    end
    subgraph "GeoPurify 方案"
        P --> B1["阶段1（训练）<br/>几何对比蒸馏<br/>从 3D SSL teacher 学亲和性"]
        P --> B2["阶段2（推理）<br/>几何引导池化<br/>净化噪声语义特征"]
        B1 --> B2
        B2 --> R["输出：语义丰富 + 几何一致的特征<br/>ScanNetV2: 50.2 → 55.1 mIoU (+4.9)"]
    end
```

**一句话**：2D VLM 特征投影到 3D 后"语义在、几何乱"；GeoPurify 用一个只花 1.5% 数据训练的小网络学"点间几何亲和"，再用它把噪声特征沿几何图"洗"干净。

---

## 2. 原文核心方法拆解

### 2.1 总架构（两阶段）

```mermaid
flowchart LR
    subgraph "训练阶段（无需 3D 语义标签，20 个场景即可）"
        T["冻结 3D SSL teacher<br/>Sonata（PTv3 架构）"]
        S["学生 Affinity Predictor<br/>稀疏 3D CNN → 128 维几何嵌入"]
        IN["输入：518 维/点<br/>= 512 维 VLM 语义<br/>+ 6 维几何(RGB+法线)"]
        IN --> S
        T -.->|"InfoNCE 蒸馏亲和性<br/>(学关系结构，非复制特征)"| S
    end
    subgraph "推理阶段（净化）"
        V["冻结 2D VLM<br/>X-Decoder (DaViT-L)"]
        V -->|"多视角投影聚合"| F0["初始语义特征 F_sem<br/>（噪声、碎片化）"]
        S -->|"生成几何嵌入"| A["亲和矩阵 A<br/>KNN=96 + sharpened softmax"]
        F0 --> M["F(t+1) = A·F(t)<br/>迭代 T=18 步"]
        A --> M
        M --> Fp["净化后特征 F'_sem<br/>（语义+几何一致）"]
    end
    S -.->|"同一网络，训练后冻结"| A
```

### 2.2 阶段 1：几何对比蒸馏（训练）

```mermaid
flowchart TD
    subgraph "每个锚点 p_a 的样本构造"
        P["正样本 p_p<br/>= 全场景内特征相似度<br/>最高的点"]
        N1["macro 负样本 ×48<br/>全局特征最不相似的点<br/>→ 学全局场景结构"]
        N2["micro 负样本 ×16<br/>空间邻居中特征<br/>最不相似的点<br/>→ 学细粒度边界<br/>（椅子腿 vs 地板）"]
    end
    subgraph "损失"
        L["InfoNCE<br/>L = -E log[ exp(sim(g_a,g_p)/τ) /<br/>  (exp(sim(g_a,g_p)/τ) + Σ exp(sim(g_a,g_n)/τ)) ]<br/>τ=0.07"]
    end
    P --> L
    N1 --> L
    N2 --> L
    L --> O["学生学到的：<br/>'哪些点在几何上属于同一个面/物体'"]
```

**关键设计决策**（原文论证）：
1. **学亲和性而非回归特征**：目标不是复制 teacher 的向量，而是复制其"关系结构"——所以用对比损失而不是 L2 回归；
2. **macro + micro 负样本**：消融证明去掉 micro 掉 1.6 mIoU（macro-only = 53.5）——micro 专门解决"空间邻近但几何不同"的边界歧义；
3. **为什么 20 个场景就够**：学的是"类无关几何规则"（表面连续性等），这类规则可重复、普适；20→50 场景性能平台期（54.7→55.1→55.1→55.0）证明瓶颈在 VLM 语义质量，不在几何数据量；
4. **输入含语义（518 维）**：学生网络同时看到语义和几何，学"语义引导的几何亲和"——语义给它分组线索，几何给它结构约束。

### 2.3 阶段 2：几何引导池化（推理）

```mermaid
flowchart TD
    subgraph "步骤1： 亲和矩阵"
        VX["voxel 化（0.02m）"]
        E["学生网络 → 每个 voxel 的<br/>128 维几何嵌入 g_i"]
        K["KNN 邻域（K=96）"]
        AF["A_ij = exp(α·sim(g_i,g_j)) /<br/>Σ_{k∈N(i)} exp(α·sim(g_i,g_k))<br/>α=0.05（锐化因子）"]
        VX --> E --> K --> AF
    end
    subgraph "步骤2： 迭代净化"
        F0["F(0) = 初始语义特征"]
        IT["F(t+1) = A·F(t)<br/>迭代 T=18 步"]
        MP["F(T) 映射回原始点"]
        F0 --> IT --> MP
    end
    AF --> IT
    MP --> OUT["净化特征：<br/>同表面点被平均在一起（去噪）<br/>跨表面点互不污染（保边界）"]
```

**本质**：一次"几何感知的图滤波"——高亲和邻居的特征互相平均，碎片化噪声被洗掉；迭代 T 步让信息沿几何面传播足够远（T=18 最优，T=1 只够局部、T=36 开始过平滑）。

### 2.4 超参数表（复现注意）

| 类别 | 超参数 | 值 | 备注 |
|---|---|---|---|
| 训练 | 优化器 | AdamW | 余弦退火 + 线性 warmup（2 epochs） |
| 训练 | 学习率 | **正文 1e-3 / 附录表 1e-4** | ⚠️ 论文自相矛盾，以代码为准 |
| 训练 | 权重衰减 | 1e-5 | |
| 训练 | epochs | 50 | |
| 蒸馏 | InfoNCE τ | 0.07 | |
| 蒸馏 | 锚点/场景 | 4096 | |
| 蒸馏 | 负样本/锚点 | 64（48 macro + 16 micro） | |
| 推理 | 池化迭代 T | 18 | T=1:52.3 / T=18:55.1 / T=36:55.1 |
| 推理 | 亲和锐化 α | 0.05（1/20） | |
| 推理 | KNN | 96 | |
| 推理 | voxel | 0.02m | |
| 数据 | 训练场景 | 20（~1.5%） | 随机/聚类选场景结果几乎不变 |

---

## 3. 实验证据（哪些数字是硬的）

```mermaid
flowchart LR
    subgraph "主结果"
        S1["ScanNetV2<br/>50.2 → 55.1 mIoU<br/>+4.9（净化模块）"]
        S2["Matterport3D<br/>37.5 → 40.2<br/>+2.7"]
        S3["ScanNet200 长尾<br/>f-mIoU 11.9（SOTA）"]
        S4["跨数据集 MP3D→ScanNetV2<br/>54.9（超次优 16.3）"]
    end
    subgraph "消融"
        A1["无净化 50.2<br/>+净化 55.1"]
        A2["macro-only 53.5<br/>（micro 负样本关键）"]
        A3["T=1/18/36<br/>52.3/55.1/55.1"]
        A4["10/20/30/50 场景<br/>54.7/55.1/55.1/55.0"]
    end
    subgraph "per-class 洞察"
        C1["涨：chair +8.5<br/>sofa +7.1, desk +5.6<br/>（几何结构强）"]
        C2["掉：picture −1.7<br/>shower curtain 微降<br/>（薄/贴面结构）"]
    end
```

**解读**：
- +4.9 mIoU 全部来自净化模块（同一 VLM、同一数据、只差净化）；
- 收益集中在**几何结构强的类**，代价是**薄/贴面类**（邻域被大表面主导，语义泄漏）；
- 跨数据集大涨证明学的是**类无关几何先验**（不绑定语义分布）；
- 子集选择策略不敏感（heuristic/random/cluster = 55.1/54.6/54.9）→ 收益来自机制本身。

---

## 4. 局限与失败模式（原文自述 + 对我们的警告）

| 失败模式 | 原文描述 | 对我们的警告 |
|---|---|---|
| ① 过平滑 | 迭代传播模糊紧邻物体的边界（T=36 开始掉） | 净化层不能多步迭代，T=1 起步 |
| ② 继承语义错误 | 2D backbone 的根本性语义错误，净化无法纠正 | 我们的 AI 若把整块区域标成错误 Novel 类且几何自洽，净化滤不掉——需要 energy 证据补 |
| ③ 薄/贴面结构 | picture、shower curtain 类被大表面（墙）主导 | 我们审计过 picture/shower curtain 恰是 v3 的 harm 类——净化可能加剧，需豁免机制 |
| ④ 依赖 VLM 质量 | 性能上界受 VLM 语义质量限制 | 我们的上界受 AI/VLM 联合质量限制，净化是"修正器"不是"换脑" |

---

## 5. 与我们的问题匹配

### 5.1 我们的瓶颈①（实测数据，v3 full audit，312 scenes）

```mermaid
flowchart TD
    AI["AI 补全（VLM 特征 + prototype 余弦）"] --> NO["标为 Novel 的点<br/>5,596,056"]
    NO --> OK["类别正确 4,116,645<br/>（67.1%）"]
    NO --> W1["类别标错 1,479,411<br/>（26.4%）← AI 新产生的噪声"]
    NO --> W2["Base 误判 2,397,005<br/>（B2N FP 11.15%）<br/>← raw 阶段已存在，AI 继承"]
    OK --> STU["学生作业<br/>每 3 点 1 错"]
    W1 --> STU
    W2 --> STU
    STU --> FIN["学生 mIoU-N 仅 33.1%<br/>（伪标签 exact 67.1% 打了五折）"]
```

**根因**：AI 按 VLM 特征判断"谁和谁像"，缺几何约束 → 与 GeoPurify 的"2D 特征几何不一致"同病。

### 5.2 同构性论证（为什么这篇最相关）

| 维度 | GeoPurify | 我们 | 是否同构 |
|---|---|---|---|
| 噪声来源 | 2D VLM 特征多视角投影聚合 | AI 用 VLM 特征补全 | 同源（VLM 特征缺几何约束） |
| 噪声形态 | 碎片化、几何不一致 | 类错 + B2N FP | 部分同构（类错 ≈ 碎片化的一种） |
| 可用的几何先验 | 冻结 3D SSL teacher | **冻结 Base-pretrained PTv3** | 同角色（且同架构：PTv3） |
| 净化对象 | 连续特征 → 再分类 | 离散 AI 标签（或 AI 输入特征） | **不同，见 §5.4 必须选路线** |
| 数据条件 | 20 个无标注场景 | NB-Mix + few-shot GT（更强） | 我们条件更好 |

### 5.3 资产盘点（我们已有的 vs 缺的）

```mermaid
flowchart LR
    subgraph "已有资产（直接复用）"
        P1["冻结 PTv3 + Base head<br/>（几何特征 + energy）"]
        P2["v3 Adapter 共享空间<br/>（PTv3/VLM 已对齐 64 维）"]
        P3["v3 KNN affinity<br/>边权 = 几何×语义双亲和<br/>（已验证）"]
        P4["region prototype<br/>+ self-support<br/>+ conformal p-value"]
        P5["v4 TPG 门控<br/>（adapter 修正的可信门控）"]
    end
    subgraph "缺失（要新建）"
        M1["AI 输出后净化层<br/>（本文方案核心）"]
        M2["（可选）几何亲和网络<br/>微调（若共享空间偏置大）"]
    end
    P1 --> M1
    P2 --> M1
    P3 --> M1
    P4 --> M1
```

### 5.4 三种适配路线（关键决策，v1 没讲清楚）

```mermaid
flowchart TD
    AI["AI 补全输出"] --> X{"选哪条路线？"}
    X -->|"A：标签过滤"| A["净化 AI 输出的离散标签<br/>几何孤立点 → 删除/回退<br/>优点：不改任何内部逻辑、最简单<br/>缺点：只能删不能纠正；离散操作"]
    X -->|"B：特征净化"| B["在 AI 之前净化 VLM 特征<br/>（真正照搬 GeoPurify）<br/>优点：有纠正能力、最贴近原文<br/>缺点：AI 输入变了=改了 AI，<br/>违反'不动 PS/AI'不变量，需重验"]
    X -->|"C：替代补全"| C["用净化后的特征+亲和矩阵<br/>重新做一次补全（替代 AI 的 unknown 填充）<br/>优点：保留纠正能力、AI 本体不动<br/>缺点：与 AI 输出并存需仲裁；工作量最大"]
```

**推荐**：**先做 A（标签过滤，最小侵入、最快验证方向）**；若 A 显示"删除不足以修复（噪声几何自洽）"，升级到 **C（净化特征 + 替代补全）**；B 违反现有不变量，除非重开"AI 内部不变"的协议讨论，否则不做。

---

## 6. 适配方案：Post-AI Purification（PAP）

### 6.0 总体管线（与现有工作的组合）

```mermaid
flowchart LR
    V["VLM 原始 logits"] --> AD["Adapter 修正<br/>（v3，TPG 门控过滤）"]
    AD --> PS["原 PS（不动）"]
    PS --> AI["原 AI（不动）"]
    AI --> PAP["★ PAP 净化层（本方案）<br/>滤掉 AI 噪声"]
    PAP --> RT["V3U/RCPL 候选路由<br/>（hard/partial）"]
    RT --> HP["Hard Participation<br/>高置信写 hard"]
    HP --> ST["学生训练"]
    ST --> FT["final_test<br/>mIoU-B/N/A/HM"]
```

**分工**：TPG 管"adapter 修正哪些可信"，PAP 管"AI 输出哪些可信"，Hard Participation 管"哪些写 hard"——三层各管一段，独立开关、逐个验证。

### 6.1 P0：可行性诊断（先证明证据可分，再动手）

```mermaid
flowchart TD
    D0["离线统计（不改代码）<br/>对 AI 补全的 Novel 点分类：<br/>正确点 / 类错点 / B2N FP 点"] --> F1["计算每组点的几何证据分布：<br/>① 邻居标签一致性<br/>② 共享空间 prototype 匹配分<br/>③ 跨模态 cosine<br/>④ conformal Base p-value"]
    F1 --> AUC{"噪声 vs 正确的<br/>可分性 AUROC?"}
    AUC -->|"≥ 0.65"| GO["证据有效 → 启动 P1"]
    AUC -->|"< 0.65"| NO["证据无效 → 换证据组合<br/>或放弃（诚实负结果）"]
```

**通过标准**：类错点/正确点至少在一个几何证据上 AUROC ≥ 0.65，否则净化无从谈起。

### 6.2 P1：净化层 1 —— 几何邻居一致性（路线 A 起步）

```mermaid
flowchart TD
    IN["AI 补全的每个 Novel 点 i"] --> K["KNN(i)，K=8（坐标）"]
    K --> GS["geo_support(i) =<br/>邻居中'标签相同 且 共享空间<br/>prototype 匹配达标'的比例"]
    GS --> CHK{"geo_support(i) ≥ τ_geo ?"}
    CHK -->|"是"| KEEP["保留（进候选构造）"]
    CHK -->|"否"| REJ["标记噪声 → 回退<br/>第一版：ignore<br/>第二版：回退原始 VLM 判断"]
```

**参数**：K=8（复用 v3）、T=1（只查邻居，不做多步传播——GeoPurify 过平滑教训）、τ_geo/τ_proto 由 P3 support 校准。

### 6.3 P2：净化层 2 —— 三视角投票（增强，可选）

```mermaid
flowchart LR
    PT["AI 标签 i"] --> V1{"视角A<br/>VLM raw top-1 == i?"}
    PT --> V2{"视角B<br/>PTv3 prototype 匹配<br/>top-1 == i?"}
    PT --> V3{"视角C<br/>Adapter 共享空间<br/>分数支持 i?"}
    V1 --> VOT
    V2 --> VOT
    V3 --> VOT
    VOT["votes ∈ {0,1,2,3}"]
    VOT -->|"3"| H["保留（hard 候选）"]
    VOT -->|"2"| PA["保留但降权（partial）"]
    VOT -->|"≤1"| F["过滤"]
```

### 6.4 P3：阈值校准（不碰 val GT）

```mermaid
flowchart LR
    S["support 数据"] --> LORO["leave-one-shot/<br/>region-out 拆分"]
    LORO --> T["在留出 region 上统计：<br/>滤掉噪声数 / 误滤正确数"]
    T --> C{"误滤正确率<br/>≤ 10% 且<br/>滤掉:误滤 ≥ 2:1?"}
    C -->|"是"| OK["确定 τ_geo / τ_proto / votes 规则"]
    C -->|"否"| LOOP["调阈值或换证据<br/>（最多 3 轮）"]
    LOOP --> T
    C -->|"仍失败"| STOP["关闭净化，诚实负结果"]
```

### 6.5 P4–P6：验证流程（沿用全部现有协议）

```mermaid
flowchart TD
    P4["P4: 实现 + smoke<br/>新配置开关（默认 False）<br/>不变量检查：hard/checksum/count-1 = 0"] --> P5
    P5["P5: 312-scene full audit<br/>报告：净化前后噪声率<br/>AI benefit/harm、membership/exact<br/>11 项 full20 gate"] --> G{"gate 全过?"}
    G -->|"否"| REV["复盘：误滤率？<br/>噪声几何自洽？<br/>→ 调阈值 / 升级路线 C"]
    G -->|"是"| P6["P6: matched full20<br/>对比 strict baseline 0.4445<br/>接受：ΔB≥-0.002 且 (ΔN≥+0.003 或 ΔHM≥+0.003)"]
```

---

## 7. 风险表（含 v2 新识别）

| # | 风险 | 等级 | 缓解 |
|---|---|---|---|
| 1 | 误滤 AI 补对的 75.6 万点（薄/贴面类最危险） | 高 | P0 先验可分性；τ 保守；per-class 审计 picture/shower curtain 类豁免机制 |
| 2 | PTv3 是 Base-pretrained（有监督），几何先验含 Base 类偏置（GeoPurify 用自监督 Sonata 规避了这点） | 中 | 用共享空间"跨模态一致性"证据而非 PTv3 原始特征；必要时用 NB-Mix 无标注部分微调小 affinity 网络（仿 20 场景） |
| 3 | 噪声几何自洽（整块区域被 AI 标成错误 Novel 类） | 中 | 邻居一致性滤不掉 → 依赖 v3 的 conformal Base p-value / energy 证据（P0 验证） |
| 4 | 净化与 TPG / Hard Participation 交互未知 | 中 | 独立开关、逐个验证、新 tag |
| 5 | 净化的离散删除降低伪标签覆盖率（部分正确点也被删） | 低 | 回退策略二档（ignore vs 回退 VLM），对比审计 |
| 6 | 学生端仍是主要矛盾（HOP3D 教训，49% 蒸馏效率） | 高 | **诚实定位：净化是必要不充分**；若净化后 mIoU 仍不足，需叠加学生端改进（另立课题） |

## 8. 预期收益（诚实版）

- 无法先验给出 mIoU 数字（v1 的"保守估计 +0.5~1.5pp"撤回）；
- **可验证的中间目标**（P5 报告必报）：
  1. 伪标签噪声率 33% → 目标 ≤ 20%；
  2. 误滤正确率 ≤ 10%；
  3. 净化后 AI benefit/harm 与成员/exact 不下降；
- 最终收益由 full20 实测决定，任何中间指标不等于最终 mIoU。

## 9. 参考文献

1. Dou, W., Zhang, X., Bin, Y., Liu, J., Peng, B., Wang, G., Yang, Y., Shen, H.T. GeoPurify: A Data-Efficient Geometric Distillation Framework for Open-Vocabulary 3D Segmentation. ICLR 2026. arXiv:2510.02186
2. Yang, L., Zhuo, W., Qi, L., Shi, Y., Gao, Y. ST++: Make Self-training Work Better for Semi-supervised Semantic Segmentation. CVPR 2022. arXiv:2106.05095
3. An, Z. et al. Generalized Few-shot 3D Point Cloud Segmentation with Vision-Language Model (GFS-VL). CVPR 2025. arXiv:2503.16282
4. Wu, X. et al. Sonata: Self-supervised Learning of Reliable Point Representations. CVPR 2025.（GeoPurify 的 teacher，PTv3 架构）
