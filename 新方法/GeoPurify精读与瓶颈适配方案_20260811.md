# GeoPurify 论文精读报告与瓶颈适配方案

> 报告日期：2026-08-11
> 精读论文：**GeoPurify: A Data-Efficient Geometric Distillation Framework for Open-Vocabulary 3D Segmentation**
> 作者：Weijia Dou, Xu Zhang, Yi Bin, Jian Liu, Bo Peng, Guoqing Wang, Yang Yang, Heng Tao Shen（同济大学、天津大学、电子科技大学）
> 会议：**ICLR 2026**（已录用）
> arXiv：2510.02186 | 代码：github.com/tj12323/GeoPurify
> 精读材料：官方 PDF 全文 22 页（含附录 A-E），已完整提取
> 目的：拆解原文核心方法，匹配我们 GFS-VL/V3U/Adapter 工作的第一瓶颈（AI 补全伪标签噪声），给出详细适配方案

---

## 第一部分：论文原文拆解

### 1.1 研究问题

开放词表 3D 语义分割要把 2D VLM 的丰富语义搬到 3D 点云上，但存在一个持久的两难：

| 路线 | 优点 | 致命缺点 |
|---|---|---|
| 训练-free（直接投影 2D 特征/预测到 3D） | 无需标注 | **噪声、碎片化**，几何不一致严重 |
| 训练式（学 3D 几何→语义映射） | 几何一致 | 需要海量稠密 3D 标注，代价极高 |

**核心观察**：主流的 "Segmentation and Matching" 范式（先分割区域、再匹配文本标签）割裂了"形状理解"和"语义理解"；2D VLM 特征投影到 3D 后**几何信息并未消失，而是变为 latent（潜藏）状态**——从噪声语义特征中恢复潜藏几何结构，比重新学几何更高效。

### 1.2 方法总览（两阶段）

```
阶段1（训练，无需语义标签）：
  冻结 3D SSL teacher（Sonata）───► 提供几何目标空间
  学生 affinity 网络 φ_S（稀疏 3D CNN）──► 学"点间几何亲和性"
  用 InfoNCE 对比蒸馏，只用 ~20 个场景（~1.5% 数据）

阶段2（推理，净化）：
  冻结 2D VLM（X-Decoder）──► 投影生成初始语义特征 F_sem（噪声）
  学生网络 φ_S ──► 生成几何嵌入 → 构建亲和矩阵 A
  Geometry-Guided Pooling：F(t+1) = A·F(t)，迭代 T 步
  ──► 输出净化后的 F'_sem（语义丰富 + 几何一致）
```

### 1.3 核心机制 1：Geometric Contrastive Distillation（几何对比蒸馏）

**目标**：学生网络不是复制 teacher 的特征向量，而是学习 teacher 特征空间中定义的**点间几何亲和性（relational structure）**。

**InfoNCE 损失**：

```
L = -E[ log( exp(sim(g_a, g_p)/τ) / (exp(sim(g_a, g_p)/τ) + Σ_k exp(sim(g_a, g_nk)/τ)) ) ]
```

- g_a：锚点几何嵌入；g_p：正样本（场景内特征相似度最高的点）；g_nk：负样本
- **负样本两类**：
  - **macro-negatives（48 个）**：全局特征最不相似的点 → 学全局场景结构
  - **micro-negatives（16 个）**：锚点空间邻居中特征最不相似的点 → 学细粒度几何区分（如椅子腿 vs 地板）
- 训练细节：AdamW，lr 1e-4（余弦退火），τ=0.07，每场景 4096 锚点 × 64 负样本，50 epochs，输出 128 维几何嵌入，仅需 20 个场景

**关键设计**：学"类无关的几何先验"（如表面连续性），这类规则可重复、普适，所以小数据就够；不会像纠缠式 geo-semantic 模型那样过拟合语义分布。

### 1.4 核心机制 2：Geometry-Guided Pooling（几何引导池化）

推理期净化，分三步：

**① 构建局部亲和矩阵**：voxel 化（0.02m）→ 每个 voxel 用学生网络得到几何嵌入 g_i → KNN（K=96）邻域 N(i)

**② 亲和权重**（sharpened softmax）：

```
A_ij = exp(α·sim(g_i, g_j)) / Σ_{k∈N(i)} exp(α·sim(g_i, g_k))
```

α = 0.05（锐化因子，控制权重集中度）

**③ 迭代传播**：

```
F(0) = 初始语义特征
F(t+1) = A·F(t)，迭代 T=18 步
最终 F(T) 映射回点，得到净化特征 F'_sem
```

**效果**：同表面点之间高亲和（绿线），跨表面低亲和（灰线）；迭代平均把碎片化噪声"洗掉"，同时保持语义丰富性。**本质是"几何感知的平滑滤波器"**。

### 1.5 实验与消融证据（关键数字）

| 实验 | 结果 | 结论 |
|---|---|---|
| 主结果 ScanNetV2 | 基线 50.2 → **55.1 mIoU（+4.9）**；mAcc 68.1→72.5（+4.4） | 纯净化模块价值 +4.9 mIoU |
| Matterport3D | 37.5 → 40.2（+2.7） | 跨数据集成立 |
| 长尾 ScanNet200 | f-mIoU **11.9**（SOTA） | 稀有类受益（语义种子 + 类无关几何放大） |
| 跨数据集 | MP3D→ScanNetV2 **54.9**（超次优 16.3） | 类无关几何先验高度可迁移 |
| 无净化 vs 净化 | 50.2 vs 55.1 | 几何净化是核心贡献 |
| macro-only 负样本 | 53.5（-1.6） | micro 负样本对边界区分关键 |
| T=1 / 18 / 36 | 52.3 / 55.1 / 55.1 | 迭代太少不足、太多过平滑 |
| 10/20/30/50 scenes | 54.7/55.1/55.1/55.0 | 20 场景足够，性能受 VLM 语义质量限制 |
| 子集选择策略 | heuristic/random/cluster = 55.1/54.6/54.9 | 收益来自机制本身，不依赖数据挑选 |

**Per-class 洞察**（附录 B.1）：
- 几何结构强的类大涨：chair +8.5、sofa +7.1、desk +5.6、toilet +6.8
- 薄/贴面结构类受损：picture −1.7、shower curtain 微降——局部邻域被大表面（墙）主导，语义"泄漏"进小物体

### 1.6 失败模式与局限（原文自述）

1. **过平滑**：迭代传播模糊了紧邻不同物体之间的边界；
2. **继承语义错误**：若 2D backbone 产生根本性语义错误，几何净化无法纠正（净化是"修正器"不是"换脑"）；
3. **细粒度表面级细节**（薄结构、与大表面共面的物体）仍是挑战。

---

## 第二部分：与我们工作的瓶颈匹配

### 2.1 我们的瓶颈①（已量化，v3 full audit 312 scenes）

```
AI 后标为 Novel 的点：5,596,056
  类别正确：4,116,645（67.1%）
  类别标错：1,479,411（26.4%）← 噪声
Base 误判成 Novel：2,397,005（B2N FP 11.15%）← 噪声
学生作业里每 3 个点就有 1 个错 → 学生蒸馏效率仅 49.3%（伪标签 exact 67.1% → 学生 mIoU-N 33.1%）
```

**根因**：AI 补全阶段按**原始 VLM 特征 + prototype 余弦**判断"谁和谁像"，缺少几何约束——和 GeoPurify 面对的"2D VLM 特征几何不一致产生噪声"是**同一类病**。

### 2.2 适配对照表（GeoPurify ↔ 我们）

| GeoPurify 组件 | 我们已有的对应资产 | 适配度 |
|---|---|---|
| 冻结 3D SSL teacher（Sonata）几何先验 | **冻结 Base-pretrained PTv3**（现成、已验证 correspondence 100%） | ★★★ 完全可替代 |
| 学生 affinity 网络（对比蒸馏） | v3 Adapter 的 PTv3/VLM 共享空间 + KNN affinity（已实现、已验证） | ★★★ 已有一半 |
| Geometry-Guided Pooling（推理期净化） | **缺失 ← 这正是我们要补的** | ★ 新建 |
| 噪声语义特征 F_sem | AI 补全的伪标签 / VLM 特征 | ★★★ 直接对应 |
| 20 场景训练数据 | NB-Mix / support 数据（我们还有 few-shot GT，比它条件更好） | ★★★ |

**核心发现**：v3 已经实现了 GeoPurify 的"affinity 传播"机制，但**用错了位置**——只用于传播 adapter 的 2 万点级 residual delta；GeoPurify 的原始用途是**净化百万点级的噪声输出**。把同一机制挪到 AI 输出之后，就是直接的适配。

### 2.3 适配之处：能解决的问题（按优先级）

| 能解决的问题 | 机制 | 量级 |
|---|---|---|
| ① 147.9 万 AI 类错点（Novel 内部错类） | 几何邻居一致性净化：孤立于几何邻居的点 = 噪声 | 百万点级 |
| ② 部分 B2N FP（239.7 万中几何上孤立的） | 同上（Base 点在几何上常与 Novel 邻居不一致） | 百万点级 |
| ③ 学生作业噪声率 33% → 目标 ≤15% | 两层净化（§3.2-3.3） | 伪标签质量整体提升 |
| ④ 学生蒸馏效率提升 | 作业变干净 → 学生学到更准 | 最终 mIoU-N/HM |

### 2.4 不能解决的问题（必须诚实标注）

1. **根本性语义错误**：VLM/AI 连类别语义都搞错且几何自洽的点（如整个柜子被 AI 统一标成错误的 Novel 类）——GeoPurify 也承认无法纠正；
2. **薄/贴面结构**：picture、shower curtain 类（GeoPurify 自己在此类掉点）——净化要防"墙的语义泄漏进画框"；
3. **B2N FP 中几何完全自洽的部分**（AI 把一大块连续的 Base 区域整体标成 Novel）——单点邻居一致性滤不掉，需要额外的能量/OOD 证据（v3 已有 base_conformal_pvalue 可补充）。

---

## 第三部分：后续解决瓶颈的详细步骤方案

### 方案名：Post-AI Purification（PAP，AI 后置净化）

### 步骤 P0：可行性诊断（只读，1 个工作日）

在现有 v3 audit 数据上做离线统计（不改代码）：
- 对 AI 补全的每个 Novel 点，用**已保存的冻结输出**（v3 audit JSON 里有足够信息或补一次诊断 run）计算：
  1. KNN 邻居标签一致性分布（AI 标签 vs 邻居 AI 标签）
  2. PTv3 共享空间内"与同类 prototype 匹配"分数分布
  3. B2N FP 点与 Novel 正确点在这两个分布上的可分性（AUROC）
- **通过标准**：噪声点与正确点在这些几何证据上 AUROC ≥ 0.65；否则该证据不足以做净化，调整特征或放弃。

### 步骤 P1：净化层 1 —— PTv3 几何邻居一致性（GeoPurify 式，T=1 起步）

```
位置：AI 输出之后、候选构造之前（不动 PS/AI 内部）
输入：AI 补全的 Novel mask；冻结 PTv3 特征；v3 共享空间 prototype
对每个 AI Novel 点 i：
    KNN(i) = 坐标 K=8 邻居（v3 已有）
    geo_support(i) = |{j∈KNN(i): 标签(j)==标签(i) 且
                       cos(A_P(P_i), p_{c}^V) ≥ τ_proto}| / 8
    geo_support(i) < τ_geo → 标记为噪声
处理：噪声点回退为 ignore（第一版）；回退原始 VLM 判断（第二版，对比）
```

**关键参数（从 GeoPurify 借鉴）**：K=8（我们已有，比它的 96 小，专为过滤而非扩散）、T=1（**只查邻居不一致，不做多步传播**——避免过平滑，GeoPurify T 太大掉点教训）、α 思想用于权重而非必须。

### 步骤 P2：净化层 2 —— 三视角投票（ST++ 式一致性，可选增强）

```
对每个 AI Novel 点 i：
  视角A：原始 VLM raw top-1 == AI 标签？
  视角B：PTv3 几何 prototype 匹配 top-1（m_PV）== AI 标签？
  视角C：Adapter 共享空间跨模态分数支持 AI 标签？
  votes = A+B+C
  votes ≥ 2 → 保留；votes ≤ 1 → 降权（partial 低权重）或过滤
```

### 步骤 P3：阈值校准（不碰 val GT）

- 在 support 上 leave-one-shot/region-out 校准 τ_geo、τ_proto；
- 目标函数：净化层滤掉的"噪声 : 误滤的正确点" ≥ 2:1（保守起步），且保留的 AI 正确点 ≥ 90%；
- 找不到安全阈值 → 净化关闭，记为负结果，不允许放宽掩盖。

### 步骤 P4：实现与 smoke（0.5-1 个工作日）

- 代码：`novel_adapter_v3u_fusion_trainer.py` 的 target 构造链中插入净化层（新配置开关 `adapter_fusion_post_ai_purify_enable`，默认 False）；
- 复用 v3 的 KNN、affinity、prototype、correspondence 断言；
- 不变量：hard target / checksum / count-1 = 0；
- 2-batch smoke：检查净化统计（滤掉点数、保留点数）、不变量、AI 后 benefit/harm 方向。

### 步骤 P5：312-scene full frozen audit

报告重点：
```
净化前/后 AI 伪标签噪声率（33% → ?）
净化层滤掉点中：类错率、B2N FP 率、误滤正确率
净化后 AI benefit/harm、Novel membership/exact
学生最终目标的质量（噪声率）
full20 gate 全套（与 v3 相同 11 项）
```

### 步骤 P6：matched full20

- 仅当 full gate 全过；
- 复用 strict V3U baseline（0.6768/0.3309/0.4037/0.4445）；
- 接受标准：ΔmIoU-B ≥ −0.002 且 (ΔmIoU-N ≥ +0.003 或 ΔHM ≥ +0.003)；
- 若 P5 显示伪标签噪声率显著下降但 mIoU 提升不足，则叠加 Hard Participation（高置信净化后点直接写 hard）。

### 风险与缓解

| 风险 | 缓解 |
|---|---|
| 误滤 AI 补对的 75.6 万点（尤其薄/贴面类） | T=1 只查邻居、τ_geo 保守、support 校准目标"误滤正确率 ≤10%" |
| 薄结构类（picture/shower curtain）被大表面主导 | 参考 GeoPurify 教训：对薄类（用 PTv3 局部几何密度检测）降低净化强度或豁免 |
| 净化无效（证据可分性不足） | P0 诊断先验 AUROC，不过关就不启动 P1 |
| 与 Hard Participation / TPG 的交互未验证 | 分开关验证（先单独净化，再叠加），新 tag 逐步加 |
| 改变学生轨迹 | hard target/checksum 不变量 + 新 tag 复现协议 |

### 预期收益（参照 GeoPurify 先例，保守估计）

```
GeoPurify：净化 = +4.9 mIoU（其 zero-shot 设置）
我们：AI 已比 raw 好（exact 54.8%→67.1%），净化空间更小但量级仍为百万点
保守目标：伪标签噪声率 33%→20% 以下，Novel mIoU +0.5~1.5pp（足以过 ΔHM+0.003 门槛）
```

---

## 附录：GeoPurify 完整超参数表（可直接参考）

| 类别 | 超参数 | 值 |
|---|---|---|
| 训练 | 优化器 | AdamW |
| 训练 | 基础学习率 | 1e-4（输入层 0.1×，输出层 5×） |
| 训练 | 调度 | 余弦退火 + 线性 warmup（2 epochs） |
| 训练 | 权重衰减 | 1e-5 |
| 训练 | 总 epochs | 50 |
| 蒸馏 | InfoNCE 温度 τ | 0.07 |
| 蒸馏 | 锚点数/场景 | 4096 |
| 蒸馏 | 负样本/锚点 | 64（48 macro + 16 micro） |
| 推理 | 池化迭代 T | 18 |
| 推理 | 亲和锐化 α | 0.05（1/20） |
| 推理 | 亲和 KNN | 96 |
| 推理 | Voxel 尺寸 | 0.02m |
| 数据 | 训练场景数 | 20（~1.5%） |

## 参考文献

1. Dou, W., Zhang, X., Bin, Y., Liu, J., Peng, B., Wang, G., Yang, Y., Shen, H.T. GeoPurify: A Data-Efficient Geometric Distillation Framework for Open-Vocabulary 3D Segmentation. ICLR 2026. arXiv:2510.02186
2. Yang, L., Zhuo, W., Qi, L., Shi, Y., Gao, Y. ST++: Make Self-training Work Better for Semi-supervised Semantic Segmentation. CVPR 2022. arXiv:2106.05095
3. An, Z. et al. Generalized Few-shot 3D Point Cloud Segmentation with Vision-Language Model (GFS-VL). CVPR 2025. arXiv:2503.16282
