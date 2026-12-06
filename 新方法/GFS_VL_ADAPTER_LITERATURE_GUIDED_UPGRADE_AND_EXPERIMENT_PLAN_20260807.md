# GFS-VL Novel-Class Adapter：文献引导的升级设计与实验计划

> 日期：2026-08-07  
> 状态：方法与实验协议冻结稿，尚未实现升级版代码、尚未产生升级版结果  
> 目标：在不改变 Novel-Base Mix、原始 PS/AI 特征空间和最终 PTv3 微调主体的前提下，验证冻结 PTv3 几何先验能否通过一个 few-shot 条件化、低秩、可校准的 residual adapter 改善进入 PS 前的 Novel 判断，并最终提高 mIoU-N/HM。  
> 工作名称：**Uncertainty-Calibrated Geometry Residual Adapter（UCGRA）**。这是内部工作名，论文命名可后续统一。

---

## 0. 决策摘要

当前 Adapter 不应通过增大 rank、增加训练 epoch 或继续放宽 bridge 阈值来补救。已有实验已经说明：

1. PTv3 与 VLM 的低秩共享空间可以学成，held-out prototype diagonal cosine 为 `0.95717`，同类与最难异类的平均 margin 为 `0.16620`。
2. 当前 residual 没有改变 Novel membership：raw Novel membership recall 在 Adapter 前后均为 `0.650815`；它主要做 Novel-to-Novel 换类。
3. 当前 Adapter side view 在 PS/AI 后是净负收益：PS benefit/harm 为 `2,487/4,030`，AI 为 `13,833/18,831`。
4. 当前 bridge 只有 `151` 个新增 candidate，Adapter-supported partial mass ratio 仅 `0.003004`，几乎没有形成 student 可消费的新增监督。
5. 严格单卡 baseline 为 `0.6768/0.3309/0.4037/0.4445`；当前 matched Adapter 为 `0.6767/0.3310/0.4038/0.4446`。这个量级只能说明安全接入，不能说明性能提升。

文献调研进一步给出一个直接警告：在同一 generalized few-shot 3D benchmark 上，把 raw prototype cosine 直接混入温度化 VLM score，最轻的融合也造成 `-4.89 mIoU-N`；简单 support metric gate 只有 `+0.03 mIoU-N`，置信区间触及 0。因此升级版必须先把几何证据校准为与 VLM log-odds 同尺度的 evidence，再以受限残差进入原始 logits。

本轮建议实现一个仍为 `5,704` 个梯度参数的升级版：

- 将单一、点数加权的 Novel prototype 改为 per-shot/per-region、区域等权的多原型；
- 用 region-balanced 双向对齐、leave-one-region-out cycle 和 hard negative 训练 rank=8 双投影；
- 从 support 多原型估计类内方差、query-to-prototype disagreement 和 class reliability；
- 用 support-only 的 leave-one-region-out 分布把 geometry affinity 转换为 log-likelihood ratio，并稳健匹配 VLM margin 尺度；
- 类别身份始终来自 original VLM Novel top-k，PTv3 不输出独立 K-way Novel 分类；
- 增加受严格 gate 约束的 Base-to-Novel 零和 logit transfer，解决当前 membership 不变的问题；
- 复用现有 KNN/edge scorer，只对 `adapter_delta_logits` 做一次 class-consistent PTv3 affinity 聚合；
- 用 capacity-preserving bridge 确保 adapted evidence 真正进入合法 partial loss，hard target/checksum 始终不变。

只有 frozen held-out audit 同时通过安全、净收益和 partial-bandwidth 门槛，才运行一次 matched full20。已有 baseline 不重训，端到端主比较仍只有 baseline 与完整 UCGRA 两组。

---

## 1. 术语与边界锁定

| 规范术语 | 本文定义 | 禁止混淆为 |
|---|---|---|
| original VLM logits | 冻结 3D VLM 对全部 Base/Novel 类输出的逐点 `seg_scores` | Adapter 自己的分类头输出 |
| VLM point feature | 冻结 3D VLM 的逐点语言对齐特征 `all_feats` | 离散 pseudo-label |
| PTv3 geometry feature | Base-pretrained、尚未 Novel 微调的冻结 PTv3 逐点 backbone feature | 最终 student 的 Novel-aware feature |
| PS/AI support prototype | 原始 GFS-VL 按 VLM point feature 与 Novel GT 池化的 prototype | Adapter 的多原型缓存 |
| Adapter region prototype | 同一 Novel GT 下按 shot/connected region 分别池化的 PTv3/VLM prototype | PS/AI prototype 的替代品 |
| geometry evidence | PTv3 query feature 与 VLM Novel region prototype 在共享空间中的匹配证据 | 独立 Novel classifier |
| residual / delta | 加到 original VLM logits 上的有界、零初始化校准量 | 重新训练 VLM 或 LoRA 微调 backbone |
| capacity-preserving bridge | 将高置信 Adapter evidence 映射到合法 RCPL candidate/partial 结构的无参数路由 | 修改 PS/AI 特征空间或改写 hard target |

本文中的 `-1` 始终表示 unknown/ignore。除非一个点具有可靠 Base GT，否则不得把 `-1` 当作背景或 Novel 负样本。

---

## 2. 原始 GFS-VL 的真实数据流

本地原文为 `D:\AI\A800\GFS-VL.pdf`，arXiv 版本为 [2503.16282](https://arxiv.org/abs/2503.16282)。论文公式与当前仓库共同确认：

1. Segmentor 先在 Base 类上预训练，注册 Novel 类时增加 student 的 Novel linear head。
2. Novel-Base Mix 将 few-shot Novel crop 放入 Base scene，同时保留局部场景上下文。
3. 冻结 3D VLM 使用全部 Base/Novel 类名生成逐点 raw prediction、original logits 与 VLM point feature。
4. PS 在 **VLM 特征空间**内：
   - 用 Novel support GT 池化 support prototype `p_c`；
   - 用 raw predicted mask 池化 query predicted prototype `u_c`；
   - 以 `cos(u_c, p_c)` 过滤不可靠 Novel mask。
5. AI 仍在 **VLM 特征空间**内：
   - 若当前 scene 已有该类可靠 pseudo-label，则使用 scene prototype；
   - 否则回退到 support prototype；
   - 用 VLM point feature 与 adaptive prototype 的 cosine 对 unknown 区域补全。
6. 校准后的离散 target 最后用于微调 PTv3 student。

所以原始方法中 PTv3 与 VLM 的关系只发生在“VLM 产出 pseudo-label，PTv3 学离散 target”这一末端。PS/AI 并不读取 PTv3 feature。

### 2.1 Adapter 的合法插入点

```mermaid
flowchart LR
    MIX[Novel-Base Mix scene] --> VLM[Frozen 3D VLM]
    MIX --> GEO[Frozen Base-pretrained PTv3]
    VLM --> Z[original logits]
    VLM --> FV[VLM point feature]
    GEO --> FG[PTv3 geometry feature]
    SUP[few-shot Novel GT] --> AP[Adapter region prototypes and calibration]
    FG --> AD[rank-8 UCGRA]
    FV --> AD
    Z --> AD
    AP --> AD
    AD --> ZA[adapted Novel logits / mask]
    ZA --> PS[Original PS]
    FV --> PS
    PS --> AI[Original AI]
    FV --> AI
    AI --> BR[capacity-preserving target bridge]
    BR --> STU[Original PTv3 student fine-tuning]
```

PS/AI 读取的 VLM point feature 和 PS/AI support prototype 保持原样。Adapter 只改变进入 PS 的 Novel logits/mask；bridge 只保证由该 adapted side view 产生的证据能以合法 candidate/partial 形式进入 student，不改变 PS/AI 内部计算。

---

## 3. 当前仓库实现与实证瓶颈

远端根目录：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp
```

当前关键实现：

```text
pointcept/models/novel_class_adapter_d2.py
pointcept/engines/novel_adapter_d2_trainer.py
pointcept/engines/novel_adapter_psaware_v2_trainer.py
pointcept/engines/novel_adapter_v3u_fusion_trainer.py
pointcept/engines/novel_adapter_v3u_fusion_audit_trainer.py
```

### 3.1 已经正确实现的部分

- PTv3 与 VLM 都冻结；geometry encoder 明确从独立 Base-pretrained checkpoint 构造。
- `_check_correspondence()` 显式检查 feature/point 数据流；held-out `origin_segment` 在 `312/312` scene 对齐。
- 双分支投影均为 rank=8，shared dimension 为 64。
- edge scorer 的最后一层零初始化，初始 `adapted_logits == original_logits`。
- current forward 需要坐标与 offset，使用 scene-local KNN，不把 feature 索引当空间邻接。
- original VLM view 仍由父类执行 PS/AI；Adapter side view 不替换其 VLM feature/prototype。
- fusion bridge 已有 count=0/1/2/3/>3 审计、hard target protection 与 partial mass 统计。

### 3.2 当前结构性问题

| 问题 | 代码/数据事实 | 后果 |
|---|---|---|
| 单一类均值 | `_collect_support()` 对所有 Novel GT 点直接 `sum/count` | 大物体、点多的 shot 主导 prototype，无法估计类内方差 |
| raw cosine 阈值 | `prototype_score/margin` 使用手工阈值，与 VLM score 无同尺度校准 | residual 大小缺少概率解释，直接融合存在压过 VLM 的风险 |
| Novel-only transfer | 当前 `transfer_mask` 要求 raw top-1 已是 Novel | Base-to-Novel membership 无法改变 |
| 类别 argmax 过自由 | geometry prototype 可在全部 Novel 类上 argmax | 容易退化成 PTv3-to-prototype Novel classifier |
| average alignment 掩盖类风险 | 高收益和高损失 Novel 类同时存在 | 全局 alpha 不能处理 class-conditioned reliability |
| Adapter side view 带宽过低 | `151` candidate added，partial mass ratio `0.003004` | student 几乎不消费 Adapter evidence |
| audit/full 逻辑历史上分叉 | audit trainer 与 full trainer 曾各自实现 target adjustment | frozen audit 通过不自动等于 full20 使用同一路径 |

### 3.3 当前结果

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM | 解释 |
|---|---:|---:|---:|---:|---|
| strict V3U baseline | 0.6768 | 0.3309 | 0.4037 | 0.4445 | 已有 baseline，不重训 |
| Plan31 + Adapter preserve-first | 0.6767 | 0.3310 | 0.4038 | 0.4446 | 仅为极小正向信号，不能声称提升 |
| fair 1-GPU fusion control | 0.6768 | 0.3309 | 0.4037 | 0.4445 | 证明同协议下当前 reweight 基本为 identity |

Held-out 全量审计：

| stage | Novel membership recall | Novel exact recall | Base→Novel FP |
|---|---:|---:|---:|
| original raw VLM | 0.650815 | 0.548698 | 0.111851 |
| Adapter pre-PS | 0.650815 | 0.548371 | 0.111851 |
| original PS | 0.649894 | 0.548509 | 0.111839 |
| Adapter PS | 0.649643 | 0.547996 | 0.111822 |
| original AI | 0.902615 | 0.660921 | 0.111839 |
| Adapter AI | 0.901800 | 0.659257 | 0.111822 |

因果结论是：**共享空间学到了结构，但当前 residual 的决策自由度放错了位置。它能在 Novel 类内换身份，却没有经过校准地处理 Base–Novel 边界；随后又被 PS/AI 净放大为 harm，并被 candidate topology 截断。**

---

## 4. 相关文献调研

### 4.1 检索范围与证据等级

检索日期为 2026-08-07。优先级如下：

- **A：直接任务证据**。generalized few-shot segmentation、3D、VLM/support fusion，与当前决策最接近。
- **B：直接机制证据**。few-shot VLM adapter、概率 prototype、跨模型 affinity 或 residual preservation。
- **C：背景与边界证据**。说明 VLM point feature、region-level 3D language feature 或低秩参数化为何成立，但不直接证明本方法有效。

预印本与同行评审论文分开标记。文献中的 2D 结论只作为机制假设，不能直接等价为 3D GFS-PCS 结果。

### 4.2 文献—机制矩阵

| 工作 | 状态/证据级 | 关键思想或直接结果 | 迁移到 UCGRA | 不照搬的部分 |
|---|---|---|---|---|
| [GFS-VL](https://arxiv.org/abs/2503.16282) | 原方法，A | VLM raw mask → PS → AI → student；PS/AI 均在 VLM 特征空间 | 严格保留主体与插入位置 | 不把 PTv3 feature 塞入 PS/AI |
| [Training-Free Open-Vocabulary 3D Point-Cloud Segmentation](https://arxiv.org/abs/2607.15331) | 2026 预印本，A | support L1 gate `+0.03`，CI `[+0.00,+0.12]`；raw prototypical logit fusion `-4.89`，CI `[-7.92,-1.45]`；根因是 cosine 与 temperature-shaped VLM score 尺度不匹配 | 将 support-derived scale calibration 设为硬约束；先校准为 log-likelihood ratio 再残差相加 | 不采用 raw cosine + alpha 的直接融合 |
| [FewCLIP](https://arxiv.org/abs/2506.22979) | ICCV 2025，A/B | generalized few-shot segmentation 中以概率 calibration prototype 表达不确定性，并保护冻结语义 prototype | 多原型均值/方差、variance shrinkage、class reliability、冻结原始 VLM prior | 不引入其完整 cross-attention/概率网络 |
| [Tip-Adapter](https://arxiv.org/abs/2207.09519) | ECCV 2022，B | few-shot cache、指数 affinity、与 CLIP prior 残差融合 | per-shot/per-region cache；用 support variance 决定 affinity bandwidth | 不用 one-hot cache 直接产生独立 Novel logits |
| [CLIP-Adapter](https://arxiv.org/abs/2110.04544) | IJCV，B | bottleneck feature adapter 与 residual blending | 保留 rank=8 bottleneck 和 near-identity residual | 不微调 VLM feature backbone |
| [TaskRes](https://arxiv.org/abs/2211.10277) | CVPR 2023，B | 冻结原始 classifier prior，只学习 task residual | original logits 永远保留；delta 零初始化、零和、有幅度上限 | 不学习一个新的完整 classifier weight matrix |
| [PANet](https://arxiv.org/abs/1908.06391) | ICCV 2019，B | prototype alignment regularization 与 support-query cycle | region-balanced 双向对齐；leave-one-shot/region-out cycle | 不使用 query GT，不把 adapted query mask反哺训练 |
| [SSP](https://arxiv.org/abs/2207.11549) | ECCV 2022，B | 用高置信 query prediction 构造 self-support prototype | 仅保留为后续可选的 raw-VLM、stop-gradient、低权重 shrinkage | 首轮不使用 adapted mask 自增强，避免与 AI 形成错误反馈环 |
| [ProxyCLIP](https://arxiv.org/abs/2408.04883) | ECCV 2024，B | 用另一视觉基础模型的空间 correspondence 作为 proxy attention，同时保留 CLIP zero-shot identity | 用冻结 PTv3 affinity 对 class-consistent `delta_logits` 做一次聚合 | 不替换 VLM feature，不引入多层 proxy attention |
| [GeoPurify](https://arxiv.org/abs/2510.02186) | ICLR 2026，B | 3D teacher affinity 净化语言语义，并用 geometry-guided pooling 提升局部一致性 | 对齐 affinity/边界，并只传播 residual；审计 thin/surface 类过平滑 | 不训练大型 affinity student，不做多轮特征扩散 |
| [RegionPLC](https://arxiv.org/abs/2304.00962) | CVPR 2024，B/C | region-aware point-language contrastive learning，说明区域监督比单纯全局聚合更适合稠密 3D 语言特征 | support prototype 按 shot/connected region 等权 | 不改变当前冻结 RegionPLC/VLM |
| [OpenScene](https://arxiv.org/abs/2211.15654) | CVPR 2023，C | 稠密 3D point feature 与语言共同嵌入 | 支持“VLM point feature 是可对齐向量”的技术前提 | 不对 VLM 做新的 2D-to-3D distillation |
| [GP-Adapter](https://arxiv.org/abs/2606.07102) | IJCNN 2026，B/C | few-shot cache 上的 predictive variance 与 OOD uncertainty | 采用低成本的 class/region variance 和 shrinkage | 首轮不引入完整 GP、kernel search 或 `O(CK^2)` 推理链 |
| [LoRA](https://arxiv.org/abs/2106.09685) | ICLR 2022，C | 用低秩参数限制更新自由度 | 只借 rank constraint 与小参数预算 | 不向 PTv3/VLM backbone 注入 LoRA，不把方法表述为 LoRA 微调 |

### 4.3 文献综合后的核心判断

这些工作不是简单叠加关系，而是回答四个不同问题：

1. **类别身份由谁决定？** Tip-Adapter、TaskRes 与 ProxyCLIP 都支持保留预训练 VLM prior。UCGRA 中 Novel identity 必须来自 original VLM Novel top-k。
2. **few-shot prototype 如何避免过拟合？** FewCLIP、GP-Adapter、PANet 与 RegionPLC共同支持从单均值升级为 region-balanced、带方差与 cycle 检验的多原型。
3. **几何证据如何进入语义判断？** ProxyCLIP 与 GeoPurify支持利用视觉/几何 affinity 改善局部一致性，但不应接管开放词表语义。
4. **为什么不能直接加 cosine？** 2607.15331 的直接负结果说明，不同 score space 必须先校准。UCGRA 采用 likelihood-ratio 和 VLM-margin scale matching，而非 raw cosine blending。

---

## 5. 升级方法：UCGRA

### 5.1 不变量

升级版必须满足：

1. PTv3 geometry encoder 来自 Base-pretrained checkpoint，冻结。
2. 3D VLM 冻结。
3. 只训练 rank=8 双投影与现有 rank=8 edge scorer。
4. PS/AI 继续读取 original VLM point feature 和原始 PS/AI support prototype。
5. Adapter prototype 与 PS/AI prototype 分开保存，不得复写 `self.vlm_novel_proto`。
6. Adapter 初始 residual 为精确 0；epoch 0 是合法 identity checkpoint。
7. 不存在可训练的 `C_n × D` Novel classifier weight。
8. Novel destination class 必须位于 original VLM Novel top-2；PTv3 只决定“是否、多少”修正。
9. `-1` 不参与负样本监督。
10. hard target、原始 singleton 和 hard checksum 不变。
11. `rcpl_k_max=3`。

### 5.2 记号

对 query 点 `i`：

- `g_i ∈ R^64`：冻结 PTv3 geometry feature；
- `v_i ∈ R^512`：冻结 VLM point feature；
- `z_i ∈ R^(C_b+C_n)`：original VLM logits；
- `x_i ∈ R^3`：与上述 feature 显式对应的坐标；
- `R_(c,r)`：Novel 类 `c` 的第 `r` 个 support shot/connected region；
- `P_g`、`P_v`：PTv3/VLM 的 rank=8 投影；
- `q_i=P_g(g_i)`：单位化共享几何向量；
- `p^g_(c,r)`、`p^v_(c,r)`：同一 support GT region 分别池化并投影的 PTv3/VLM prototype。

### 5.3 Region-balanced 多原型

当前所有点直接求均值会让大 region 支配类别。升级版按以下顺序构造 prototype：

1. 每个 support scene、每个 Novel GT 类独立处理。
2. 在该 GT mask 内按 3D connected component/半径连通提取 region。
3. 小于最小点数的碎片合并到最近主 region；每个 shot 最多保留 `R_max=3` 个 region。
4. 每个 region 内分别平均 PTv3/VLM feature。
5. 类级统计对 region 等权，不对点数等权。
6. 1-shot 且只有一个 component 时，沿主轴把 GT region 确定性分成两半，仅用于 leave-one-region-out calibration；PS/AI prototype仍使用完整 GT mask。

原始 PS/AI prototype 继续按 GFS-VL 原逻辑构造。新增 buffer 命名应显式区分：

```text
vlm_novel_proto                    # 原始 PS/AI authority，不改
adapter_ptv3_region_proto          # UCGRA only
adapter_vlm_region_proto           # UCGRA only
adapter_region_class_id
adapter_region_shot_id
```

### 5.4 rank=8 双向共享空间对齐

投影结构保持现有参数量：

$$
P_g(g)=\operatorname{norm}(W^g_{up}W^g_{down}g),
\qquad
P_v(v)=\operatorname{norm}(W^v_{up}W^v_{down}v),
$$

其中 rank 固定为 8，共享维度固定为 64。

对齐使用 region-balanced、多正样本、双向 supervised contrastive objective：同类 PTv3/VLM region prototype 都是正样本，其他类为负样本。每类先平均 loss，再在类间平均，避免高频类主导。

额外加入 leave-one-region-out cycle：对每个 region，排除自身后用其余 VLM region prototype 判断 PTv3 region 的类，反向亦然。这个约束验证投影是否能跨 shot/region 泛化，而不是只记住成对均值。

hard negative 只取：

- original VLM top-2 中的混淆 Novel 类；
- 当前共享空间最相似的异类；
- 可靠 Base GT 中最容易触发 Novel proposal 的点。

### 5.5 概率 affinity 与 prototype uncertainty

对 VLM 提出的 Novel candidate `c`，计算 PTv3 query 与该类所有 VLM region prototype 的 cosine：

$$
d_{icr}=1-q_i^\top p^v_{c,r}.
$$

从 support region dispersion 估计每类各向同性方差 `sigma_c^2`，并向跨类 pooled variance 收缩。1-shot 时主要使用 pooled variance，避免零方差假置信。

借鉴 Tip-Adapter 的指数 affinity，但 bandwidth 不手工搜索：

$$
a_{ic}=\frac{1}{R_c}\sum_r
\exp\left(-\frac{d_{icr}}{2\tilde\sigma_c^2}\right).
$$

对每个类使用 leave-one-region-out support score 构造正分布与可靠负分布：把一个 region 完整留出，用其余 region prototype 对该留出 region 内的 class-balanced sampled points 打分；被留出的 region prototype 不得参与自身点的 score。负分布只来自其他已知 Novel GT 和可靠 Base GT，绝不包含 `-1`。以一维、收缩方差的 Gaussian density ratio 得到 geometry log-likelihood ratio：

$$
\ell^g_{ic}
=\log p(a_{ic}\mid y=c)-\log p(a_{ic}\mid y\neq c).
$$

同时记录：

- class prototype dispersion；
- query 对该类 region prototype 的 score disagreement；
- leave-one-region-out AUROC/accuracy；
- cross-modal Recall@1 与 per-class alignment margin。

这些量组合成 `[0,1]` 的 `rho_ic` reliability。所有均值、方差、可靠性都是 support-derived buffer，不新增梯度参数。

### 5.6 将 geometry evidence 校准到 VLM logit 尺度

禁止执行：

$$
z' = z + \alpha\cdot \operatorname{cosine}.
$$

support 上分别统计：

- original VLM candidate-vs-source margin `m_vlm`；
- geometry LLR `ell_g`。

采用 out-of-fold leave-one-region-out 样本的稳健尺度比。每个 fold 的 `kappa` 只由其余 fit region 估计，再在被留出的 region 上记录 scale ratio；最终部署 buffer 由全部 support region 汇总：

$$
\kappa =
\frac{Q_{0.75}(|m^{vlm}|)}
{Q_{0.75}(|\ell^g|)+\epsilon},
$$

并用正确 support prediction 的 VLM margin `Q_0.90` 作为 residual cap `B`：

$$
e_{ic}=\operatorname{clip}(\kappa\rho_{ic}\ell^g_{ic},-B,B).
$$

必须在日志中同时输出 raw cosine、raw LLR、scaled LLR 和 VLM margin 的 median/MAD/Q90。scale-ratio 门槛在未参与当前 fold 拟合的 support region以及后续 frozen query 上计算，不能在用于求 `kappa` 的同一批数上自证。只有 scaled LLR 与 VLM margin 达到可比量级，才允许进入 residual。

这种形式可解释为 Product-of-Experts：

$$
p_{adapt}(c\mid i)\propto
p_{vlm}(c\mid i)\exp(e_{ic}),
$$

但实际实现只更新 VLM 提出的候选对，不构造新的全类 classifier。

### 5.7 VLM-authority 的零和 residual

对每个点，original VLM 提供 Novel top-2 候选。PTv3/shared-space 只评估这些候选，不允许从全部 Novel 类自由 argmax 后写回 logits。

现有 8→8→1 edge scorer 对每条 KNN edge 输出 `h_ij`，最后一层保持零初始化。先在 scene-local、同一 VLM Novel destination 且通过 boundary mask 的邻边上归一化聚合得到 point activity `h_i`，再定义 signed adapter activity：

$$
r_i=\tanh(h_i),
\qquad
\hat e_{ic}=r_i e_{ic}.
$$

初始化时 `r_i=0`，因此 delta 精确为 0。promotion evidence 使用 `max(0, hat e_ic)`。

#### Novel-to-Novel

- source：original VLM 当前 Novel top-1；
- destination：original VLM Novel top-2 中另一类；
- 仅当 calibrated geometry evidence 更支持 destination 时转移。

#### Base-to-Novel boundary

- source：original VLM overall top-1 Base 类；
- destination：original VLM 的最高 Novel candidate；
- destination 必须位于 original VLM Novel top-2；
- Base–Novel original logit gap 必须位于 support-derived 可恢复区间；
- geometry LLR、prototype uncertainty、local edge reliability 同时通过；
- 可靠 Base head/GT 不得强烈反对；
- `-1` 不提供 Base-safe 证据。

零和更新为：

$$
\beta_{ic}=\frac{1}{2}\max(0,\hat e_{ic}),
$$

$$
\Delta z_{i,c}=+\beta_{ic},
\qquad
\Delta z_{i,s}=-\beta_{ic}.
$$

因此 destination/source 的 log-odds 只增加 `hat e_ic`，其他类别不动。最终：

$$
z^{adapt}_i=z^{original}_i+\Delta z_i.
$$

### 5.8 PTv3 proxy affinity 只作用于 delta

复用当前 `k_neighbors=8`、坐标、offset、raw PTv3 cosine 和 learned edge probability。对具有相同 VLM Novel destination 的邻点构造归一化 affinity，且跨 PTv3 边界或 VLM candidate 不一致时权重为 0。

只做一步：

$$
\Delta z_i^{smooth}
=(1-\eta_i)\Delta z_i
+\eta_i\sum_{j\in\mathcal N(i)}A_{ij}\Delta z_j,
$$

其中 `eta_i` 由 edge reliability 控制并上限为 `0.25`。不迭代、不传播 original VLM feature、不修改 PS/AI prototype。

审计必须单独报告 boundary 与 interior 点的 benefit/harm，防止 picture、shower curtain 等薄/贴面类发生过平滑。

### 5.9 Capacity-preserving bridge

bridge 是 Adapter 结果进入现有 RCPL student interface 的路由，不是新的 pseudo-label algorithm。

| 原 candidate count | 升级版行为 |
|---:|---|
| 0 | 只有 original VLM Novel top-2 中至少两个 candidate 均有独立、校准后的有效证据时才建立 partial；否则继续 ignore |
| 1 | 完全不修改，不重开 singleton，不标记成 partial |
| 2 | 优先重加权；若新增/替换，最终 count 仍须 ≤3，且新 evidence 超过最弱项一个校准 margin |
| 3 | 只允许 replacement，不扩容；保留 top-3 calibrated candidate |
| >3 | 首版不处理，只审计 |

全程要求：

```text
hard_target_changes = 0
hard_checksum_delta = 0
candidate_count1_partial_violations = 0
rcpl_k_max = 3
```

### 5.10 两阶段 Adapter 拟合

为避免 residual objective 破坏刚学到的跨模态空间，使用固定两阶段而非联合大搜索。

#### Stage A：projection alignment

- 训练参数：两条低秩投影，共 `5,632` 参数；edge scorer 保持零输出。
- epoch：`10`。
- optimizer：Adam，`lr=5e-4`，`weight_decay=1e-4`。
- loss：

$$
L_A=L_{align}+0.5L_{cycle}+0.1L_{hardneg}.
$$

- checkpoint selection：先满足 per-class 安全条件，再最大化 macro leave-one-region-out Recall@1/margin；不以 support point micro accuracy 选模型。

#### Stage B：calibrated residual

- 冻结投影，重新确认 edge final layer 为零初始化。
- 训练参数：edge scorer，共 `72` 参数。
- epoch：`10`。
- optimizer：Adam，`lr=5e-4`，`weight_decay=1e-4`。
- loss：

$$
L_B=L_{odds}+0.25L_{candidate-rank}
+0.10L_{hardneg}+0.05L_{base-safe}+0.02L_{delta}.
$$

其中：

- `L_odds` 只优化 original VLM candidate pair 的 adapted log-odds；
- `L_candidate-rank` 只在 GT Novel 位于 original VLM Novel top-2 或已有合法 RCPL candidate 时计算；
- `L_base-safe` 只使用可靠 Base GT/Base head anchor；
- `L_delta` 约束 residual 能量；
- 所有 loss 先按类平均，再跨类平均。

epoch 0 identity 必须保留为合法回退。如果任何训练 epoch 的 held-out region net benefit 非正，选择 identity 而不是强行保存非零 Adapter。

### 5.11 首版不迁移的机制

以下机制有文献依据，但首轮不进入完整 UCGRA：

1. SSP 式 query self-support：可能与 AI 形成自增强错误环。若后续启用，只能由 **raw VLM 高置信** mask 生成、stop-gradient、最大 shrinkage 0.2，并且只供 Adapter 使用。
2. 完整 Gaussian Process：样本少但工程与 kernel calibration 复杂，首版只保留 variance/shrinkage。
3. FewCLIP 的大型 cross-attention：违反当前轻量与快速验证目标。
4. GeoPurify 式多轮 pooling：有过平滑风险，首版只做一步 delta aggregation。
5. 类别 text embedding：仓库虽可能间接包含 prompt score，但首版用 VLM point feature/prototype 即可；没有可靠导出接口时不强行加入。

---

## 6. 为什么这不是普通分类头、LoRA 或伪标签蒸馏

| 可能误解 | UCGRA 的实际约束 |
|---|---|
| 普通 Novel 分类头 | 没有可训练 `C_n×D` weight；destination 来自 original VLM Novel top-2；PTv3 只校准候选 log-odds |
| LoRA 微调 | PTv3/VLM backbone 均无 LoRA 参数；rank=8 只用于新增投影和 residual scorer 的容量约束 |
| pseudo-label distillation | GT 用于对齐 PTv3/VLM feature prototype 与拟合 evidence calibration，不是把离散 pseudo-label 回归到 PTv3 feature |
| 把 PS/AI 搬到 PTv3 空间 | PS/AI 继续使用 original VLM point feature、support prototype 与原阈值逻辑 |
| 独立 geometry classifier | geometry 不允许从 40 个 Novel 类自由输出新身份；只评价 VLM 已提出的候选 |

---

## 7. 代码改造计划

远端 worktree 很脏，已有实验文件与备份不得覆盖。建议新增版本化文件，保留当前 D2/PS-aware/V3U 作为冻结对照。

### 7.1 新文件

```text
pointcept/models/novel_class_adapter_ucgra.py
pointcept/engines/novel_adapter_ucgra_trainer.py
pointcept/engines/novel_adapter_ucgra_v3u_trainer.py
pointcept/engines/novel_adapter_ucgra_audit_trainer.py
configs/scannet200/novel_adapter_ucgra_v1_k5_regis1.py
configs/scannet200/novel_adapter_ucgra_v1_heldout_audit.py
tools/smoke_ucgra_adapter.py
tools/run_ucgra_support_fit_20260807.sh
tools/run_ucgra_frozen_audit_20260807.sh
tools/run_ucgra_full20_20260807.sh
```

### 7.2 函数级修改

| 位置 | 修改 |
|---|---|
| model `__init__` | 复用当前两条 rank=8 projection 与 8→8→1 edge scorer；不新增 class-specific parameter |
| model `forward` | 接收 region prototype、calibration buffer、original VLM top-k；输出 raw/scaled LLR、reliability、boundary delta、smoothed delta 与 rejection reason |
| trainer `_collect_support` | 同时保留原始 PS/AI point-weighted prototype和 Adapter region-balanced cache |
| trainer `_fit_adapter` | 实现 Stage A/Stage B，shot/region-level split，epoch-0 identity selection |
| trainer `_loss_for_record` | class-balanced alignment/cycle/odds/base-safe；明确排除 `labels==-1` |
| trainer `_save_checkpoint` | 保存 region cache、calibration buffer、support manifest、两阶段 selection report 与全部 SHA256 |
| V3U `_attach_adapter_view` | 只替换 side-view logits/mask；original VLM feature/prototype保持父类 authority |
| V3U `rcpl_fusion_adjust_target` | 调用唯一的 capacity-preserving bridge helper；禁止 audit/full 各写一份 |
| audit trainer | 只增加 metric hook，不 override forward/bridge 语义 |

### 7.3 必须消除 audit/full 双实现

`novel_adapter_ucgra_audit_trainer.py` 必须继承 full trainer，只覆盖统计和数据选择。核心 adapter forward 与 `rcpl_fusion_adjust_target()` 只能有一个实现。每次 smoke/audit/full/test 均打印：

```text
trainer class
trainer source SHA256
model source SHA256
resolved config SHA256
adapter checkpoint SHA256
geometry checkpoint SHA256
student/base checkpoint SHA256
support manifest SHA256
```

### 7.4 checkpoint schema

```text
version = ucgra_v1
state_dict
rank = 8
num_parameters = 5704
adapter_ptv3_region_proto
adapter_vlm_region_proto
adapter_region_class_id
adapter_region_shot_id
calibration_buffers
projection_selection_report
residual_selection_report
support_manifest
provenance_hashes
```

旧 Adapter checkpoint 不允许 `strict=False` 静默载入新模型。需要兼容时显式写转换脚本并记录来源；首轮建议从零/identity 初始化重新拟合 UCGRA。

---

## 8. 参数量、buffer 与计算预算

### 8.1 梯度参数

| 模块 | 参数计算 | 数量 |
|---|---:|---:|
| PTv3 low-rank projection | `64×8 + 8×64` | 1,024 |
| VLM low-rank projection | `512×8 + 8×64` | 4,608 |
| edge scorer | `8×8 + 1×8` | 72 |
| **总计** |  | **5,704** |

没有 class-specific trainable weight。Stage A 同时训练 `5,632`，Stage B 只训练 `72`，但 checkpoint 中总梯度参数仍为 `5,704`。

### 8.2 非梯度 buffer

ScanNet200 当前为 40 个 Novel 类、5-shot。若每 shot 最多 3 个 region，则上限 600 个 region prototype：

- raw PTv3 region prototype：约 `0.15 MiB` FP32；
- raw VLM region prototype：约 `1.17 MiB` FP32；
- projected prototype、class id、shot id、均值/方差/reliability：约 `0.3 MiB`；
- 总持久 buffer 预计 `<1.7 MiB`。

这些 support-derived 统计必须单独报告为 buffers，不能把 `5,704 parameters` 写成“模型全部状态只有 5,704 个数”。

### 8.3 推理计算

不对每点与 600 个 prototype 全量相乘。先由 original VLM 取 Novel top-2，再只 gather 这两个类的 region cache。KNN=8 已存在；新增 affinity 只传播一次 delta。这样复杂度与当前 Adapter 同量级，不引入大型 Cross-Attention。

---

## 9. 实验协议

### 9.1 锁定设置

```text
dataset               ScanNet200
shot                  5-shot
registration/support  regis1
seed                  5032528
batch_size            12
batch_size_val        1
batch_size_test       1
epoch                 20
eval_epoch            20
rcpl_k_max            3
GPU protocol          single physical GPU, default GPU4
```

只允许物理 GPU `4,5,6,7`。禁止 GPU `0-3`，不得终止其他用户进程。若 GPU4 被占用，则在 5/6/7 中选择空闲卡并保持单卡协议；不得为了并行而改成当前已经证明会改变训练轨迹的 3-GPU DDP。

### 9.2 冻结的现有资产

```text
Base-pretrained PTv3 geometry:
/duqifei/duqifei/fewshot/exp/scannet200/ptv3_bk/model/model_best.pth
SHA256: 09f5f6ceb08c2b93c657349e66f45bfbe9c59bc78235a1d4ec66bd55b4233301

V3U/base student initialization:
/duqifei/duqifei/fewshot/REQUIRED_CHECKPOINTS_FOR_NEW_SERVER_20260515/flat/
scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_regis1_20260509_attempt01_bs12_chunk32768__model_regis1_model_last.pth
SHA256: 027c04214764e2568ce2eda8e57b85c7d9b3bb3fbf62219a88a7776b6ac8bfb8

Current Adapter checkpoint for diagnostics only:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
codex_psaware_frozen_projection_nbmix_full_20260806_run1/
novel_class_adapter_psaware_v2_last.pth
SHA256: 76b3c40a71c28d7ca71a6635a621b6ce58b6becdc125b85f696145b8c9fc19cf
```

当前远端 fusion trainer SHA256：

```text
novel_adapter_v3u_fusion_trainer.py
2a6c97abcf0e7be918e7b500c9a6d065abb9f7d51e4576f71e6f6d0198db1b33

novel_adapter_v3u_fusion_audit_trainer.py
9d5dafc97c802589528d285583de6b050cc4bc73c5a7c0855995375e434e425b
```

本地 `.codex_remote_*` 镜像与上述远端 SHA256 一致；本地无点前缀的旧副本不是最新 authority。

### 9.3 端到端比较范围

正式 full20 只比较：

1. 已有 strict V3U/GFS-VL baseline，不重训；
2. 完整 UCGRA + 原 PS + 原 AI + 原 PTv3 student full20。

identity、关闭 boundary、关闭 affinity 等开关只在同一 frozen checkpoint 上做诊断，不启动多组 full20。只有完整方法先达到主结果门槛后，才考虑论文消融。

### 9.4 Stage 0：静态与 CPU unit test

必须通过：

```text
rank == 8
trainable parameter count == 5704
PTv3/VLM requires_grad == False
edge_up zero initialization
max_abs(adapted_logits - original_logits) == 0 at identity
labels == -1 never enters positive/negative loss
PS/AI prototype object identity/hash unchanged
count=1 never becomes partial
audit trainer uses exact full forward/bridge implementation
```

unit test 至少覆盖：

- 1-shot 单 region 的 split/shrinkage fallback；
- 5-shot 多 region 的等权聚合；
- PTv3/VLM 点数或 offset 不一致时 fail-fast；
- raw top-1 Base、VLM Novel top-2 有正确类时 boundary delta；
- reliable Base anchor veto；
- one-step affinity 不跨 scene/offset；
- hard target checksum 不变。

### 9.5 Stage 1：GPU smoke 与 support fit

先在物理 GPU4 跑：

1. 2 scene forward smoke；
2. Stage A 1 epoch；
3. Stage B 1 epoch；
4. 完整 10+10 epoch support fit。

support fit 的模型选择只使用 support 内 shot/region split。`data.val/origin_segment` 绝不用于反向传播、threshold、early stopping 或 checkpoint selection。

Stage A 最低门槛：

```text
mean diagonal-offdiag margin >= 0.10
5th percentile class margin > 0
macro cross-modal Recall@1 >= 0.80
no missing Novel class / no zero-variance unshrunk class
```

Stage B 最低门槛：

```text
held-out region known-point benefit/harm >= 1.5
Base-to-Novel FP increase <= 0.30 percentage points
epoch-0 identity retained as fallback
scaled geometry LLR and VLM margin Q75 ratio in [0.5, 2.0]
```

### 9.6 Stage 2：312-scene frozen held-out audit

冻结 UCGRA 后，在 `data.val` 上使用 `origin_segment` 只做评估。运行链：

```text
original raw VLM
→ UCGRA pre-PS
→ original PS with adapted mask
→ original AI with adapted mask
→ capacity-preserving bridge
```

同一个 Adapter checkpoint 依次执行下列无训练开关。它们是 frozen 机制诊断，不作为额外端到端 baseline：

| ID | calibration | Base→Novel | affinity step | bridge | 回答的问题 |
|---|---:|---:|---:|---:|---|
| F0 | off | off | off | off | original VLM reference |
| F1 | identity delta | off | off | off | 代码是否严格复现 F0 |
| F2 | on | off | off | off | calibrated Novel-to-Novel residual 是否避免 raw-cosine scale failure |
| F3 | on | on | off | off | raw Novel membership recall 是否首次变为正增益 |
| F4 | on | on | on | off | 一步 PTv3 affinity 是净化 interior 还是损伤 boundary |
| F5 | on | on | on | on | 完整 UCGRA 是否产生合法、可消费的 partial bandwidth |

若 F2 已发生尺度爆炸，不继续 F3；若 F3 membership 无增益，不以 affinity/bridge 掩盖；若 F4 boundary harm 超标，回退到 F3；只有 F5 通过全部门槛才进入 full20。

必须输出：

#### 对齐与校准

```text
point/origin alignment
prototype diagonal cosine and off-diagonal margin
macro/per-class cross-modal Recall@1
per-class prototype dispersion and reliability
raw cosine / raw LLR / scaled LLR / VLM margin quantiles
calibration AUROC, Brier score, ECE
```

#### pseudo-label stage quality

```text
Novel membership precision/recall/F1
Novel exact-class precision/recall/F1
known-point benefit/harm
Base-to-Novel FP
pre-PS flip count/fraction
PS benefit/harm
AI benefit/harm
per-class recall delta
boundary vs interior metrics
```

#### bridge 与 student bandwidth

```text
candidate_count before/after: 0/1/2/3/>3
candidate added/replaced/removed
known-Novel candidate hit
known-Base candidate FP
partial_loss_mass_before/after
adapter_supported_partial_loss_mass_ratio
student_consumed_partial_loss_mass_ratio
hard_target_changes
hard_checksum_delta
candidate_count1_partial_violations
```

进入 full20 的硬门槛：

```text
point/origin alignment                   = 100%
hard_target_changes                      = 0
hard_checksum_delta                      = 0
candidate_count1_partial_violations      = 0
raw Novel membership recall delta        > 0
known-point benefit/harm                 >= 1.5
post-AI benefit/harm                     >= 1.2
Base-to-Novel FP increase                <= 0.30 pp
adapter-supported partial mass ratio     >= 0.05
known-Novel bridge evidence              > 0
```

当前 partial mass ratio 为 `0.003004`，升级版至少需要提高约一个数量级才值得启动 full20。

### 9.7 Stage 3：matched full20

只在 Stage 2 全部通过后运行。训练时 Adapter、PTv3 geometry encoder 与 3D VLM 均冻结；只训练原 GFS-VL/PTv3 student。

接受标准：

```text
ΔmIoU-B >= -0.002
且
ΔmIoU-N >= +0.003 或 ΔHM >= +0.003
```

`+0.003` 表示绝对 `+0.3` percentage point。若只达到其中一个 Novel/HM 条件或增益接近门槛，不能立即声称有效，先用已有 regis2-5 baseline 资产做 support-seed 复验。

### 9.8 成功后的最小复验

若 regis1 full20 通过：

1. 固定所有方法超参数；
2. 仅替换 regis2-5 support list/seed；
3. 复用对应已有 baseline，不重训 baseline；
4. 报告 5 个 support seed 的 mean±std；
5. 对 scene/per-class paired delta 做 bootstrap 95% CI；
6. 若 CI 仍跨 0，只能表述为趋势。

---

## 10. 完整运行命令模板

以下命令在第 7 节计划文件实现后执行。所有 GPU 命令显式使用物理 GPU4；若 GPU4 非空闲，只能改为 5/6/7 中确认空闲的一张卡。

### 10.1 环境变量

```powershell
$repo = "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp"
$root = "/duqifei/duqifei/fewshot"
$py = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
$gpu = "4"
```

### 10.2 只读检查 GPU，不终止进程

```powershell
ssh a800 "nvidia-smi -i 4,5,6,7 --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv"
ssh a800 "nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name,used_memory --format=csv"
```

若目标卡上存在其他用户计算进程，换用另一张允许卡；不得 kill。

### 10.3 编译与 unit smoke

```powershell
ssh a800 "cd $repo && CUDA_VISIBLE_DEVICES=$gpu $py -m py_compile pointcept/models/novel_class_adapter_ucgra.py pointcept/engines/novel_adapter_ucgra_trainer.py pointcept/engines/novel_adapter_ucgra_v3u_trainer.py pointcept/engines/novel_adapter_ucgra_audit_trainer.py configs/scannet200/novel_adapter_ucgra_v1_k5_regis1.py configs/scannet200/novel_adapter_ucgra_v1_heldout_audit.py"

ssh a800 "cd $repo && CUDA_VISIBLE_DEVICES=$gpu $py tools/smoke_ucgra_adapter.py --rank 8 --shared-dim 64 --edge-k 8 --require-zero-identity --require-hard-checksum"
```

### 10.4 1-epoch support smoke

```powershell
$tag = "ucgra_v1_support_smoke_k5_regis1_20260807"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpu ALIGN_EPOCHS=1 RESIDUAL_EPOCHS=1 bash tools/run_ucgra_support_fit_20260807.sh"
```

检查：

```powershell
ssh a800 "tail -n 160 $root/logs/$tag/$tag.train.out"
ssh a800 "cat $repo/exp/scannet200/$tag/ucgra_support_fit_report.json"
```

### 10.5 完整 10+10 support fit

```powershell
$tag = "ucgra_v1_support_full_k5_regis1_20260807"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpu ALIGN_EPOCHS=10 RESIDUAL_EPOCHS=10 bash tools/run_ucgra_support_fit_20260807.sh"
```

预期 Adapter checkpoint：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
ucgra_v1_support_full_k5_regis1_20260807/novel_class_adapter_ucgra_v1_last.pth
```

### 10.6 2-batch frozen audit smoke

```powershell
$adapter = "$repo/exp/scannet200/ucgra_v1_support_full_k5_regis1_20260807/novel_class_adapter_ucgra_v1_last.pth"
$tag = "ucgra_v1_heldout_smoke_k5_regis1_20260807"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpu ADAPTER_CHECKPOINT=$adapter AUDIT_MAX_BATCHES=2 bash tools/run_ucgra_frozen_audit_20260807.sh"
```

### 10.7 312-scene frozen audit

```powershell
$tag = "ucgra_v1_heldout_full_k5_regis1_20260807"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpu ADAPTER_CHECKPOINT=$adapter AUDIT_MAX_BATCHES=-1 bash tools/run_ucgra_frozen_audit_20260807.sh"
```

预期报告：

```text
$repo/exp/scannet200/$tag/ucgra_frozen_quality_audit.json
$root/logs/$tag/$tag.audit.out
```

### 10.8 full20 启动

```powershell
$tag = "ucgra_v1_matched_full20_k5_regis1_20260807"
ssh a800 "mkdir -p $root/logs/$tag"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpu NUM_GPUS=1 EPOCHS=20 ADAPTER_CHECKPOINT=$adapter nohup bash tools/run_ucgra_full20_20260807.sh > $root/logs/$tag/launcher.out 2>&1 < /dev/null &"
```

启动后立即只检查一次：

```powershell
ssh a800 "cat $root/logs/$tag/start_$tag.status"
ssh a800 "ps -ef | grep $tag"
ssh a800 "nvidia-smi -i $gpu --query-gpu=index,memory.used,utilization.gpu --format=csv"
ssh a800 "tail -n 120 $root/logs/$tag/$tag.train.out"
```

若 SSH 启动返回超时，先做上述检查，禁止直接重复启动同一 tag。

### 10.9 小时级前台等待

用户指定的等待粒度为 3600 秒。确认训练已经真实占用目标 GPU 后，Codex 前台使用：

```powershell
Start-Sleep -Seconds 3600
```

睡眠结束后检查一次：

```powershell
ssh a800 "tail -n 160 $root/logs/$tag/$tag.train.out"
ssh a800 "cat $root/logs/$tag/done_$tag.status"
ssh a800 "nvidia-smi -i $gpu --query-gpu=index,memory.used,utilization.gpu --format=csv"
```

若尚未完成，再执行下一次：

```powershell
Start-Sleep -Seconds 3600
```

不得用 60 秒短轮询代替小时级等待，也不得在等待期间启动第二个同 tag 进程。

### 10.10 失败与恢复

失败时先保存并检查：

```text
last 300 log lines
CUDA OOM/traceback
start/done status
GPU activity marker
latest student checkpoint
adapter checkpoint SHA256
resolved config SHA256
```

只有同一代码/config/checkpoint provenance 完全一致时才从最近 student checkpoint 恢复：

```powershell
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpu NUM_GPUS=1 EPOCHS=20 ADAPTER_CHECKPOINT=$adapter RESUME=1 bash tools/run_ucgra_full20_20260807.sh"
```

不得通过换 seed、换 DDP 卡数或静默降低 batch size 来“修复”失败后再与 strict baseline 比较。

---

## 11. 日志、checkpoint 与结果路径

### 11.1 已有 baseline 与当前 Adapter

```text
Strict baseline summary:
/duqifei/duqifei/fewshot/logs/v3u_identity_strict_full20_20260803/
summary_codex_v3u_identity_strict_full20_20260803_run1.txt

Current preserve-first checkpoint:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
codex_plan31_adapter_preserve_full20_20260804_run1/model/regis1_model_last.pth

Current preserve-first test log:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
codex_plan31_adapter_preserve_full20_20260804_run1/final_test/test.log

Current full held-out audit JSON:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
codex_heldout_bridge_audit_20260807_full_regis1_gpu6/
v3u_fusion_frozen_quality_audit.json
```

### 11.2 UCGRA 预定路径

```text
Support fit:
$repo/exp/scannet200/ucgra_v1_support_full_k5_regis1_20260807/

Frozen audit:
$repo/exp/scannet200/ucgra_v1_heldout_full_k5_regis1_20260807/

Full20:
$repo/exp/scannet200/ucgra_v1_matched_full20_k5_regis1_20260807/

Logs:
$root/logs/<same-tag>/
```

每个目录必须包含：command、resolved config、source/checkpoint hashes、support manifest、runtime report、quality audit、checkpoint 与 final metric summary。

---

## 12. 结果记录模板

### 12.1 Prototype 与 calibration

| 指标 | 当前 Adapter | UCGRA | 通过门槛 |
|---|---:|---:|---:|
| point/origin alignment | 100% | 待跑 | 100% |
| diagonal cosine | 0.95717 | 待跑 | 仅诊断，不以越高越好 |
| diag-offdiag margin | 0.16620 | 待跑 | ≥0.10 且 P5>0 |
| macro cross-modal R@1 | 未记录 | 待跑 | ≥0.80 |
| LORO calibration AUROC | 未记录 | 待跑 | 待 support 报告 |
| scaled LLR/VLM margin Q75 ratio | 未记录 | 待跑 | `[0.5,2.0]` |

### 12.2 Pseudo-label quality

| stage | 方法 | Novel membership P/R/F1 | Novel exact P/R/F1 | B→N FP | benefit/harm |
|---|---|---|---|---:|---:|
| raw | original VLM | 待补 precision/F1 | R=0.548698 | 0.111851 | reference |
| pre-PS | current Adapter | membership R=0.650815 | R=0.548371 | 0.111851 | 54,407/56,412 |
| pre-PS | UCGRA | 待跑 | 待跑 | 待跑 | 待跑 |
| PS | original/current/UCGRA | 待跑 | 待跑 | 待跑 | 待跑 |
| AI | original/current/UCGRA | 待跑 | 待跑 | 待跑 | 待跑 |

### 12.3 Bridge 与 bandwidth

| 指标 | 当前 | UCGRA | 门槛 |
|---|---:|---:|---:|
| candidate added | 151 | 待跑 | 非零且净收益 |
| known-Novel bridge hit | 75 | 待跑 | >0 |
| Adapter partial mass ratio | 0.003004 | 待跑 | ≥0.05 |
| count=1 partial violation | 0 | 待跑 | 0 |
| hard target changes | 0 | 待跑 | 0 |
| hard checksum delta | 0 | 待跑 | 0 |

### 12.4 最终结果

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM | ΔB | ΔN | ΔHM |
|---|---:|---:|---:|---:|---:|---:|---:|
| strict V3U baseline | 0.6768 | 0.3309 | 0.4037 | 0.4445 | 0 | 0 | 0 |
| current Adapter preserve-first | 0.6767 | 0.3310 | 0.4038 | 0.4446 | -0.0001 | +0.0001 | +0.0001 |
| full UCGRA | 待跑 | 待跑 | 待跑 | 待跑 | 待跑 | 待跑 | 待跑 |

---

## 13. 停止条件与后续决策

### 13.1 立即停止当前实现路线

出现任一项即停止，不通过扩大 rank 或搜索 threshold 补救：

1. scaled LLR 仍明显压过 VLM margin，或校准在 support LORO 上不稳定；
2. Base-to-Novel branch 仍使 raw membership recall 完全不变；
3. known-point 或 post-AI benefit/harm 未达到门槛；
4. Base-to-Novel FP 增幅超过 `0.30 pp`；
5. partial mass ratio 仍低于 `0.05`；
6. count=1 partial、hard target 或 checksum 不变量被破坏；
7. full20 的 mIoU-N 与 HM 均未达到 `+0.003`，或 mIoU-B 下降超过 `0.002`。

### 13.2 值得继续研究的条件

本方法值得继续一次严格实现与验证，原因不是当前最终指标已经提升，而是：

- 跨模型 prototype alignment 已有明确 held-out 结构证据；
- 当前失败可以定位到 score calibration、Base–Novel routing 和 student bandwidth，而非笼统的“rank=8 不够”；
- 相关工作对概率 prototype、冻结 prior、proxy affinity 与 calibrated residual 分别提供了独立支持；
- 升级不增加梯度参数，不破坏原 GFS-VL 主体，验证成本可控。

继续研究的上限应是“实现 UCGRA → frozen gate → 一次 matched full20”。如果仍不能把 alignment 转化为 `mIoU-N/HM` 增益，应把结论收束为：

> PTv3–VLM 共享表示在 few-shot support 上是可学习的，但在当前 GFS-VL/V3U candidate topology 与 student partial-loss interface 下，经过严格校准和安全路由后仍无法形成足够的有效监督。此时不应继续增加 Adapter 容量，而应转向重构 candidate/student interface，或放弃该路线。

### 13.3 当前可声明与不可声明

可声明：

- 当前 rank=8 Adapter 能在 held-out 数据上形成非平凡 PTv3–VLM prototype alignment；
- 当前 preserve-first 接口能保持 hard target 与 baseline 性能；
- 现有瓶颈是 membership/routing/bandwidth，而不是简单参数不足；
- 文献和直接负实验共同支持对 geometry evidence 做 logit-scale calibration。

不可声明：

- 当前 Adapter 已提高 GFS-VL；
- prototype cosine 高就证明最终 segmentation 会提高；
- UCGRA 在尚未运行前“能够”提高 mIoU-N/HM；
- 2D FewCLIP/ProxyCLIP 的收益可直接迁移到 3D；
- `-1` 是真实背景；
- 该方法是 LoRA、独立分类头或传统 pseudo-label distillation。

---

## 14. Claim–evidence map

| Claim | Evidence | 状态 |
|---|---|---|
| PTv3/VLM 共享空间可学 | held-out diagonal `0.95717`、margin `0.16620` | 已支持 |
| 当前 residual 改善 raw Novel membership | recall `0.650815→0.650815` | 不支持 |
| 当前 Adapter 已改善最终结果 | `+0.0001` 量级且 fair control 为 identity | 不支持 |
| raw prototype cosine 不应直接加到 VLM score | 2607.15331 的 `-4.89 mIoU-N` 与尺度分析 | 直接外部证据；需本仓库复核 |
| region-balanced uncertainty calibration 可改善当前 Adapter | FewCLIP/PANet/Tip-Adapter/GP-Adapter + 当前单均值缺陷 | 合理假设，待实验 |
| PTv3 affinity 一步传播可提高局部一致性 | ProxyCLIP/GeoPurify + 当前 edge 结构 | 合理假设，待 boundary audit |
| UCGRA 能提高 mIoU-N/HM | 尚无升级版 full20 | 未验证 |

---

## 15. 参考文献

1. An et al. **Generalized Few-shot 3D Point Cloud Segmentation with Vision-Language Model (GFS-VL)**. arXiv:2503.16282. https://arxiv.org/abs/2503.16282
2. Gah and Owusu. **Training-Free Open-Vocabulary 3D Point-Cloud Segmentation on the Generalized Few-Shot Benchmark**. arXiv:2607.15331, 2026 preprint. https://arxiv.org/abs/2607.15331
3. Liu et al. **Probabilistic Prototype Calibration of Vision-Language Models for Generalized Few-shot Semantic Segmentation (FewCLIP)**. ICCV 2025. https://arxiv.org/abs/2506.22979
4. Zhang et al. **Tip-Adapter: Training-free Adaption of CLIP for Few-shot Classification**. ECCV 2022. https://arxiv.org/abs/2207.09519
5. Gao et al. **CLIP-Adapter: Better Vision-Language Models with Feature Adapters**. IJCV. https://arxiv.org/abs/2110.04544
6. Yu et al. **Task Residual for Tuning Vision-Language Models**. CVPR 2023. https://arxiv.org/abs/2211.10277
7. Wang et al. **PANet: Few-Shot Image Semantic Segmentation with Prototype Alignment**. ICCV 2019. https://arxiv.org/abs/1908.06391
8. Fan et al. **Self-Support Few-Shot Semantic Segmentation**. ECCV 2022. https://arxiv.org/abs/2207.11549
9. Lan et al. **ProxyCLIP: Proxy Attention Improves CLIP for Open-Vocabulary Segmentation**. ECCV 2024. https://arxiv.org/abs/2408.04883
10. Dou et al. **GeoPurify: A Data-Efficient Geometric Distillation Framework for Open-Vocabulary 3D Segmentation**. ICLR 2026. https://arxiv.org/abs/2510.02186
11. Yang et al. **RegionPLC: Regional Point-Language Contrastive Learning for Open-World 3D Scene Understanding**. CVPR 2024. https://arxiv.org/abs/2304.00962
12. Peng et al. **OpenScene: 3D Scene Understanding with Open Vocabularies**. CVPR 2023. https://arxiv.org/abs/2211.15654
13. Saito et al. **GP-Adapter: Gaussian Process CLIP-Adapter for Few-Shot Out-of-Distribution Detection**. IJCNN 2026. https://arxiv.org/abs/2606.07102
14. Hu et al. **LoRA: Low-Rank Adaptation of Large Language Models**. ICLR 2022. https://arxiv.org/abs/2106.09685

---

## 16. 实施顺序清单

- [ ] 新增 UCGRA model/trainer/config，不覆盖现有实验文件。
- [ ] 将 audit trainer 改为只加统计，核心 forward/bridge 与 full trainer 共用。
- [ ] 实现 region cache、shot/region equal weighting 与 1-shot shrinkage fallback。
- [ ] 实现 Stage A 双向 alignment/cycle，并验证 macro/per-class 指标。
- [ ] 实现 support-only LLR calibration 与 VLM margin scale matching。
- [ ] 实现 VLM top-2 authority 的 Novel-to-Novel 与 Base-to-Novel 零和 residual。
- [ ] 将现有 edge/KNN 改为一次 class-consistent delta aggregation。
- [ ] 实现 capacity-preserving bridge 与 hard checksum invariant。
- [ ] CPU/unit smoke。
- [ ] GPU 1-epoch smoke，只用物理 GPU4/5/6/7。
- [ ] 完整 support fit。
- [ ] 312-scene frozen audit。
- [ ] 只有全部 gate 通过才启动 single-GPU matched full20。
- [ ] 长任务使用 `Start-Sleep -Seconds 3600` 小时级等待。
- [ ] 填写第 12 节结果表，再决定是否扩展 regis2-5。
