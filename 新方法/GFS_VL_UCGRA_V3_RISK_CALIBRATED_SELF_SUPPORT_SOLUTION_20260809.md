# GFS-VL UCGRA v3：风险校准自支持语义仲裁解决方案

> 日期：2026-08-09  
> 数据集与协议：ScanNet200，5-shot，`regis1`，复用现有 strict V3U baseline  
> 方案简称：UCGRA v3 / RCSSA（Risk-Calibrated Self-Support Semantic Arbitration）  
> 文档状态：实现前锁定版；本文通过校验后才允许修改代码和启动实验  
> 硬件约束：所有训练、伪标签生成与评估仅使用物理 GPU `4,5,6,7`

## 0. 决策摘要

当前 UCGRA v2g 不是“对齐没有学会”，而是“学会的对齐没有作用在真正缺失的决策面上”。现有 rank-8 Adapter 已将 PTv3/VLM 同类 Novel prototype 对齐到较好的共享空间，但其有效 residual 被限制在原始 VLM Novel top-2 内部，因此只能修正少量 Novel-to-Novel 类别身份，理论上和实证上都无法改善 Base/Novel membership。

本轮不扩大 rank，不引入 Cross-Attention，不重训 VLM/PTv3，也不把 `-1` 当背景负样本。解决方案是将 Adapter 升级为一个受风险约束的 Base-vs-Novel 语义仲裁器：

1. 保留现有 rank-8 PTv3/VLM 投影和已验证的 prototype 对齐。
2. 使用冻结 PTv3 Base head 的完整 logits 计算 energy，以可靠 Base GT 建立 conformal Base evidence，替换覆盖不足的 Base prototype cache 和不可靠的 max-softmax gate。
3. Novel 类身份只取自 original VLM 的 best-Novel 类，不允许 PTv3 或 Adapter创造类别。
4. 仅从 original VLM 高置信 query seeds 构造 stop-gradient self-support prototype，并使用 support prototype、方差和一致性进行 capped shrinkage。
5. 复用坐标 KNN、PTv3/VLM affinity，仅做一步 class-consistent residual propagation，不传播离散标签，不改写 VLM feature。
6. 用一个全类别共享、零初始化的 `12 -> rank 8 -> 1` scorer 生成 Base-vs-Novel 仲裁分数；它只控制 best-Base/best-Novel 两个 original VLM logits 间的有界零和 residual。
7. residual 在 PS 前生效；PS/AI 继续使用原始 VLM 点特征、原始 VLM support prototype 和原有逻辑。
8. 只有 full frozen audit 同时证明 membership、benefit/harm、Base 风险和 student-consumable bridge 均通过，才允许启动唯一一次 matched `full20`。

该组合直接针对 v2g 已观测到的三个瓶颈：membership 决策面缺失、Base cache 覆盖不足、有效证据无法进入学生监督。它是当前最有希望的修复方向，但不能预先承诺“大幅提升”；提升幅度必须由 frozen audit 和 matched full20 决定。

---

## 1. 当前事实与失败机制

### 1.1 已复用的 strict baseline

baseline 已完成，不重新训练：

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Strict V3U baseline | 0.6768 | 0.3309 | 0.4037 | 0.4445 |

baseline provenance 继续使用现有实验资产，不允许换 checkpoint、support seed、数据划分、batch size 或评估脚本后再进行比较。

### 1.2 v2g 已经成功的部分

| 指标 | v2g 结果 | 结论 |
|---|---:|---|
| Adapter 参数量 | 5,704 | 轻量、rank=8 |
| 同类 PTv3/VLM prototype cosine | 0.960333 | 同类对齐成功 |
| diagonal-off-diagonal margin | 0.358713 | 类间仍可区分 |
| region forward accuracy | 0.848889 | PTv3 到 VLM prototype 可用 |
| region reverse accuracy | 0.960000 | VLM 到 PTv3 prototype 可用 |
| region cycle accuracy | 0.817778 | region-level 双向一致性可用 |

因此，不应通过增加 rank、增加共享维度或重新训练大型模块来“修复对齐”。当前证据不支持参数量不足这一判断。

### 1.3 v2g 的结构性失败

| 现象 | 实测 | 根因 |
|---|---:|---|
| Raw Novel membership recall | `0.650642 -> 0.650642` | residual 仅在 Novel top-2 内换类 |
| Raw Novel exact recall | `0.547849 -> 0.548495` | 只获得 `+0.0646 pp` 的 Novel identity 修正 |
| AI Novel exact recall | `0.671001 -> 0.671571` | 小增益能经过 PS/AI，但规模太小 |
| Raw benefit/harm | `12648/8684=1.4565` | 未达到预设 `1.5` |
| Base cache 覆盖 | 12 个 Base 类 | 无法建立广泛 Base 边界模型 |
| 独立 Base holdout | 527 个候选、0 个可接受 | v2g 边界规则不能泛化 |
| `base_conflict_cap` | `-1e-6` | 风险校准正确地关闭了全部边界迁移 |
| hard target/checksum change | 0/0 | 证据没有形成新的离散学生监督 |
| bridge partial-loss mass | 0 | 学生没有消费新的边界证据 |

当前逻辑可写为：

```text
original top-1 已是 Novel
    -> 允许在 original Novel top-2 中做零和换类
original top-1 是 Base
    -> Base-to-Novel proposal 被 holdout gate 全部否决
```

所以 raw Novel membership 不变并非偶然，而是现有可执行路径的必然结果。

### 1.4 不能采用的“修复”

以下做法不能解决已定位的问题，或会破坏实验有效性：

1. 增大 rank/shared dimension：对齐已经成功，membership 接口仍然不存在。
2. 放宽 `base_conflict_cap`：独立 Base holdout 已证明会违反 Base 风险约束。
3. 将所有 `-1` 当背景负样本：`-1` 是未知/忽略区域，不是真实负类。
4. 直接把 PTv3-prototype cosine 加到 VLM logits：两者尺度不同，且容易把 support prototype 变成独立分类器。
5. 用 adapted mask 反复生成 query prototype：会与 AI 形成确认偏差反馈环。
6. 修改 PS/AI 到 PTv3 空间：违反原 GFS-VL 数据流和本方法边界。
7. 未通过 frozen gate 就跑 full20：无法区分 Adapter 无效与学生训练噪声。

---

## 2. 文献依据到当前问题的具体映射

本文只迁移能够直接修复当前瓶颈的机制，不照搬完整网络。

| 文献思想 | 对当前问题的作用 | 本方案中的受限迁移 |
|---|---|---|
| Open-V：Base/Novel semantic arbitration | 当前缺少显式 membership 决策面 | 将 original VLM best-Base 和 best-Novel 构造成逐点二元仲裁对 |
| BAM：冻结 Base learner 与 few-shot learner 自适应融合 | PTv3 Base learner 的数据集知识尚未真正参与边界判断 | 使用冻结 Base head energy 作为 Base membership evidence，不让 Base head输出 Novel 类 |
| Energy-based OOD Detection | max-softmax 不能可靠表示 Base/OOD | 使用 `-T logsumexp` 和 split-conformal Base p-value，而非 max-softmax |
| FewCLIP / GP-Adapter | few-shot prototype 均值在小样本下方差大 | region-balanced 方差、query uncertainty 和 capped prototype shrinkage |
| Self-Support FSS | 高置信 query 可补充 support prototype 的场景适配性 | 仅使用 original VLM seeds、stop-gradient、每类每场景低权重更新 |
| ProxyCLIP / GeoPurify | 冻结几何模型的空间 correspondence 可净化 VLM 局部证据 | PTv3/VLM KNN affinity 只做一步 residual propagation，不替换 VLM feature |
| LaplacianShot | prototype unary 与 query graph consistency 可联合 | 采用一次 Jacobi/Laplacian 更新，不做多轮 transductive label propagation |
| Prediction Calibration for GFSS | GFSS 更适合 score-level calibration | 只校准 pairwise logits，不融合或重训分类器参数 |
| Training-Free OV 3D GFSS | raw prototypical fusion 可能退化，一致性证据更稳健 | 不直接加 raw cosine；先标准化、风险校准，再做 bounded residual |
| Tip-Adapter | cache residual 应保留 pretrained prior | original VLM logits 始终保留，新增分支零初始化且有最大 residual cap |

2026 年的 Open-V、Training-Free OV 3D、GeoPurify 和 GP-Adapter 属于较新的论文或预印本，其数值不能直接外推到当前 3D GFS-VL 设置；本文只借鉴机制，所有有效性声明都必须由本仓库实验重新验证。

---

## 3. 方法边界与不变量

UCGRA v3 必须同时满足以下条件：

1. Novel-Base Mix、原始 PS、原始 AI、最终 PTv3 student 微调流程保持不变。
2. Adapter 插入点固定为 frozen VLM original logits 产生后、PS 前。
3. geometry encoder 使用 Base-pretrained、尚未 Novel 微调的 PTv3 checkpoint。
4. PTv3、PTv3 Base head、3D VLM 全部冻结；仅训练 Adapter 新增参数。
5. PTv3/VLM 点数、坐标、offset、scene 边界必须逐批验证；不得假设 feature row 天然对应。
6. PS/AI 仍读取 original VLM `all_feats` 和 original support prototype；Adapter shared feature 不进入 PS/AI 内部。
7. Novel 类身份 `c_N` 只能来自 original VLM Novel logits 的 argmax/top-k。
8. Base 类身份 `c_B` 只能来自 original VLM Base logits 的 argmax；PTv3 Base head 只给 membership/风险证据。
9. `-1` 只作为 ignore，不参与 Base/Novel 正负监督和阈值拟合。
10. query self-support 不读取 query GT、`origin_segment`、PS/AI 输出或 adapted prediction。
11. residual 必须为 Base/Novel pair 内零和变化，所有其他类 logits 原样保留。
12. 新 residual scorer 最后一层严格零初始化；加载模型后关闭 scorer 时必须逐 bit 恢复 original logits。
13. rank 固定为 8，不进行大型超参数搜索。

---

## 4. 真实数据流与插入位置

### 4.1 Support fit

```text
few-shot Novel support GT
    -> 冻结 PTv3 点特征 P_s
    -> 冻结 VLM 点特征 V_s 和 original logits Z_s
    -> 使用同一 Novel GT 分区/分 shot 池化
    -> rank-8 双分支 prototype alignment

reliable NB-Mix/Base-train GT（只取明确 Base 标签）
    -> 冻结 PTv3 Base head logits B_s
    -> Base energy reference / conformal calibration
    -> 与 Novel support 的已知点共同训练 class-agnostic pairwise scorer
    -> 独立 scene/shot holdout 选择风险阈值
```

### 4.2 Query / NB-Mix inference

```text
Novel-Base Mix 场景
    -> frozen VLM: V_i, original logits z_i
    -> frozen PTv3: P_i, frozen Base-head logits b_i
    -> correspondence assertions
    -> rank-8 shared features
    -> original VLM best-Base / best-Novel pair
    -> Base energy evidence
    -> original-VLM-only self-support shrinkage
    -> one-step class-consistent geometry propagation
    -> rank-8 pairwise arbitration score
    -> bounded zero-sum Base<->Novel residual
    -> adapted logits / adapted Novel mask
    -> 原 PS（仍用 original VLM feature/prototype）
    -> 原 AI（仍用 original VLM feature/prototype）
    -> 原 PTv3 student fine-tuning
```

### 4.3 仓库中的合法插入点

现有 `pointcept/engines/novel_adapter_v3u_fusion_trainer.py::_attach_adapter_view` 已提供：

```text
ptv3_features
base_anchor_logits = frozen_base_head(ptv3_features)
coords
offsets
original VLM logits = ret_dict["seg_scores"]
original VLM point features = ret_dict["all_feats"]
```

UCGRA v3 在这个函数内调用 Adapter。只允许新增 `base_anchor_logits` 参数并消费 Adapter 标准输出，不允许在 fusion trainer 中重新实现一份不同的 residual 公式。audit trainer 必须复用同一 forward/output contract。

---

## 5. 记号

对点 `i`：

| 记号 | 含义 |
|---|---|
| `P_i in R^{d_P}` | frozen PTv3 点特征，当前 ScanNet 配置 `d_P=64` |
| `V_i in R^{d_V}` | frozen 3D VLM 语言对齐点特征，当前配置 `d_V=512` |
| `z_i in R^{C_B+C_N}` | original VLM logits |
| `b_i in R^{C_B}` | frozen PTv3 Base head logits |
| `A_P(P_i), A_V(V_i)` | rank-8 投影后的 64 维归一化 shared feature |
| `c_B(i)` | original VLM best-Base 类 |
| `c_N(i)` | original VLM best-Novel 类 |
| `g_i=z_i[c_N]-z_i[c_B]` | original Base/Novel pair gap；正值倾向 Novel |
| `E_i` | PTv3 Base-head energy |
| `q_c^P,q_c^V` | original VLM seeds 池化的 query self-support prototype |
| `p_c^{P,s},p_c^{V,s}` | few-shot GT support prototype |
| `x_i in R^{12}` | 标准化后的仲裁证据向量 |
| `r_i` | rank-8 scorer 的 class-agnostic Novel evidence logit |
| `beta_i` | 加到 Novel、从 Base 减去的 bounded residual |

---

## 6. UCGRA v3 / RCSSA 具体实现

### 6.1 rank-8 双分支跨模态对齐

保持现有 D2/UCGRA 投影：

```text
A_P(P) = normalize(W_P_up W_P_down P)
A_V(V) = normalize(W_V_up W_V_down V)
rank(W_*_up W_*_down) <= 8
shared_dim = 64
```

Novel support prototype 使用同一份 GT、按 scene/shot/connected region 池化，避免大物体点数支配均值：

```text
p_c^{P,s} = normalize(mean_r A_P(pool(P_s, GT=c, region=r)))
p_c^{V,s} = normalize(mean_r A_V(pool(V_s, GT=c, region=r)))
```

Stage A loss 沿用双向 prototype alignment 和 leave-one-region-out cycle loss：

```text
L_align = L_diag + 0.5 L_symmetric_CE + 0.5 L_cycle
```

验收重点不是 cosine 越高越好，而是同类高于异类、跨 shot/region 能泛化。

### 6.2 Base-head energy 与 split-conformal Base evidence

不再将 Base-head `max softmax` 当作 Base 置信度。对冻结 Base logits 计算：

```text
E_i = -T_E * logsumexp(b_i / T_E)
T_E = 1.0
```

energy 越低，越像 Base in-distribution。只从训练侧可靠 Base GT 收集 calibration energy；标签为 `-1`、Novel 或无法对应的点全部排除。为避免同一场景的大量相关点虚增样本，先按 scene、GT Base class 和 region 做 capped sampling，再建立全局 empirical reference。

对 query energy 计算有限样本 conformal Base p-value：

```text
p_B(i) = (1 + sum_j 1[E_j^base >= E_i]) / (N_base + 1)
s_E(i) = clip(-log p_B(i) / -log p_floor, 0, 1)
p_floor = 1 / (N_base + 1)
```

解释：`p_B` 大表示该点与可靠 Base energy 分布相容；`s_E` 大表示 frozen Base learner 将该点视为 Base-OOD。此证据只参与 membership 仲裁，不产生任何 Novel class logit。

额外保存 predicted-Base-class-conditioned reference；当某个 Base 类的 calibration region 数不少于 8 时使用 class-conditioned p-value，否则回退到 global reference。这样避免 v2g 必须为所有 Base 类建立 VLM prototype cache 的覆盖问题。

### 6.3 original-VLM-only self-support prototype

对每个 query scene，先由 original VLM 定义 best-Novel `c_N(i)` 和 pair probability：

```text
p_pair_N(i) = sigmoid(g_i / T_pair)
T_pair = 1.0
```

候选 seed 必须同时满足：

```text
original global top-1 是 Novel 类 c
p_pair_N >= tau_seed
Base conformal p_B <= 0.10
KNN 内 same best-Novel 比例 >= 0.75
```

`tau_seed` 由 support 中“best-Novel 等于 GT”的点的第 10 百分位确定，并裁剪到 `[0.70,0.95]`。这是一次 support-derived calibration，不是 query 超参数搜索。

每类每 scene 最多保留 512 个 seed；不足 16 个时禁用该类 query prototype。所有 seed mask、feature pooling 和 reliability 均 `detach()` / `no_grad()`：

```text
q_c^P = normalize(mean_{i in seed_c} A_P(P_i))
q_c^V = normalize(mean_{i in seed_c} A_V(V_i))
```

以 seed 内离散度、跨模态 prototype agreement、seed 数量构造可靠度：

```text
R_count = min(1, n_c / 64)
R_var   = exp(-0.5 * (var_P + var_V) / tau_var)
R_cross = max(0, cosine(q_c^P, q_c^V))
R_c     = R_count * R_var * R_cross
rho_c   = min(0.35, 0.35 * R_c)
```

使用 uncertainty-aware shrinkage：

```text
p_c^{P,*} = normalize((1-rho_c) p_c^{P,s} + rho_c q_c^P)
p_c^{V,*} = normalize((1-rho_c) p_c^{V,s} + rho_c q_c^V)
```

若 query prototype 与 support prototype 的 cosine 低于该类 leave-one-region-out support cosine 的第 5 百分位，则令 `rho_c=0`。adapted mask、PS mask、AI mask 和 query GT 均不得参与该步骤。

### 6.4 跨模态 geometry unary

对 original VLM best-Novel 类 `c_N(i)` 计算：

```text
m_PV(i) = cosine(A_P(P_i), p_{c_N}^{V,*})
m_PP(i) = cosine(A_P(P_i), p_{c_N}^{P,*})
m_VV(i) = cosine(A_V(V_i), p_{c_N}^{V,*})
m_i     = 0.50 m_PV + 0.25 m_PP + 0.25 m_VV
```

其中 `m_PV` 是本方法的核心跨模型连接：PTv3 点几何特征与 VLM Novel prototype 在共享空间中匹配。`m_PP` 和 `m_VV` 只作为稳定性证据，不替代 `m_PV`。

geometry class margin 仍在 original VLM best-Novel identity 条件下计算：

```text
margin_geo(i) = m_i(c_N) - max_{c != c_N} m_i(c)
```

raw cosine 不直接加到 VLM logits。所有 unary 先用 support/fit records 的 median/MAD 标准化并裁剪到 `[-3,3]`，再缩放到 `[-1,1]`。

### 6.5 单步 class-consistent geometry graph propagation

复用 D2 已验证的 coordinate KNN：`K=8`。边权只依赖 frozen feature/coordinate evidence：

```text
w_ij = valid_ij
       * 1[c_N(i)=c_N(j)]
       * exp(-dist_ij / scene_median_dist)
       * relu(cos(A_P(P_i), A_P(P_j)))
       * relu(cos(A_V(V_i), A_V(V_j)))
```

归一化后只做一次更新：

```text
m_graph(i) = (1-lambda_G) m_i
             + lambda_G * sum_j normalized(w_ij) m_j
lambda_G = 0.25
```

没有有效同类候选邻居时 `m_graph=m_i`。禁止多轮传播，禁止传播 GT/伪标签，禁止用图结果改写 VLM feature 或 support prototype。这样借用 PTv3 的局部几何 correspondence，同时限制薄结构过平滑和错误区域扩张。

### 6.6 12 维仲裁证据与 rank-8 scorer

对每个 original VLM best-Base/best-Novel pair 构造固定 12 维向量：

| 维度 | 证据 |
|---:|---|
| 1 | 标准化 pair gap `g_i` |
| 2 | `p_pair_N(i)` |
| 3 | conformal Base-OOD evidence `s_E(i)` |
| 4 | `m_PV(i)` |
| 5 | `m_PP(i)` |
| 6 | `m_VV(i)` |
| 7 | `margin_geo(i)` |
| 8 | point-level cross-modal cosine `cos(A_P(P_i),A_V(V_i))` |
| 9 | self-support reliability `R_{c_N}` |
| 10 | propagated unary `m_graph(i)` |
| 11 | KNN same-best-Novel weighted ratio |
| 12 | original VLM pair certainty `abs(2*p_pair_N-1)` |

除天然位于 `[0,1]` 的量外，其余量均使用 support/fit median/MAD buffer 标准化。scorer 对所有类共享，没有 class embedding、class-specific weight 或独立 K-way output：

```text
h_i = tanh(W_down x_i), W_down: 12 -> 8
r_i = W_up h_i,         W_up:    8 -> 1
```

`W_up` 严格零初始化，因此初始 `r_i=0`，新增 membership branch 对 original VLM 完全恒等。该 scorer 只判断“original VLM 提出的 best-Novel 是否值得相对 best-Base 上调”，不能提出新类别。

### 6.7 pairwise 风险门控

训练标签只从明确 GT 构造：

```text
y_i = 1：GT 是 Novel 且 c_N(i) 等于 GT Novel 类
y_i = 0：GT 是 Base，或 GT 是 Novel 但 c_N(i) 不是 GT 类
ignore：GT = -1 或空间对应不确定
```

scorer 使用 class/scene/region-balanced BCE；Base 和 Novel 每个 batch 等权，单 scene、单类、单 region 都设上限。Stage B loss：

```text
L_pair = balanced_BCEWithLogits(r_i, y_i)
L_base = mean_{known Base} relu(r_i - m_base)^2
L_delta = mean(beta_i^2)
L_B = L_pair + 0.25 L_base + 0.05 L_delta
```

support Novel 使用 leave-one-shot/leave-one-region-out score；Base records 按 scene hash 固定划分 fit/holdout。阈值 `tau_promote` 只从 out-of-fold Novel 和独立 Base holdout 中选择，目标是在约束内最大化正确 Base-to-Novel 修正数：

```text
Base-to-Novel FP increase <= 0.0015
heldout benefit/harm      >= 2.5
correct Novel support hits >= 8
至少一个非空 accepted set
```

找不到满足条件的非空阈值时，checkpoint 必须记录 `promotion_enabled=false`，frozen audit 视为方法失败，不允许静默放宽阈值。

### 6.8 bounded zero-sum residual

定义：

```text
c_B = argmax original VLM Base logits
c_N = argmax original VLM Novel logits
d_i = z_i[c_B] - z_i[c_N]
```

Base-to-Novel promotion 仅在以下条件同时成立时启用：

```text
original global top-1 是 Base
r_i >= tau_promote
d_i <= 2*beta_max - target_margin
Base conformal p_B <= p_base_cap
self-support 不冲突（缺失时允许 support-only）
geometry/graph evidence 为正
```

固定：

```text
beta_max = 0.35
target_margin = 0.02
p_base_cap = 0.10
```

对通过 gate 的点使用“刚好跨过 pair 边界”的最小残差：

```text
beta_i = min(beta_max, 0.5 * (d_i + target_margin))
delta_i[c_N] = +beta_i
delta_i[c_B] = -beta_i
delta_i[c]   = 0, c not in {c_B,c_N}
adapted_logits = original_logits + delta
```

该形式保证：

1. 类别身份完全来自 original VLM。
2. residual 总和为零，不整体抬高 Novel logits。
3. 每点每类改变量不超过 `0.35`。
4. 只有原始 Base/Novel 边界附近的点可能迁移。
5. rank-8 scorer 关闭或 gate 不通过时严格恢复 original VLM。

v2g 已验证的 Novel-to-Novel identity residual 保留，但与 Base-to-Novel residual 分开统计；frozen audit 必须分别报告 identity gain 和 membership gain，禁止用前者冒充后者。

### 6.9 PS/AI 与 student-consumable bridge

Adapter 输出：

```text
adapted_logits
adapter_delta_logits
base_to_novel_gate
proposal_prediction = c_N
pairwise_score / energy / self-support / graph diagnostics
```

进入 side-view PS/AI 的只有 `adapted_logits` 和由其得到的 Novel mask。PS/AI 内部仍使用：

```text
original VLM all_feats
original VLM support prototype
原 PS threshold/logic
原 AI threshold/logic
```

被 PS/AI 保留下来的 accepted Base-to-Novel evidence 可以加入现有 partial candidate 集合或增加其 partial weight，但必须满足：

1. hard target 和 hard checksum 不变。
2. candidate set 为 union，不删除 original candidate。
3. candidate count 不能从 0 直接变成 1；partial loss 的 candidate count-1 violation 必须为 0。
4. 每点新增 Novel candidate weight 上限 `0.20`，并保持总权重归一化。
5. 只允许 accepted proposal 的 `c_N` 加入，不允许 PTv3 geometry argmax 独立加类。
6. 必须记录 bridge evidence、merge point、added mass、partial-loss mass 和 student-consumed mass。

若 raw/PS/AI 有增益但 bridge partial-loss mass 仍为 0，则说明方法没有形成学生可消费监督，禁止 full20。

---

## 7. 参数量与计算预算

当前 ScanNet200 实际维度由 v2g 的 5,704 参数反向核验为 `d_P=64`、`d_V=512`：

```text
PTv3 projection: 64*8 + 8*64   = 1,024
VLM projection:  512*8 + 8*64  = 4,608
rank-8 edge scorer: 8*8 + 8*1  =    72
v2g total                         = 5,704

new pair scorer: 12*8 + 8*1    =   104
UCGRA v3 total                    = 5,808 trainable parameters
```

energy reference、median/MAD、threshold、support/query prototype 和 risk calibration 均为 buffer 或运行时张量，不计入 trainable parameter。实现后必须由程序实际打印参数总数并与 `5,808` 比较；不一致时停止，而不是修改报告数字。

额外计算为：

1. 已存在的 frozen PTv3/VLM forward。
2. 已存在的 `K=8` coordinate KNN。
3. 每点 12 维 scorer。
4. 每 scene 每 Novel 类一次 capped seed pooling。
5. 一次稀疏邻域聚合。

不引入大型 attention、全点二次复杂度或多轮图优化。

---

## 8. 固定超参数

| 项目 | 固定值 |
|---|---:|
| rank | 8 |
| shared dimension | 64 |
| KNN | 8 |
| alignment epochs | 10 |
| residual epochs | 10 |
| Adapter LR | `5e-4` |
| weight decay | `1e-4` |
| grad clip | 5.0 |
| energy temperature | 1.0 |
| graph propagation `lambda_G` | 0.25 |
| self-support min seeds | 16 |
| self-support max seeds/class/scene | 512 |
| self-support `rho_max` | 0.35 |
| seed Base p-value cap | 0.10 |
| seed local agreement | 0.75 |
| residual `beta_max` | 0.35 |
| target pair margin | 0.02 |
| promotion Base p-value cap | 0.10 |
| per-scene flip budget | 0.05 |
| hard flip cap | 0.075 |
| Base FP increase tolerance | 0.0015 |
| holdout benefit/harm threshold | 2.5 |
| frozen raw benefit/harm threshold | 1.5 |
| frozen post-AI benefit/harm threshold | 1.2 |
| bridge candidate weight cap | 0.20 |

只允许在 smoke 阶段为修复数值错误调整实现，不允许通过扫阈值、rank、graph steps 或 `beta_max` 追 validation GT。任何变更必须先更新本文档并重新建立新 tag。

---

## 9. 代码修改清单

历史 v2/v2g 文件保留不动。新建 v3 文件，避免覆盖已有负结果 provenance。

### 9.1 新模型文件

```text
pointcept/models/novel_class_adapter_ucgra_v3.py
```

职责：

1. 继承 v2g 已验证的 rank-8 projection/edge/correspondence 接口。
2. 增加 Base energy reference buffer 和 conformal p-value。
3. 增加 self-support shrinkage。
4. 增加 one-step residual graph propagation。
5. 增加 `12 -> 8 -> 1` zero-init scorer。
6. 输出统一 diagnostics 和 bounded pairwise residual。

禁止在此模块读取 GT；GT 只在 trainer 的 support/calibration 数据构造中使用。

### 9.2 新 support trainer

```text
pointcept/engines/novel_adapter_ucgra_v3_trainer.py
```

职责：

1. 复用 v2g support region 收集和 Stage A alignment。
2. 从 frozen Base head logits 收集可靠 Base energy；排除 `-1`。
3. 构造 12 维 fit records，按 scene/shot 做 fit/holdout。
4. Stage B 只训练 edge scorer 和 pair scorer；PTv3/VLM projection 在 Stage A 后冻结。
5. 选择 conformal/risk threshold；无非空安全阈值时写 disabled checkpoint。
6. 保存参数量、能量分离度、cross-fit、risk curve 和 support provenance。

### 9.3 新 V3U integration 与 audit trainer

```text
pointcept/engines/novel_adapter_ucgra_v3_v3u_trainer.py
pointcept/engines/novel_adapter_ucgra_v3_audit_trainer.py
```

职责：

1. build/load v3 Adapter。
2. 将 `base_anchor_logits` 原值传入 Adapter，不先压成 max-softmax。
3. fusion/full 与 audit 调用同一 Adapter forward 和同一 bridge helper。
4. 记录 raw、adapted、PS、AI、bridge 和 risk diagnostics。

必要时只对以下现有共享文件做最小改动：

```text
pointcept/engines/novel_adapter_v3u_fusion_trainer.py
```

修改目标是传递新字段和复用 shared helper，不能在 audit/full 两处复制不同逻辑。

### 9.4 新配置与工具

```text
configs/scannet200/novel_adapter_ucgra_v3_k5_regis1.py
configs/scannet200/novel_adapter_ucgra_v3_heldout_val_audit_20260809.py
tools/smoke_ucgra_v3_adapter.py
tools/run_ucgra_v3_support_fit_20260809.sh
tools/run_ucgra_v3_frozen_audit_20260809.sh
tools/run_ucgra_v3_full20_20260809.sh
```

launcher 必须：

1. 强制 `CUDA_DEVICES=4,5,6,7` 和 `NUM_GPUS=4`。
2. 拒绝复用已有 tag/output。
3. 写 start/done status、resolved command、GPU activity markers。
4. full20 要求显式 `ALLOW_FULL20_AFTER_FROZEN_GATE=1`。
5. 失败后优先从同 provenance 的最近 checkpoint 恢复。

### 9.5 checkpoint schema

checkpoint 至少包含：

```text
version = ucgra_v3_risk_calibrated_self_support
adapter state_dict
rank/shared_dim/feature dims/parameter_count
support manifest + registration seed
PTv3/VLM/base-head checkpoint path + SHA256
region prototypes + class/shot/scene ids
energy global/class-conditioned references
normalization median/MAD
self-support thresholds
pairwise risk threshold and enabled flag
risk calibration summary
source/config SHA256
```

缺少任一关键字段时拒绝 resume，禁止以默认值静默补齐。

---

## 10. 实验执行与停止规则

### 10.1 P0：只读 separability/coverage audit

在训练 scorer 前先验证 frozen Base energy 是否提供独立信息：

```text
Base energy AUROC：reliable Base GT vs leave-one-shot Novel GT
global 与 class-conditioned energy quantile
Base train/holdout scene 数、class 数、region 数
best-Novel identity upper-bound recall
满足 beta_max gap 的 Novel candidate upper-bound recall
坐标/点数/origin mapping 对应率
```

判断：

1. correspondence 不为 100%：立即修对应关系，不继续。
2. best-Novel identity upper-bound recall 没有覆盖待修 Novel：本路线无法通过 residual 修复，停止。
3. energy AUROC `<0.55`：energy 只能作弱特征，不能作硬 gate；仍可由跨模态/图证据仲裁，但报告必须明确。
4. Base holdout 不独立或含 `-1`：停止并修数据构造。

### 10.2 P1：静态与 CPU/GPU smoke

必须检查：

```text
py_compile/import 成功
rank == 8
parameter_count == 5808
W_up 全零时 adapted_logits 与 original_logits 完全相等
delta 每点求和 == 0
非 pair 类 logits 完全不变
beta <= 0.35
query prototype 不读取 GT/adapted/PS/AI
scene offset 隔离，KNN 不跨 scene
无 seed 时 support-only fallback
无 safe threshold 时 promotion disabled
-1 不进入 energy/scorer/risk calibration
```

然后运行 1+1 epoch、2 个 NB-Mix batch 的 GPU smoke。GPU activity、checkpoint、report 和退出码必须齐全。

### 10.3 P2：完整 10+10 support fit

固定 `regis1`、原 support seed、10 epoch alignment + 10 epoch residual。必须输出：

```text
prototype diagonal/off-diagonal/cycle metrics
energy AUROC/AUPRC/quantiles
pair scorer cross-fit AUROC/AUPRC
accepted threshold coverage
heldout benefit/harm
heldout Base FP increase
self-support threshold/reliability distribution
parameter count and checkpoint SHA256
```

若 safe accepted set 为空，不启动完整 validation frozen audit；只运行最小诊断并记录负结果。

### 10.4 P3：312-scene full frozen audit

只评估冻结 PTv3/VLM/Adapter，不训练 student。对同一批点同时记录 matched original 和 Adapter：

| 阶段 | 必报指标 |
|---|---|
| original raw VLM | Novel membership P/R/F1、exact P/R/F1、Base->Novel FP |
| Adapter pre-PS | 同上、flip、benefit/harm、identity/membership 分解 |
| original/Adapter PS | 同上 |
| original/Adapter AI | 同上 |
| bridge | evidence/merge/candidate/partial mass/student-consumed mass |
| 分组 | per-class、boundary/interior、self-support on/off、energy quantile |

full20 硬门槛：

```text
point/origin alignment                       = 100%
query GT leakage                             = 0
hard_target_changes                          = 0
hard_checksum_delta                          = 0
candidate_count1_partial_violations          = 0
raw Novel membership recall delta            > 0
raw known-point benefit/harm                 >= 1.5
post-AI benefit/harm                         >= 1.2
reliable Base-to-Novel FP increase           <= 0.0015
accepted Base-to-Novel set                   > 0
adapter bridge partial-loss mass             > 0
adapter-supported partial mass ratio         >= 0.05
```

任一项失败，禁止设置 `ALLOW_FULL20_AFTER_FROZEN_GATE=1`。不能用 Novel-to-Novel exact gain 掩盖 membership gate 失败。

### 10.5 P4：唯一 matched full20

只在 P3 全部通过后启动，复用 strict baseline 的：

```text
initial student checkpoint
regis1 support seed
train/val/test split
20 epochs
batch size 12
PS/AI thresholds
evaluation script
```

最终报告：

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM | Delta B | Delta N | Delta A | Delta HM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Strict baseline | 0.6768 | 0.3309 | 0.4037 | 0.4445 | - | - | - | - |
| UCGRA v3 | 待跑 | 待跑 | 待跑 | 待跑 | 待跑 | 待跑 | 待跑 | 待跑 |

最低接受条件：

```text
Delta mIoU-B >= -0.002
且 (Delta mIoU-N >= +0.003 或 Delta HM >= +0.003)
```

“值得继续研究”的更强目标：

```text
Delta mIoU-N >= +0.010
Delta HM >= +0.005
Delta mIoU-B >= -0.002
```

只达到最低条件时应表述为“初步有效”；达到更强目标并在其他 support seeds 复验后，才可以声称有稳定、实质增益。

---

## 11. 预定运行命令

远端仓库：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp
```

以下命令只有在对应代码完成并通过前一阶段后执行。

### 11.1 GPU 只读检查

```powershell
ssh a800 "nvidia-smi -i 4,5,6,7 --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv"
ssh a800 "nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name,used_memory --format=csv"
```

不得使用 GPU 0-3，不得终止其他用户进程。

### 11.2 compile/unit smoke

```powershell
ssh a800 "cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp && CUDA_VISIBLE_DEVICES=4,5,6,7 /duqifei/duqifei/.conda/envs/pointcept/bin/python -m py_compile pointcept/models/novel_class_adapter_ucgra_v3.py pointcept/engines/novel_adapter_ucgra_v3_trainer.py pointcept/engines/novel_adapter_ucgra_v3_v3u_trainer.py pointcept/engines/novel_adapter_ucgra_v3_audit_trainer.py configs/scannet200/novel_adapter_ucgra_v3_k5_regis1.py configs/scannet200/novel_adapter_ucgra_v3_heldout_val_audit_20260809.py"

ssh a800 "cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp && CUDA_VISIBLE_DEVICES=4,5,6,7 /duqifei/duqifei/.conda/envs/pointcept/bin/python tools/smoke_ucgra_v3_adapter.py"
```

### 11.3 support smoke

```powershell
$tag = "ucgra_v3_rcssa_support_smoke_k5_regis1_20260809_run1"
ssh a800 "cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp && TAG=$tag CUDA_DEVICES=4,5,6,7 NUM_GPUS=4 ALIGN_EPOCHS=1 RESIDUAL_EPOCHS=1 NBMIX_BATCHES=2 bash tools/run_ucgra_v3_support_fit_20260809.sh"
```

### 11.4 full support fit

```powershell
$tag = "ucgra_v3_rcssa_support_full_k5_regis1_20260809_run1"
ssh a800 "cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp && TAG=$tag CUDA_DEVICES=4,5,6,7 NUM_GPUS=4 ALIGN_EPOCHS=10 RESIDUAL_EPOCHS=10 NBMIX_BATCHES=64 bash tools/run_ucgra_v3_support_fit_20260809.sh"
```

### 11.5 frozen smoke 与 full audit

```powershell
$adapter = "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/ucgra_v3_rcssa_support_full_k5_regis1_20260809_run1/novel_class_adapter_ucgra_v3_last.pth"

$tag = "ucgra_v3_rcssa_val_frozen_smoke_k5_regis1_20260809_run1"
ssh a800 "cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp && TAG=$tag CUDA_DEVICES=4,5,6,7 NUM_GPUS=4 ADAPTER_CHECKPOINT=$adapter AUDIT_MAX_BATCHES=2 bash tools/run_ucgra_v3_frozen_audit_20260809.sh"

$tag = "ucgra_v3_rcssa_val_frozen_full_k5_regis1_20260809_run1"
ssh a800 "cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp && TAG=$tag CUDA_DEVICES=4,5,6,7 NUM_GPUS=4 ADAPTER_CHECKPOINT=$adapter AUDIT_MAX_BATCHES=-1 bash tools/run_ucgra_v3_frozen_audit_20260809.sh"
```

### 11.6 matched full20

仅在 frozen report 自动判定全部 gate 通过后：

```powershell
$tag = "ucgra_v3_rcssa_matched_full20_k5_regis1_20260809_run1"
ssh a800 "cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp && TAG=$tag CUDA_DEVICES=4,5,6,7 NUM_GPUS=4 EPOCHS=20 ADAPTER_CHECKPOINT=$adapter ALLOW_FULL20_AFTER_FROZEN_GATE=1 bash tools/run_ucgra_v3_full20_20260809.sh"
```

### 11.7 阻塞等待

长作业启动并确认 GPU activity 后，优先使用本地等待器，不启动重复 tag：

```powershell
python .\wait_remote_experiment.py --host a800 --tag $tag --gpu-ids 4,5,6,7 --strict-completion --ssh-connect-timeout 120 --quiet
```

若等待器因基础设施原因不可用，才使用用户指定的小时级前台等待：

```powershell
Start-Sleep -Seconds 3600
```

等待结束后检查 log、done status、checkpoint 和 GPU activity；失败时分析 traceback，并仅在代码/config/checkpoint hash 一致时从最近 checkpoint 恢复。

---

## 12. 日志、checkpoint 与结果路径

已有 v2g 负结果继续保留：

```text
Support checkpoint:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
ucgra_v2g_cache64_support_full_k5_regis1_20260809_run1/
novel_class_adapter_ucgra_v2_last.pth

Frozen audit:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
ucgra_v2g_cache64_val_frozen_k5_regis1_20260809_run1/
v3u_fusion_frozen_quality_audit.json
```

v3 预定路径：

```text
Support fit:
$REPO/exp/scannet200/ucgra_v3_rcssa_support_full_k5_regis1_20260809_run1/

Frozen audit:
$REPO/exp/scannet200/ucgra_v3_rcssa_val_frozen_full_k5_regis1_20260809_run1/

Full20:
$REPO/exp/scannet200/ucgra_v3_rcssa_matched_full20_k5_regis1_20260809_run1/

Logs:
/duqifei/duqifei/fewshot/logs/<same-tag>/
```

每个 tag 必须保存 command、resolved config、source hashes、checkpoint hashes、start/done status、GPU activity、support manifest、risk calibration、quality audit 和 summary。

---

## 13. 风险、可证伪条件与后续判断

### 13.1 主要风险

1. PTv3 Base energy 对 Novel 不具备足够 OOD 分离度；此时它只能作弱证据，不能硬门控。
2. original VLM best-Novel 对错误 Novel 身份的覆盖不足；Adapter 受 VLM authority 约束，无法修复 VLM top-Novel 完全错误的点。
3. self-support seeds 可能受场景类不平衡和高置信错误影响；因此必须 stop-gradient、support consistency gate 和 `rho<=0.35`。
4. 图传播可能损伤薄结构；因此只做一步、只传播 residual、报告 boundary/interior 和 per-class 指标。
5. Base holdout 风险约束可能再次导致 accepted set 为空；这属于方法负结果，不能放宽阈值掩盖。
6. pseudo-label gain 可能仍无法进入 student partial loss；因此 bridge mass 是 full20 的独立硬门槛。

### 13.2 何时判定该路线不值得继续

满足任一条件即停止当前 v3 路线：

1. best-Novel upper bound 无法覆盖足够的 missed Novel 点。
2. 独立 Base holdout 上不存在非空安全 promotion set。
3. raw Novel membership 仍无正增益。
4. raw benefit/harm `<1.5` 或 AI benefit/harm `<1.2`。
5. Base FP increase `>0.0015`。
6. bridge partial-loss mass 仍为 0。
7. full20 的 mIoU-N/HM 不超过 baseline，或 mIoU-B 明显下降。

### 13.3 何时值得继续研究

只有当以下证据形成完整链条时才值得继续：

```text
cross-modal prototype alignment
    -> safe Base/Novel membership correction
    -> gain survives PS and AI
    -> non-zero student-consumable supervision
    -> final mIoU-N/HM improvement without material Base loss
```

若 `regis1` 达到更强目标，再固定所有超参数复用已有 `regis2-5` baseline 资产，报告 support seeds 的 mean/std 和 paired bootstrap confidence interval。否则不扩展完整消融。

---

## 14. 参考文献

1. GFS-VL: Generalized Few-Shot 3D Semantic Segmentation with Vision-Language Models. arXiv:2503.16282, 2025. https://arxiv.org/abs/2503.16282
2. Training-Free Generalized Few-Shot Segmentation through Open-Vocabulary Semantic Arbitration (Open-V). arXiv:2606.09474, 2026 preprint. https://arxiv.org/abs/2606.09474
3. Training-Free Open-Vocabulary 3D Point-Cloud Segmentation on the Generalized Few-Shot Benchmark. arXiv:2607.15331, 2026 preprint. https://arxiv.org/abs/2607.15331
4. Probabilistic Prototype Calibration of Vision-Language Models for Generalized Few-shot Semantic Segmentation (FewCLIP). ICCV 2025. https://arxiv.org/abs/2506.22979
5. GeoPurify: A Data-Efficient Geometric Distillation Framework for Open-Vocabulary 3D Segmentation. ICLR 2026. https://arxiv.org/abs/2510.02186
6. GP-Adapter: Gaussian Process CLIP-Adapter for Few-Shot Out-of-Distribution Detection. IJCNN 2026. https://arxiv.org/abs/2606.07102
7. ProxyCLIP: Proxy Attention Improves CLIP for Open-Vocabulary Segmentation. ECCV 2024. https://arxiv.org/abs/2408.04883
8. Self-Support Few-Shot Semantic Segmentation. ECCV 2022. https://arxiv.org/abs/2207.11549
9. LaplacianShot: Simple and Scalable Laplacian Regularization for Few-Shot Learning. ICML 2020. https://arxiv.org/abs/2006.15486
10. BAM: A Base and Meta Learning Framework for Few-Shot Segmentation. IEEE TPAMI 2023. https://doi.org/10.1109/TPAMI.2023.3265865
11. Energy-based Out-of-distribution Detection. NeurIPS 2020. https://arxiv.org/abs/2010.03759
12. Prediction Calibration for Generalized Few-Shot Semantic Segmentation. arXiv:2210.08290, 2022. https://arxiv.org/abs/2210.08290
13. Open-set Foreground Perception for Generalized Few-Shot Semantic Segmentation. arXiv:2308.04952, 2023. https://arxiv.org/abs/2308.04952
14. Tip-Adapter: Training-free Adaption of CLIP for Few-shot Classification. ECCV 2022. https://arxiv.org/abs/2207.09519

---

## 15. 实施前签核清单

- [x] 本文档 UTF-8、Markdown 结构、公式和表格通过本地检查。
- [x] v2g 数字与 frozen audit JSON/报告一致。
- [x] 参数量公式与当前 `d_P=64,d_V=512` 一致。
- [x] 新方法没有把 `-1` 当负样本。
- [x] Novel identity 始终来自 original VLM。
- [x] PTv3 Base head 只提供 energy/membership evidence。
- [x] self-support 完全 stop-gradient 且不读取 query GT/adapted/PS/AI。
- [x] PS/AI feature/prototype 空间不变。
- [x] full20 gate、GPU 锁和等待协议明确。
- [x] 文档签核后再创建 v3 源码、配置和脚本。
