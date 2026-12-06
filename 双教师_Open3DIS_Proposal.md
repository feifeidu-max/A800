# 基于 Open3DIS 与 RegionPLC 的跨模态双教师伪标签提纯方案

> **文档类型**：调研、可行性论证、数据接口与实验设计（不修改训练代码，不运行训练）  
> **项目**：GFS-VL，ScanNet200，5-shot 增量分割  
> **编制日期**：2026-08-18  
> **当前决策状态**：方案评审稿；Open3DIS 缓存尚未下载、尚未完成场景/点序对齐，因此本文不宣称双教师已经带来下游增益。

## Executive Summary

本方案评估在 GFS-VL ScanNet200 5-shot 任务中引入 Open3DIS 作为 RegionPLC 第二教师的可行性。现有 E1 只证明 adaptive infill 噪声高但净价值为正，并未证明 AI 是最终 HM 的全局主瓶颈；GeoPurify 对当前以 coherent semantic error 为主的错误也不宜直接作为主解法。Open3DIS 的官方结果入口存在，但代码显示其缓存是实例级 `.pth`，尚未验证为覆盖 312 场景的点级语义缓存。方案因此废除 RCPL，要求所有双教师逻辑在离线阶段收敛为 vanilla GFS-VL 的 hard target 或 `-1` ignore，并先完成下载、点序、类别映射和条件纠错审计，再决定是否进入 full20。推荐形态是只作用于 AI-infill 的 selective semantic agreement/veto/override，而不是全量替换 RegionPLC。

Decision order: cache verification, point alignment, class mapping, conditional complementarity, target-contract smoke, paired training, and only then cross-registration confirmation.

## 0. 结论先行

### 0.1 总判断

这条路线**技术上可行，但当前不能直接进入 full20 训练**。Open3DIS 适合作为 RegionPLC 的第二个语义证据源，尤其适合给 AI adaptive infill 提供实例边界、细粒度视觉语义和“否决/弃权”信号；它不应被当作 RegionPLC 的完整替代，也不应直接接入 RCPL。

在工程可行性上，必须先区分两个不同的任务：

```text
验证集 cache -> 可做冻结互补性审计
训练集 cache -> 才能生成 GFS-VL 的 20-epoch 训练 target
```

官方 Open3DIS ScanNet200 结果入口在完成 scene manifest 前只能按 validation-only candidate 处理；不能把 312 个验证场景缓存直接放进 GFS-VL 训练。

当前最稳妥的定位是：

```text
RegionPLC（教师 A：3D 原生、空间连续）
        +
Open3DIS（教师 B：2D 多视角实例、纹理/类别）
        -> 离线对齐与互补性审计
        -> 仅在高置信且可解释的点/实例上输出 hard target
        -> 冲突或证据不足输出 -1（ignore）
        -> vanilla GFS-VL 的标准 CE
```

不得把“两个模型不同”直接等同于“误差独立”。RegionPLC 和 Open3DIS 都可能继承 CLIP、开放词表、ScanNet 类别长尾和相似的 2D 视觉偏差；是否具有足够的条件互补性，必须用冻结缓存和校准场景测量。

### 0.2 对当前瓶颈的重新判定

本项目现有 E1 审计提供了三个可靠事实：

| 事实 | 数值 | 能推出什么 | 不能推出什么 |
|---|---:|---|---|
| AI adaptive infill 内部 class-wrong | `860,791 / 1,550,439 = 55.52%` | infill 是高风险监督源 | 不能推出删除 infill 会更好 |
| infill 对全部 class-wrong 的贡献 | `860,791 / 1,482,786 = 58.05%` | 它是最大单一来源之一 | 不能推出它是最终 HM 的最大可恢复瓶颈 |
| 关闭 adaptive infill 的配对效果 | `ΔHM=-0.01564`，95% CI `[-0.02064,-0.01064]` | infill 当前有显著净价值 | 不能把 adaptive infill 当作纯噪声 |

上述数字来自本项目 E0-E4 路线复核报告 [L2]。因此，当前最严谨的表述是：

> AI adaptive infill 是高噪声、但净贡献为正的监督源；它是否是 GFS-VL 的全局主瓶颈，仍需 source-specific oracle 和统一监督接口验证。

E1 的 v7a/v7b 分别约为 `+0.00456/+0.00508 HM`，动态 random-drop 约为 `+0.00494 HM`。但 B4 每次调用重新采样，且 original/adapted/baseline 路径可能使用不同 mask，不能把 B4 解释成干净的“随机选择器对照”。B5/B6 也改变了 source 集合或破坏了 RCPL candidate/partial/hard 接口 [L2]。这正是本方案坚持**废除 RCPL、回到 vanilla hard-target CE**的依据。

### 0.3 Go/No-Go 闸门

在下列条件全部满足前，不进入大规模训练：

1. 官方 Open3DIS 结果包实际覆盖当前目标 split，或有明确的可接受覆盖比例及缺失场景处理；
2. 若目标是 full20，Open3DIS cache 必须覆盖 GFS-VL 的 1201 个训练场景；仅有 312 个 val cache 时不得训练；
3. 每个场景的实例 mask 能够无损或可审计地映射到当前 GFS-VL 点序；
4. ScanNet200 类别名称映射、`0/1` 基准和 void/unknown 规则经过逐类审计；
5. Open3DIS 在 RegionPLC 错误条件下有可观的条件纠错率，而不是重复同一类 coherent semantic error；
6. 双教师输出经过 calibration scene 选择后，满足 precision-risk 和 coverage 的预注册约束；
7. 最终 target 只包含合法类别整数或 `-1`，训练损失只使用 vanilla 交叉熵。

若官方缓存只有 1 个示例场景、50 个场景或无法完成点序对齐，当前阶段应停止双教师训练，不得为了“跑起来”自行混入未对齐数据。

---

## Introduction | 1. 问题定义与约束重置

### 1.1 目标任务

GFS-VL 在 ScanNet200 上进行 generalized few-shot 3D semantic segmentation：Base 类有较多监督，Novel 类仅有 5-shot 支持。当前流程是冻结 RegionPLC/3D VLM 产生逐点语义证据，经 PS 选择和 AI adaptive infill 补全后，训练 PTv3 类学生模型。

本方案只研究一个窄而明确的问题：

> 在不运行新的 SAM/2D-to-3D 提取管线的前提下，能否利用现成 Open3DIS 结果缓存，降低 RegionPLC AI-infill 进入学生监督时的 class-wrong，同时保留足够的 Novel coverage？

### 1.2 RCPL 全面废除

此前 RCPL 的 candidate set、partial label、消歧逻辑和 hard-GT post-hoc 替换出现了监督接口失配：纠正后的标签没有从同一个 source 重新构建 candidate/action/loss，B6 因此发生损失质量剧烈波动和训练崩溃 [L2]。

本方案明确采用以下监督契约：

```text
target[i] ∈ {0, 1, ..., C-1, -1}

target[i] = c       -> 标准 hard target
target[i] = -1      -> CrossEntropy(ignore_index=-1)
不存在 candidate set、partial target、RCPL disambiguation 或 partial loss
```

学生损失为：

\[
\mathcal L_{CE}
=-\frac{1}{|H|}\sum_{i\in H}\log p_\theta(y_i\mid x_i),
\qquad
H=\{i:y_i\neq -1\}.
\]

双教师的所有复杂性都必须在**离线 target 生成阶段**解决；训练代码只接收最终 `hard_target` 和 `-1` mask。

### 1.3 三类“AI”必须区分

1. **VLM teacher**：RegionPLC/3D VLM 的原始逐点预测或语义特征；
2. **PS**：对 VLM 输出进行 prototype/支持集选择后的保留点；
3. **adaptive infill**：对未覆盖或被过滤区域进行补全的分支。

E1 的 B1 只关闭第 3 类，不是关闭整个 VLM teacher [L2]。后续报告中统一使用 `adaptive-infill-off`，避免把 B1 错写成 `AI-off`。

---

## Main Analysis | 2. 现有实验的证据链与瓶颈诊断

### 2.1 已证实的部分

E0 完成了 Route B 的 311/312 对账、manifest/SHA256 固化和分母口径确认；但 capture 层少 1 个 batch，Route B 额外覆盖了约 43,198 个点，因此 Route B 百分比只能作为近似诊断 [L2]。

E1 的配对 seed 结果如下：

| 实验 | 配对 `ΔHM` | 当前可解释含义 |
|---|---:|---|
| B1 adaptive-infill-off | `-0.01564` | 当前 adaptive infill 的净价值显著为正 |
| B2 v7a gate | `+0.00456` | v7 选择/参与策略在 regis1 有小幅稳定收益 |
| B3 v7b gate+HP | `+0.00508` | Hard Participation 可能有小的额外收益 |
| B4 dynamic random-drop | `+0.00494` | 动态 drop 也有效，但 selector/time 机制混杂 |
| B5 current oracle-drop | `-0.00052` | CI 同时允许收益和损失，不能称“剂量中性” |
| B6 current oracle-correct | HM `0.3189` | post-hoc correction 与 RCPL contract 不兼容，不是语义纠正上限 |

### 2.1.1 服务器产物索引（来自 E0-E4 固化记录）

本地报告中记录的 `a800` 实验根目录为：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp
```

关键可复核产物包括：

```text
/tmp/evidence_manifest_20260814.json
/tmp/e0_e1_results.json
exp/scannet200/geopurify_e1_b{1,4,5}_full20_k5_regis1_20260814_seed*_run1/
exp/scannet200/geopurify_e1_b6_full20_k5_regis1_20260814_seed5032528_run1/
exp/scannet200/geopurify_v7{a,b}_matched_full20_k5_regis1_*/
pointcept/engines/novel_adapter_v3u_fusion_trainer.py
```

这些路径是实验报告所引用的服务器证据索引，不代表本方案已经在服务器上发现 Open3DIS cache。E0-E4 报告明确记录：服务器当时没有 Sonata/等价 affinity teacher，也没有 Open3DIS/独立区域教师资源 [L3]。在实际实施前仍应通过 `ssh a800` 只读复核目录、文件大小和 SHA256；若 SSH 不可达，不得把“未检索到”写成“服务器不存在”。

### 2.2 AI 是不是“主瓶颈”？

目前不能作二元结论。需要区分：

\[
\text{入口非 exact 率}
\neq
\text{进入 hard-Novel loss 的有效噪声率}
\neq
\text{最终 HM 的可恢复损失}.
\]

E0-E4 复核给出的 AI-stage 入口非 exact 率约为 48.95%，而当前 target routing 下的有效 hard-Novel class-wrong 约为 26.78% [L2]。B2N 错误相当一部分来自 raw/PS，不能全部归因于 adaptive infill。

要回答“AI 是否是主瓶颈”，必须完成以下 source-specific 量：

\[
\begin{aligned}
M_A&=\text{adaptive-infill points},\\
M_R&=\text{raw/PS points},\\
Q_{A\to O}&=P(\text{Open3DIS correct}\mid A\text{ wrong}),\\
Q_{O\to A}&=P(\text{RegionPLC correct}\mid O\text{ wrong}),\\
\Delta HM_{A\text{-only}}&=Y(\text{correct/drop }M_A)-Y(\text{baseline}).
\end{aligned}
\]

在没有这些量之前，双教师应被视为“针对高风险 source 的可检验假设”，不是已经验证的全局瓶颈解法。

### 2.3 错误拓扑与 GeoPurify 适配性

现有邻域投票 proxy 显示 class-wrong 中约 92.4% 属于 coherent、约 0.01% 属于 fragmented [L2]。该统计不是严格 connected-component 分析，但足以提出方向性警告：

\[
F_i^0=F_j^0\text{ 且 }\hat y_i=\hat y_j\neq y_i
\quad\Longrightarrow\quad
A F^0\text{ 可能只会把错误变得更平滑}.
\]

GeoPurify 的几何 affinity 传播主要解决局部碎片、边界断裂和特征不连续 [9]。它不能凭几何单独创造正确的 coherent class identity。因此本方案把 GeoPurify 降级为双教师之后的局部边界/组件约束，不把它当作 Open3DIS 的替代物。

## Claims-Evidence Table | 主张—证据表

| 主张 | 类型 | 当前证据 | 置信度/行动 |
|---|---|---|---|
| AI adaptive infill 是高风险 source | 已证实事实 | infill class-wrong 55.52%，贡献全部 class-wrong 的 58.05% [L2] | 高；需要针对性审计 |
| 删除 AI infill 能提升系统 | 被反证 | adaptive-infill-off `ΔHM=-0.01564` [L2] | 不成立；不能全删 |
| AI 是最终 HM 的全局主瓶颈 | 未决命题 | 现有 oracle 不是 AI-only，且 B6 破坏 RCPL contract [L2] | UNKNOWN；需 source-specific oracle |
| v7 的收益来自置信度选择 | 未决命题 | dynamic random-drop 得到相似平均收益，但实验存在动态重采样混淆 [L2] | UNKNOWN；需静态 matched control |
| GeoPurify 能直接修复主要错误 | 低适配推断 | 错误以 coherent 为主；GeoPurify 更适合边界/碎片 [9][L2] | 不作主线 |
| Open3DIS 与 RegionPLC 具有互补性 | 可检验假设 | 2D mask-guided instance 与 3D regional prior 的机制不同 [2][3] | 中；必须测 `Q_{O|R}` 和 `rho_err` |
| 官方已有可用 Open3DIS 点级 cache | 当前不成立 | 官方提供结果入口，但代码读取实例级 `.pth`；未发现官方 `.npy/.npz` [4][16][17] | 先下载、转换、对齐 |
| 双教师可以进入 vanilla GFS-VL | 设计上成立 | fusion 可在离线阶段收敛为 hard target/`-1` | 需通过 P0/P1/P2 后验证 |

---

## 3. 双教师互补性：机制、假设与反例

### 3.1 RegionPLC（教师 A）

RegionPLC 通过区域级点-语言对比学习，把点云区域与文本语义对齐，面向 open-world 3D scene understanding [2][20][21]。在当前 GFS-VL 里，它的优势和缺陷可概括为：

**优势**

- 3D 原生稀疏卷积和局部邻域使空间连续性、结构关系和跨视角融合较稳定；
- 对 ScanNet 点序和 3D backbone 的接口已经存在；
- 可直接输出逐点或区域级语义证据，容易保留 dense coverage。

**缺陷**

- Novel 类只有 5-shot，开放词表的文本/视觉先验可能压过当前场景几何；
- coherent semantic error 会在整块物体上保持高置信，单模型 confidence/margin 不能可靠自检；
- AI infill 的本质是基于已有 VLM 语义空间补全，容易把一个系统性判断扩展到整块区域。

### 3.2 Open3DIS（教师 B）

Open3DIS 是 CVPR 2024 的开放词表 3D instance segmentation 方法，核心是把多视角 2D instance masks 映射到几何一致的 3D 区域，并与 3D class-agnostic proposals 融合 [3][4]。官方 README 明确支持 ScanNet200、RAM++/Grounding DINO/SAM/YOLO-World 等 2D segmenter，以及 ISBNet 3D segmenter [3]。

**预期互补优势**

- 2D mask + 多视角聚合更容易保留物体边界、纹理线索和小物体实例；
- instance proposal 具备物体级 extent，可作为 RegionPLC coherent 区域的独立空间分块；
- CLIP/开放词表类别语义可能纠正 RegionPLC 在外观相似类别上的 3D 先验偏差；
- 对 AI infill 覆盖的“整块物体”可以提供第二个 class unary，而不仅是邻域平滑。

**潜在缺陷**

- Open3DIS 官方结果是实例级，不是天然的点级 semantic logits；实例 mask 的覆盖、重叠、void 和投影误差必须重新处理；
- 遮挡、视角缺失、深度噪声和小物体少视角会造成低 coverage；
- 2D SAM/CLIP 的类别错误也可能是 coherent 的，只是从 3D 连续错误变为 2D 多视角一致错误；
- Open3DIS 与 RegionPLC 可能共享 CLIP、ScanNet 类别名称和开放词表偏差，误差未必正交；
- ScanNet200 的长尾类别、同义词和层级名（如 `couch/sofa`、`cabinet/kitchen cabinet`）需要 canonical mapping，不能直接按整数 ID 相加。

### 3.3 正交误差不是假设，而是待测量量

定义在同一 scene/point 对齐后的错误指示：

\[
E_R(i)=\mathbf 1[\hat y_R(i)\ne y(i)],\qquad
E_O(i)=\mathbf 1[\hat y_O(i)\ne y(i)].
\]

关键指标：

\[
Q_{O\mid R}=P(E_O=0\mid E_R=1),
\qquad
Q_{R\mid O}=P(E_R=0\mid E_O=1).
\]

如果只在 RegionPLC 错误点上看，Open3DIS 的 precision 仍很低，则它不是纠错教师。还要报告错误相关性：

\[
\rho_{err}=\operatorname{Corr}(E_R,E_O\mid \text{scene,class,source}).
\]

理想情况是 `Q_{O|R}` 高、`rho_err` 低；若 `rho_err` 高，双教师只是在重复错误。由于最终 target 只保留 hard/ignore，双教师的真实部署价值应由 risk-coverage 曲线而非平均 agreement 决定。

### 3.4 反例分析

| 场景 | RegionPLC | Open3DIS | 不应采取的动作 | 推荐动作 |
|---|---|---|---|---|
| 两者同类且均高置信 | `chair` | `chair` | 不加权重复写入 | 写入 `chair` hard target |
| RegionPLC 高置信，Open3DIS 无覆盖 | `chair` | invalid | 视 invalid 为反对 | 保留 vanilla label，或在 AI-infill 高风险区置 `-1`，由预注册策略决定 |
| 两者冲突且均高置信 | `chair` | `stool` | 任意投票 | `-1`；只有通过独立校准的 override 才可改写 |
| RegionPLC 低 margin，Open3DIS 高质量实例 | `chair` | `stool` | 仅因 Open3DIS 是新模型就替换 | 满足实例质量、视角数、类别校准和几何一致性后才允许 override |
| 两者同类但实例边界与点云不一致 | `chair` | `chair` | 整个实例全部写 hard | boundary guard；边界点 `-1` 或沿用原 target |
| Open3DIS 只覆盖实例内部少量点 | dense | sparse | 用未覆盖点外推整块类别 | 只在有效覆盖点写 hard，不做无证据外推 |

## Counterevidence Register | 反证登记

以下证据专门用于约束“双教师一定有效”的乐观叙事：

| 反证/不利证据 | 它否定什么 | 对设计的约束 |
|---|---|---|
| 关闭 adaptive infill 显著降低 HM | “AI 都是坏监督” | 必须保留正确 infill coverage，采用 selective 而非全删 |
| B4 动态 random-drop 与 v7 平均收益接近 | “confidence selector 已被证明必要” | 双教师必须与 matched random-ignore 比较 |
| 92.4% coherent 只是邻域投票 proxy | “错误拓扑已被精确测量” | P1 要补 connected-component/instance-level 统计 |
| Open3DIS 和 RegionPLC 可能共享 CLIP/开放词表偏差 | “架构不同就意味着误差独立” | 必须测条件误差相关，不能只看 agreement |
| Open3DIS 官方结果是 instance AP 格式 | “公开 benchmark 结果可直接作为点级伪标签” | 必须做 instance-to-point 转换和 point-order 审计 |
| GFS train/val scene 数量不同 | “312 个 val cache 可以直接支持训练” | split firewall；val cache 只做评估/审计 |
| 官方 Google Drive 包尚未下载校验 | “完整 312 场景 cache 已存在并可用” | 资产状态保持 `candidate`，不提前安排 full20 |
| E2 registration 配置和 checkpoint 混淆 | “regis1 收益可泛化” | 跨 registration 必须从独立资产重新开始 |
| precision 可通过大量 ignore 人为提高 | “入口 precision 提高必然带来 HM 提升” | 同时报告 coverage、Novel loss 和 matched dose |

---

## 4. 文献调研与可借鉴方法

| 方法 | 主要贡献 | 对本项目的直接启示 | 不应照搬的部分 |
|---|---|---|---|
| GFS-VL [1] | 用 VLM 处理 generalized few-shot 3D segmentation | 保留 Base/Novel/HM 评价和 5-shot 设定 | 不把其 VLM 输出当作无噪声真值 |
| RegionPLC [2] | 区域级 point-language contrastive learning | 作为 3D 原生教师 A | 不能依赖单模型 confidence 解决 coherent error |
| Open3DIS [3][4] | 2D mask guidance + 3D proposals 的开放词表实例分割 | 作为实例级教师 B，提供独立 semantic/extent 证据 | 不把实例 cache 直接当 point semantic cache |
| OpenScene [5] | 2D-3D 对齐的开放词表场景理解 | 可作为未来第三种 semantic cache 或对照 | 与 Open3DIS 共享 CLIP 时独立性有限 |
| OpenMask3D [6] | 查询式开放词表 3D instance masks | 启发 instance-to-point 的 object-level fusion | 其输出格式与 Open3DIS 不同，不能混用 ID |
| ISBNet [7] | class-agnostic 3D proposals | Open3DIS 的 3D proposal 侧，解释其实例输出形态 | proposal recall 不等于 semantic correctness |
| SAM [8] | 2D mask foundation model | 解释 Open3DIS 边界/覆盖优势来源 | 本任务禁止重新运行 SAM 管线 |
| GeoPurify [9] | 几何 affinity distillation 与特征传播 | 只作为双教师之后的 boundary/fragment repair 支线 | 几何传播不能独立纠正 coherent class identity |
| FlexMatch [10] | class-aware quantity-quality threshold | 用 class/scene-aware coverage-risk 替代全局阈值 | 图像 iid 假设不适用于点云组件 |
| FreeMatch [11] / SoftMatch | 自适应阈值和软置信筛选 | 可借鉴 calibration/threshold 更新思想 | 最终仍需离散 hard/ignore 接口 |
| DivideMix [12] | clean/noisy sample 分流 | 可借鉴 clean/ambiguous/noisy 三路审计 | 两个共享 VLM 的一致不等于 clean |
| PiCO+ [13] | partial-label disambiguation | 只作为废除 RCPL 后的理论对照，说明为何不能 post-hoc 改 hard | 本项目明确不重新引入 partial loss |
| Conformal Risk Control [14] | 在校准集上控制选择风险 | 用 scene-level calibration 约束 hard target precision | 点云空间相关性破坏 iid，需 cluster/bootstrap |
| 训练免调优 GFS 预印本 [15] | RegionPLC dense prior + promptable segmenter + cross-view consistency | 支持“3D dense prior + 独立 promptable teacher”方向值得试 | 2026 预印本，且不是 Open3DIS cache 的直接证据 |

综合来看，最有价值的不是再堆一个几何传播模块，而是：

1. **独立语义证据源**：Open3DIS 提供 instance-level visual semantic unary；
2. **risk-coverage 选择**：只把可校准的少量高质量点写成 hard target；
3. **统一 target contract**：任何纠正先生成唯一最终分布，再转换为 hard/ignore。

---

## 5. Open3DIS 缓存检索结果与可用性分级

### 5.1 官方来源

官方仓库为 `VinAIResearch/Open3DIS`，CVPR 2024；README 宣称支持 ScanNet200 并提供复现代码 [3]。官方数据指南明确写出“只提供一个 ScanNet200 示例处理场景”和 ScanNet++ 50 个验证场景，同时列出 ScanNet200 Open3DIS 结果 [4]。

这里存在原方案未充分强调的 P0 资产断层。当前 GFS-VL 本地配置把训练数据设为 `split="train"`、训练 20 epoch；本地 ScanNet 元数据列表计数为 `scannetv2_train.txt=1201`、`scannetv2_val.txt=312`、`scannetv2_test.txt=100` [L4][L5]。而 Open3DIS 官方数据指南的目录和结果说明以 ScanNet200 validation 为中心 [4]。因此，“官方结果入口存在”不等于“有可用于 GFS-VL 训练的 1201 场景 cache”。

必须维护两个独立 manifest：

```text
cache_train_manifest: 1201 GFS train scenes，才能支持 full20 target
cache_val_manifest:    312 GFS val scenes，只能用于冻结评估/互补性审计
```

把 `cache_val_manifest` 中的场景写入训练 target，再在同一 312 场景上报告 HM，会把验证信息泄漏进训练；这不是“训练覆盖率降低”，而是实验协议失效。若只拿到 312 场景，允许做 P1 的 descriptive/offline audit，但不得运行或宣称 full20 双教师训练。

官方结果入口 [17]：

- `Scannet200_OpenVocab_ISBNet-GSAM`：
  `https://drive.google.com/file/d/1DpuNSdLjNHIjjNr6fAu6oVwVRabatnpy/view?usp=sharing`
- `Scannet200_OpenVocab_GSAM`：
  `https://drive.google.com/file/d/1EV2BuRn8Qu889EnmI8vUc2y9tmRTnVPW/view?usp=sharing`
- 官方数据说明：
  `https://github.com/VinAIResearch/Open3DIS/blob/main/docs/DATA.md`

截至 2026-08-18 的只读检索结果：

| 来源 | 结果 | 结论 |
|---|---|---|
| GitHub Releases API | `[]` | 没有可直接下载的 Release asset |
| Open3DIS GitHub tree | 代码、脚本、配置；没有可见的完整 `.npy/.npz` 预测包 | 不能把代码仓库当作缓存 |
| 官方 Google Drive | 两个 HTTP 200 的分享入口 | 真实文件大小、下载完整性、场景覆盖仍需人工下载核验 |
| Hugging Face 搜索 `Open3DIS` | 未找到官方预测数据集 | 不存在已验证的官方 HF point cache |

因此官方 Google Drive 是当前**第一优先级缓存候选**，但在实际下载前只能标记为 `candidate`，不能标记为 `verified`。

### 5.2 官方结果的真实格式

官方 `ablation/inst_run.py` 以如下方式读取每场景结果 [3][16]：

```python
pred_mask = torch.load(scene_path)
masks = pred_mask["ins"]
category = pred_mask["final_class"]
score = pred_mask["conf"]
```

随后将内部类别转为 benchmark label：

```python
label_id = final_class + 1
```

因此官方结果应按以下格式理解：

```text
每场景一个 .pth
  ins:         实例 mask 列表（tensor 或 RLE）
  final_class: 每实例 0-based 类别 id
  conf:        每实例置信度
```

这是**instance-level cache**，不是 point-level semantic `.npy/.npz`。要接入 GFS-VL，必须完成：

1. RLE/tensor mask 解码；
2. 按 ScanNet 原始 vertex/point 顺序恢复 mask；
3. 实例重叠仲裁；
4. 无覆盖点标记 invalid；
5. `final_class` 按 canonical class name 映射到 GFS 类 ID；
6. 生成 point-level `top1/conf/valid/instance_id`。

### 5.3 社区候选来源

| 资源 | 只读检索结果 | 可用性判断 |
|---|---|---|
| `maartenImjalli143/scannet200_50_2d_mask` [19] | 50 个 scene 目录，949 个 `.pth`；目录名为 scene，文件类似帧级编号 | 更像 2D mask cache，不是 Open3DIS 3D 语义结果，且不足当前 312 场景 |
| `jkim50104/OVMap-scannet200` [18] | `ovmap_scannet200_mask_features.tar.gz`、`mesh_seg_0.05_20.tar.gz`、`save_3d_mask.tar.gz` | 可能是有价值的 3D mask/feature 资产，但不是 Open3DIS 官方结果，需单独核验格式、许可证和类别映射 |
| `jihanyang/RegionPLC_ScanNet200` | `train.zip`、`val.zip` | RegionPLC 数据/预处理资产，不是第二教师 |
| `PhucDucAnhNguyen/Scannet200_subset10` | 仅 `.gitattributes` 可见 | 不可用 |

社区资源只能作为后续对照，不能在没有格式说明和 checksum 的情况下拼接进主实验。

### 5.4 下载后的验收清单

人工下载官方 Google Drive 文件后，必须生成：

```text
open3dis_source_url
download_timestamp
archive_sha256
archive_size_bytes
scene_manifest_sha256
scene_count
scene_id_set_sha256
format_version
license_note
```

并逐场景检查：`scene_id` 是否属于 GFS 当前 312 scene；mask 长度是否等于原始点数；类别是否落在合法映射集合；空实例/重复实例比例是否可接受。

---

## 6. 数据接口设计

### 6.1 中间层：实例级 canonical record

无论来源是官方 Open3DIS 还是社区替代资源，先转换到统一 schema：

```text
scene_id:             str                  # 例如 scene0011_00
source:               "open3dis_official" | "community"
source_sha256:        str
point_order_ref:      str                  # 原始 PLY/groundtruth 的 point-order hash
instance_id:          int
mask_encoding:        "dense_bool" | "rle"
point_mask:           bool[N]             # 解码后的点级实例 mask
class_id_source:      int
class_name_source:    str
class_name_canonical: str | null
class_id_gfs:         int | null
instance_conf:        float
mask_area:            int
view_count:           int | null
visible_ratio:        float | null
mean_depth_residual:  float | null
proposal_origin:      "2d" | "3d" | "fused" | null
valid:                bool
invalid_reason:       str | null
```

### 6.2 输出层：点级 Open3DIS evidence cache

建议每个场景保存一个压缩 `.npz`，字段如下：

```text
scene_id                 UTF-8 scalar
point_uid                int64[N]
open3dis_top1            int16[N]       # GFS class id；无效为 -1
open3dis_conf            float32[N]
open3dis_valid           bool[N]
open3dis_instance_id     int32[N]       # 无效为 -1
open3dis_coverage        float32[N]      # 视角/实例覆盖质量
open3dis_margin          float32[N]
open3dis_source_type     uint8[N]       # 2D/3D/fused
```

若缓存能提供 top-k 类别，优先保存稀疏矩阵：

```text
open3dis_topk_ids        int16[N,K]
open3dis_topk_scores     float32[N,K]
```

不要求生成完整 `[N,C]` logits；完整矩阵会浪费空间且容易让未覆盖类被误解释成低概率。最终 fusion 前再构造校准后的稀疏分布。

### 6.3 RegionPLC 侧适配字段

在不改动训练代码的前提下，离线导出当前 RegionPLC/AI target 所需字段：

```text
regionplc_top1
regionplc_conf
regionplc_margin
regionplc_valid
ai_infill_mask
source_mask              # raw / PS / adaptive_infill
current_vanilla_target
point_uid
```

双教师缓存只允许通过 `point_uid + scene_id` join，禁止按数组位置盲拼。

---

## 7. 场景、点序和类别对齐规范

### 7.1 Scene ID 对齐

所有来源统一使用 `sceneNNNN_YY`（`N/Y` 均代表十进制数字），并执行：

```text
set(open3dis_scene_ids) ∩ set(gfs_val_scene_ids)
set(open3dis_scene_ids) - set(gfs_val_scene_ids)
set(gfs_val_scene_ids) - set(open3dis_scene_ids)
```

必须输出三者的数量和完整列表。当前本地 GFS/Pointcept 元数据是 `D_train=1201`、`D_val=312`、`D_test=100` [L4][L5]。官方指南的默认 ScanNet200 结果目录是 validation-oriented，不能因为目录名相似就假设 split 一致 [4]。

执行 split firewall：

```text
D_train: 允许生成训练 target；必须由 cache_train 覆盖
D_val:   只允许冻结评估、互补性审计和最终报告
D_test:  无 GT 时不参与阈值选择或伪标签训练
```

校准集必须从 `D_train` 中另划 `D_cal`，并与 few-shot support/mix 的 scene 集合隔离；若只能在 `D_val` 上测量，只能标记为 exploratory calibration，不能用于部署阈值或 full20 target。

### 7.2 Point UID 优先级

Open3DIS 的 3D mask 在官方管线中应当与原始 PLY/预处理点顺序绑定，但具体发布包仍需在下载后验证。GFS-VL 则在 Pointcept `GridSample(grid_size=0.02, hash_type="fnv")` 后训练，训练模式每个 voxel 随机选择代表点 [L4][L6]。因此“原始 vertex index -> GFS voxel point”的映射必须显式保存，不能以数组长度相等代替对齐。

对齐优先级从高到低：

1. 共同的 ScanNet 原始 vertex index；
2. 相同原始 PLY 行号及文件 SHA256；
3. 官方预处理记录中显式保存的 `point_id`；
4. 坐标近邻匹配（只作为审计工具，不作为默认生产映射）。

禁止只用 `xyz` 四舍五入近邻作为最终对齐键：重复坐标、下采样、法向/颜色排序和 voxelization 都可能制造一对多映射。

### 7.2.1 无损整数 voxel-to-vertex 映射

以原始 PLY 顶点表为唯一源，令 `x_v` 是 vertex `v` 的坐标，`h=0.02`：

\[
q_v=\left\lfloor \frac{x_v}{h}\right\rfloor\in\mathbb Z^3,
\qquad
H[q]=\{v:q_v=q\}.
\]

`H` 必须保存为 tuple/int64 key 到**全部 vertex IDs** 的多值字典，而不是只保存一个近邻。对每个 GFS 训练 voxel：

1. 按与 Pointcept 完全相同的 `floor(coord/0.02)` 和最小坐标平移生成 `q`；
2. 用 `H[q]` 找到该 voxel 的原始 vertex 集合；
3. `GridSample(mode="train")` 选择的 `idx_unique` 直接继承对应原始 vertex 的 Open3DIS evidence；
4. 若一个 voxel 内存在多个实例/类别，计算 purity 和 top-2 margin；不满足阈值则输出 `open3dis_valid=false`，不使用 KD-tree 强行决策；
5. 保存 `raw_vertex_id`, `voxel_key`, `idx_unique`, `inverse` 和 `point_order_sha256`。

Pointcept 的 `GridSample` 在训练模式会随机抽取每个 voxel 的一个代表点，在测试模式通过 `inverse` 将 voxel 结果还原到原点集 [L6]。因此标签应在**原始点/voxel 选择前**携带并随同一 `idx_unique` 传播；随机旋转、jitter、elastic 等增强后禁止重新用欧氏 KD-tree 反查。薄墙、重合面和隔断两面即使欧氏距离很小，也不会因为整数 voxel key 被静默交换。

### 7.3 坐标和点数检查

每场景至少记录：

```text
N_ply
N_groundtruth
N_regionplc
N_open3dis_mask
xyz_sha256
point_order_sha256
```

验收条件：

```text
N_ply == N_groundtruth == N_regionplc == N_open3dis_mask
```

这个等式只适用于“原始 vertex-level cache”场景；若 Open3DIS cache 本身已经 voxel/downsample，必须改为：

```text
N_open3dis_points != N_ply 允许存在
但必须提供 voxel_to_original_vertex_ids（多值）和覆盖审计
```

没有这个映射时，该场景只能作为离线可行性样本，不能训练。

### 7.4 ScanNet200 类别映射

Open3DIS `configs/scannet200.yaml` 的 `num_classes` 是 198，并使用 `final_class + 1` 生成 benchmark label [3][16]。本地 GFS 配置则从 `CLASS_LABELS_BASE` 和 `CLASS_LABELS_BASE_NOVEL` 构造 12 Base + 45 Novel，并用 `ignore_index=-1` [L4][L5]。因此不能假设“ScanNet200 就是连续 0–199 且两个工程整数相同”。

特别注意：Open3DIS 的 `final_class + 1` 只是其 benchmark evaluator 的 1-based label，不是 GFS-VL 的训练类别 ID；ScanNet 原始 taxonomy ID、Open3DIS `final_class`、Open3DIS evaluator label 和 GFS internal ID 是四套不同坐标。

建立唯一的 `class_map.yaml`：

```yaml
version: scannet200_gfs_canonical_v1
source:
  open3dis_internal_zero_based: 0
  open3dis_eval_one_based: 1
  gfs_internal: 0
classes:
  - canonical_name: chair
    open3dis_id: 0
    gfs_id: <from_current_gfs_mapping>
    split: base_or_novel
    aliases: [chair, seat]
```

映射规则：

- 唯一允许的主链是 `Open3DIS final_class -> canonical_name -> GFS internal id`，融合阶段禁止使用 `final_class + 1` 直接索引 GFS；
- 先按 canonical English name，再按人工审核的 aliases；
- 任何一对多或多对一映射必须显式列入 `ambiguous`，默认输出 invalid；
- `void`, `unannotated`, `other` 不得强行映射到 Novel；
- Base/Novel split 由当前 GFS 配置提供，不能从 Open3DIS 结果反推；
- 每个类别输出 support count、覆盖率和校准样本数，防止长尾类因 zero evidence 被错误当作低置信。

本地配置副本的 `CLASS_LABELS_BASE_NOVEL` 文字列表出现重复 `object`；这可能是当前 fork 的类别配置问题，也可能是有意的占位类别。必须在 `a800` 实际运行配置上复核：若重复存在，则 `object` 两个位置都标记为 `ambiguous`，在未给出额外区分字段前不得自动映射。强校验应包含：

```text
source_id ∈ [0,197]
canonical_name -> exactly one GFS id
GFS id ∈ [0,56] or target=-1
void/unknown -> target=-1
no integer-only +1/-1 conversion
```

### 7.5 实例重叠和空洞处理

Open3DIS 输出多个实例可能在点级重叠。默认不使用简单“最后写入覆盖”，而采用可审计的优先级：

\[
v_k(i)=
\operatorname{conf}_k
\cdot q_{\text{view},k}
\cdot q_{\text{geom},k}
\cdot q_{\text{area},k},
\]

取最大 `v_k(i)`，但若前两名差值小于 `δ_overlap`，则点标记 `open3dis_valid=false`。实例边界内外分别统计 coverage，避免用大实例吞掉相邻小类。

---

## Methodology | 8. 双教师融合算法（只生成 hard/ignore）

### 8.1 只处理 AI-infill 的第一版

第一版应严格限制作用范围：

- Base 已有硬标签不改；
- 当前 raw/PS target 不改，作为 non-AI source 对照；
- 只在 `ai_infill_mask=True` 的点上测试双教师；
- Open3DIS 无效或冲突时默认 `-1` 或保留 vanilla target，具体选择由 calibration scene 预注册；
- 不把 Open3DIS 标签传播到它没有覆盖的点。

这样才能回答“第二教师是否降低 AI infill 噪声”，而不是同时改变整个 GFS-VL 数据分布。

### 8.2 先校准，再融合

Open3DIS 的 `conf` 和 RegionPLC 的 confidence 不能直接比较。对每个教师分别在 calibration scenes 上做：

1. temperature scaling 或 isotonic calibration；
2. class-conditional reliability；
3. instance size、view count、boundary distance 分桶；
4. scene-level bootstrap/Wilson upper bound；
5. 只使用 calibration GT 选择阈值，test/train scene 不得泄漏 GT。

记校准后的稀疏分布为 `p_R(c|i)` 与 `p_O(c|i)`。若 Open3DIS 只有 top-1 和 confidence，则构造一个明确的“top-1 + unknown”分布，不能把缺失类别伪装成均匀低概率。

### 8.3 融合分数

可用的诊断分数为：

\[
s_i(c)=w_R(i)\log(p_R(c\mid i)+\epsilon)
       +w_O(i)\log(p_O(c\mid i)+\epsilon)
       +w_G(i)\,g_i(c),
\]

其中：

- `w_R(i)`：RegionPLC 校准可靠度；
- `w_O(i)`：Open3DIS 实例/视角/覆盖可靠度；
- `g_i(c)`：几何一致性，仅作边界和 component guard，不独立创造类别；
- `ε`：防止稀疏分布取对数发散。

第一版不建议直接学习一个大型 fusion network。规则和线性校准足以做因果审计，降低过拟合和数据泄漏风险。

### 8.3.1 连续分数与离散执行的职责边界

连续分数 `s_i(c)` 在本方案第一版中**不直接生成训练 target**。它的用途限定为：

1. 在 `D_cal` 上画 risk-coverage 曲线、按 source/class/component 排序；
2. 诊断两个教师的相对可靠度和冲突强度；
3. 为透明规则中的 `tau_R/tau_O/tau_margin/tau_instance` 提供离线候选范围；
4. 写入 provenance，便于后续分析。

实际执行使用 8.4 的显式 decision tree，只读取校准后的 top-1、confidence、margin、instance quality、coverage 和 geometry guard；第一版代码不得使用 `argmax_c s_i(c)` 直接写入 hard target。若未来要让 `s_i` 参与最终 argmax，必须另立 `score-policy-v2` 实验，并与 rule-v1 做独立 paired comparison，不能在同一 arm 中混用。

### 8.4 Hard/ignore 决策规则

令 `c_R=argmax p_R`，`c_O=argmax p_O`，令 `a_R,a_O` 为校准后的置信度、`m_R,m_O` 为 margin，`q_O` 为 Open3DIS 实例质量。`s_i(c)` 只作为离线诊断字段，不参与下列 rule-v1 的直接赋值。

推荐的部署策略：

```text
if source != adaptive_infill:
    target = current_vanilla_target

elif not open3dis_valid:
    target = current_vanilla_target 或 -1
    # 由 calibration 预注册；不得按样本结果临时选择

elif c_R == c_O
     and a_R >= tau_R
     and a_O >= tau_O
     and min(m_R, m_O) >= tau_margin
     and q_O >= tau_instance:
    target = c_R                 # agreement hard target

elif c_R != c_O
     and a_O >= tau_override
     and q_O >= tau_instance
     and a_R <= tau_R_uncertain
     and geometry_guard_pass:
    target = c_O                 # independent Open3DIS override

else:
    target = -1                  # unresolved conflict -> ignore
```

这不是 RCPL：不存在候选集合或 partial loss；每个点最终只有一个离散类别或 `-1`。

### 8.5 选择性监督的目标函数

双教师的离线优化不是最大化 agreement，而是风险-覆盖折中：

\[
\operatorname{Risk}(\tau)
=P(\hat y_{dual}\ne y\mid \hat y_{dual}\ne -1),
\qquad
\operatorname{Coverage}(\tau)
=P(\hat y_{dual}\ne -1).
\]

优先要求 high-confidence hard target 的 risk 下降，再逐步提高 coverage。对 AI-infill 区域尤其要报告：

```text
hard precision
hard coverage
AI class-wrong reduction
correct infill lost by abstention
Base-to-Novel false positive
per-class / per-component risk
```

### 8.6 为什么不直接加权平均 logits

Open3DIS 是 instance-level、RegionPLC 是 dense point-level，两者的置信度校准、覆盖集合和错误条件不同。未经校准的 arithmetic/logit average 可能让“高置信但覆盖很小的实例”支配整块场景。融合分数只能用于离线诊断；部署仍需经过 hard/ignore gate。

---

## 9. 伪代码与数据流

```python
for scene in gfs_train_scenes:  # 1201; never use D_val cache for training
    r = load_regionplc_evidence(scene)
    o = load_open3dis_point_evidence(scene)
    assert r.scene_id == o.scene_id
    assert r.point_uid_hash == o.point_uid_hash

    y = load_current_vanilla_target(scene)
    source = load_source_mask(scene)
    out = y.copy()

    for i in np.flatnonzero(source == ADAPTIVE_INFILL):
        if not o.valid[i]:
            out[i] = policy_invalid(r[i], y[i])  # calibrated: keep or -1
            continue

        r_cal = calibrate_regionplc(r[i])
        o_cal = calibrate_open3dis(o[i])

        if agree_high_conf(r_cal, o_cal) and instance_quality_ok(o[i]):
            out[i] = top1(r_cal)
        elif independent_override(r_cal, o_cal, o[i]):
            out[i] = top1(o_cal)
        else:
            out[i] = -1

    validate_hard_or_ignore(out, num_classes=C)
    save_npz(scene, hard_target=out, provenance={...})
```

必须保存每个点的 provenance：

```text
target_source = vanilla | dual_agree | open3dis_override | ignore_conflict
regionplc_conf, open3dis_conf, open3dis_instance_id
calibration_version, threshold_version, cache_sha256
```

这样才能在训练后把 HM 变化回溯到具体 source 和 action，而不是只看到一个黑盒结果。

---

## 10. 分阶段实验计划

### P0：缓存下载、格式和对齐审计（不训练）

**输入**：官方 Google Drive 候选包；若下载失败，记录失败原因，不立即启动自提取。

#### P0.0 Split firewall（先于所有格式检查）

建立并签名保存：

```text
D_train = 1201 scenes  # GFS-VL 20-epoch train split
D_val   = 312 scenes   # frozen evaluation split
D_test  = 100 scenes   # no-GT test split，不用于校准
```

执行以下硬断言：

```text
train_cache_scene_ids ⊆ D_train
val_cache_scene_ids   ⊆ D_val
train_cache_scene_ids ∩ D_val = ∅
```

若官方包只含 `D_val`，则：

- 允许 P1 做一次不调阈值的 descriptive/offline audit；
- 不允许从 `D_val` 生成训练 target；
- 不允许运行 P2/P3 full20；
- 不能把 val-only 的互补性结果写成训练收益。

full20 的必要条件是 `coverage(train_cache, D_train)=100%`，或者明确改题为“受限训练子集实验”并重新命名、重新报告分母。使用验证场景伪标签训练并在同一验证场景报告 HM 属于 data leakage。

**检查**：

1. archive checksum、解压目录和文件类型；
2. scene count 与对应 split manifest（训练必须对 1201，验证必须对 312）；
3. 每场景实例字段 `ins/final_class/conf`；
4. mask 长度、RLE 解码和点数；
5. class map 逐类对账；
6. 实例覆盖率、重叠率、空洞率、视角统计；
7. 10 个代表场景人工/脚本抽样检查，关注 thin/small/long-tail 类。

**通过条件**：

```text
scene alignment = 100% of intended split
full20 training cache coverage = 100% of D_train
point alignment = 100% for every admitted scene
class mapping ambiguity = 0 for admitted classes
no silent RLE/dtype/point-order conversion
```

如果官方包只有部分场景，生成 `admitted_scene_manifest`，后续只做对应 split 的 offline complementarity，不得直接宣称 ScanNet200 full-val 或 full-train 结果。

### P1：离线互补性审计（使用 GT 仅作评价）

固定 RegionPLC 和 Open3DIS，不训练学生。对每个 point/component/class 计算：

阈值选择只允许使用 `D_cal ⊂ D_train`，且 `D_cal` 与 few-shot support/mix scenes、`D_val` 互斥。若只有 val cache，P1 只能报告验证集 descriptive metrics，不能据此选择 `tau`、不能生成训练 cache；这一步是防止把评估集信息反向写入训练策略的必要条件。

| 指标 | 目的 |
|---|---|
| `Acc_R`, `Acc_O` | 各教师边际质量 |
| `Q_{O|R}` | Open3DIS 修复 RegionPLC 错误的能力 |
| `Q_{R|O}` | RegionPLC 修复 Open3DIS 错误的能力 |
| `rho_err` | 错误相关性 |
| agreement precision | 两者同意时是否真的可靠 |
| valid coverage | Open3DIS 有效覆盖率 |
| override precision | Open3DIS 冲突改写的安全性 |
| thin-class harm | 小/薄/长尾类的副作用 |

切分至少包含：AI-infill、raw/PS、Base-to-Novel、novel class、boundary/interior、small/large instance。

**建议准入门槛（预注册，可由人工评审调整）**：

- agreement hard target precision 的 calibration UCB 不高于目标风险（例如 10%）；
- Open3DIS override 在 calibration scenes 的 precision 明显高于 RegionPLC 冲突保留策略；
- `Q_{O|R}` 有正的 scene-bootstrap 下界，而不是仅点级大样本显著；
- AI-infill coverage 不低于预设最低值，否则只是把监督删除掉；
- Base-to-Novel FP 和 worst-tail class 不恶化。

如果 P1 显示 `Q_{O|R}` 接近 0 或 `rho_err` 接近 1，停止双教师路线，不跑 full20。

### P2：1-epoch target-contract smoke

只测试 target 文件和训练接口，不追求最终指标。对每个 admitted scene：

1. 生成 vanilla target；
2. 生成 RegionPLC-only selective target；
3. 生成 Open3DIS-only target；
4. 生成 agreement-only target；
5. 生成 agreement + selective override target。

每个 arm 必须报告：hard/ignore 数、每类数量、每 scene 数量、loss 有效点数、target checksum、首个 epoch 是否出现 NaN/崩溃。若目标数量差异仅来自 ignore，必须显式记录 coverage，不能用隐含 loss scaling 掩盖。

### P3：regis1 配对 full20

只有在 `cache_train_manifest` 覆盖 1201 个 `D_train` scenes、且 P0/P1 通过后，才允许进入该阶段。`cache_val_manifest` 只能用于冻结评估，不得混入 train loader。保持现有 E1 seed 约定，建议至少以下 arms：

| Arm | 作用 |
|---|---|
| V0 | vanilla GFS-VL 当前 baseline |
| V1 | RegionPLC-only，当前 vanilla target |
| V2 | Open3DIS-only（只在有效覆盖点） |
| V3 | agreement-only |
| V4 | agreement + Open3DIS selective override |
| V5 | matched random-drop/ignore 对照，匹配 V3 coverage |
| V6 | oracle-only 诊断，不作为方法结果 |

主指标：paired `ΔHM`；次指标：`ΔmIoU-N`、`ΔmIoU-B`、hard precision、AI class-wrong、coverage、B2N FP、45 个 Novel 类逐类变化。

**预注册建议**：

- Base non-inferiority margin：`-0.002 HM` 或更严格；
- practical HM gain：`+0.003`；
- 至少 5 个 paired seeds，scene-level bootstrap CI；
- 不因中途结果追加/删除 seed；
- 所有阈值只能来自 calibration scenes。

### P4：跨 registration 确认

E2 当前不能直接支持泛化结论：regis2-4 同时改变了多个权重，并发生 checkpoint 路径覆盖；regis5 尚未完成 [L2]。双教师只有在 regis1 通过 P3 后，才进入 regis2-5；每个 registration 必须独立保存：

```text
RegionPLC checkpoint SHA256
Open3DIS cache SHA256
class_map SHA256
calibration manifest
target manifest
student checkpoint
```

### P5：条件 GeoPurify 支线

只有当 P1 证明双教师能提供正确 semantic anchor，才在 fragmented/boundary 子集测试 GeoPurify 风格 affinity：

\[
A_{ij}=\frac{\exp(\operatorname{sim}(g_i,g_j)/\tau)}
{\sum_{k\in\mathcal N(i)}\exp(\operatorname{sim}(g_i,g_k)/\tau)},
\qquad
F^{t+1}=AF^t.
\]

传播只能在已通过双教师语义门控的 instance/component 内进行，并设 boundary guard、最大步数和小类保护；不能对全体 AI labels 初始化传播。

---

## 11. 评价指标与分析模板

### 11.1 入口质量

\[
\text{Precision}_{hard}
=\frac{\#\{i:y_i\neq -1, y_i=y_i^{GT}\}}
{\#\{i:y_i\neq -1\}},
\qquad
\text{Coverage}=\frac{\#\{i:y_i\neq -1\}}{N}.
\]

同时报告 `Precision × Coverage`，避免通过全部置 `-1` 获得虚高 precision。

### 11.2 双教师增益上限

在离线 GT 诊断中计算：

\[
\operatorname{OracleGain}_{O|R}
=P(E_R=1,E_O=0),
\]

它是 Open3DIS 理论上可纠正 RegionPLC 错误的上限；实际 selective override 只能低于该上限。若该量本身很小，继续调阈值没有意义。

### 11.3 下游指标

- `mIoU-B`、`mIoU-N`、`mIoU-A`、`HM`；
- Novel 45 类的 macro mean、worst-10、每类 support/coverage；
- Base-to-Novel false positive；
- scene-level and component-level bootstrap；
- paired seed CI，而不是只对数百万点做 iid 显著性检验。

### 11.4 必须做的反事实对照

至少包含：

```text
vanilla target
RegionPLC-only target
Open3DIS-only target
agreement-only target
matched random ignore with identical coverage
Open3DIS override-only target
```

`random ignore` 必须匹配 scene×class×source coverage，不能重复 E1 B4 的动态多次采样混淆。

---

## Limitations | 12. 主要风险与缓解

| 风险 | 影响 | 检测 | 缓解 |
|---|---|---|---|
| 官方缓存不是 full 312 场景 | 无法做全量结论 | scene manifest | 只做 admitted-scene offline；不足则暂停训练 |
| 实例级 `.pth` 不能直接点化 | 点标签错位 | mask 长度/point hash | 先构造 canonical converter，保存 provenance |
| mask overlap/void | 边界错标、实例吞并 | overlap histogram、boundary audit | margin conflict -> invalid；不强行覆盖 |
| 类别 ID 0/1 或 taxonomy mismatch | 全局系统性错标 | name-based map、逐类对账 | canonical mapping；ambiguous 默认 ignore |
| Open3DIS coverage 低 | coverage 降、HM 下降 | valid coverage、per-class coverage | 只作为 selective teacher；保留 vanilla fallback |
| 共享 CLIP/2D 偏差 | 双教师错误相关 | `rho_err`、conditional correction | 不以 agreement 当真值；增加 random/geometry 对照 |
| coherent 2D 错误 | 第二教师自信地重复错误 | component-level confusion | override 需独立校准 + 视角/几何质量 |
| 小物体/薄结构被 mask 吞掉 | Novel tail/Base 下降 | thin-class harm、boundary F1 | boundary guard；边界 ignore；类级阈值收缩 |
| Open3DIS confidence 未校准 | 错误 hard target | reliability diagram/ECE | temperature/isotonic + scene bootstrap |
| GT 泄漏到阈值 | 结果虚高 | calibration/test manifest | scene-level split，阈值只在 calibration 选 |
| 训练 loss mass 变化 | HM 增益无法归因 | effective supervised count | vanilla CE + 记录 hard/ignore coverage；matched random control |
| 许可证/数据再发布 | 合规风险 | LICENSE/Google Drive terms | 只在内部使用，记录来源，不将缓存提交仓库 |
| 服务器暂时不可达 | 无法核对现有本地资产 | SSH connectivity log | 不虚构“服务器已有缓存”；恢复后先只读盘点 |

---

## Recommendations | 13. 失败时的路线选择

### 13.1 官方 cache 无法下载或不覆盖目标 split

本阶段不自行运行 SAM + CLIP + 反投影管线。先使用已有 GFS/RegionPLC 资产完成 P0/P1 的 source-specific 审计；只有人工评审批准并明确 GPU、时间、许可证后，才把 Open3DIS 官方脚本作为下一阶段工程任务。

### 13.2 Open3DIS 只能提供 instance AP 结果

仍可做离线实例级互补性分析，但不能直接生成 GFS 点级 target。不得把 instance AP 提升误写成 semantic point precision 提升。

### 13.3 Open3DIS 互补性不足

若 `Q_{O|R}` 低、`rho_err` 高或 coverage 太低，则停止双教师 full20，转回：

1. source-aware selective hard/ignore；
2. 静态/动态 random matched dose 实验；
3. 学生吸收和 loss mass 的 vanilla 接口优化；
4. 仅在 boundary/fragmented 子集尝试 GeoPurify。

### 13.4 结果 precision 提高但 HM 不提高

这不一定说明教师失败。需要检查：

```text
coverage 是否过低
Novel 类是否被过度 ignore
Base 是否被误伤
学生是否能吸收 hard target
scene/component 分布是否变化
```

但在本方案的最小约束下，不能为了提高 coverage 重新引入 RCPL partial loss；应先调整 hard/ignore gate 和 class/scene calibration。

---

## Synthesis | 14. 最终可行性结论

### 14.1 路线是否正确

方向是正确的：针对 coherent semantic error，引入**不同生成机制的第二语义教师**比继续做单教师 confidence 自检更有理论依据。Open3DIS 的 2D mask guidance、实例级 extent 与 RegionPLC 的 3D dense prior 具有潜在互补性 [2][3]。

但“适配”必须限定为：

- 先离线缓存对齐；
- 先测 conditional correction；
- 只选择性进入 AI-infill；
- 最终输出 hard/ignore；
- 不使用 RCPL；
- 不把 GeoPurify 的局部几何传播当成语义纠错器。

### 14.2 当前瓶颈在哪里

当前首要瓶颈不是“缺一个更大的 teacher”，而是四个接口问题：

1. **因果瓶颈**：AI source、raw/PS source 和 student routing 没有完全隔离；
2. **资产瓶颈**：Open3DIS 官方缓存的真实下载、覆盖和点序尚未验证；
3. **监督瓶颈**：RCPL 已证明 post-hoc correction 不可用，必须先回到统一 hard/ignore target；
4. **泛化瓶颈**：E2 的 registration 资产和配置被混淆，当前尚无跨 registration 证据。

### 14.3 下一步执行顺序

```text
人工下载并校验官方 Open3DIS cache
    -> P0 scene/point/class alignment
    -> P1 offline Q_{O|R}, rho_err, risk-coverage
    -> 若准入通过：P2 target-contract smoke
    -> P3 regis1 paired full20
    -> P4 regis2-5 独立确认
    -> 只有有 semantic anchor 后，才做局部 GeoPurify
```

这条顺序能够回答用户最关心的三个问题：

1. **AI 是否真是瓶颈**：由 source-specific oracle 和下游 paired effect 回答；
2. **Open3DIS 是否适配**：由 point alignment、conditional correction 和 coverage-risk 回答；
3. **效果是否值得工程化**：由 vanilla CE 的 full20 HM、Novel、Base non-inferiority 和 tail-class 分析回答。

在上述证据完成前，最严谨的结论仍然是：

> Open3DIS 双教师是一个有明确互补机制、但尚未经过缓存对齐和条件纠错验证的候选路线；其最可能的有效形态是 selective semantic veto/override，而不是全量替换 RegionPLC 或直接做几何平滑。

---

## 15. 交付前检查表

### 数据

- [ ] 官方 Google Drive 文件下载成功并记录 SHA256；
- [ ] 312 scene coverage 或 admitted-scene manifest 已确认；
- [ ] `.pth` 字段和 RLE 解码已抽样验证；
- [ ] point UID/点序 hash 一致；
- [ ] class map、Base/Novel split、void 规则签名固化。

### 方法

- [ ] RCPL 相关代码路径不参与新方案；
- [ ] 训练 target 只含 `0..C-1` 或 `-1`；
- [ ] fusion 只作用于预注册的 AI-infill mask；
- [ ] agreement、override、invalid fallback 三个 action 可追溯；
- [ ] 阈值只来自 calibration scenes。

### 实验

- [ ] P1 报告 `Q_{O|R}`、`Q_{R|O}`、`rho_err` 和 risk-coverage；
- [ ] matched random-ignore 对照与双教师 coverage 匹配；
- [ ] full20 使用 paired seeds 和 scene-level bootstrap；
- [ ] 报告 45 Novel 类、Base-to-Novel FP、thin/small class harm；
- [ ] regis2-5 的 checkpoint/config/cache 互不覆盖。

---

## 16. 参考资料

> 链接均在 2026-08-18 进行公开页面/API 检索；本节同时区分论文事实与项目内部实验事实。

### 项目内部资料

- **[L1]** `D:\Ai\a800\新方法\GFS_VL_研究总报告_20260811.md`，项目路线、GFS-VL/V3U/adapter 历史结果。
- **[L2]** `D:\Ai\a800\新方法\文献精读报告\GFS_VL_E0-E4_路线再评估_20260817.md`，E0-E4 审计、B1-B6 数值、RCPL 接口和 GeoPurify 适配性复核。
- **[L3]** `D:\Ai\a800\新方法\文献精读报告\GeoPurify_实验矩阵执行总报告_E0-E4_20260815.md`，E1 完成情况及 E2/E3/E4 资源状态。
- **[L4]** `D:\Ai\a800\fewshot\remote_work\configs\scannet200\semseg-pt-v3m1-0-gfsregistrain_k5.py`，当前 GFS-VL 配置：`split="train"`、20 epoch、12 Base/45 Novel、`ignore_index=-1`、`GridSample(grid_size=0.02)`。
- **[L5]** `D:\Ai\a800\fewshot\HOP3D_official_20260626\pointcept\datasets\preprocessing\scannet\meta_data\scannet200_constants.py` 与 `scannet200_splits.py`，ScanNet200 类别、Base/Novel 常量及本地 1201/312/100 scene 列表。
- **[L6]** `D:\Ai\a800\fewshot\HOP3D_official_20260626\pointcept\datasets\transform.py`，Pointcept `GridSample` 的 `floor(coord/grid_size)`、FNV hash、train 随机代表点和 test inverse 实现。

## Bibliography | 论文、代码和数据

[1] GFS-VL, *Generalized Few-shot 3D Point Cloud Segmentation with Vision-Language Model*, arXiv:2503.16282.  https://arxiv.org/abs/2503.16282

[2] Yang et al., *RegionPLC: Regional Point-Language Contrastive Learning for Open-World 3D Scene Understanding*, CVPR 2024, arXiv:2304.00962.  https://arxiv.org/abs/2304.00962

[3] Nguyen et al., *Open3DIS: Open-Vocabulary 3D Instance Segmentation with 2D Mask Guidance*, CVPR 2024, arXiv:2312.10671.  https://arxiv.org/abs/2312.10671

[4] Open3DIS official repository and data guide.  https://github.com/VinAIResearch/Open3DIS ； https://github.com/VinAIResearch/Open3DIS/blob/main/docs/DATA.md

[5] Peng et al., *OpenScene: 3D Scene Understanding with Open Vocabularies*, CVPR 2023, arXiv:2211.15654.  https://arxiv.org/abs/2211.15654

[6] Takmaz et al., *OpenMask3D: Open-Vocabulary 3D Instance Segmentation*, NeurIPS 2023, arXiv:2306.13631.  https://arxiv.org/abs/2306.13631

[7] Wang et al., *ISBNet: a 3D Point Cloud Instance Segmentation Network with Instance-aware Sampling and Box-aware Dynamic Convolution*, CVPR 2023, arXiv:2303.00246.  https://arxiv.org/abs/2303.00246

[8] Kirillov et al., *Segment Anything*, ICCV 2023, arXiv:2304.02643.  https://arxiv.org/abs/2304.02643

[9] *GeoPurify: A Data-Efficient Geometric Distillation Framework for Open-Vocabulary 3D Segmentation*, ICLR 2026, arXiv:2510.02186.  https://arxiv.org/abs/2510.02186

[10] Zhang et al., *FlexMatch: Boosting Semi-Supervised Learning with Curriculum Pseudo Labeling*, NeurIPS 2021, arXiv:2110.08263.  https://arxiv.org/abs/2110.08263

[11] Wang et al., *FreeMatch: Self-adaptive Thresholding for Semi-supervised Learning*, ICLR 2023, arXiv:2205.07246.  https://arxiv.org/abs/2205.07246

[12] Li et al., *DivideMix: Learning with Noisy Labels as Semi-supervised Learning*, ICLR 2020, arXiv:2002.07394.  https://arxiv.org/abs/2002.07394

[13] Wang et al., *PiCO+: Contrastive Label Disambiguation for Robust Partial Label Learning*, arXiv:2201.08984.  https://arxiv.org/abs/2201.08984

[14] Angelopoulos et al., *Conformal Risk Control*, arXiv:2208.02814.  https://arxiv.org/abs/2208.02814

[15] *Training-Free Open-Vocabulary 3D Point-Cloud Segmentation on the Generalized Few-Shot Benchmark*, arXiv:2607.15331 (2026 preprint).  https://arxiv.org/abs/2607.15331

[16] Open3DIS official `ablation/inst_run.py` and `configs/scannet200.yaml`, showing instance `.pth` fields, `final_class + 1`, `num_classes: 198`, and ScanNet200 path contract.  https://raw.githubusercontent.com/VinAIResearch/Open3DIS/main/ablation/inst_run.py ； https://raw.githubusercontent.com/VinAIResearch/Open3DIS/main/configs/scannet200.yaml

[17] Official Open3DIS result candidates: `Scannet200_OpenVocab_ISBNet-GSAM` and `Scannet200_OpenVocab_GSAM` Google Drive links listed in [4].  https://drive.google.com/file/d/1DpuNSdLjNHIjjNr6fAu6oVwVRabatnpy/view?usp=sharing ； https://drive.google.com/file/d/1EV2BuRn8Qu889EnmI8vUc2y9tmRTnVPW/view?usp=sharing

[18] `jkim50104/OVMap-scannet200` community asset index (not Open3DIS; format/licence require independent audit).  https://huggingface.co/datasets/jkim50104/OVMap-scannet200

[19] `maartenImjalli143/scannet200_50_2d_mask` community 50-scene 2D mask asset (not point-level Open3DIS cache).  https://huggingface.co/datasets/maartenImjalli143/scannet200_50_2d_mask

[20] RegionPLC official repository and ScanNet data guide.  https://github.com/CVMI-Lab/PLA/tree/regionplc ； https://github.com/CVMI-Lab/PLA/blob/regionplc/docs/DATASET.md

[21] RegionPLC Hugging Face model/data organization.  https://huggingface.co/jihanyang/RegionPLC ； https://huggingface.co/datasets/jihanyang/RegionPLC_ScanNet200
