# Open3DIS PS 修复 + HOP3D 学生端实验计划

> 项目：GFS-VL × ScanNet200 5-shot generalized few-shot 3D segmentation
> 目标路线：保留 GFS-VL 原生 adaptive infill 完整开启；用 Open3DIS 仅修复 RegionPLC 的 raw/PS（不触碰 AI 区）；用 HOP3D 提升学生端的 Base/Novel 稳定性。
> 本文只定义实验、数据接口和判定规则，不修改训练代码、不启动训练。
> 映射状态：已完成官方 ScanNet200 taxonomy 锚定的静态对齐；后续实验只沿用静态映射主线。

> **⚠️ 勘误声明（2026-08-20，重要）**：
> 为了消除语义歧义，本版明确：**原生 GFS-VL adaptive infill（AI）为基线管线固定部分，在所有 arm 中一律保持开启，本实验从不关闭它**。
> 本实验真正控制的因子是 **Open3DIS 是否纠错**：
> ① **Open3DIS 默认并核心地纠错 raw/PS**（S1/S2/S3）；
> ② **Open3DIS 不纠错 AI-infill**（这就是用户语义的 “AI-off”；原生 AI 保留）；
> ③ “AI-on” 仅指 Open3DIS 额外纠错 AI-infill 的**探针**（默认关闭，需 P1-v3 门槛）。
> 之前把 “AI-off” 误实现为关闭原生 AI 的已运行训练**全部作废**，重新按本语义挂起（见 §5.1、§7.4）。

## 1. 执行摘要

当前数据支持一条比“用 Open3DIS 修复 AI-infill”更合理的路线：用官方 taxonomy 静态解码后的 Open3DIS 作为 raw/PS 阶段第二证据源，保留 GFS-VL 原生 AI adaptive infill 完整不变（Open3DIS 不对 AI 区做任何类别改写），再用 HOP3D 的 HOP-Rep、HOP-Grad、HOP-Ent 处理学生端的表示分离、Base forgetting 和 Novel 适配。
但必须先限定三条结论的含义：

1. 静态对齐已经由论文、官方代码和 312 个 val 场景 × 两种 cache 实测共同锁定：`final_class` 是 `INSTANCE_CAT_SCANNET_200[final_class]` 的 0-based 索引。旧经验映射及其派生统计全部废弃。
2. 新静态解码覆盖显著扩大，但质量数字更诚实：55/198 个 Open3DIS 类别进入 GFS-57，点级覆盖 GSAM 55.4% / ISB 58.9%，点级 precision 仅 33.5%；限定 object 类后 precision 为 62.8% / 61.7%。因此不能再把 Open3DIS 写成 95% 单教师。
3. 旧 P1 中基于错误 GT/映射的 `Acc_B=77%`、agreement `92.6%`、`Q_OR=74.5%`、override `80%--83%` 等数字全部作废，必须使用 `point_evidence_v3` 重跑 P1 后再冻结 target 规则。
4. 勘误（2026-08-20）：本方案**保持原生 GFS-VL 自适应 AI 恒开**（从不关闭），主线是 **Open3DIS 纠错 raw/PS 且不纠错 AI**（“AI-off”=Open3DIS 不纠 AI）；“Open3DIS 纠错 AI-Infill”（AI-on）仅为探针，须经 P1-v3 门槛。“关闭原生 AI”已作废弃用，不得再据此排期。
5. HOP3D 只能提高学生对已有监督的利用和 Base/Novel 稳定性，不能补救 Open3DIS 没有覆盖的类别，也不能把错误的整块语义监督自动变成正确标签。教师增益和学生增益必须通过因子实验拆开。

核心因果分解如下。令 (Y(T,S,A)) 表示教师 target 策略 (T)、学生结构 (S)、**Open3DIS 是否纠错 AI**（A，off=不纠 AI 主线默认；原生 GFS-VL AI 恒开）下的 HM：

\[
\Delta_T=Y(T_{repair},S_{HOP},A_{off})-Y(T_{vanilla},S_{HOP},A_{off}),
\]
\[
\Delta_S=Y(T_{vanilla},S_{HOP},A_{off})-Y(T_{vanilla},S_{GFS},A_{off}),
\]
\[
\Delta_{T\times S}=\left[Y(T_{repair},S_{HOP})-Y(T_{vanilla},S_{HOP})\right]
-\left[Y(T_{repair},S_{GFS})-Y(T_{vanilla},S_{GFS})\right].
\]

只有同时测量这三个量，才能判断“Open3DIS 修复教师 + HOP3D 学生”是否存在真实协同，而不是把两个独立增益相加后作口头归因。

## 2. 已有证据与路线重估

### 2.1 双教师离线证据

来自 `实验记录_完整版_v2_20260819.md`、`实验记录_完整版_20260819.md`、`实验运行日志.md` 和静态对齐重做报告的可复用事实。下表中旧 P1 的 Open3DIS 侧数字已经标记为废弃，不得用于新实验：

| 区域/指标 | RegionPLC | Open3DIS | 结论 |
|---|---:|---:|---|
| raw precision | 70.6% | - | 原始 VLM 仍有大量系统性误标 |
| PS valid precision | 52.6% | **object 类 62.8% / 61.7%**（GSAM/ISB） | 新静态解码后 Open3DIS 仍可能优于 A，但必须重算 raw/PS 条件精度 |
| Open3DIS 点级覆盖 | - | **55.4% / 58.9%**（GSAM/ISB） | 覆盖较旧经验表翻倍，但不能等价于有效高精度监督 |
| Open3DIS object 类覆盖 | - | **64.6% / 69.9%** | Open3DIS 不产 wall/floor 实例；两类应 abstain |
| Open3DIS 可映射类别 | - | **55/198 个 fc → 55 个 GFS 类** | 官方名称唯一映射，不再使用经验 fc→GFS 表 |
| Open3DIS 点级 precision | - | **33.5% / 33.5%** | 全点口径受 mask 边界、遮挡和 CLIP 近义混淆影响，不能宣称 95% |
| raw/PS agreement、override、Q_OR | - | **待 P1-v3 重算** | 旧 95.0%、92.6%、74.5%、80%--83% 均作废 |
| AI-infill agreement/override | 约 44.5% vanilla | **待 P1-v3 重算** | 原结论可作假设，不能直接作为新静态映射结果 |
| Open3DIS 长尾覆盖 | - | 仍需按 57 类重算 | 不能把 55 个 fc 覆盖推广为所有 Novel 类解决 |

静态对齐报告已经确认：旧经验映射的错误来自把 `segment200.npy` 的官方 `CLASS_LABELS_200` 位置序号误解成了 fork 自有编号。新链路必须是：

```text
Open3DIS final_class
  -> INSTANCE_CAT_SCANNET_200[final_class]
  -> canonical official ScanNet200 name
  -> GFS57.index(name) if name in GFS57 else -1
```

旧报告曾在错误映射上计算错误互补性指标。正确静态解码后，以下量必须重新计算，当前不预注册数值结论：

\[
Q_{O|R}=P(E_O=0\mid E_R=1),\qquad
\rho_{err}=\operatorname{Corr}(E_R,E_O),
\]
其中 (E_R,E_O) 分别是 RegionPLC 和正确静态解码后的 Open3DIS 点级错误指示。只有 P1-v3 的独立结果才能决定 agreement 或 override 是否进入训练。

### 2.2 HOP3D 本地证据

服务器已有正式结果，来源：
`D:\Ai\a800\fewshot\gfs-vl-official\paper_ieee_label_free_router_strict5e_gpuhour_audited_20260706_latex_review_20260707\latest_results_20260704\final_report_hop3d_formal.md`

本地 ScanNet200 5-shot HOP3D full5 正式均值：

| 指标 | HOP3D full5 |
|---|---:|
| mIoU | 0.4046 ± 0.0053 |
| Base | 0.6704 ± 0.0070 |
| Novel | 0.3337 ± 0.0053 |
| HM | 0.4456 ± 0.0059 |

相对有效本地 GFS-VL Route32 baseline HM=0.4242，提升 2.14 pp。正式实验使用 HOP3D `w_orth=0.1`，bs16 OOM 后采用 bs8 fallback；总成本约 201.36 GPU-hours（Phase-1 44.17，Phase-2 full5 157.19）。该结果是学生端参考，不可直接当成新教师 target 下的结果。
HOP3D 的目标是缓解 stability-plasticity trade-off。

**HOP-Grad**：从 Base 阶段梯度集合 (G={g^{(t)}}_{t=1}^T) 构造正交基 (B=GS(G))，Phase-2 时对 Novel 梯度做投影：
\[
\tilde g=g-B(B^\top g).
\]

**HOP-Rep**：先将特征投影到 Base 原型子空间，再取残差投影到 Novel 子空间：
\[
f_b(x)=\sum_k\langle f_\theta(x),\hat s_{b,k}\rangle\hat s_{b,k},\qquad
r^{(0)}(x)=f_\theta(x)-f_b(x),
\]
\[
f_n(x)=\sum_l\langle r^{(0)}(x),\hat s_{n,l}\rangle\hat s_{n,l},\qquad
r^{(1)}(x)=r^{(0)}(x)-f_n(x).
\]

**HOP-Ent**：提高置信度高的 Novel 预测并最小化条件熵，对 batch-level Novel 边际分布最大化熵，以避免 Novel 预测塌缩。HOP3D 原文损失结构为：
\[
L_{P1}=L_{base-seg}+\lambda_{orth}L_{orth},
\]
\[
L_{P2}=L_{seg}+L_{ent}+\lambda_{orth}L_{orth}.
\]

## 3. 不可违反的实验约束

### 3.1 监督接口

RCPL 全面废除。所有教师复杂性逻辑必须在 target 生成阶段解决，训练代码只接收：

\[
y_i\in\{0,1,\ldots,56,-1\}.
\]

其中 `-1` 作为 `CrossEntropyLoss(ignore_index=-1)`，不存在 candidate set、partial target、partial loss 或 RCPL disambiguation。

\[
L_{CE}=-\frac{1}{|H|}\sum_{i\in H}\log p_\theta(y_i|x_i),\qquad
H=\{i:y_i\ne-1\}.
\]

### 3.2 Split firewall

- (D_train=1201) 场景：只用于 Phase-1/Phase-2 训练和 train-only calibration；
- (D_val=312) 场景：只用于最终验证和描述性统计；
- (D_test=100) 场景：最后一次冻结配置后的测试；
- 当前官方 Open3DIS cache 仅有 312 个 val 场景；不能用它生成 full20 的训练监督；
- 若没有 train-side Open3DIS cache，则所有依赖 Open3DIS 的 “full20” 实验保持 blocked，只能完成 val-only target audit，不能把 val target 训练后再在同一 val 上报 HM。

### 3.3 点序对齐

```text
scene_id + raw ScanNet vertex id (point_uid)
```

Pointcept `GridSample` 后必须保留 `idx_unique`，目标标签必须通过 `point_uid` 映射到体素点；增强和 sphere crop 必须让已对齐的点标签同步变化。任何点数、唯一性、范围或 checksum 检查失败，实验立即停止。

### 3.4 类别坐标

固定四层坐标并在 manifest 记录：

1. ScanNet 原始 taxonomy id；
2. Open3DIS `final_class`（0-based open-vocabulary label space 索引）；
3. Open3DIS evaluator 使用的 `final_class+1`；
4. GFS internal id（0--56）。

禁止直接加减 1。正式静态映射使用 `open3dis_fc2scannet200_v3.yaml` 和 `gfs57_to_scannet200_v1.yaml`：先经过 canonical class name，再映射到 GFS-57。旧 `fork_seg2gfs.json`、`open3dis_fc_map_confident*.json`、`class_map.yaml` 和 `point_evidence_v2` 全部标记 deprecated，不得进入新实验。生成后用断言保证输出只在 `0..56` 或 `-1`。

静态映射的“成立”只表示**类别坐标解码正确**，不表示 Open3DIS 预测准确率高，也不表示所有冲突点都应 override。映射正确性和教师预测质量必须由 P1-v3 分开评估。

## 4. 统一数据产品与目标

每个场景生成统一的 evidence 文件，至少包含：

```text
scene_id
point_uid                 int64, 原始顶点索引
regionplc_raw             int16
regionplc_ps              int16
regionplc_ai              int16
regionplc_conf            float32
regionplc_margin          float32
source_mask               uint8  # raw / ps / adaptive_infill
open3dis_valid            bool
open3dis_conf             float32
open3dis_instance_id      int32
open3dis_final_class      int16  # 审计用原始字面值
open3dis_gfs_class        int16  # v3 静态映射；非 GFS 类或 wall/floor 则为 -1
instance_area             int32
boundary_score            float32
target_<arm>              int16
```

每个 arm 必须另存：

```text
target_manifest.json
target_stats.json
class_histogram.csv
sha256.txt
```

输出目录结构：

```text
<experiment_root>/
  manifests/
  evidence/{regionplc,open3dis}/
  targets/static/<arm>/<scene>.npz
  configs/{gfs,hop3d}/
  logs/<arm>/<regis>/
  metrics/{teacher,student}/
  provenance/
```

## 5. 公共 target 生成规则

### 5.1 语义澄清与精确定义（2026-08-20 勘误）

**不变式（最重要）**：GFS-VL 的 **原生 adaptive infill（AI）是本管线基线的一部分，在所有 arm 中一律保持开启**；本实验**从不关闭原生 AI**。

**Open3DIS 的纠错角色（本实验真实因子）**：
1. **Open3DIS 默认并核心地纠错 raw/PS**（S1 agreement-only / S2 selective-override / S3 veto，见 §6.2/§7.4）——这是方案的修复主线；
2. **Open3DIS 不纠错 AI-infill**——这就是用户语义里的 “AI-off”（AI-off = 原生 AI 保留 + Open3DIS 不碰 AI-infill 的标签）；
3. 只有专门的 AI-infill-repair 探针（“AI-on”）才允许 Open3DIS 改写 AI-infill 冲突点，且必须经 P1-v3 证明其优于 vanilla infill（当前默认关闭，§7.3.4）。

**名词兼容**：`AI-off / AI-on` 只描述 **Open3DIS 是否纠错 AI-infill**，与原生 AI 的开关无关（原生 AI 恒开）。
正式矩阵中，「target（vanilla/agreement/override/…）」列决定 Open3DIS 是否纠错 raw/PS；「AI」列决定是否纠错 AI-infill（默认 off）。
S0（vanilla target）= 纯基线（Open3DIS 既不改 PS 也不改 AI）；S1/S2/S3 = Open3DIS 纠错 PS、不纠 AI；AI-on 探针 = 额外纠 AI。

### 5.2 Base 保护

任何实验中，权威 Base target 不被 Open3DIS 改写。若一个候选 override 会造成 Base→Novel，则默认：

```text
target = original_base_target
```

只有专门的 `base-unfrozen` 探针允许写入冲突标签，并且必须单独报告 Base→Novel FP；它不能作为主结果。

### 5.3 通用质量门

Open3DIS 实例级质量特征：

\[
q_j=q^{conf}_j\cdot q^{area}_j\cdot q^{interior}_j,
\]

其中面积过小、边界比例过高、或实例内 RegionPLC 类别不一致的实例降低 (q_j)。边界和 small-instance 是 Open3DIS 的弱区，默认 abstain，不改写整块实例。
阈值只允许在 (D_cal ⊂ D_train) 选择，不能用 D_val GT 选阈值。每个阈值在 manifest 中登记结果，禁止根据最终 HM 反调。

## 6. 静态映射主线：target 规则

### 6.1 已冻结的静态前提

Open3DIS `final_class` 已按与场景、split、seed 无关的官方静态表映射到 canonical name 与 GFS id。正式映射文件为 `open3dis_fc2scannet200_v3.yaml` 和 `gfs57_to_scannet200_v1.yaml`，不再使用经验表。

```json
{
  "final_class": "<0..197>",
  "canonical_name": "<official ScanNet200 name>",
  "gfs_id": "<0..56 or -1>",
  "source": "open3dis_fc2scannet200_v3",
  "mapping_sha256": "..."
}
```

静态主线不再使用 val GT 动态重估映射；val 只用于最终诊断。Open3DIS 未覆盖或无法映射的点统一为 `-1`。

### 6.2 静态 target 决策表

设 RegionPLC PS 标签为 (r_i)，静态映射后的 Open3DIS 标签为 (o_i)，raw/PS 指示为 (p_i)，Open3DIS 质量门为 (g_i)。

**S0：vanilla-PS（原生 AI 恒开）**

```text
S0_PS: target = r_i if p_i and r_i valid else -1
（原生 GFS-VL AI 管线在全部 arm 恒开，不属于本规则开关；本规则只决定 raw/PS 证据是否写入 target）
```

**S1：agreement-only（主安全 arm）**

```text
if p_i and valid(r_i) and valid(o_i) and r_i == o_i and g_i:
    target = r_i
else:
    target = -1
```

S1 的目标是验证高纯度 anchor 是否足以改善学生，而不是追求 coverage 最大化。

**S2：selective-override（主探索 arm）**

```text
if authoritative_base(i):
    target = original_base_target
elif p_i and r_i == o_i and g_i:
    target = r_i
elif p_i and conflict(r_i, o_i) and high_conf_o(i) and large_interior_instance(i):
    target = o_i
else:
    target = -1
```

S2 只允许作用于 raw/PS，不允许作用于 AI-infill。若 `o_i` 是 Novel、`r_i` 是 Base，进入 Base 保护分支。

**S3：agreement + veto**

```text
if p_i and valid(r_i) and valid(o_i) and r_i == o_i and g_i:
    target = r_i
elif p_i and high_conf_o(i) and conflict(r_i, o_i):
    target = -1
else:
    target = -1
```

S3 用于判断“冲突时擦除”是否比“保留 vanilla PS”更好，不能把它称为 Open3DIS 纠错。

## 7. 静态映射 v3 的实施闸门

静态映射已经成立，但静态映射正确不等于教师预测正确。训练前必须将旧 P1 的所有 Open3DIS 侧指标用 `point_evidence_v3` 重算，形成新的 teacher quality baseline。

### 7.1 P1-v3 必须重算的项目

1. Open3DIS GSAM/ISB 的点级 valid precision、coverage 与 object-only precision；
2. raw/PS 与 AI-infill 分区的 precision、coverage；
3. agreement precision、Q_{O|R}、Q_{R|O}、rho_err 与 OracleGain；
4. boundary/interior、small/large instance 分层；
5. risk-coverage 与 train-only calibration；
6. rule grid：agreement-only、selective override、veto；
7. per-class coverage、Novel coverage、Base-to-Novel FP 和同 coverage random control。

### 7.2 v3 资产与旧资产隔离

正式输入只能来自：

```text
/chencen005/users/duqifei/open3dis_cache/point_evidence_v3/{gsam,isb}/
open3dis_fc2scannet200_v3.yaml
gfs57_to_scannet200_v1.yaml
```

以下资产仅保留用于历史统计，禁止进入 target 或训练：

```text
open3dis_fc_map_confident.json
open3dis_fc_map_confident_v2.json
class_map.yaml
fork_seg2gfs.json
point_evidence_v2/
```

### 7.3 静态主线 target 规则

P1-v3 完成前，不冻结 override 阈值。完成后按以下优先级：

1. `agreement-only`：raw/PS 中 (r_i=o_i) 且 Open3DIS 实例通过独立质量门时保留 (r_i)；
2. `selective-override`：只有 P1-v3 显示冲突 override precision 高于 vanilla PS 且 Base-to-Novel FP 不增加时启用；
3. `veto/abstain`：若冲突无法可靠改写，则置 `-1`，不把 Open3DIS 低置信类别写入 target；
4. AI-infill 冲突 override 默认关闭，只有 P1-v3 重新证明其优于 vanilla infill 才允许探针；
5. wall/floor 和不在 GFS-57 的官方类统一 `-1`。

### 7.4 静态主线实验矩阵

> 勘误说明（2026-08-20）：「AI」列指 **Open3DIS 是否纠错 AI-infill**（off = 不纠 AI，主线默认）；**原生 GFS-VL AI 在所有 arm 恒开**。
> Open3DIS 对 raw/PS 的纠错由「target」列决定（S1/S2/S3）；S0 = 纯基线（Open3DIS 不改 PS 也不改 AI）。

| 编号 | target | Open3DIS 纠错 AI | 学生 | 目的 |
|---|---|---|---|---|
| S0-G | vanilla PS（原生 AI 开） | off | 原 GFS-VL | 纯基线（GFS-VL 原生管线） |
| S0-H | vanilla PS（原生 AI 开） | off | HOP3D | HOP3D 独立增益（基线） |
| S0-H-on | vanilla PS（原生 AI 开） | **on（AI-infill repair 探针）** | HOP3D | 仅当 P1-v3 证明后才启用 |
| S1-G | v3 agreement-only（纠错 PS） | off | 原 GFS-VL | 静态教师对 PS 的净效应 |
| S1-H | v3 agreement-only（纠错 PS） | off | HOP3D | 安全 anchor + HOP3D 主臂 |
| S2-G | v3 selective override（纠错 PS） | off | 原 GFS-VL | 冲突改写是否有效 |
| S2-H | v3 selective override（纠错 PS） | off | HOP3D | 完整新路线主臂 |
| S3-H | v3 agreement + veto（纠错 PS） | off | HOP3D | 冲突擦除对照 |
| S4-H | 同 coverage random | off | HOP3D | 排除稀疏监督造成的假增益 |
| S1-H-on | v3 agreement（纠 PS）+ AI repair | on | HOP3D | 探针（需门槛） |
| S2-H-on | v3 override（纠 PS）+ AI repair | on | HOP3D | 探针（需门槛） |

S1-H、S4-H、S0-H 是第一批；S2-H 只有在 P1-v3 的 selective override 通过门槛后才运行。
所有 `on`（AI-infill repair）行当前为**探针**，默认关闭；原生 GFS-VL AI 恒开不参与该开关。

## 8. 训练集 cache 与可行性分叉

这是当前路线的物理前提，不是可由调参解决的问题。

### 8.1 路径 C：获取 train-side Open3DIS cache

只有在获得 1201 个 train 场景的 Open3DIS evidence 后，S1/S2/S3 才能进入 full20/full5 训练。新的 cache 必须：

1. 保留原始 ScanNet vertex id；
2. 通过 integer voxel/vertex hash 或原始 vertex id 对齐，不使用近邻猜测；
3. 生成 SHA256、scene manifest 和版本号；
4. 不使用 D_val GT 做 mapping 或选择阈值；
5. 在 D_cal（仅 D_train 子集）上冻结阈值后，锁定全部 train target。

本计划不重新运行新的 SAM/2D-to-3D 管线；若工程上必须自产 cache，需另立数据许可与提取任务，不能把提取结果混入本实验的 teacher/student 因子结论而不单独登记成本。

### 8.2 路径 D：暂时没有 train cache

允许完成：

- D_val 上的映射/对齐/target contract/风险-coverage 诊断；
- 现有 vanilla GFS-VL 与 HOP3D 的不依赖 Open3DIS 的训练；
- 静态 v3 映射与 target 规则的 val-only 统计验证。

禁止完成或声称：

- 用 val Open3DIS target 训练后再在同一 val 上报 end-to-end HM；
- 把 val-only target 结果当成 train-side full20 等价性；
- 把 val-only 的 v3 质量数字推广到 train 或全部 57 类。

## 9. HOP3D 接入协议

### 9.1 阶段一：Phase-1

使用已有正式 HOP3D Phase-1 思路进行 Base pretraining 和梯度基收集。

- Base 类：12 个；
- gradient samples: T=500；
- HOP-Rep 原型和正交损失保持官方实现；
- Phase-1 checkpoint 对所有 teacher arms 复用，避免把 Phase-1 差异混入 teacher gain。

如果 Phase-1 checkpoint 的 config、数据或 class list hash 不同，必须重新建立独立 cell，不能直接混用。

### 9.2 阶段二：Phase-2

每个 teacher/AI arm 使用相同的 HOP3D Phase-2 配置：

- `enable_ogd=True`；
- `w_orth=0.1` 作为正式主配置；
- HOP-Ent 保持官方条件熵 + 边际熵；
- 同一 `k=5`、同一 `regis1`--`regis5`、同一 batch/AMP/voxel 配置；
- 使用 hard target + `-1`，不把 target confidence 注入 partial loss；
- 先运行 1-epoch smoke，再运行正式 Phase-2。

必须保留一个 `HOP3D-off` 学生对照（原 GFS-VL student），否则无法判断 Open3DIS target 是否真正有效。

**训练时长口径必须单独记录**：原 GFS-VL 配置用的是 `full20` 即 20 epoch；HOP3D 官方配置是 Phase-1 约 800 epoch、Phase-2 配置约 80 epoch。这里的 `full5` 是 `regis1`--`regis5` 五个 registration 的均值，不是 5-shot。若新实验沿用 HOP3D 官方 800/80 schedule，GFS-VL 对照必须使用同一 Phase-1 checkpoint、同一 Phase-2 schedule，或在报告中明确标注为“不同训练预算的参考对比”，不能把绝对 HM 直接归因于 Open3DIS。

### 9.3 预算与运行纪律

原正式 HOP3D full5 约 201.36 GPU-hours，且 bs16 在本机 OOM，正式结果采用 bs8 fallback。新实验应：

- 先用 regis1 做 smoke 和单 seed；
- 先跑 S1-H、S4-H 与 S0-H，再决定是否扩展 S2-H/S3-H；
- 复用 Phase-1 checkpoint；
- 每个 cell 保存 config、代码 commit、checkpoint hash、GPU-hours、exit code、terminal evaluation；
- 不以 early/best-HM checkpoint 替代预注册的 terminal checkpoint。

## 10. 分阶段执行顺序

### P0：数据与协议审计

输入：train/val split、RegionPLC evidence、Open3DIS evidence、mapping manifest。输出：

- scene split firewall；
- point_uid 唯一性和范围；
- 点数与 checksum；
- 类别范围断言；
- static v3 mapping manifest；
- train cache presence/absence 报告。

任一检查失败，停止后续阶段。

### P1：离线 teacher target 审计

先完成 P1-v3，再对每一个 arm 计算：

\[
Precision_{hard}=\frac{\#\{i:y_i\ne-1,\ y_i=y_i^{GT}\}}{\#\{i:y_i\ne-1\}},
\quad
Coverage=\frac{\#\{i:y_i\ne-1\}}{N}.
\]

另外报告：

- raw/PS/infill 分区；
- Base→Novel FP；
- Novel coverage 和每类 coverage；
- boundary/small/large instance；
- 跨 scene precision 与 bootstrap CI；
- hard 点数、Novel hard 点数、类别分布、场景间方差；
- S1/S2/S3 相对 matched random 的增益。

P1 的硬门槛：target 值域 100% 合法、无 split 泄漏、无 point join 丢失；否则不前进。

### P2：1-epoch smoke

优先顺序：

1. S0-H、S1-H、S4-H；
2. 原 GFS-VL 对照 S0-G、S1-G；
3. HOP3D target 接口和静态 v3 类别范围；
4. AI-on 探针 S0-H-on、S1-H-on。

检查 loss 是否 finite、有效 hard 点是否非零、Novel batch 是否非空、Base/Novel logits 是否完整、HOP-Grad 是否成功投影、HOP-Ent 是否发生数值爆炸。Smoke 只验证接口，不作精度结论。

### P3：核心正式实验

在 train-side cache 可用且 P2 通过后，固定 `regis1`--`regis5`，优先跑：

```text
vanilla PS + HOP3D + S0_PS(原生AI恒开)
static v3 agreement + HOP3D + S0_PS(原生AI恒开)
matched random + HOP3D + S0_PS(原生AI恒开)
vanilla GFS-VL + S0_PS(原生AI恒开)                  (student control)
```

这四个 cell 是最小可回答集合。S2 selective override 与 S3 agreement+veto 在最小集合达到预设门槛后再扩展。

### P4：AI 因子和学生因子

对最小 teacher arm 运行：

```text
S0_PS(原生AI恒开) + GFS-VL
S0_PS(原生AI恒开) + HOP3D
AI-on  + GFS-VL
AI-on  + HOP3D
```

这样可以得到分别的 AI 主效应、HOP3D 主效应及二者交互。AI-on 只在启用 Open3DIS conflict override 时有意义。

### P5：稳定性与长尾复核

- regis1--regis5 全部完成后，报告均值、sample 标准差与 scene bootstrap CI；
- 对 57 类逐类报告，重点检查 12 个 Base、有静态 fc 映射条目的 GFS 类，以及其余类别的实际 point coverage；
- 检查 worst-10 Novel 类是否仍无救援；
- 若只提升高频类而 Novel HM 不升，判定为 coverage 偏差而非成功；
- 若 Base→Novel FP 上升，即使 HM 上升，也标注为风险结果。

## 11. 评估指标与统计方法

### 11.1 Teacher 侧

主指标：`hard precision`、`coverage`、`noise rate=1-precision`、`Base→Novel FP`。辅助指标：per-class coverage、boundary/small precision、scene-level bootstrap、同覆盖 random gain。

禁止只报告一个 precision 数字而不同时报告 coverage；统计一律写成 `precision @ coverage`，例如 `62.8% @ 64.6% object coverage`。旧报告的 `95.0% @ 8.8%` 属于错误映射下的历史数字，不得再用。

### 11.2 Student 侧

报告：

\[
HM=\frac{2\cdot mIoU_B\cdot mIoU_N}{mIoU_B+mIoU_N},
\]

以及 mIoU-Base、mIoU-Novel、mIoU-All、每类 IoU、Base forgetting、Novel class coverage。

### 11.3 配对统计

- 每个 arm 使用相同 `regis1`--`regis5` 和同一 Phase-1 checkpoint；
- 以 registration 为配对单位计算差值；
- 报告 mean ± sample std、5 个 registration 的正/负方向数量；
- 对场景级指标使用 scene bootstrap 95% CI；
- 不选择有利的 registration 代替 full5 均值；
- 不把论文 HOP3D 45.52 或本机 44.56 当作新 target 下的预期必达值。

## 12. 预注册成功、失败和停止条件

### 12.1 Teacher arm 进入正式训练的门槛

相比同 AI 状态下的 vanilla PS，至少满足：

- hard precision 提升 ≥ 5 pp；
- coverage ≥ 5%，否则只标记为 anchor-only；
- Base→Novel FP 不增加；
- 没有静态映射条目但实际 point coverage 为零的类别被错误称为已解决；
- 相对同 coverage random selector 有正向增益。

这些是预注册准入门槛，不是事后调参结果。

### 12.2 End-to-end 成功标准

以 `HM` 作为主终点，建议预注册：

- repair + HOP3D 相比 vanilla PS + HOP3D：HM 平均提升 ≥ 1.0 pp；
- Novel mIoU 平均不下降，且至少 4/5 registration 为正；
- Base mIoU 下降不超过 1.0 pp；
- Base→Novel FP 不增加；
- repair + GFS-VL 也至少不显著劣于 vanilla，避免把收益全归因于 HOP3D 的鲁棒性。

若只提高 teacher precision 而 HM 不提高，结论写“监督提纯有效但学生利用失败”；若 HOP3D 单独提高而 repair 无附加增益，结论写“当前瓶颈主要在学生端，不支撑 Open3DIS repair 主线”；若 repair 在 GFS-VL 与 HOP3D 上都提高，才支持教师增益真实。

### 12.3 立即停止条件

- 任何 val target 进入 train；
- `point_uid` 对齐失败或通过近邻替代；
- target 出现 `0..56,-1` 之外的值；
- train target 中 Base→Novel FP 显著增加；
- smoke 中发现 Novel hard 点为零；
- HOP3D Phase-2 出现 NaN/Inf、梯度基维度错误或 Base logits 丢失；
- 只依赖单一 registration 或单一高频类别取得增益，其余 registration 全部下降。

## 13. 结果解释模板

最终报告按以下四类情况归类：

| 结果 | 解释 |
|---|---|
| Teacher precision↑ 且 coverage 损失可控，Student HM↑ | 支持 Open3DIS PS repair + HOP3D 路线 |
| Teacher precision↑ 但 coverage 极低、HM≈不变 | 得到高纯度 anchor，未形成有效监督信号 |
| Teacher precision↑ 但 HM↓ | 监督覆盖的长尾覆盖损失超过去噪收益 |
| HOP3D↑ 但 repair 无收益 | 学生端是主要瓶颈，Open3DIS 不是当前主要增益来源 |
| S1/S2 与 matched-random 都≈0，但 vanilla+HOP3D↑ | Open3DIS 选择没有形成可靠监督，回到 HOP3D-only |
| S1/S2 优于 vanilla PS | 静态映射后的类别证据被有效利用，采用通过门槛的安全臂 |
| S1/S2 不优于 vanilla PS | 静态坐标虽正确，但 Open3DIS 预测质量不足；保留 vanilla PS + HOP3D，不把 Open3DIS 写入 target |

无论哪个 arm，不能把“Open3DIS 单教师精度 95%”写成全体教师精度；所有描述必须带上子集和 coverage。

## 14. 建议的最小执行清单

```text
[ ] 冻结 static v3 mapping manifest
[ ] 确认 train-side Open3DIS cache；若不存在则切换 val-only diagnostic
[ ] 完成 point_uid、split、class-range、checksum 审计
[ ] 生成 S0/S1/S2/S3 与 matched-random target
[ ] 生成 matched random target
[ ] 完成 teacher precision/coverage/per-class/boundary 审计
[ ] 复用同一个 HOP3D Phase-1 checkpoint
[ ] 完成 1-epoch smoke
[ ] 完成最小 5-cell full5
[ ] 完成 AI-on/off 和 GFS-VL/HOP3D 因子拆解
[ ] 完成 regis1--regis5 配对统计和 bootstrap
[ ] 按停止/成功标准写结论，不按单次 best checkpoint 写结论
```

## 15. 参考文件

- 静态对齐重做报告：`static_alignment/静态对齐重做报告_20260819.md`
- 双教师实验记录：`D:\Ai\a800\新方法\双教师\实验记录_完整版_v2_20260819.md`
- 双教师运行日志：`D:\Ai\a800\新方法\双教师\实验运行日志.md`
- 双教师原方案：`D:\Ai\a800\新方法\双教师\双教师_Open3DIS_Proposal.md`
- HOP3D 正式结果：`D:\Ai\a800\fewshot\gfs-vl-official\paper_ieee_label_free_router_strict5e_gpuhour_audited_20260706_latex_review_20260707\latest_results_20260704\final_report_hop3d_formal.md`
- HOP3D 原文：`D:\Ai\a800\fewshot\outputs\hop同时长对比\hop3d.pdf`
- HOP3D 本地代码：`D:\Ai\a800\fewshot\HOP3D_official_20260626\`
