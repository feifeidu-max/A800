# GeoPurify 适配方案 P1/P3 结果：PAP-C 仲裁器 v1 实现与验收门槛评估（2026-08-12）

> 依据：`GeoPurify精读与瓶颈适配方案_v3_20260811.md` §5.3（P1/P3）与 §7（P0）
> 前置：P0 预注册诊断已通过（见 `GeoPurify_P0预注册诊断结果_20260812.md`）
> 执行：2026-08-12，GPU3，312 scenes / 7,942,480 AI-Novel 点逐点记录
> 报告路径：`exp/scannet200/geopurify_p1_capture_heldout_full_k5_regis1_20260812_run1/`

---

## 0. 结论（先给 verdict）

**P1 规则式仲裁器 v1：未通过 P3 验收门槛（n_passing = 0），诚实负结果。**

```text
门槛（v3 §5.3）               实测最佳                    判定
① exact precision 显著上升   51.05% → 52.36%（+1.3pp）    ✗ 不显著，远低于 60% 目标
② exact recall 不下降        73.22% → 72.5%（-0.7pp）     ✗ 任何"移除"动作必然降 recall
③ 误滤正确率 ≤ 10%           最低 0.7% ✓                   ✓
④ B2N FP 率下降              回退率最高 7.5%（<10%）      ✗ 有限
```

**根因（机制级，非调参问题）**：类错噪声的 97.7% 位于**几何连贯误标区域**——整块
区域被 AI 标成同一错误类，邻居（AI 标签）与错误自洽，任何"邻居主流类投票"都投回
同一错误类。可用证据（VLM 特征/AI 标签/PTv3 几何）全部与产生错误的信号同源，无法
提供"正确类"。oracle（邻居 GT 投票 AUROC 0.9997）证明**几何信号足够**，缺的是
**干净的标签来源**。

---

## 1. 实现（P1 = PAP-C 仲裁器 v1）

按 v3 §5.1 实现规则式仲裁器，作用在 AI-Novel 点（进入候选构造前）：

```text
证据1：类无关 PTv3 几何亲和 = 邻居加权投票（raw-PTv3 cosine × 空间亲和，K=8）
证据2：conformal Base energy（B2N FP 的 OOD 检测）
规则（threshold 可配）：
  R1 REVERT-base   ：energy 低（Base-like）且邻居 Base 为主 → 回退
  R2 CORRECT       ：邻居主流是另一 Novel 类且共识强 → 纠正为邻居主流类
  R3 REVERT-ignore ：邻居非 Novel-like（孤立 Novel 点）→ 回退
  R4 KEEP          ：否则保持
```

评估方式：对逐点记录（P0 基础设施，7,942,480 AI-Novel 点）离线应用仲裁器，
计算 v3 §5.3 的门槛指标。threshold 在网格上扫描（625+ 配置），GT 仅用于评估。

**与真实管道的集成**：仲裁器为纯函数（evidence → purified labels），
暂未侵入 `target_calibrate_rcpl`（该函数有数百个配置开关，直接修改风险极高）。
P1 先验证"标签级门槛"（即 v3 P3 的核心），集成与 P6 full20 留待门槛通过后。

---

## 2. 主要实验结果

### 2.1 规则式 v1（文档原设计：投票 + energy）

| 配置 | precision | recall | misfilter | 类错纠正率 | B2N 回退率 |
|---|---:|---:|---:|---:|---:|
| baseline | 51.05% | 73.22% | 0 | 0 | 0 |
| 最优 precision | 52.36% | 72.5% | 1.8% | **2.2%** | 7.5% |
| 最优 misfilter | 51.37% | 73.2% | 0.16% | 0.4% | 1.5% |

- **类错纠正率仅 2.2%**：94.5% 的类错点邻居投回同一错误类（连贯误标）→ R2 不触发。
- **B2N 回退率最高 7.5%**：连贯的 AI-Novel B2N 区域邻居也是 Novel → R1 的
  "邻居 Base 为主"条件不满足。
- 任何配置都无法同时满足 ①precision 显著上升 且 ②recall 不下降。

### 2.2 消融：纠正型 vs 移除型（揭示矛盾）

| 动作类型 | precision 效果 | recall | misfilter | 结论 |
|---|---:|---:|---:|---|
| **CORRECT-only**（只改类，不移除） | +0.24pp（51.29%） | **73.31%（↑ 保持）** | 0.66% ✓ | 保 recall，但只修 2.2% 类错 → 提升可忽略 |
| **VLM 置信门控移除**（`vlm_novel_prob<0.10` 回退） | +4.2pp（54.7%） | −7.4pp | 10.1% | 提 precision 但必降 recall，违反门槛② |
| **移除+纠正混合** | +5.0pp（55.6%） | −4pp | 10-19% | 同上 |

**矛盾的本质**：
- 门槛②"recall 不下降" ⟺ 不移除任何正确点 ⟺ misfilter = 0；
- 门槛③允许 misfilter ≤10%——两门槛只在"零移除"处兼容；
- 唯一零移除的路径是**纠正**，但纠正需要"正确类"来源，而连贯误标区域
  没有可用来源 → 纠正率 2.2%。

### 2.3 噪声构成诊断（解释为什么修不动）

| 项 | 值 | 含义 |
|---|---|---|
| 类错点 `vlm_novel_prob` 中位数 | 0.10（均值 0.17） | AI 低置信 Novel 赋值是类错主体（84.9% < 0.3） |
| 正确点 `vlm_novel_prob` 均值 | 0.52 | VLM 置信能区分类错（AUROC 0.817）但**不能给正确类** |
| 类错点 `orig_target` | 100% = AI 错误 Novel 类 | 最终 hard target 就是错误标签 → 直接污染 |
| B2N FP `orig_target` | 100% = 正确 Base 类 | **B2N FP 在最终 target 中不污染**（被 Base GT 覆盖） |
| energy 均值 | 正确 −5.27 / 类错 −5.05 / B2N −7.15 | energy 区分 B2N（0.763）但区分不了类错 |

**关键事实**：真正写入 hard 的污染是**类错**（148 万，低 VLM 置信、连贯误标）；
B2N FP（240 万）在最终 target 中保持正确 Base 标签，不直接污染学生。

---

## 3. 与 v3 文档 §5.3 逐条对照

| 门槛 | 结果 | 判定 | 说明 |
|---|---|---|---|
| exact precision 显著上升（目标 ≥60%） | +1.3pp（52.4%） | ✗ | 连贯误标区域修不动 |
| exact recall 不下降 | 纠正型保持 / 移除型必降 | ✗（混合） | 无零移除的提 precision 路径 |
| 误滤 ≤10% | 最低 0.66% | ✓ | 纠正型可满足 |
| B2N FP 下降 | 回退 7.5% | ✗（有限） | energy 阈值两难 |
| 原 11 项 full20 gate | N/A（未跑 full20） | — | 门槛未过，不进入 P6 |

**文档给出的失败路径**（§5.3）："复盘：证据分辨力？纠正率不足？→ 升级仲裁器
（学习式）或路线 B（重开协议）"。

---

## 4. 复盘与建议（文档 §5.3 失败分支）

### 4.1 为什么规则式 v1 失败（机制层）

1. **连贯误标是主矛盾**：97.7% 类错处于整块同错区域，邻居投票自洽；
2. **证据同源**：可用证据全部来自产生错误的 VLM/AI 信号，缺少独立"正确类"来源；
3. **门槛内在矛盾**："recall 不下降"与"移除噪声提 precision"不可兼得，
   纠正型是唯一出路但缺正确类来源。

### 4.2 三条出路（按文档框架排序）

| 路线 | 内容 | 预期 | 代价 |
|---|---|---|---|
| **A. 路线 B（VLM 特征净化，真 GeoPurify）** | 在 AI 之前净化 VLM 特征（净化连续特征而非离散标签），保留纠正能力 | 有纠正能力，理论上可破连贯误标 | 违反"不动 PS/AI"不变量，需重开协议讨论 |
| **B. 升级仲裁器（学习式，独立证据 scorer）** | 在类无关 PTv3 亲和 + energy 上训练 scorer 打分（非文档否定的 shared-space scorer） | 打分能识别"可疑"但**仍不能给正确类** → 对连贯误标同样有限 | 中等 |
| **C. 有界 P1 + v6 配套** | 保留"纠正型"对可修类错（~2-24%，混合区域）的修正；B2N 回退配合 v6 Hard Participation 的通道；诚实定位 PAP 为"必要不充分" | precision +0.5~1pp、recall 保持、misfilter 低，作为干净的小增益 | 低 |

### 4.3 明确建议

- **不建议继续调规则式 v1 阈值**：2.2% 纠正率的瓶颈在机制（连贯误标），不在阈值。
- **优先级最高的是路线 B（净化 VLM 特征）**：它是唯一有"纠正能力"且能触及
  连贯误标的机制（净化后特征重新分类，等价于给邻居投票提供干净标签源）。
  P0 的 oracle（0.9997）强烈支持"几何 + 干净标签"路线。
- 若暂不重开协议，**路线 C** 可作为近期低风险选项：纠正混合区域类错 + 配合
  v6 Hard Participation，收益小但干净、不破坏不变量。

---

## 5. 复现信息

```text
实验 tag   : geopurify_p1_capture_heldout_full_k5_regis1_20260812_run1
P0 诊断    : exp/.../geopurify_p0_diagnosis.json   （同前，数字一致）
逐点记录   : exp/.../geopurify_p0_records.npz       （984MB，含邻居投票字段）
仲裁器门槛 : exp/.../geopurify_p1_arbitrator_gates.json        （规则式 v1，625 配置）
组成诊断   : exp/.../geopurify_p1_noise_composition_diagnosis.json
置信门控   : exp/.../geopurify_p1_confidence_gate_variant.json （移除型对照）
纠正型     : exp/.../geopurify_p1_correct_only_variant.json    （CORRECT-only 对照）
分析脚本   : scripts/analyze_p1_arbitrator.py / analyze_p1_composition.py
            / analyze_p1_confidence_gate.py / analyze_p1_correct_only.py

本轮代码改动：
  pointcept/engines/novel_adapter_v3u_geopurify_p0_trainer.py
    增加邻居加权投票分布字段（nbr_vote_top1_class/frac, novel/base_frac）
    —— 仲裁器纠正所需的"邻居主流类"
  （其余改动同 P0 轮次：fusion trainer +1 处 config-gated 存储、train.py 注册）
```
