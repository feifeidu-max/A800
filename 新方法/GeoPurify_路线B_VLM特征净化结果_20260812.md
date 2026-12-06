# GeoPurify 适配：路线 B（VLM 特征净化）实验结果（2026-08-12）

> 依据：`GeoPurify精读与瓶颈适配方案_v3_20260811.md` §4.2/§5.4（路线 B：在 AI 之前净化 VLM 特征，真 GeoPurify 适配）
> 前置：P0 通过、P1（路线 C 规则式仲裁器）未过门槛 → 按复盘建议测试路线 B
> 执行：2026-08-12，GPU3，312 scenes 冻结审计
> 报告路径：`exp/scannet200/geopurify_routeB_strong_full_k5_regis1_20260812_run1/`

---

## 0. 结论（先给 verdict）

**路线 B（几何引导的 VLM 特征净化）：未改善 precision（反而微降），诚实负结果。**

```text
实现：F' = self_w·F + (1-self_w)·A·F，A = exp(α·raw-PTv3-cosine)·空间亲和，K=8
      （GeoPurify 式特征传播，T=1/3 步；仅改 all_feats，PS/AI 逻辑不动）
强净化参数（self_w=0.1, α=0.1, steps=3）在 312 scenes 上的结果：

  exact precision   51.05% → 50.98%   （−0.07pp，反降）
  exact recall      66.10% → 66.36%   （+0.26pp）
  membership recall  0.9026 → 0.9097  （+0.7pp）
  class_wrong       1,482,786 → 1,509,460  （+26,674）
  b2n_fp            2,404,948 → 2,404,920  （≈不变）
```

**根因（与前两轮一致，三重确认）**：AI 噪声是**连贯区域误标**，不是特征碎片化。
几何平滑对 AI 的 prototype 匹配**近似等变**（查询特征与原型同时被平滑，相对相似度
不变），因此决策几乎不变；只会让 AI 更激进地补全（+4.3 万 Novel 点），正确与错误
同时增加，precision 反微降。b2n_fp 完全不受影响（它由 PS 基于原始预测驱动）。

---

## 1. 实现（route B = GeoPurify 式特征净化）

在 `_attach_adapter_view` 中，config-gated（`adapter_fusion_vlm_purify_enable`，默认
False）：在 PS/AI 消费 all_feats 之前，用冻结 PTv3 的几何亲和做特征平滑：

```text
F'(i) = self_w·F(i) + (1−self_w)·Σ_j A_ij·F(j)
A_ij  = exp(α·raw_ptv3_cosine_ij) · 空间亲和_ij   （K=8 空间 KNN，冻结 PTv3 类无关）
```

- 与 GeoPurify 阶段 2 同构（几何引导池化），但用**冻结 Base-pretrained PTv3 的
  raw 亲和**（非自监督 teacher），且只做 1-3 步（防过平滑，v3 §4 失败模式①）。
- **仅改 all_feats**（PS/AI 的输入特征）；VLM logits / PS / AI 逻辑完全不改。
- 新配置：`adapter_fusion_vlm_purify_{enable,alpha,self_weight,steps}`。

## 2. 参数效应（smoke 4 batches）

| 配置 | AI-Novel | precision | 说明 |
|---|---:|---:|---|
| 基线 | 74,762 | 47.28% | |
| 弱净化（self_w=0.5, T=1） | 75,024 | 47.34% | 变化极小（+262 点） |
| 强净化（self_w=0.1, T=3） | 75,434 | 47.52% | 仍极小（+672 点） |

**b2n_fp 在三种配置下完全相同（24,803）**——净化对 PS 驱动的 B2N 错误零影响。

## 3. 为什么失败（机制层）

1. **AI 补全的决策结构**：AI 对 -1 点做 `argmax_c cosine(F_i, prototype_c)`，
   原型 = 置信点特征均值。净化是局部线性算子，**同时作用于查询与原型**，
   区域内部相对相似度结构近似不变 → 决策几乎不动。
2. **连贯区域误标**：错误区域内所有点特征都指向同一错误 prototype，平滑后仍指向
   同一错误 prototype（self_w 只保留一部分原特征，方向不变）。
3. **与 GeoPurify 差异**：GeoPurify 的噪声是 2D 多视角投影的**逐点碎片化**（同表面
   特征不一致），平滑能真实去噪；我们的噪声是 VLM 整体把区域归错类的**连贯误标**，
   平滑无信息可去。
4. **b2n_fp 不受影响**：b2n_fp 由 PS 基于原始 logits 选 Novel（Base→Novel 的
   高置信错误），净化 all_feats 不改变原始预测，故完全不变。

## 4. 与 P1（路线 C）对照

| 维度 | 路线 C（邻居投票纠正） | 路线 B（特征净化） |
|---|---|---|
| 机制 | 离散标签纠正/回退 | 连续特征平滑 |
| class_wrong 纠正率 | 2.2% | ~0（净增更多错） |
| precision 变化 | +0.24pp | −0.07pp |
| recall | 保持（纠正型） | +0.26pp（更激进补全） |
| 根因 | 邻居标签与错误自洽 | 平滑对 prototype 匹配近似等变 |
| **共同根因** | **连贯区域误标，可用证据无法提供"正确类"** | 同左 |

## 5. 结论与建议

1. **路线 B 与路线 C 均已实证不可行**（在现有证据体系内）：两者对连贯区域误标都
   无能为力，precision 增益 ≤0.3pp（噪声带内）。
2. **瓶颈是"正确类信息来源缺失"**：oracle（邻居 GT 投票 AUROC 0.9997）证明几何
   信号足够，缺的是独立于 VLM/AI 的正确标签/特征源。这不属于"净化 AI 输出/输入"
   所能解决的范围。
3. **诚实的下一步选项**：
   - **改进 AI 的置信门控**：class_wrong 点 VLM 置信中位数仅 0.10，AI 对低置信点
     的 Novel 赋值过激进。收紧 `ai_thresh`/增加 VLM 支持门槛可减少 class_wrong
     生成（代价是 recall 下降）——但这是 precision-recall 权衡，非免费午餐。
   - **换更强的独立证据**：自监督几何模型（Sonata 式，无 Base 偏置）为邻居投票
     提供干净标签源——工程量大的长期路线。
   - **接受有界增益 + v6 通道**：保留 CORRECT-only（+0.24pp、recall 保持）与
     v6 Hard Participation 配套，收益小但干净、不破坏不变量。
4. **不建议**：继续调特征净化参数（强净化已证反降）、或对规则式仲裁器再调阈值
   （2.2% 纠正率是机制上限，非阈值问题）。

---

## 6. 复现信息

```text
实验 tag   : geopurify_routeB_strong_full_k5_regis1_20260812_run1
配置       : configs/scannet200/novel_adapter_ucgra_v3_geopurify_routeB_strong_heldout_20260812.py
代码改动   : pointcept/engines/novel_adapter_v3u_fusion_trainer.py
             +_geo_purify_vlm_features()（GeoPurify 式特征净化）
             +_attach_adapter_view 中 config-gated 调用（默认 OFF）
             +fusion_step_stats["vlm_purify_points"]
诊断报告   : exp/.../geopurify_p0_diagnosis.json（数字见 §0）
逐点记录   : exp/.../geopurify_p0_records.npz（986MB）
```
