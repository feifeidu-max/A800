# 原因分析55（Route28解析头失败与候选筛选降预算复盘）

生成时间：2026-06-02  
阶段状态：Route28 当前实验已结束；远端 GPU6/GPU7 已确认空载，未发现 route28/train/test/supervisor 相关运行进程。  
结论口径：本轮不再继续启动 P2/P4/full5 AHR 实验。

---

## 0. 一句话结论

Route28 的 ACIL-inspired analytic head re-alignment 作为“零反传直接替换分割头”的路线失败，不能作为 HM 涨点主线继续推进；但同一阶段的 P3 候选筛选结果有价值，说明 label-free proxy 可以用于减少候选训练预算，在保留较优候选的同时显著少训无效候选。

因此当前决策是：

```text
终止：AHR zero-BP / direct analytic head deployment
保留：bounded_cleanup top2 candidate screening
不做：P2/P4 full5 direct AHR
后续：只有出现新的大候选池时，才把 P3 作为预筛协议使用
```

---

## 1. 当前实验状态

远端检查结果：

```text
GPU6: 4 MB, 0%
GPU7: 4 MB, 0%
route28/train/test/supervisor 相关进程：无
```

本轮关键产物：

```text
D:\Ai\a800\scripts\route28_ahr_p1_zero_bp.py
D:\Ai\a800\scripts\route28_ahr_support_diag.py
D:\Ai\a800\scripts\route28_p3_proxy_audit.py
D:\Ai\a800\scripts\route28_stage_summary.py

D:\Ai\a800\tmp\route28_ahr_p1_rows_route28_ahr_p1_ridge_anchor_20260602_run1.csv
D:\Ai\a800\tmp\route28_ahr_p1_smoke_scannet200_proto.json
D:\Ai\a800\tmp\route28_current\route28_p3_proxy_audit_rows.csv
D:\Ai\a800\tmp\route28_current\route28_p3_proxy_audit_summary.csv
D:\Ai\a800\tmp\route28_current\route28_p3_screening_replay_rows.csv
D:\Ai\a800\tmp\route28_current\route28_p3_screening_replay_summary.csv
D:\Ai\a800\tmp\route28_current\summary_route28_current.txt
```

---

## 2. P1：AHR zero-BP 直接部署失败

### 2.1 结果表

| action | shot | dataset | split | HM | reference HM | delta HM | Base | Novel | 判断 |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| proto | 1 | ScanNet200 | regis1 | 0.0773 | 0.4096 | -0.3323 | 0.2981 | 0.0444 | 崩塌 |
| ridge_anchor | 1 | ScanNet200 | regis1 | 0.0000 | 0.4096 | -0.4096 | 0.6197 | 0.0000 | novel 完全失效 |
| ridge_anchor | 1 | ScanNet++ | regis1 | 0.0016 | 0.2876 | -0.2860 | 0.6209 | 0.0008 | novel 几乎失效 |

其中 proto 的构建耗时只有约 6.76 秒，总评测耗时约 274.78 秒，说明它确实很快，但 HM 直接掉穿，速度优势没有实用意义。

### 2.2 失败不是小波动，而是机制性失败

这次 AHR 失败不是“差一点没涨”，而是 novel 侧识别机制被破坏：

```text
proto:
  ScanNet200 Base 从 0.6706 掉到 0.2981
  Novel 从 0.2948 掉到 0.0444
  HM 从 0.4096 掉到 0.0773

ridge_anchor:
  ScanNet200 Novel = 0.0000
  ScanNet++ Novel = 0.0008
```

这种量级的下降说明 head-only 的解析重对齐没有继承 GFS-VL 原训练流程中由 BP、pseudo labels、base-novel calibration 共同形成的 logit 几何。

---

## 3. AHR 为什么失败

### 3.1 support 监督与 query 分布之间存在严重断层

1-shot support 能提供的 novel 点虽然数量不一定少，但它们来自极少数场景和极少数标注实例。解析头直接用这些点构造 novel class weight，会把 support 上的局部形态当作全局类别边界。

这会造成两个后果：

```text
1. support 上看起来有可分性，但 query 上泛化失败；
2. novel head 的方向被少量 support 形态牵引，不能覆盖真实 query 中的形态变化。
```

这解释了 proto 的现象：它不是完全不识别 novel，而是识别边界太窄，同时还破坏了 base/novel 之间的整体 logit 平衡。

### 3.2 ridge_anchor 实际没有拿到 base anchor

ridge_anchor 的 manifest 中：

```text
ScanNet200 base_anchor_sample_count = 0
ScanNet++  base_anchor_sample_count = 0
```

也就是说，所谓 anchor 版本在这次 regis support 条件下没有真实 base anchor 注入，实际退化为“纯 novel ridge”。这会让模型只根据 novel support 解出一组权重，却没有可靠 base/background 约束去校准边界。

因此它出现了更极端的结果：

```text
Base 还大致保住一部分；
Novel 几乎全灭；
HM 接近 0。
```

### 3.3 GFS-VL 的关键不是单个线性头，而是训练后形成的联合校准

原文流程中，novel 适配并不只是把 novel prototype 写进 head。它还隐含了几层联合机制：

```text
support mask 监督
pseudo / candidate label 选择
base-novel calibration
dense point feature 的类别边界再塑形
训练过程中的 logit scale 适配
```

AHR 直接替换 head 等于跳过这些机制，只保留一个闭式解。对于分类任务，这种设定可能成立；但在 GFS-VL 的 3D dense segmentation 中，类间边界、背景点、base 类干扰和 novel 类空间覆盖都更复杂，所以直接解析头不能等价替代 full BP。

### 3.4 1-shot 场景尤其不适合直接解析头

1-shot 的最大问题不是 support 点数，而是 support scene 的覆盖不够。解析头方法会放大这个问题：

```text
support 越少，closed-form head 越容易过拟合；
没有反传微调，backbone feature 不会为 novel 类重新整理；
没有可靠 base anchor，novel 权重无法和 base 权重稳定对齐；
没有 ULFR 风险门时，错误 action 会被直接部署。
```

所以 P1 结果已经足够否定 AHR direct deployment，不需要再浪费 full5 预算验证。

---

## 4. P3：候选筛选反而是有效方向

虽然 AHR 直投失败，但 P3 的 label-free proxy 筛选结果是正面的。

当前最好的 proxy 是 `bounded_cleanup`：

```text
delta_novel_mass < 0
delta_entropy < 0
delta_abs_margin > 0
delta_novel_mass >= -0.10
delta_entropy >= -0.20
base_to_novel_ratio < 0.08
high_conf_base_flip_ratio < 0.05
```

它的含义是：只保留“novel 质量有所清理，但没有过度压缩 novel 质量，也没有明显 base 被翻成 novel”的候选。

### 4.1 1-shot regis1 候选池 replay

| shot | dataset | shortlist | selected | selected delta HM | best candidate | 是否命中 best |
|---:|---|---|---|---:|---|---|
| 1 | ScanNet200 | fgtight / expand125_bgcap2 | expand125_bgcap2 | +0.0019 | expand125_bgcap2 | 是 |
| 1 | ScanNet++ | fgtight / expand1375_bgcap2 | expand1375_bgcap2 | +0.0268 | expand1375_bgcap2 | 是 |

汇总：

```text
selected = 2/2
mean selected delta HM = +0.0144
training_reduction_keep_top2 = 0.800
```

解释：在当前候选池回放中，`bounded_cleanup top2` 能把最好候选保留下来，同时理论上减少约 80% 的候选 full training/eval 成本。

### 4.2 5-shot trained-pair 外部审计

| scope | keep rate | decision accuracy | mean deployed delta HM | training reduction |
|---|---:|---:|---:|---:|
| k5 trained pair gate | 0.500 | 1.000 | +0.0058 | 0.500 |
| k5 all splits audit | 0.375 | 0.875 | +0.0053 | 0.625 |

这说明 `bounded_cleanup` 不是只在 1-shot regis1 上碰巧有效。它在 5-shot 既有候选审计里也能保守地区分“值得部署/训练”的候选。

### 4.3 不采用 dual_shape_gate 的原因

`dual_shape_gate` 曾尝试放宽筛选条件，但结果更差：

```text
k5 all splits:
  keep_rate = 0.875
  decision_accuracy = 0.625
  training_reduction = 0.125
```

它虽然保留更多候选，但也把太多低质量候选放进来，降预算价值明显下降，且判断准确率变差。因此当前不应为了覆盖个别漏掉的正例而放宽主门控。

---

## 5. 当前最优结论

当前最优情况应分成两个层面说：

### 5.1 HM 方法主线

当前可靠主线仍然是此前已经收口的 ULFR-v1，而不是 Route28 AHR。

ULFR-v1 的 full5 真实口径是：

| shot | dataset | reference HM | ULFR-v1 HM | delta |
|---:|---|---:|---:|---:|
| 1 | ScanNet200 | 0.4038 | 0.4042 | +0.0004 |
| 1 | ScanNet++ | 0.2965 | 0.3005 | +0.0040 |
| 5 | ScanNet200 | 0.4469 | 0.4472 | +0.0003 |
| 5 | ScanNet++ | 0.3274 | 0.3274 | +0.0000 |

因此论文里关于 HM 的主张应该是：

```text
ULFR-v1 在 1-shot 上有小幅真实增益，在 5-shot 上保持不伤；
这是一个 label-free recovery/router 方法，而不是新训练框架。
```

### 5.2 效率方法支线

Route28 当前最值得保留的是：

```text
bounded_cleanup top2 candidate screening
```

它不能声称直接提升最终 HM 上限，但可以声称：

```text
在候选池较大时，label-free diagnostics 可以提前筛掉明显高风险候选，
减少 full BP 训练/评测预算，同时保留较优候选。
```

这是比 AHR 更稳妥的效率贡献。

---

## 6. 终止 Route28 AHR 的理由

终止理由不是“还没调好”，而是当前证据已经足够说明方向不合适：

```text
1. proto 和 ridge_anchor 都在 regis1 直接出现数量级崩塌；
2. ridge_anchor 没有真实 base anchor，说明当前数据/流程很难自然构造可靠 anchor；
3. AHR 的优势是速度，但速度只有在 HM 接近 reference 时才有意义；
4. full5 继续验证大概率只是扩大失败成本；
5. 当前已有更稳的 P3 筛选方向，不应继续把 GPU 花在 direct head replacement 上。
```

因此：

```text
不跑 P2；
不跑 P4；
不跑 direct AHR full5；
不把 AHR direct deployment 写进论文主方法。
```

---

## 7. 当前可写入论文/汇报的表述

建议表述为：

```text
We further explored whether analytic head re-alignment could replace expensive
candidate fine-tuning under frozen GFS-VL features. However, direct zero-BP
head deployment was unstable in 1-shot segmentation, mainly because the
support-derived head did not preserve the base-novel logit geometry required
by dense query scenes. We therefore do not use analytic head replacement as
our deployed method.
```

如果要保留效率支线，可以写：

```text
Instead of replacing training, we use label-free diagnostics as a candidate
screening signal. The bounded-cleanup rule identifies candidates that reduce
uncertain novel mass without excessive base-to-novel leakage, allowing us to
retain a small shortlist before expensive full training/evaluation.
```

这两个表述都比较安全：不夸大 AHR，也不会让 reviewer 误以为我们把失败路线包装成主贡献。

---

## 8. 最终决策

本轮实验到此结束。

最终判断：

```text
Route28-AHR direct：失败，终止。
Route28-P3 screening：有效，保留为候选训练预算优化工具。
主线 HM 方法：仍以 ULFR-v1 为准。
下一步 GPU 策略：没有新候选池时不再训练；若有新候选池，先用 bounded_cleanup top2 预筛。
```

最重要的经验：

```text
不要把 ACIL 的 closed-form classifier 更新直接等价迁移到 GFS-VL dense segmentation。
在当前项目里，label-free diagnostics 更适合做“选择/拒绝/预筛”，
而不是直接生成一个替代 full BP 的新 head。
```
