# 行动路线7：蒸馏-候选协同与 HM 涨点路线

生成时间：2026-05-25

本文目标：把当前 VLM 蒸馏、LPFA、baseanchor/class-wise 校准、以及既有 v3J/v3U 候选标签路线统一成一条可执行的 HM 涨点路线。本文只规划，不要求立即启动实验；当前远端仍在运行的 `baseanchor_classwise_regis3_gpu67_20260525_run1` 不应被中断或修改。

---

## 0. 当前状态

当前正在运行的实验：

```text
tag = baseanchor_classwise_regis3_gpu67_20260525_run1
method = VLM distill + base-head anchor + class-wise support-margin calibration
split = regis3
datasets = ScanNet200 + ScanNet++
status = training, summary still empty
```

已读日志显示：

```text
ScanNet200: train still running, about epoch 8/20 when checked
ScanNet++:  train still running, about epoch 12/20 when checked
loss_ce ≈ 0.5-0.9
loss_vlm_distill ≈ 0.0009-0.0014
loss_vlmd_base_anchor ≈ 0.0006-0.0007
```

因此：

```text
1. 不停止、不重启、不覆盖当前实验；
2. 等待该 run 自然完成；
3. 完成后先读 summary/test.log，再判断是否进入 regis1/regis3 双点确认；
4. 当前不能把 regis3 结果提前纳入结论。
```

---

## 1. 阶段性判断

### 1.1 VLM dense distillation 有信号，但不能作为单独主线

已完成的 VLM distill 结果显示一个稳定模式：

```text
ScanNet++ 经常收益；
ScanNet200 经常掉 Novel/HM；
双数据集稳定超过 v3J/v3U 的证据不足。
```

关键结果：

| 方法 | ScanNet200 HM | ScanNet++ HM | 判断 |
|---|---:|---:|---|
| paper baseline | 0.4312 | 0.3182 | 原文口径 |
| v3J regis1 | 0.4329 | 0.3374 | 当前候选标签强参考 |
| v3U regis1 | 0.4444 | 0.3241 | ScanNet200 强，ScanNet++ 稳定性一般 |
| VLM distill run1 | 0.4291 | 0.3203 | 弱正向，不稳定 |
| VLM distill run2 | 0.4225 | 0.3363 | ScanNet++ 强，ScanNet200 掉 |
| VLM distill run3 | 0.4226 | 0.3245 | ScanNet++ 过 paper，ScanNet200 掉 |
| VLM distill labeled | 0.4160 | 0.3391 | ScanNet++ 强，ScanNet200 明显掉 |
| baseanchor w0.01 | 0.4271 | 0.3323 | base anchor 不足以救回 200 |
| baseanchor w0.05 | 0.4243 | 0.3391 | ScanNet++ 强，200 仍掉 |
| LPFA + VLM distill | 0.4174 | 0.3414 | ScanNet++ 当前最强，200 失败 |
| SVSB run3 | 0.4139 | 0.3088 | support-only VLM bridge 失败 |
| baseanchor + class-wise bias | 0.4322 | 0.3318 | 有协同信号，但仍未过 v3J/v3U 强点 |

结论：

```text
VLM dense distill 不是“直接扩 full5”的主方法。
但它证明 VLM feature 对 ScanNet++ novel/HM 有正信号。
下一步应把它变成经过候选风险门筛选后的辅助信号，而不是独立 dense loss。
```

### 1.2 LPFA/VLM 的主要问题不是没有语义，而是噪声写入位置不对

当前蒸馏实现是：

```text
PTv3 point feature -> projection head -> VLM feature space
loss = 1 - cosine(projected PTv3 feature, frozen VLM point feature)
target points = calibrated novel target or labeled target
```

它的问题是：

```text
1. VLM feature 是 open-vocabulary 检索空间，不一定等价于 segmentation 判别空间；
2. dense distill 绑定 pseudo-label target，错误 novel 点会把噪声写进 backbone；
3. 当前 loss 量级远小于 CE，更多像弱正则，不像能重塑 feature space 的主监督；
4. ScanNet200 长尾/细粒度类多，support/VLM 局部语义更容易错误对齐；
5. ScanNet++ 对 VLM 语义更敏感，所以常出现 ++ 涨、200 掉的分裂。
```

### 1.3 class-wise bias 是重要信号，但不能直接当最终方法

`baseanchor + class-wise support-margin bias` 在 regis1 上有一个值得保留的现象：

```text
ScanNet200:
  baseanchor 原始 HM = 0.4271
  class-wise scale=0.50/0.75 HM = 0.4322
  过 paper 0.4312，但低于 v3U 0.4444

ScanNet++:
  baseanchor 原始 HM = 0.3323
  class-wise scale=0.25 HM = 0.3318
  基本持平，低于 v3J 0.3374
```

这个结果说明：

```text
1. 一部分失败来自 class-wise base/novel 决策校准；
2. support margin 可以作为 novel 类可靠性/补偿强度的证据；
3. 但 eval-time bias 不是完整训练方法，必须经过 split 验证；
4. 如果 regis3 当前实验也正向，才值得把它训练化或并入 V3J。
```

---

## 2. 总路线

下一阶段主线不应写成：

```text
继续扫 VLM distill weight；
继续扫 LPFA weight；
继续扫 global novel bias；
继续单独扩 dense distill full5。
```

应写成：

```text
Evidence-Calibrated V3J:
候选标签风险门负责“哪些点可以作为监督”；
VLM/LPFA 负责“低风险 novel 点的语义几何微调”；
base KD/baseanchor 负责“保护 base 边界”；
class-wise support-margin calibration 负责“按类修正低尾 novel 的 base 压制”。
```

一句话：

```text
不要让 VLM dense distill 自己决定训练信号；
让 v3J 先筛掉高风险候选，再把 VLM/LPFA 作为低风险辅助语义正则。
```

---

## 3. 立即行动：等待当前 regis3 结束

当前只允许做只读检查：

```bash
cd /duqifei/duqifei/fewshot
cat logs/baseanchor_classwise_regis3/summary_baseanchor_classwise_regis3_gpu67_20260525_run1.txt
tail -n 80 logs/baseanchor_classwise_regis3/scannet200_gpu6_baseanchor_classwise_regis3_gpu67_20260525_run1.train.out
tail -n 80 logs/baseanchor_classwise_regis3/scannetpp_gpu7_baseanchor_classwise_regis3_gpu67_20260525_run1.train.out
pgrep -af baseanchor_classwise_regis3_gpu67_20260525_run1
```

完成判据：

```text
1. summary 非空；
2. ScanNet200 test.log 出现最终 Val/Eval result；
3. ScanNet++ test.log 出现最终 Val/Eval result；
4. pgrep 不再有该 tag 的 train/test/supervisor 进程；
5. GPU6/GPU7 不再有该 tag 对应进程。
```

如果当前 regis3 失败或中断：

```text
不立刻重跑；
先读 train.out 的错误；
判断是代码/资源错误，还是方法效果问题；
再决定是否补跑。
```

---

## 4. 当前实验完成后的判断表

当前实验输出两个版本：

```text
1. baseanchor_regis3：训练后正常 evaluate；
2. classwise_scale0.50：基于 support-margin bias 的 eval-time 校准。
```

需要与以下参考点比较：

| 数据集 | split | paper HM | v3J HM | v3U HM |
|---|---|---:|---:|---:|
| ScanNet200 | regis1 | 0.4312 | 0.4329 | 0.4444 |
| ScanNet200 | regis3 | 0.4312 | 0.4571 | 0.4477 |
| ScanNet++ | regis1 | 0.3182 | 0.3374 | 0.3241 |
| ScanNet++ | regis3 | 0.3182 | 0.3374 | 0.3135 |

### 4.1 通过标准

当前 regis3 只有满足下面条件，才说明 `baseanchor + class-wise` 不是 regis1 偶然点：

```text
ScanNet200 regis3:
  baseanchor or classwise HM >= paper 0.4312；
  最好接近 v3U 0.4477；
  如果低于 v3J 0.4571，不算击败主线。

ScanNet++ regis3:
  baseanchor or classwise HM >= paper 0.3182；
  最好接近 v3J 0.3374；
  至少不能像 v3U 那样掉到 0.3135。
```

更强通过标准：

```text
classwise_scale0.50 同时提高两个数据集的 HM；
且提升来自 Novel 上升，而不是只靠 Base 上升。
```

### 4.2 分支判断

分支 A：regis3 双数据集正向

```text
说明 class-wise support-margin calibration 可能是有效协同模块。
下一步做 V3J + classwise calibration 的 regis1/regis3 对照。
```

分支 B：ScanNet++ 正向，ScanNet200 失败

```text
说明它仍是 VLM/LPFA 同类模式：对 ScanNet++ 有语义收益，对 ScanNet200 伤害长尾。
下一步不能扩 full5，应把校准只作用于 v3J-kept low-risk novel points。
```

分支 C：ScanNet200 正向，ScanNet++ 失败

```text
说明 class-wise bias 与 ScanNet++ 的候选重/边界复杂性冲突。
下一步优先做 base-preserving KD，而不是继续加 novel bias。
```

分支 D：双数据集失败

```text
停止 baseanchor/classwise 作为主线。
蒸馏路线只保留为分析，不再扩展。
回到 V3J/ECCS-lite 候选质量路线。
```

---

## 5. 下一轮最小实验矩阵

当前实验完成后，不直接 full5。建议先做 4 个小实验，只覆盖 regis1 和 regis3。

### 5.1 实验 E1：V3J + low-risk VLM distill

目标：

```text
验证“VLM distill 必须经过候选风险门筛选”是否成立。
```

设计：

```text
base method = v3J
新增 loss = VLM feature distill
distill points = v3J 保留下来的 hard novel / partial novel 点
exclude points = v3J 判定的 base-conflict singleton / ignored high-risk 点
weight = 0.01 起步，不扫大范围
```

建议 tag：

```text
v3j_vlmdistill_lowrisk_regis13_gpu67_202605xx_run1
```

任务：

| GPU | 数据集 | split |
|---|---|---|
| 6 | ScanNet200 | regis1/regis3 |
| 7 | ScanNet++ | regis1/regis3 |

通过标准：

```text
ScanNet200 不低于 v3J 对应 split 超过 0.003 HM；
ScanNet++ 至少不低于 v3J，最好保留 LPFA/VLM 在 ++ 上的 Novel 收益；
如果 200 掉而 ++ 涨，说明 low-risk mask 仍不够干净。
```

### 5.2 实验 E2：V3J + base-preserving KD/baseanchor

目标：

```text
保护 base head/base logits，减少候选监督和蒸馏对 base 边界的破坏。
```

设计：

```text
base method = v3J
新增项 = base KD 或 base-head anchor
启用点 = teacher/base pretrained 对 base 高置信点，尤其是 base-conflict singleton
不新增 VLM distill
```

推荐优先级：

```text
先 base-head anchor，工程量小；
如果有效，再做 base-logit KD。
```

建议 tag：

```text
v3j_baseanchor_regis13_gpu67_202605xx_run1
```

通过标准：

```text
ScanNet++ Base/allAcc 不下降；
Novel/HM 不低于 v3J；
如果只涨 Base、Novel 掉，说明过度保守。
```

### 5.3 实验 E3：V3J + class-wise support-margin calibration

目标：

```text
把 eval-time class-wise bias 信号迁移到候选标签主线中。
```

第一版只做 eval-time 对照，不训练化：

```text
checkpoint = v3J regis1/regis3
bias_c = min(max(0, -support_margin_c) * scale, cap)
scale = 0.25 / 0.50 / 0.75
cap = 2.0
```

如果 eval-time 对 v3J 正向，再考虑训练期引入：

```text
z_novel_c = z_novel_c + beta_c
beta_c 由 support-margin 初始化，可学习或 EMA 更新
```

建议 tag：

```text
eval_v3j_classwise_bias_regis13_gpu67_202605xx_run1
```

通过标准：

```text
至少两个数据集、两个 split 中有 3/4 个 HM 正向；
正向来自 Novel 提升；
Base 不应大幅下降。
```

### 5.4 实验 E4：V3J + LPFA support-only low-risk

目标：

```text
避免 LPFA-lite 把 noisy pseudo-label 点拉向局部 support prototype。
```

设计：

```text
base method = v3J
LPFA alignment points = support true novel points + v3J high-confidence novel points
exclude = v3J blocked high-risk points
alignment target = PTv3 support prototype
weight = 0.01
```

与已经失败的 `LPFA-support` 区别：

```text
LPFA-support 只测试 support-only alignment，且没有 V3J 风险门协同；
E4 要测试 support + v3J-clean novel points，而不是全 pseudo novel 或 support-only。
```

建议 tag：

```text
v3j_lpfa_lowrisk_regis13_gpu67_202605xx_run1
```

通过标准：

```text
ScanNet++ 保留 LPFA 的 Novel/HM 收益；
ScanNet200 不再出现 LPFA-lite 那种 HM 低于 paper 的失败。
```

---

## 6. 推荐优先级

如果当前 `baseanchor_classwise_regis3` 结果正向：

```text
P0: E3 v3J + class-wise support-margin eval
P1: E1 v3J + low-risk VLM distill
P2: E2 v3J + baseanchor/KD
P3: E4 v3J + LPFA low-risk
```

如果当前结果负向：

```text
P0: E1 v3J + low-risk VLM distill
P1: E2 v3J + baseanchor/KD
P2: E4 v3J + LPFA low-risk
P3: 暂停 E3
```

如果当前结果呈现 ScanNet++ 涨、ScanNet200 掉：

```text
P0: E1，但 distill mask 必须更保守；
P1: E2，先保护 base；
P2: E3 只作为 eval diagnostic；
P3: 不扩 dense distill full5。
```

---

## 7. 不建议继续做的事

当前阶段不建议：

```text
1. 不直接把 VLM distill 扩 full5；
2. 不继续大范围扫 vlm_distill_weight；
3. 不继续扫 svsb_weight，SVSB run3 已经双数据集失败；
4. 不再做 support-only VLM bridge；
5. 不把 LPFA/VLM 在 ScanNet++ 的单点高分包装为主方法；
6. 不只看 mIoU/Base，核心仍看 Novel/HM；
7. 不用单 split 结果决定 full5。
```

---

## 8. 如果协同路线仍失败，回到原文 GFS-VL 的可优化环节

原文 GFS-VL 最大涨点来自：

```text
raw pseudo-label HM = 33.28
+ PS HM = 38.35
+ PS + AI HM = 39.39
+ PS + AI + NB-Mix HM = 43.22
```

因此如果 E1-E4 仍不能稳定涨 HM，应转向原文上游链路，而不是继续 point-feature loss。

### 8.1 PS：class-adaptive pseudo-label selection

问题：

```text
原文 PS 使用 support prototype 与 predicted prototype 的相似度阈值。
但不同 novel 类 support 稳定性差异很大。
```

改法：

```text
每个 novel 类维护 reliability：
support_count
support_margin
support_proto_dispersion
teacher_top2_agreement

PS threshold:
reliable class -> 阈值更高，防止噪声；
rare/low-support class -> 不直接放宽，而是转入 partial/AI，不 hard pseudo。
```

目标：

```text
提升候选源质量，而不是只改变候选进入 loss 的方式。
```

### 8.2 AI：region/component-level adaptive infilling

问题：

```text
AI 可以发现 missed novel，但也可能把错误 novel 扩散到 unlabeled 区域。
```

改法：

```text
先做 logging-only：
对 baseline ignore 区域按 voxel/component 聚合；
统计 region majority class、candidate entropy、base conflict ratio；
看高 consensus 区域是否对应更高 Novel IoU。
```

通过 logging 后再训练：

```text
只对高 region consensus 的 unlabeled 区域做 AI infilling；
低 consensus 区域保留 ignore 或 partial candidate。
```

### 8.3 NB-Mix：low-tail targeted context-preserving mix

问题：

```text
原文 NB-Mix 是最大收益来源之一；
当前低尾失败类反复集中在小物体、细粒度物体、上下文依赖类。
```

改法：

```text
优先采样低 IoU / 低 support margin / 小物体 novel 类；
保持原文 corner-pair context-preserving mix；
避免像 Mix3D 那样破坏上下文。
```

优先类例子：

```text
ScanNet200: recycling bin, jacket, dresser, telephone, backpack, keyboard, shoe
ScanNet++: bottle, mouse, paper, telephone, book, smoke detector
```

### 8.4 Base-preserving KD

问题：

```text
ScanNet++ 候选监督更重，base/novel 边界更容易被扰动。
```

改法：

```text
保存 base-pretrained segmentor 或 GFS-VL baseline logits；
在 base 高置信点上做 KL distillation；
只保护 base logits，不压制 clean novel points。
```

这比 global bias 更合理，因为它保护的是稳定 base 决策，而不是全局调高/调低 novel 分支。

---

## 9. full5 扩展条件

任何方法进入 full5 前必须满足：

```text
1. 至少 regis1/regis3 双 split 完成；
2. 两个数据集都不低于 paper baseline；
3. 至少一个数据集超过 v3J 或 v3U 强参考；
4. 另一个数据集不能明显退化；
5. Novel/HM 提升来自 Novel 端，而不是只来自 Base；
6. 训练统计没有 candidate_size/partial_ratio 异常暴涨；
7. class-wise 低尾类不能出现大面积归零。
```

full5 顺序：

```text
先 ScanNet++ full5，因为它更能暴露候选质量和 base/novel 冲突；
再 ScanNet200 full5；
最后双数据集 paired summary。
```

如果 full5 中出现 split 反向：

```text
不立刻调权重；
先做 split-level class-wise delta；
判断是强度错误、触发错误、还是 base 边界破坏。
```

---

## 10. 论文叙事建议

如果 E1/E2/E3/E4 中任一组合稳定正向，论文故事可以从 RCCS 扩展为：

```text
Generalized few-shot 3D segmentation requires not only filtering risky candidate labels,
but also calibrating which semantic evidence is allowed to shape the final segmentor.
```

中文表达：

```text
广义 few-shot 3D 分割不只是决定候选标签进 hard、partial 还是 ignore；
更关键的是，哪些语义证据可以安全地进入最终 segmentor 的判别几何。
```

方法定位：

```text
V3J: base-preserving risk gate；
low-risk VLM/LPFA: semantic auxiliary alignment；
base KD/baseanchor: base boundary preservation；
class-wise support-margin calibration: per-class novel recovery。
```

如果协同路线失败，论文主线仍可保留为：

```text
RCCS / v3J 是稳定候选风险控制；
VLM/LPFA 蒸馏实验作为 negative analysis，说明 naive dense semantic distillation 会被伪标签噪声和数据集差异限制；
下一步贡献转向 evidence-calibrated candidate quality，而不是 dense feature distillation。
```

---

## 11. 最终行动清单

短期：

```text
1. 等待 baseanchor_classwise_regis3 当前实验自然完成；
2. 读取 summary/test.log；
3. 对照 paper/v3J/v3U 判断分支；
4. 不根据单点直接 full5。
```

中期：

```text
1. 跑 E1: V3J + low-risk VLM distill；
2. 跑 E2: V3J + baseanchor/base KD；
3. 跑 E3: V3J + class-wise support-margin eval；
4. 跑 E4: V3J + LPFA low-risk；
5. 每个实验先 regis1/regis3，双数据集。
```

长期：

```text
1. 若协同有效，扩 full5；
2. 若协同无效，转向 PS/AI/NB-Mix 的 evidence-calibrated 上游优化；
3. 最终目标始终是 Novel/HM 稳定提升，而不是单数据集单 split 的 mIoU 高点。
```

