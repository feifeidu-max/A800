# GFS-VL Novel-Class Adapter D2/D2.5/候选传递 结果深度分析与下一步行动

日期：2026-07-29
实验：ScanNet200，5-shot，regis1，12 Base + 45 Novel；D2.5 oracle 已完成 312-scene full audit
有效运行：D2 fullfit run3 + 312-scene causal audit run3 + D2.5 312-scene oracle audit + candidate-transfer v3 312-scene audit + final PTv3 20 epochs
远端仓库：`/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp`
报告性质：完成实验的结果审计、机制诊断、下一轮可证伪实验设计；不重新训练已有 baseline

## 0. 执行结论

**旧 D2 的 top-1 suppression 确实是 no-go；candidate-transfer v3 已经通过 frozen-teacher 的主要 Novel 增益验证，并完成了最终 PTv3。最终学生的 Novel、overall 和 HM 均高于 baseline，但 mIoU-B 下降 `0.25 pp`，因此当前结论是“有研究价值但尚未满足 Base 安全约束”，不能直接作为无损方法定稿。**

本次结果必须分阶段读取。candidate-transfer 先在冻结的 PTv3/VLM teacher 链上验证，再把同一校准逻辑送入原始 PS/AI 和最终 PTv3 学生：

| 阶段/方法 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Raw VLM（candidate-transfer 312-scene audit） | 47.4425 | 23.8542 | 28.8202 | 31.7463 |
| Candidate-transfer（进入 PS 前的 adapted logits） | 47.4425 | 24.3389 | 29.2028 | 32.1727 |
| 已有 GFS-VL baseline final PTv3 | 67.49 | 31.26 | 38.89 | 42.73 |
| Candidate-transfer final PTv3 | 67.24 | 31.79 | 39.25 | 43.17 |
| Final Adapter - baseline | **-0.25** | **+0.53** | **+0.36** | **+0.44** |

相对 Raw VLM，candidate-transfer 的 frozen-teacher 增益为 Novel `+0.4847 pp`、overall `+0.3826 pp`、HM `+0.4264 pp`，Base 不变；相对 baseline，最终 PTv3 的 Novel 增益为 `+0.53 pp`，但 Base 下降 `-0.25 pp`。这说明 Adapter 不是没有作用，也不是单纯把随机伪标签送进学生；真正的问题是它把一部分 teacher 级别的 Novel 改善转换成学生参数更新时，伴随了 Base 风险。

因此，当前最重要的判断不是“mIoU-N 是否上涨”，而是：**candidate identity 和 bounded transfer 已经足以产生可重复的方向性增益，但现有 Base veto 只保护 teacher 的 raw Base -> Novel 直接翻转，不能保护最终 PTv3 在伪标签训练后的 Base 类边界。**

D2 在 312 个验证场景上的 frozen-teacher 全点审计结果为：

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Raw VLM | 47.4694 | 23.7596 | 28.7511 | 31.6684 |
| D2 | 47.4943 | 23.7694 | 28.7641 | 31.6826 |
| D2 - Raw | **+0.0249** | **+0.0098** | **+0.0130** | **+0.0142** |

这些增量在同一组场景的配对全量审计中确实存在，但量级远低于方法有效性门槛，也远低于最终 PTv3 训练的正常波动。更关键的是：

- pre-PS Novel IoU 只增加 `+0.0104 pp`；
- PS 后只保留 `+0.0096 pp`；
- AI 后变为 `-0.0035 pp`；
- `+5,741` 个净正确点中，`4,998` 个来自 Base，Novel 只有 `743` 个，约 **87.1% 的点数收益由 Base 类贡献**；
- holdout edge AUC 为 `0.9335`，但完整验证集只有 `0.7688`，低于未经学习的 raw PTv3 cosine AUC `0.8418`；
- PTv3 scene mean 仍保留约 71% 的 nominal mIoU-N 增益；VLM feature shuffle 几乎不改变输出；
- 代码中 VLM projected point feature、VLM projected prototype 和 class-group 信息没有进入 edge scorer 或 point delta 的直接决策路径。

因此，当前结果不能解释为“PTv3 几何没有价值”。更准确的结论是：

> D2 学会了一个具有一定泛化能力的局部同类 edge predictor，但当前 top-1-only 标量抑制算子无法把“区域是否连通”转化为“应该改成哪个 Novel 类”。代理任务、决策自由度、checkpoint 选择目标和最终 macro Novel IoU 之间存在结构性错位。

D2.5 无训练 oracle decomposition 已完成。它把瓶颈从 edge 估计、候选类生成、logit 更新算子和 PS/AI 传播中分离出来；结果显示 GT-region + VLM aggregation 仍低于放行门槛，而 GT true-class candidate 才出现大幅上界。这个结论推动了 candidate-transfer：候选 identity 改由 VLM top-2 提供，PTv3 只提供可靠性，残差保持 bounded zero-sum。旧 top-1 suppression 路线应停止，但不能据此否定 candidate-transfer 路线。

D2.5 的核心结果如下：

| Variant | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Raw VLM | 47.4694 | 23.7596 | 28.7511 | 31.6684 |
| D2 learned | 47.4943 | 23.7694 | 28.7641 | 31.6826 |
| GT edge + top1 | 47.5239 | 23.7972 | 28.7923 | 31.7139 |
| PTv3 region forced | 47.5425 | 23.8426 | 28.8321 | 31.7584 |
| GT region forced | 47.6395 | 23.9055 | 28.9022 | 31.8358 |
| GT candidate forced (upper bound) | 80.6803 | 56.4033 | 61.5143 | 66.3921 |

GT edge + top1 只有 `+0.0376 pp` Novel，GT region forced 只有 `+0.1459 pp` Novel，均未达到 pre-PS `+0.30 pp` 门槛；GT candidate forced 的巨大增益只证明候选类 identity 是核心瓶颈，不能作为可部署结果。

## 1. 论证边界与术语

本报告的一句话论证为：

> 在 GFS-VL 的 frozen-teacher 伪标签链中，D2 审计显示 PTv3 局部特征含有可利用的几何关系，但现有 edge-to-top1 标量校准无法产生有意义的 macro Novel IoU 增益；这一判断由全量阶段指标、类级变化、因果干预和源码信息路径共同支持，边界是当前仅完成 regis1 单 seed 的 Adapter-only 审计，且 AI 指标使用 oracle Novel eligibility mask。

为避免把不同阶段的数值混为一谈，本文固定使用以下术语：

| 术语 | 含义 |
|---|---|
| Raw VLM | 冻结 3D VLM 的原始逐点 logits/argmax，尚未进入 PS |
| D2 | D2 Adapter 校准后的 frozen-teacher logits/argmax |
| pre-PS | Raw VLM 或 D2 直接输出的伪标签质量 |
| post-PS | 保持原始 VLM feature/prototype 和原始 PS 逻辑后的结果 |
| post-AI | 保持原始 AI 逻辑后的结果；当前审计只在 Novel GT eligibility mask 内运行 |
| final PTv3 | 使用最终伪标签完成学生微调后的测试指标 |
| pp | percentage point，百分点，而非相对百分比 |

### 1.1 不能跨阶段直接比较

已有 GFS-VL baseline 的最终学生结果为：

| 最终学生 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| 已有 GFS-VL baseline PTv3 | 67.49 | 31.26 | 38.89 | 42.73 |
| Candidate-transfer final PTv3 | 67.24 | 31.79 | 39.25 | 43.17 |
| Candidate-transfer - baseline | **-0.25** | **+0.53** | **+0.36** | **+0.44** |

本报告中的 `47.4425/23.8542/28.8202/31.7463` 和 `47.4425/24.3389/29.2028/32.1727` 是 candidate-transfer frozen-teacher 全点指标，不是 final PTv3 指标，不能与 `67.49/31.26/38.89/42.73` 直接混为同一阶段。最终学生比较已经单独完成，结果是 Novel/HM 提升但 Base 下降，因此仍需 Base-safe 复现实验后才能形成强结论。

## 2. 实验完整性与可复现性

### 2.1 运行状态

- fullfit run3 退出码：`0`
- full audit run3 退出码：`0`
- 审计场景：`312`
- D2/D2.5 历史 audit 使用物理 GPU `4`；candidate-transfer final 使用 `CUDA_VISIBLE_DEVICES=4,5,6,7`、`world_size=4`，312 scenes 按 rank 分片，每个 rank 78 scenes。训练、测试命令和日志均记录了四卡配置。
- candidate-transfer final 退出码：训练 `0`，测试 `0`；等待器在完成前观察到 GPU 4、5、6、7 均有真实显存/计算活动，完成后四卡回到空闲。当前空载是正常结束状态，不是任务未启动。
- final checkpoint：`regis1_model_last.pth`，epoch `20`；无 OOM、无 traceback，测试日志包含明确的 `Eval result: Final`。
- Adapter checkpoint 成功加载，未回退到 raw VLM
- Adapter 参数量：`5,704`
- rank：`8`

### 2.2 数据与 split

| 项目 | 数量 |
|---|---:|
| support records | 225 |
| support sampled points | 921,600 |
| support Novel GT points | 548,552 |
| NB-Mix collection batches / records | 10 / 120 |
| NB-Mix cached points | 491,520 |
| support fit / holdout scenes | 180 / 45 |
| NB-Mix fit / holdout scenes | 96 / 24 |
| 每场景最多缓存点数 | 4,096 |

训练使用 276 个 fit records，epoch selection 使用 69 个 holdout records。fit 与 holdout 场景名不复用，但同一 holdout 被连续用于 10 个 epoch 的模型选择，因此它不是一次性、完全独立的最终测试集。

### 2.3 参数量分解

| 分支 | 结构 | 参数量 | 占比 |
|---|---|---:|---:|
| PTv3 low-rank projection | `64 -> 8 -> 64` | 1,024 | 18.0% |
| VLM low-rank projection | `512 -> 8 -> 64` | 4,608 | 80.8% |
| shared edge scorer | `8 -> 8 -> 1` | 72 | 1.3% |
| 合计 |  | **5,704** | 100% |

需要注意：VLM projection 的 4,608 个参数参与 prototype alignment loss，但其 projected point feature 和 projected prototype 没有进入最终 edge features。因此它们在推理时不直接改变 D2 输出。

### 2.4 本地与远端源码一致性

| 文件 | SHA256 |
|---|---|
| `novel_class_adapter_d2.py` | `83524979eab34556382f0854554fe111eb480b1e795e5ccc7ac7cce182aa060a` |
| `novel_adapter_d2_trainer.py` | `f0cccbd49a756ebc9eb8fe1e39c768a1968158eeb49dcd2d52dc9362b7682602` |
| `novel_adapter_d2_audit_trainer.py` | `aec97e2240e07e6c99d7e8438bd68087084bb9cd47c8527011c203e4118761e3` |

本地 `D:\AI\A800\d2_patch` 与远端运行版本的三个 SHA256 完全一致，因此以下代码诊断针对的就是实际产生 run3 结果的版本。

candidate-transfer v3 final 的本地与远端 SHA256 也逐项一致：

| 文件 | SHA256 |
|---|---|
| `novel_adapter_candidate_transfer_trainer.py` | `58e1f3b446215e2ebf89d84689a21764d89f2660bb0bffca0bf02d182185bdfb` |
| `train_candidate_transfer_final.py` | `9522438f65e77959b93f3d1704978eeeb03f91b8079f9998c3f77ca284ee1ac4` |
| `novel_class_adapter_candidate_transfer_final_k5_regis1.py` | `5aac92ac656b76f9163910d8f1e5f0f9b29d4ec50b6c2fce2ef8ca87250c1011` |
| `run_adapter_candidate_transfer_final_20260729.sh` | `b3411cc1a9621f1432dbe1b568bd0cb38c9edf29c0f287f3b0e7e131ee616ddb` |

## 3. D2 实际执行的数据流

原始 GFS-VL 数据流保持不变：

```text
Base-pretrained PTv3
  -> Novel-Base Mix
  -> frozen 3D VLM: all_feats + original seg_scores
  -> raw mask
  -> PS: original VLM feature + original VLM support prototype
  -> AI: original VLM feature + original scene/support prototype
  -> calibrated discrete pseudo-label
  -> PTv3 student fine-tuning
```

D2 的插入点是正确的：

```text
frozen PTv3 feature + frozen VLM feature/logits + explicit coordinates
  -> spatial kNN
  -> D2 local edge score
  -> only modify current raw top-1 logit
  -> adapted mask
  -> original PS
  -> original AI
```

PS/AI 没有迁移到 PTv3 特征空间。PTv3 与 VLM 的点数和索引对应检查仍在运行，D2 还强制要求显式坐标并用坐标构建 kNN，而不是把 feature index 当作空间邻接。

### 3.1 prototype alignment

同一 Novel 类的 few-shot GT 分别池化 PTv3 与 VLM feature，经过 rank-8 projection 后执行对称 CE 和对角 cosine alignment：

```text
z_p,k = normalize(U_p D_p prototype_ptv3,k)
z_v,k = normalize(U_v D_v prototype_vlm,k)
L_align = 1 - mean(cos(z_p,k, z_v,k)) + 0.5 * symmetric_CE(z_p z_v^T / 0.07)
```

run3 support prototype 指标为：

```text
same-class diagonal cosine      = 0.971292
closest off-diagonal mean       = 0.802494
diagonal - closest off-diagonal = 0.168798
```

数值上对齐成功，但该指标来自训练所用 support prototype，而且 class-specific VLM prototype 不进入下述 point decision。因此它只能说明“两个投影能在 support 上形成对角结构”，不能说明“prototype alignment 改善了全场景 Novel 决策”。

### 3.2 edge scorer

每个空间 kNN edge 使用 8 个标量：

```text
1. raw PTv3 cosine
2. raw PTv3 L1 affinity
3. spatial affinity
4. two endpoints have the same raw VLM top-1
5. raw VLM cosine
6. center-point VLM confidence
7. neighbor VLM confidence
8. projected PTv3 cosine
```

共享 rank-8 scorer 输出 `edge_logit`。监督目标是：相邻点 GT 类相同为 1，不同为 0；`-1` 不生成 hard edge target。

### 3.3 edge-to-point 与 logit 更新

```text
same_support = mean(tanh(edge_logit) on neighbors with same raw top-1)
connected_boundary = mean(relu(tanh(edge_logit)) on neighbors with different raw top-1)
point_signal = same_support - 0.5 * connected_boundary

confidence = sigmoid((top1_logit - top2_logit) / T)
gate = 0.25 + 0.75 * (1 - confidence)
delta = 0.35 * tanh(gate * point_signal)

adapted_logit[raw_top1] = original_logit[raw_top1] + delta
```

只有原始 top-1 的一个 logit 被改动。D2 不生成候选类，也不把分数转移给邻域候选或 region candidate。

### 3.4 Candidate-transfer v3 的实际决策路径

candidate-transfer 只复用 D2 的 rank-8 geometry reliability，不复用 D2 的“改当前 top-1”决策。实际路径为：

```text
original VLM logits
  -> top-2 runner-up candidate
  -> VLM point feature <-> frozen Novel support prototype semantic gate

PTv3 point feature + explicit coordinates
  -> raw PTv3 cosine neighbor reliability

reliability + VLM uncertainty + semantic gate
  -> beta in [0, beta_max]
  -> original_logits[raw_novel] -= beta
  -> original_logits[candidate_novel] += beta
  -> adapted logits -> original PS -> original AI -> PTv3 student
```

其中 candidate 必须满足：raw top-1 和 runner-up 都是 Novel、raw top-1 不变的 Base veto 条件不被触发、geometry reliability 和 uncertainty 超过阈值、且 candidate 的 VLM prototype score 高于 raw class。残差为：

```text
r = geometry_reliability
u = 1 - softmax(original_logits)[raw_top1]
s = sigmoid((semantic_margin - margin_threshold) / temperature)
r_s = clamp((r - reliability_threshold) / (1 - reliability_threshold), 0, 1)
u_s = clamp((u - uncertainty_threshold) / (1 - uncertainty_threshold), 0, 1)
beta = beta_max * r_s * u_s * s * 1[all gates pass]

adapted_logits = original_logits + delta
delta[raw_top1] -= beta
delta[candidate] += beta
```

因此每个点的 logit 总和保持不变，Adapter 不会凭空制造 Novel 分数，且 `-1` 只用于审计统计，不进入 hard negative。最终实现的关键文件为：

- `d2_patch/novel_adapter_candidate_transfer_trainer.py`：覆盖 `target_calibrate`，在 PS 前完成 candidate transfer，PS/AI 继续走继承的原始逻辑；
- `d2_patch/train_candidate_transfer_final.py`：注册 final trainer 并启动原始 PTv3 训练循环；
- `d2_patch/novel_class_adapter_candidate_transfer_final_k5_regis1.py`：保持 regis1、20 epochs、四卡 batch 配置；
- `d2_patch/run_adapter_candidate_transfer_final_20260729.sh`：强制四卡环境、checkpoint、训练/测试 rc 和结果路径。

## 4. 完整结果

### 4.1 全点 frozen-teacher 指标

| 指标 | Raw VLM | D2 | 变化 |
|---|---:|---:|---:|
| mIoU-B | 47.4694 | 47.4943 | +0.0249 pp |
| mIoU-N | 23.7596 | 23.7694 | +0.0098 pp |
| mIoU-A | 28.7511 | 28.7641 | +0.0130 pp |
| HM | 31.6684 | 31.6826 | +0.0142 pp |
| all-point accuracy | 70.5570 | 70.5778 | +0.0208 pp |
| Base -> Novel FP | 11.1716 | 11.1685 | -0.0031 pp |
| Novel -> Base FN | 34.9707 | 34.9622 | -0.0085 pp |
| Novel -> wrong Novel | 10.3413 | 10.3377 | -0.0036 pp |

D2 没有造成 Base 崩溃，也产生了净正确点，但所有主指标增量都只有百分之一个百分点量级。

### 4.2 transition 统计

```text
evaluated GT points          = 27,638,754
changed points               =     33,141
flip fraction                =    0.1199%
wrong -> right               =     13,428
right -> wrong               =      7,687
wrong -> different wrong     =     12,026
net correct                  =     +5,741
benefit / harm               =      1.7468
```

按类别组分解净 TP 变化：

| 类别组 | 净 TP 变化 | 占全部净正确点 |
|---|---:|---:|
| 12 Base 类 | +4,998 | 87.1% |
| 45 Novel 类 | +743 | 12.9% |

12 个 Base 类的 IoU 全部略有增加；45 个 Novel 类中 29 个增加、11 个下降、5 个不变。Novel 类 IoU 变化的中位数只有 `+0.0059 pp`。当前 checkpoint selection 的点数收益主要反映 Base 大类，而不是 macro Novel 改善。

### 4.3 PS/AI 增益留存

以下只在 Novel GT 区域评估：

| 阶段 | Raw chain Novel IoU | D2 chain Novel IoU | 变化 |
|---|---:|---:|---:|
| pre-PS | 31.4974 | 31.5078 | +0.0104 pp |
| post-PS | 31.3516 | 31.3612 | +0.0096 pp |
| post-AI, oracle Base-protected | 38.6248 | 38.6214 | **-0.0035 pp** |

AI 后 all-point accuracy 在 Novel GT 区域反而从 `66.9189%` 上升到 `67.0543%`，增加 `+0.1353 pp`，但 macro Novel IoU 下降。这不是矛盾，而是大类点数收益与小类 IoU 损失同时发生。

AI 后最明显的类级变化为：

| Novel 类 | IoU 变化 |
|---|---:|
| bookshelf | +3.3794 pp |
| computer tower | +0.3167 pp |
| refrigerator | +0.2014 pp |
| armchair | **-2.2000 pp** |
| microwave | **-0.7668 pp** |
| pillow | **-0.5315 pp** |

一个仅改变 `0.1199%` 全点预测的 Adapter，在 AI 后引发单类数个百分点的正负摆动，说明 AI 是明显的非线性 seed/prototype 放大器。微小 pre-PS 平均增益不能保证 post-AI 增益方向。

### 4.4 NB-Mix 独立审计

```text
batches                       = 10
points                        = 12,084,803
flip fraction                 = 0.2274%
wrong -> right                = 3,680
right -> wrong                = 2,344
net                           = +1,336
benefit / harm                = 1.5700
Base -> Novel FP              = 11.7329% -> 11.7305%
Novel accuracy                = 35.5569% -> 35.5764%
unknown predicted Novel       = 32.8219% -> 32.8232%
```

NB-Mix 没有暴露 D1 那样的直接净伤害，说明 D2 的风险约束比 D1 更稳。但是 Novel accuracy 仅增加 `+0.0195 pp`，仍然没有达到方法级效应。

### 4.5 edge 与 prototype 指标

| 数据/信号 | affinity AUC | boundary F1 | best boundary F1 |
|---|---:|---:|---:|
| train-time holdout learned edge | 0.9335 | 0.6056 | 0.6060 |
| 312-scene learned edge | 0.7688 | 0.2196 | 0.2387 |
| 312-scene raw PTv3 cosine | **0.8418** | 0.0000 at threshold 0 | 0.2079 |
| 312-scene raw VLM cosine | 0.6386 | 0.0000 at threshold 0 | 0.0726 |
| 312-scene spatial affinity | 0.4788 | 0.0000 at threshold 0 | 0.0421 |
| 312-scene raw class agreement | 0.5153 | 0.0000 at threshold 0 | 0.0536 |

完整验证的 2,000,000 条采样 edge 中，positive 为 1,957,402，negative 仅 42,598，占 `2.13%`。总体 edge AUC 不是最关键的指标；真正决定纠错能力的是 VLM-wrong、raw boundary、Base-Novel boundary 和 Novel-Novel boundary 等条件子集。

## 5. 因果干预结果

| 干预 | mIoU-B | mIoU-N | mIoU-A | HM | 相对 Raw 的 N 变化 |
|---|---:|---:|---:|---:|---:|
| Raw VLM | 47.4694 | 23.7596 | 28.7511 | 31.6684 | 0 |
| 正常 D2 | 47.4943 | 23.7694 | 28.7641 | 31.6826 | +0.0098 pp |
| PTv3 within-scene shuffle | 47.4471 | 23.7410 | 28.7318 | 31.6469 | -0.0186 pp |
| PTv3 scene mean | 47.4794 | 23.7666 | 28.7587 | 31.6768 | +0.0069 pp |
| VLM feature shuffle | 47.4940 | 23.7694 | 28.7640 | 31.6826 | +0.0098 pp |
| coordinate shuffle | 47.8125 | 23.7659 | 28.8283 | 31.7500 | +0.0063 pp |

### 5.1 能够支持的因果结论

PTv3 shuffle 使正常的微小增益消失并低于 Raw，说明 D2 输出确实依赖 PTv3 point identity；这排除了“PTv3 完全没有进入计算”的解释。

### 5.2 不能过度声称的部分

PTv3 scene mean 仍保留 `+0.0069 pp`，约为正常 `+0.0098 pp` 增益的 71%。scene mean 已删除点级 PTv3 几何身份，因此大部分 nominal 增益仍可由 spatial、same-raw、confidence 和 raw VLM 等非点级 PTv3 信号产生。

VLM feature shuffle 后只有 349 个 GT 点的预测不同于正常 D2，占 `0.00126%`。这与源码一致：projected VLM point feature 和 VLM prototype 没有进入 edge scorer；raw VLM logits、same-raw 和 confidence 未被 shuffle。因此当前增益不能归因于 VLM feature/prototype 的直接跨模态推理。

coordinate shuffle 意外使 mIoU-B 比 Raw 高 `+0.3431 pp`，远大于正常 D2 的 Base 增益。单次随机干预不能作为新方法结果，但它是重要警报：旧 top-1 suppression 可能部分充当随机或分布性的 logit calibration，而非严格的空间几何纠错。candidate-transfer v3 虽然主效应更大，下一轮仍必须重复 coordinate-shuffle negative controls；不能把一次正向对照当作几何因果证据。

## 6. 深层根因

### 6.1 edge 目标与最终决策目标不等价

edge loss 回答：

```text
两个相邻点是否属于同一个 GT 类？
```

最终需要回答：

```text
当前点的 raw VLM 类是否错误？如果错误，正确的候选类是谁？
```

这两个问题只有在局部边界恰好暴露 raw 错误时才等价。若一整块区域被 VLM 一致错分，例如整块真实 armchair 被预测为 chair，则区域内部：

- 邻点 GT 类相同，edge target 要求正 affinity；
- 邻点 raw top-1 也相同，`same_support` 为正；
- D2 给错误 top-1 增加正 delta；
- 几何一致性反而强化了语义一致错误。

这不是训练不充分，而是从 class-agnostic connectivity 到 semantic correctness 的不可辨识性。

### 6.2 当前算子不能指定正确候选类

D2 只给 raw top-1 加一个标量：

- 正 delta 只会增强原 argmax，对进入 PS 的 mask 没有任何改变；
- 负 delta 只有在 raw top-1 与 runner-up 的 margin 足够小时才会翻转；
- 翻转目标永远是原始 logits 中自然出现的 runner-up；
- 若真类排在 top-3 或更低，即使 edge 完全正确也无法恢复；
- 邻域中更可靠的 VLM 类、region 聚合类和 VLM Novel prototype 都没有成为显式候选。

因此，当前 D2 的理论上限由“raw-wrong 点中真类是 top-2 且 margin 足够小”的比例决定。现有审计没有报告这一比例，这是下一步第一个必须测量的量。

### 6.3 edge loss 与 point loss 在关键样本上冲突

point target 定义为：raw 正确则 `point_signal -> +1`，raw 错误则 `point_signal -> -1`。对于“几何一致但语义整体错分”的区域：

- edge loss 要求内部 edge 为正；
- point loss 要求同一批 edge 聚合后的 point signal 为负。

配置权重是：

```text
edge loss      1.00
point loss     0.10
alignment loss 0.05
delta loss     0.05
```

run3 训练轨迹正好体现了冲突：

```text
edge loss:  0.5655 -> 0.2245
point loss: 0.5567 -> 0.7253
align loss: 0.7024 -> 0.1181
```

模型越来越擅长 edge 分类和 support prototype 对齐，但 point correction objective 反而变差。简单增大 point loss 权重可能改变折中，却不能解决局部证据本身无法确定语义类的问题。

### 6.4 learned scorer 丢失了原始 PTv3 的泛化优势

完整验证上：

```text
raw PTv3 cosine AUC = 0.8418
learned edge AUC    = 0.7688
```

因此当前瓶颈不是 rank-8 容量太小。未经学习的 PTv3 几何信号已经比学习后的混合 scorer 更好。scorer 在 support/NB-Mix holdout 上达到 `0.9335`，但到完整验证下降 `0.1647` AUC，说明它学习了训练域中的 shortcut、阈值或类别构成，而没有保留 raw PTv3 affinity 的跨场景稳定性。

增加 rank 或 epoch 会增加适应训练域的自由度，缺少改善 full-validation 泛化的依据。

### 6.5 “跨模态 prototype 对齐”没有闭合到推理路径

源码中以下张量被计算：

```text
vlm_shared
neighbor_vlm
vlm_proto_shared
same_group
```

但 `edge_features` 不包含 projected VLM cosine、VLM prototype matching 或 `same_group`；`point_delta` 也不依赖 class-specific prototype。VLM projection 只通过 alignment loss 间接约束 PTv3 projection，推理输出对其没有直接依赖。

这解释了三个同时出现的现象：

1. support prototype diagonal cosine 很高；
2. VLM feature shuffle 几乎不改变 D2 输出；
3. mIoU-N 仍几乎不变。

高 prototype alignment 是一个被成功优化的辅助指标，但不是当前决策机制的证据。

### 6.6 实际 delta 比名义 epsilon 更小，flip budget 不是主要瓶颈

由于 top-1 margin 非负：

```text
confidence in [0.5, 1)
gate in (0.25, 0.625]
point_signal in [-1.5, 1]
```

在当前 `epsilon=0.35` 下，理论有效 delta 约束为：

```text
delta in approximately [-0.257, +0.194]
```

而正 delta 不会改变 argmax。只有 margin 小于约 `0.257` 的负 delta 点才可能翻转。实际 flip 为 `0.1199%`，远低于每场景 `5%` budget，所以当前不是 top-k budget 截断了大量有效 candidate。

直接放大 epsilon 的确会制造更多 flip，但不会告诉模型正确候选是谁，因而更可能同时放大 wrong-to-different-wrong 和 rare-class harm。必须先做 top1-suppression oracle，再决定幅度是否值得调整。

### 6.7 checkpoint selection 与 mIoU-N 不一致

当前 epoch score 以整数 `net_correct` 为主：

```text
score = wrong_to_right - right_to_wrong
score -= 10 * max(0, base_fp_delta)
```

问题包括：

- 点数目标由 floor、wall、object 等大类主导，不等于 45 类 macro Novel IoU；
- `base_fp_delta` 是 0-1 比例，乘 10 后与百级整数 net_correct 不同量纲，在 hard safety gate 内几乎不影响 epoch 排序；
- 同一 holdout 连续选择 10 次 epoch，`0.9335` 是 model-selection 后的乐观估计；
- 单次 80/20 split 不是原计划的五折 cross-fitting。

全验证中 87.1% 的净 TP 增量来自 Base，正是目标错位的直接结果。

### 6.8 PS/AI 不是被动滤波器，而是非线性状态转换

PS 是 mask/prototype 选择，AI 又根据被保留 seed 和场景 prototype 传播。少量点变化可能改变：

```text
class mask composition
  -> scene prototype
  -> high-confidence infilling eligibility
  -> region-level propagation
  -> rare-class precision/recall
```

因此“pre-PS 略正”不能推出“AI 后仍正”。当前 AI 后 accuracy 上升而 macro IoU 下降，说明 AI 把收益集中到大类，同时伤害少数类。只优化点数净收益与最终 mIoU-N 的目标不一致。

### 6.9 审计实现中的两个报告问题

1. `_evaluate_records()` 的 `known_accuracy_raw` 实际化简为 `1 - right_to_wrong / known`，既不是 raw accuracy，也不是 adapter accuracy。该字段不参与当前 checkpoint selection，但必须修正，避免误读 `0.9994`。
2. 旧 D2 的 AI 诊断使用 Novel GT eligibility mask，是 oracle Base-protected 上界，不是 unlabeled deployment。即使这个偏有利的上界仍产生 `-0.0035 pp` macro Novel IoU，也足以支持旧 D2 no-go；不能把该旧 D2 AI 数值冒充 candidate-transfer v3 的生产推理质量。

## 7. 对替代解释的审查

| 替代解释 | 证据 | 判断 |
|---|---|---|
| 任务没有真正运行或 GPU 空载 | 两个 status 均为 0，checkpoint、日志、312-scene JSON 完整，GPU 4 写入报告 | 排除 |
| PTv3/VLM 大规模索引错位 | 既有 D0 permutation-equivariance 检查通过；D2 强制点数检查和显式坐标 kNN | 不是当前主因，但仍缺正式 voxel-to-point map 证明 |
| PTv3 几何本身无信息 | raw PTv3 edge AUC `0.8418`，shuffle 会摧毁增益 | 排除 |
| Adapter 没训练够 | edge/alignment 已明显收敛，point loss 反而上升；full AUC 低于 raw PTv3 | 不支持继续加 epoch |
| rank=8 太小 | raw feature 已优于 learned scorer，决策缺候选类而非缺矩阵容量 | 不支持加 rank |
| epsilon/flip budget 太保守 | flip 仅 `0.1199%`，budget 未饱和；增大幅度不解决 candidate identity | D2.5 已完成；禁止直接调大 |
| PS 单独抹掉增益 | PS 基本保留 pre-PS 微增益 | 不是主因 |
| AI 抹掉增益 | AI 后 macro IoU 由正转负，类级波动显著 | 是下游重要瓶颈，但 pre-PS 本身也远未达标 |
| 单 seed 波动解释全部结果 | candidate-transfer teacher 增益为 `+0.4847 pp`，final Novel/HM 也为正，但 final Base `-0.25 pp` 且只有一个 seed | 方向有价值，强结论仍需复验 |

## 8. 当前结果真正说明了什么

### 8.1 已被证据支持

1. Base-pretrained PTv3 的局部 feature affinity 对 GT 同类 edge 有较强判别力。
2. 一个极小、受限的 Adapter 可以在几乎不伤害 Base 的前提下产生正的点数净收益。
3. 正常 D2 输出对 PTv3 point identity 存在因果依赖。
4. GFS-VL 的 PS/AI 会对极小 mask 变化产生类级非线性放大。

### 8.2 尚未被证据支持

1. PTv3 与 VLM Novel prototype 的对齐直接改善了全场景 Novel 决策。
2. VLM projected point feature 在 D2 推理中提供了有效跨模态信息。
3. D2 对 macro mIoU-N 有方法级、可迁移的改善。
4. 当前伪标签微增益能在最终 PTv3 中留存。
5. 增加容量、幅度或训练时间能够解决当前问题。

### 8.3 科研判断

在 D2.5 audit 之前，最后一个值得验证的研究假设被改写为：

> PTv3 不负责直接判断 45 个 Novel 类的语义 identity，而负责提出稳定的局部 region/affinity；VLM 负责从原始 logits、邻域预测和 region 聚合中决定候选类；Adapter 只在 raw top-1 与 VLM-derived candidate 之间做有界、可审计的分数转移。

这比“让 PTv3 prototype 直接决定 Novel 类”更符合两个模型各自真正掌握的知识。

该假设已通过 D2.5 oracle 做过上限验证，但可实现的 region candidate 仍未过门槛；因此不再把它视为当前路线的放行依据。

## 9. D2.5 无训练 oracle decomposition（已完成）

### 9.1 目标

D2.5 用一次 312-scene 只读审计把上限分解为：

```text
edge estimation ceiling
  x candidate-class availability
  x logit-update operator reachability
  x PS retention
  x AI retention
```

若其中任何一项的 oracle 上限已经低于门槛，应停止对应方向，而不是继续训练。

### 9.2 Oracle O1：当前 top-1 suppression 的可达上限

对每个 raw-wrong Novel GT 点统计：

- 真类在 original VLM top-2 / top-3 / top-5 中的覆盖率；
- 真类为 runner-up 的比例；
- top1-top2 margin 分布；
- 在 `|delta| <= 0.257` 下可翻转比例；
- 可翻转点中 runner-up 为真类、Base 类、错误 Novel 类的比例。

然后比较三种 edge source，但保持当前 update operator 不变：

| 版本 | edge source | 目的 |
|---|---|---|
| O1-a | raw PTv3 cosine | 测量无需训练的几何上限 |
| O1-b | learned D2 edge | 测量当前 scorer 的真实贡献 |
| O1-c | GT same-class edge | 隔离 edge estimation 误差，测量 top1-only 算子天花板 |

若 O1-c 的 pre-PS mIoU-N 仍达不到 `+0.30 pp`，则当前 top1-only suppression 结构应永久停止，不再调 edge scorer。

### 9.3 Oracle O2：候选类来源分解

固定同一套 edge/region，依次测试：

1. original VLM runner-up；
2. 空间邻域 raw top-1 加权投票；
3. PTv3 region 内 mean logits；
4. PTv3 region 内 mean log-probability；
5. PTv3 region 内 trimmed mean 或 confidence-weighted logits；
6. GT region 内 VLM aggregate logits，作为 region quality 的上界；
7. oracle true class candidate，仅用于确认 logit transfer 算子本身是否足够。

候选类必须来自 VLM logits 或 VLM semantics。PTv3 只决定 region/edge，不输出 K-way Novel class head。

### 9.4 Oracle O3：region quality 分解

至少比较：

- raw PTv3 cosine mutual-kNN connected components；
- learned D2 edge connected components；
- GT same-class connected components；
- 可选的 PTv3 多层 feature affinity，但不训练新头。

每种 region 报告：

```text
region purity
boundary precision / recall / F1
over-segmentation ratio
under-segmentation ratio
Base-Novel leakage
Novel-Novel merge rate
region candidate accuracy
```

### 9.5 必须增加条件 edge 指标

总体 AUC 不再作为主判断。分别报告：

1. 所有 known edge；
2. center raw VLM 错误的 edge；
3. raw top-1 不同的 boundary edge；
4. raw top-1 相同但 GT 不同的 hidden-boundary edge；
5. Base-Novel GT boundary；
6. Novel-Novel GT boundary；
7. low-margin raw points；
8. homogeneous wrong regions 内部 edge。

第 4 和第 8 项最能检验当前 D2 的结构性矛盾。

### 9.6 Oracle O4：PS/AI 增益留存

每个 oracle candidate 都必须依次跑：

```text
pre-PS -> original PS -> original AI
```

同时保存每场景、每类别 confusion matrix，使以下量可以配对 bootstrap：

- mIoU-B/N/A/HM 的 scene-bootstrap 置信区间；
- 每类别 IoU delta；
- 大类点数收益与 macro IoU 的偏离；
- PS retain ratio；
- AI retain ratio；
- AI sign reversal rate。

### 9.7 D2.5 312-scene full audit 实际结果

D2.5 smoke 和 312 个验证场景的 frozen PTv3/VLM oracle audit 均已完成，退出码为 `0`。它没有训练新 Adapter，也没有把 oracle candidate 当作部署结果；所有 PS/AI 分支仍调用原始 VLM feature、原始 support prototype 和原有逻辑。

全点指标如下：

| Variant | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Raw VLM | 47.4694 | 23.7596 | 28.7511 | 31.6684 |
| D2 learned | 47.4943 | 23.7694 | 28.7641 | 31.6826 |
| PTv3 edge + top1 | 47.4794 | 23.7665 | 28.7587 | 31.6767 |
| GT edge + top1 | 47.5239 | 23.7972 | 28.7923 | 31.7139 |
| PTv3 region forced | 47.5425 | 23.8426 | 28.8321 | 31.7584 |
| GT region forced | 47.6395 | 23.9055 | 28.9022 | 31.8358 |
| GT candidate forced | 80.6803 | 56.4033 | 61.5143 | 66.3921 |

关键分解证据：

- raw-wrong Novel 点共 `2,779,887` 个；VLM top-2 对真类的覆盖率为 `40.77%`，但 neighbor mode、PTv3 region 和 GT region candidate 的真类覆盖率分别只有 `1.68%`、`1.55%` 和 `1.63%`。
- raw PTv3 cosine edge AUC 为 `0.8418`，learned D2 edge AUC 为 `0.7688`；GT edge 为 `1.0`。因此 learned scorer 不是当前瓶颈的修复方向。
- coordinate kNN 的 GT 同类邻边比例为 `97.93%`，但 GT region forced 仍只有 `+0.1459 pp` Novel；区域纯度高不等于 VLM region aggregation 能恢复正确 semantic identity。
- GT candidate forced 的 `+32.6437 pp` Novel 只是“候选类完全正确”上界，证明主要缺口在 candidate identity，而不是几何 affinity 或零和 logit transfer 本身。

在原始 PS/AI 链上的 Novel stage 指标如下。这里的 stage metric 使用 Novel GT eligibility mask 统计，AI 数值是诊断性上界，不是无标签部署质量：

| Variant | pre-PS mIoU-N | post-PS mIoU-N | post-AI mIoU-N |
|---|---:|---:|---:|
| Raw VLM | 31.4974 | 31.3516 | 38.6248 |
| D2 learned | 31.5078 | 31.3612 | 38.6214 |
| GT edge + top1 | 31.5328 | 31.3864 | 38.6372 |
| PTv3 region forced | 31.5535 | 31.4070 | 38.4820 |
| GT region forced | 31.6045 | 31.4580 | 38.7580 |
| GT candidate forced | 62.5686 | 62.1484 | 61.9152 |

GT region 的 pre-PS 增益在该诊断口径下约 `+0.1071 pp`，post-AI 约 `+0.1332 pp`，仍低于放行条件；AI 对 PTv3 region 分支还出现明显的负向传播，说明不能用当前 AI 自动“保住”区域候选带来的局部收益。

结论：旧 D2.5 oracle 落入“GT region + VLM aggregate 仍未通过”的停止情形。它说明继续训练 rank-8 top-1 Adapter 不会解决候选类缺失；因此才转向一次严格门控的 VLM-derived candidate transfer。该 candidate-transfer v3 已完成并取得正向结果，但 final Base-safe 门槛仍未通过。

### 9.8 Candidate-transfer v3 312-scene audit 实际结果

candidate-transfer v3 已按上面的放行逻辑完成。它保留原始 VLM logits，把 VLM top-2 runner-up 作为候选 identity；PTv3 只产生 geometry reliability，VLM Novel prototype 只负责 semantic gate，最终执行 bounded zero-sum residual。它没有把 PTv3 变成独立的 45-way Novel 分类器，也没有让 raw Base prediction 转成 Novel。

冻结 teacher 的全点结果为：

| Variant | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Raw VLM | 47.4425 | 23.8542 | 28.8202 | 31.7463 |
| Candidate-transfer | 47.4425 | 24.3389 | 29.2028 | 32.1727 |
| Delta | 0.0000 | **+0.4847** | **+0.3826** | **+0.4264** |

同一套原始 PS/AI 链上的 Novel 增益为：

| 阶段 | 相对 Raw VLM 的 mIoU-N 增益 |
|---|---:|
| pre-PS | +0.6673 pp |
| post-PS | +0.8192 pp |
| post-AI | +0.6112 pp |

AI 后仍保留正增益，这是与旧 D2 top-1 suppression 的关键区别。candidate-transfer 的 frozen-teacher 统计还显示 benefit/harm=`1.2533`、Base prediction changes=`0`。但 PTv3 shuffle 和 coordinate shuffle 对照仍分别保留约 `+0.1066 pp` 和 `+0.1398 pp` 的 Novel 增益，因此主效应虽明显大于对照，尚不能把全部增益归因于点级 PTv3 几何。

Prototype alignment 的 support 诊断为 diagonal cosine=`0.971292`、off-diagonal mean=`0.802494`、margin=`0.168798`。这说明共享空间在 support 上形成了同类优先结构；它是必要的 representation evidence，但不是独立的 deployment-causality 证据。candidate-transfer 的新增可训练参数为 `0`，加载的 rank-8 Adapter 参数量为 `5,704`；final PTv3 阶段只训练原始 PTv3 学生。

### 9.9 Final PTv3 结果与 teacher-student 落差

最终 20-epoch PTv3 测试日志给出：

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| 已有 baseline | 67.49 | 31.26 | 38.89 | 42.73 |
| Candidate-transfer student | 67.24 | 31.79 | 39.25 | 43.17 |
| Delta | **-0.25** | **+0.53** | **+0.36** | **+0.44** |

这个结果同时支持两件事：第一，candidate-transfer 的方向没有在 PS、AI 或学生训练中消失，Novel/HM 的增益可以传递到最终 PTv3；第二，teacher 级别的 Base 不变不等于 student 级别的 Base 不变。当前 Base 下降最可能来自 adapted mask 对 PS/AI 的输入分布改变，以及这些改变在 PTv3 训练中扩散到 Base-Novel 边界和原本不应被当作负样本的 `-1`/unknown 区域；这需要用 stage-wise Base confusion、AI 填充来源和 per-class transition 直接验证，不能仅凭最终四个标量断言。

## 10. Candidate-transfer 实现与下一版约束

### 10.1 已实现数据流

```text
frozen PTv3 point feature + coordinates
  -> class-agnostic local affinity / compact regions

original frozen VLM logits
  -> top-2 runner-up candidate
  -> VLM point/prototype semantic gate

raw Novel top-1 + VLM-derived candidate + Base veto
  -> bounded zero-sum logit transfer
  -> adapted mask
  -> original PS
  -> original AI
```

### 10.2 有界零和转移

当 `candidate != raw_top1` 且 geometry reliability、uncertainty 和 VLM semantic gate 同时通过时：

```text
beta = epsilon * reliability * uncertainty
beta = clamp(beta, 0, beta_max)

adapted_logit[raw_top1] -= beta
adapted_logit[candidate] += beta
```

其余类保持原始 logits。与 D2 相比，这一算子：

- 明确指定 VLM-derived candidate；
- 不重新训练独立 Novel 分类器；
- 不允许 PTv3 产生类 identity；
- 正负分数守恒，便于审计；
- 可直接报告每一类分数从哪里转到哪里。

### 10.3 Base veto

- 可靠 Base GT 或 Base-pretrained PTv3 head 可以阻止明显 Base -> Novel 转移；
- `-1` 区域只用于 teacher consistency 或 abstention，不作为 hard background negative；
- Base veto 必须单独报告 coverage、precision 和误拒绝 Novel 的比例；
- 不允许用 oracle GT veto 作为最终部署结果，只能作为上界。

### 10.4 训练策略

下一版 Base-safe candidate-transfer 应优先 **不增加模型容量，只学习或校准 1-2 个标量**。若独立 audit 证明 learned edge 必要，再保留 rank-8 scorer，并采用：

- scene-level 5-fold cross-fitting；
- reliability calibration、epoch selection、最终 audit 三者数据互斥；
- checkpoint objective 直接使用 macro mIoU-N 或 class-balanced correction utility；
- Base 安全作为同量纲 hard constraint；
- raw PTv3 cosine 作为 residual/skip signal，不能被 learned projection 完全覆盖。

## 11. Go/No-Go 门槛

### 11.1 D2 当前门槛复核

| 门槛 | 要求 | D2 run3 | 判定 |
|---|---:|---:|---|
| pre-PS mIoU-N gain | >= +0.30 pp | +0.0104 pp | **Fail** |
| post-AI Novel IoU gain | >= +0.20 pp | -0.0035 pp | **Fail** |
| mIoU-B change | >= -0.10 pp | +0.0249 pp | Pass |
| Base -> Novel FP increase | <= +0.10 pp | -0.0031 pp | Pass |
| benefit / harm | >= 1.20 | 1.7468 | Pass |
| NB-Mix known-anchor net | >= 0 | +1,336 | Pass |
| PTv3 shuffle removes gain | >= 50% | 增益反转为 -0.0186 pp | Pass，但 scene mean 保留 71% |

两个旧 D2 主效应门槛均失败，因此旧 D2 总体判定是 no-go；该判断不适用于后续 candidate-transfer v3。

### 11.2 D2.5 放行门槛

只有同时满足以下条件，才运行 final PTv3：

```text
pre-PS mIoU-N gain                 >= +0.30 pp
post-PS mIoU-N gain                >= +0.25 pp
post-AI Novel IoU gain             >= +0.20 pp
full-point mIoU-B change           >= -0.10 pp
Base -> Novel FP increase          <= +0.10 pp
benefit / harm                     >= 1.20
class-balanced benefit / harm      >= 1.10
NB-Mix known-anchor net            >= 0
PTv3 shuffle removes gain          >= 50%
coordinate-shuffle control         <= normal D2.5 on primary Novel metric
five-fold direction consistency    >= 4 / 5 folds
```

最终 PTv3 还应满足：

```text
mIoU-N >= locked baseline + 0.30 pp
HM     >= locked baseline + 0.20 pp
mIoU-B >= locked baseline - 0.10 pp
```

### 11.3 Candidate-transfer v3 门槛复核

| 门槛 | 要求 | candidate-transfer v3 | 判定 |
|---|---:|---:|---|
| frozen-teacher pre-PS mIoU-N gain | >= +0.30 pp | +0.6673 pp | Pass |
| frozen-teacher post-PS mIoU-N gain | >= +0.25 pp | +0.8192 pp | Pass |
| frozen-teacher post-AI mIoU-N gain | >= +0.20 pp | +0.6112 pp | Pass |
| frozen-teacher mIoU-B change | >= -0.10 pp | 0.0000 pp | Pass |
| frozen-teacher benefit / harm | >= 1.20 | 1.2533 | Pass |
| final mIoU-N gain | >= +0.30 pp | +0.53 pp | Pass |
| final HM gain | >= +0.20 pp | +0.44 pp | Pass |
| final mIoU-B change | >= -0.10 pp | **-0.25 pp** | **Fail** |
| PTv3 shuffle / coordinate negative controls | should be near zero | +0.1066 / +0.1398 pp | Caution |

因此 candidate-transfer v3 不是 no-go；它通过了“是否有 Novel 方向性效应”的验证，但没有通过“最终学生 Base 无明显下降”的安全门槛。下一轮不应继续扩大 rank、beta 或 flip budget，而应优先定位和抑制 student-stage Base harm。

## 12. 决策树与停止条件

### 情形 A：GT edge + current suppression 仍失败

结论：不是 edge estimator 不够好，而是 top1-only update operator 上限不足。永久停止 D2 suppression，不再调 rank、epsilon、epoch。

### 情形 B：GT region + VLM aggregate 通过，但 PTv3 region 失败

结论：候选生成路径正确，region quality 是瓶颈。只研究 PTv3 layer、mutual-kNN 和 boundary threshold，不增加语义分类自由度。

### 情形 C：PTv3 region + VLM aggregate pre-PS 通过，但 AI 后失败

结论：Adapter 与当前 GFS-VL AI 不兼容。由于本项目约束要求保留原 AI，不应通过改写 AI 来掩盖结果，应判定该 Adapter 对完整 GFS-VL 链 no-go。

### 情形 D：GT region + VLM aggregate 仍失败

本次旧 D2.5 oracle 已落入该情形：GT region forced 仅比 Raw 高 `+0.1459 pp` Novel，低于 `+0.30 pp` pre-PS 门槛；在当前 VLM logits 和 support 条件下，region consensus 本身没有足够语义上限。它否定的是 region-aggregate candidate 路线，不是否定已经完成的 VLM top-2 candidate-transfer。

### 情形 E：可实现 PTv3 region 版本通过全部门槛

结论：candidate-transfer v3 已通过 frozen-teacher 和 Novel/HM final gates，但 final mIoU-B 下降超过安全阈值，因此只允许做一次 Base-safe 修正和复验；不做大规模超参数搜索。

## 13. 实施顺序

### P0：先修审计，不训练（已完成）

1. 修正 `known_accuracy_raw`；
2. 保存 per-scene confusion matrix；
3. 增加 true-class rank、margin 和 candidate coverage；
4. 增加条件 edge metrics；
5. 增加 candidate flip 与 selected flip 的分别统计；
6. 增加 5 个 coordinate-shuffle negative-control seeds；
7. 明确所有指标单位是 fraction 还是 pp。

### P1：运行 D2.5 oracle audit（已完成）

已读取 frozen PTv3/VLM feature，复用同一 forward cache，完成 O1-O4；该阶段没有训练 Adapter，也没有生成 final pseudo-label 文件。

### P2：根据决策树选择是否实现 region transfer（已完成）

GT region + VLM aggregation 未达到门槛，因此没有实现 region-aggregate candidate。改为实现 VLM top-2 candidate + PTv3 reliability + VLM prototype gate 的 candidate-transfer，并保持原始 PS/AI。

### P3：smoke test（已完成）

至少验证：

```text
GPU 仅为物理 4-7
PTv3/VLM 冻结
point count / offsets / coordinates 一致
zero reliability 时 adapted logits == original logits
candidate == raw 时严格零修改
每点 logit sum 在 transfer 前后保持不变
flip cap 生效
-1 不进入 hard negative
PS/AI 仍使用 original VLM feature/prototype
```

### P4：312-scene audit（已完成）

smoke 全通过后完成了 candidate-transfer v3 的完整 312-scene 审计；frozen-teacher Novel 增益和 PS/AI 留存均通过，shuffle 对照提示因果归因仍需加强。

### P5：final PTv3（已完成）

在 candidate-transfer v3 通过 frozen-teacher 放行门槛后，使用原始 GFS-VL 训练循环完成 20 epochs final PTv3，测试退出码为 `0`。结果为 mIoU-B/N/A/HM=`67.24/31.79/39.25/43.17`；由于 mIoU-B 比 baseline 低 `0.25 pp`，下一步只研究 Base-safe 修正，不重新训练 baseline。

## 14. 运行命令与等待约束

### 14.1 已完成 D2 run3 的等价命令

```bash
cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp

CUDA_VISIBLE_DEVICES=4 \
/duqifei/duqifei/.conda/envs/pointcept/bin/python tools/train.py \
  --config-file configs/scannet200/novel_class_adapter_d2_k5_regis1.py \
  --num-gpus 1 \
  --options \
  save_path=exp/scannet200/codex_adapter_d2_fullfit_k5_regis1_gpu4_20260728_run3 \
  adapter_train_epochs=10 \
  adapter_edge_nbmix_batches=10 \
  adapter_nbmix_smoke_batches=10 \
  adapter_resume=False \
  num_worker=2
```

```bash
cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp

CUDA_VISIBLE_DEVICES=4 \
/duqifei/duqifei/.conda/envs/pointcept/bin/python tools/train.py \
  --config-file configs/scannet200/novel_class_adapter_d2_audit_k5_regis1.py \
  --num-gpus 1 \
  --options \
  save_path=exp/scannet200/codex_adapter_d2_audit_full_k5_regis1_gpu4_20260729_run3 \
  adapter_checkpoint=exp/scannet200/codex_adapter_d2_fullfit_k5_regis1_gpu4_20260728_run3/novel_class_adapter_d2_last.pth \
  adapter_resume=True \
  d0_val_max_scenes=0 \
  d0_nbmix_batches=10 \
  num_worker=4
```

### 14.2 Candidate-transfer final PTv3 实际命令

训练和测试使用物理 GPU `4,5,6,7`，并显式使用 `--num-gpus 4`：

```bash
cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp

CUDA_VISIBLE_DEVICES=4,5,6,7 \
/duqifei/duqifei/.conda/envs/pointcept/bin/python tools/train_candidate_transfer_final.py \
  --config-file configs/scannet200/novel_class_adapter_candidate_transfer_final_k5_regis1.py \
  --num-gpus 4 \
  --options \
  save_path=exp/scannet200/codex_candidate_transfer_final_k5_regis1_gpu4567_20260729_run1 \
  adapter_checkpoint=exp/scannet200/codex_adapter_d2_fullfit_k5_regis1_gpu4_20260728_run3/novel_class_adapter_d2_last.pth \
  adapter_resume=True \
  adapter_only=False \
  num_worker=4 \
  epoch=20 \
  eval_epoch=20
```

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 \
/duqifei/duqifei/.conda/envs/pointcept/bin/python -u tools/test.py \
  --config-file configs/scannet200/novel_class_adapter_candidate_transfer_final_k5_regis1.py \
  --num-gpus 4 \
  --options \
  save_path=exp/scannet200/codex_candidate_transfer_final_k5_regis1_gpu4567_20260729_run1/final_test \
  weight=exp/scannet200/codex_candidate_transfer_final_k5_regis1_gpu4567_20260729_run1/model/regis1_model_last.pth \
  batch_size_val=4 \
  batch_size_test=4 \
  num_worker=4
```

### 14.3 后续长实验等待（四卡安全版）

启动后必须先确认完整命令行、匹配实验 PID、日志正在增长，以及物理 GPU 4、5、6、7 至少有一张出现显存或利用率；模型加载期间四张卡暂时 idle 也不能提前退出等待器。确认启动后，在 Codex 前台只运行以下等待器，直到它自行退出：

```powershell
python D:\AI\A800\wait_remote_experiment.py `
  --host a800 `
  --tag codex_candidate_transfer_final_k5_regis1_gpu4567_20260729_run1 `
  --repo /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp `
  --log-dir /duqifei/duqifei/fewshot/logs/adapter_candidate_transfer_final_20260729 `
  --gpu-ids 4,5,6,7 `
  --interval 60 `
  --require-seen-gpu-active `
  --require-seen-all-gpu-active `
  --startup-grace-seconds 300 `
  --strict-completion
```

等待脚本运行期间不执行其他命令，只在 `wait_remote_experiment.py` 自身退出后接管。轮询间隔固定为 `60` 秒，不使用小时级 `3600` 秒轮询。匹配的远端训练/测试进程是权威阻塞条件：即使某次采样 GPU 4-7 暂时全 idle，只要进程仍存在就继续等待。等待器还会逐卡累计 GPU 4、5、6、7 的活动证据；任务完成时若有任意一张卡从未超过显存/利用率阈值，则以非零状态拒绝接受，避免“只启动了单卡或任务未真正占用 GPU”被误判为成功。若启动后 300 秒仍没有匹配进程、done 文件或 GPU 负载，则报告启动失败并返回非零。禁止使用 GPU 0-3，禁止终止其他用户进程。

## 15. 产物路径

### 15.1 D2 fullfit run3

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
  codex_adapter_d2_fullfit_k5_regis1_gpu4_20260728_run3/
    novel_class_adapter_d2_last.pth
    novel_class_adapter_d2_diagnostics.json
    novel_class_adapter_d2_support_manifest.json
    adapter_d2_smoke_report.json
    train.log
```

### 15.2 D2 312-scene audit run3

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
  codex_adapter_d2_audit_full_k5_regis1_gpu4_20260729_run3/
    adapter_d2_causal_audit.json
    novel_class_adapter_d2_diagnostics.json
    novel_class_adapter_d2_support_manifest.json
    train.log
```

### 15.3 D2.5 312-scene oracle audit

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
  codex_adapter_d25_oracle_full_k5_regis1_gpu4_20260729_run1/
    adapter_d25_oracle_audit.json
```

### 15.4 launcher 日志

```text
/duqifei/duqifei/fewshot/logs/adapter_d2_20260728/
  codex_adapter_d2_fullfit_k5_regis1_gpu4_20260728_run3.train.out
  summary_codex_adapter_d2_fullfit_k5_regis1_gpu4_20260728_run3.txt
  done_codex_adapter_d2_fullfit_k5_regis1_gpu4_20260728_run3.status
  codex_adapter_d2_audit_full_k5_regis1_gpu4_20260729_run3.train.out
  summary_codex_adapter_d2_audit_full_k5_regis1_gpu4_20260729_run3.txt
  done_codex_adapter_d2_audit_full_k5_regis1_gpu4_20260729_run3.status
```

```text
/duqifei/duqifei/fewshot/logs/adapter_d25_20260729/
  codex_adapter_d25_oracle_full_k5_regis1_gpu4_20260729_run1.train.out
  summary_codex_adapter_d25_oracle_full_k5_regis1_gpu4_20260729_run1.txt
  done_codex_adapter_d25_oracle_full_k5_regis1_gpu4_20260729_run1.status
```

### 15.5 Candidate-transfer final PTv3

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
  codex_candidate_transfer_final_k5_regis1_gpu4567_20260729_run1/
    model/regis1_model_last.pth
    train.log
    novel_class_adapter_d2_diagnostics.json
    novel_class_adapter_d2_support_manifest.json
    final_test/test.log
```

```text
/duqifei/duqifei/fewshot/logs/adapter_candidate_transfer_final_20260729/
  codex_candidate_transfer_final_k5_regis1_gpu4567_20260729_run1.train.out
  codex_candidate_transfer_final_k5_regis1_gpu4567_20260729_run1.test.out
  codex_candidate_transfer_final_k5_regis1_gpu4567_20260729_run1.train.cmd
  codex_candidate_transfer_final_k5_regis1_gpu4567_20260729_run1.test.cmd
  summary_codex_candidate_transfer_final_k5_regis1_gpu4567_20260729_run1.txt
  done_codex_candidate_transfer_final_k5_regis1_gpu4567_20260729_run1.status
```

Final test evidence is in `final_test/test.log`: `Eval result: Final mIoU: 0.3925, BASE: 0.6724, NOVEL: 0.3179, hm_mIoU: 0.4317`.

## 16. Claim-Evidence Map

| Claim | 关键证据 | 状态 |
|---|---|---|
| D2 运行成功且输出不等于 Raw | status=0，flip `0.1199%`，checkpoint 未 fallback | Supported |
| D2 对 macro Novel 的增益有方法意义 | mIoU-N `+0.0098 pp`，post-AI `-0.0035 pp` | Not supported |
| PTv3 局部几何含有可用信息 | raw PTv3 edge AUC `0.8418`，PTv3 shuffle 使增益反转 | Supported |
| learned edge 优于 raw PTv3 affinity | `0.7688 < 0.8418` on full validation | Refuted |
| VLM projected feature/prototype 直接驱动 D2 | VLM shuffle 几乎不变，projected VLM/prototype 不在 edge features | Refuted for current implementation |
| support prototype 在投影空间对齐 | diagonal `0.9713`，margin `0.1688` | Supported on training support only |
| prototype alignment 导致 Novel IoU 增益 | 无直接 inference path 或独立干预支持 | Not supported |
| 当前失败源于 flip budget 太小 | 实际 flip `0.1199%` 远低于 5% budget | Not supported |
| AI 能自动保留 Adapter 增益 | macro Novel IoU 在 AI 后由正转负 | Refuted for D2 run3 |
| region-level VLM consensus 足以解决当前问题 | GT region forced 仅 `+0.1459 pp` Novel，低于放行门槛 | Refuted by D2.5 oracle |
| candidate identity 是主瓶颈 | GT candidate forced 达到 `56.4033` mIoU-N，而 PTv3/GT region candidate 真类覆盖率仅 `1.55%/1.63%` | Supported as diagnosis; oracle only |
| VLM-derived top-2 candidate transfer 有 frozen-teacher 增益 | mIoU-N `+0.4847 pp`，post-AI `+0.6112 pp`，Base 不变 | Supported on one 312-scene audit |
| candidate-transfer 的增益完全来自 PTv3 几何 | PTv3/coordinate shuffle 仍有 `+0.1066/+0.1398 pp` Novel 增益 | Not established; controls require repeats |
| 增益能传递到最终 PTv3 | final mIoU-N `31.26 -> 31.79`，HM `42.73 -> 43.17` | Supported for this run |
| 最终学生满足 Base-safe 无损要求 | final mIoU-B `67.49 -> 67.24` | Refuted; safety gate failed |
| 四卡任务真实运行且空载为正常结束 | commands use `CUDA_VISIBLE_DEVICES=4,5,6,7`; status/test rc `0`; all four GPUs observed active | Supported |

## 17. 最终科研判断

当前最可信的科研结论是：**把 PTv3 作为“候选类生成器”是错误的，把它作为“候选 transfer 的可靠性估计器”是有潜力的。** VLM top-2 提供语义 identity、VLM Novel prototype 提供语义 gate、PTv3 提供局部几何可靠性、zero-sum residual 限制改动幅度，这个组合首次在原始 PS/AI 链和最终 PTv3 上都产生了正向 Novel/HM 结果。

但这还不是无条件成功，原因有三：

1. teacher 阶段 Base 不变，而 student 阶段 Base `-0.25 pp`，说明“直接 Base veto”没有覆盖 pseudo-label 传播和学生训练的二阶风险；
2. shuffle controls 仍有小幅正增益，主效应的几何因果归因尚未干净；
3. 当前只有一个 5-shot/regis1/seed 的最终 run，没有 scene-bootstrap 置信区间和独立 Base-safe 复验。

所以，该方法值得继续研究，但下一步的目标不是“让 Novel 更高”，而是验证 **Base harm 是否来自 AI/unknown propagation，能否在不牺牲 `+0.3 pp` 以上 Novel 的前提下消除**。如果 Base-safe 修正做不到，应该把该方法定位为 trade-off adapter，而不是 generalized few-shot segmentation 的可靠改进。

## 18. 下一步行动（当前推荐）

1. **先做一次 Base-harm audit，不改模型**：逐点保存 raw/adapted/PS/AI 标签，统计 Base GT 的 `right->wrong`、`Base->Novel`、`Base->unknown`、`unknown->Novel`，并按 scene、class、边界距离和 raw confidence 分层。
2. **定位 AI 传播**：对同一 candidate-transfer logits 跑 `pre-PS -> PS -> production AI`，增加 AI 新填充点的来源类别、距离、VLM confidence 和是否位于 Base GT 区域的统计；不把 `-1` 默认当背景负样本。
3. **只尝试一个 Base-safe 修正**：在 candidate-transfer gate 之外增加可靠 Base anchor/边界 veto，或对进入学生训练的 Novel pseudo-label 施加 Base-region abstention；保持原始 PS/AI 逻辑和 zero-sum residual，不直接调大 beta/flip budget。
4. **先 smoke，再四卡复验**：使用 `CUDA_VISIBLE_DEVICES=4,5,6,7`、`--num-gpus 4`，确认四个 rank 各自拿到 scene shard；等待器使用 `--gpu-ids 4,5,6,7 --interval 60 --require-seen-gpu-active --require-seen-all-gpu-active --strict-completion`。
5. **复验必须与当前 run 可配对**：固定同一 checkpoint、split、support seed 和 dataloader seed，至少做 3 个独立随机 seed 或 scene-bootstrap CI；同时重复 5 个 PTv3 shuffle 和 5 个 coordinate-shuffle negative controls。
6. **放行条件**：Base-safe 版本必须保持 frozen-teacher post-AI Novel `>= +0.20 pp`，final mIoU-N `>= +0.30 pp`、HM `>= +0.20 pp`，且 final mIoU-B 变化 `>= -0.10 pp`；否则停止继续扩展该方向。
