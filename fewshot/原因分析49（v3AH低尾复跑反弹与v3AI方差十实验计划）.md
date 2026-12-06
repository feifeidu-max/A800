# 原因分析49（v3AH低尾复跑反弹与v3AI方差十实验计划）

生成时间：2026-05-20

本文承接：
- `原因分析48（v3AG-full5结果复盘与低尾稳定性下一步）.md`
- `原因分析47（v3AF纯v3J复跑确认与v3AG-full5正式计划）.md`

统一口径继续固定：
```text
官方 baseline 只使用论文原文 GFS-VL (ours)
ScanNet200 paper:  mIoU/Base/Novel/HM = 0.3923/0.6757/0.3167/0.4312
ScanNet++ paper:   mIoU/Base/Novel/HM = 0.3702/0.6005/0.2166/0.3182
batch size = 12
rcpl_similarity_chunk_size = 32768
OOM 不降 bs，不改 chunk
评价优先 HM，其次 Novel；允许 Base trade-off，但 HM 不能低于官方 baseline
```

## 1. 本轮实验结论

`v3AH / v3j_lowtail_repeat_20260520` 已完成，两个低尾 split 均一次 attempt 正常结束：
```text
ScanNet++ regis5:  GPU6, 2026-05-20 10:48:26 -> 11:47:47
ScanNet200 regis4: GPU7, 2026-05-20 10:48:26 -> 11:59:16
```

核心结论：
```text
v3AG 中两个最关键低尾点在 exact repeat 中全部反弹到 paper 以上。
这强烈说明 v3AG 的低尾更像运行方差/弱监督采样方差，而不是 v3J 机制在对应 split 上结构性失效。
下一步最重要的不是马上改方法，而是用十个 full5 repeat stage 系统估计 v3J 的均值、方差和低尾概率。
```

## 2. v3AH 结果表

### 2.1 ScanNet200 regis4

| run | mIoU | Base | Novel | HM | 相对 paper HM |
|---|---:|---:|---:|---:|---:|
| paper | 0.3923 | 0.6757 | 0.3167 | 0.4312 | 0.0000 |
| v3AG regis4 | 0.3867 | 0.6562 | 0.3148 | 0.4255 | -0.0057 |
| v3AH regis4 repeat | 0.4118 | 0.6842 | 0.3392 | 0.4535 | +0.0223 |
| repeat - original | +0.0251 | +0.0280 | +0.0244 | +0.0280 | +0.0280 |

ScanNet200 `regis4` 的低尾被完全推翻：repeat 后 Base/Novel/HM 全部明显超过 paper。

### 2.2 ScanNet++ regis5

| run | mIoU | Base | Novel | HM | 相对 paper HM |
|---|---:|---:|---:|---:|---:|
| paper | 0.3702 | 0.6005 | 0.2166 | 0.3182 | 0.0000 |
| v3AG regis5 | 0.3593 | 0.6037 | 0.1963 | 0.2963 | -0.0219 |
| v3AH regis5 repeat | 0.3878 | 0.6280 | 0.2277 | 0.3342 | +0.0160 |
| repeat - original | +0.0285 | +0.0243 | +0.0314 | +0.0379 | +0.0379 |

ScanNet++ `regis5` 的反弹更关键：它原本是 v3AG 中最弱的点，但 repeat 后 HM 高于 paper `+1.60pp`。

## 3. 对 full5 平均的影响

如果用 v3AH repeat 替换 v3AG 中对应低尾点，full5 平均会变成：

| 数据集 | v3AG full5 avg | 替换低尾 repeat 后 avg | 平均提升 |
|---|---|---|---|
| ScanNet200 | 0.3990/0.6720/0.3262/0.4391 | 0.4040/0.6776/0.3310/0.4447 | +0.0050/+0.0056/+0.0049/+0.0056 |
| ScanNet++ | 0.3787/0.6101/0.2245/0.3279 | 0.3844/0.6150/0.2307/0.3355 | +0.0057/+0.0049/+0.0063/+0.0076 |

这说明 v3AG 的平均收益被一次低尾显著压低。当前更稳的判断是：
```text
v3J 的真实期望收益可能高于 v3AG 单次 full5 avg；
但单次 full5 仍不足以估计稳定均值，需要 repeat 分布。
```

## 4. 训练统计对照

### 4.1 ScanNet200 regis4

| 指标 | v3AG | v3AH repeat | 差值 |
|---|---:|---:|---:|
| HM | 0.4255 | 0.4535 | +0.0280 |
| rcpl_candidate_size | 0.4148 | 0.4343 | +0.0195 |
| partial_to_hard_ratio | 0.0114 | 0.0097 | -0.0017 |
| added_partial_on_base_ignore | 0.0252 | 0.0232 | -0.0020 |
| base_reject_ratio | 0.2498 | 0.2500 | +0.0002 |
| candidate_confidence_mean | 0.2783 | 0.2661 | -0.0122 |
| candidate_margin_mean | 0.0434 | 0.0421 | -0.0013 |

ScanNet200 的关键点在于：指标大幅反弹，但候选统计没有同步变强，甚至 `partial_to_hard_ratio`、`candidate_confidence_mean` 还略低。它不像是机制触发条件突然变好，更像是弱监督训练在相同候选质量附近发生了优化路径差异。

### 4.2 ScanNet++ regis5

| 指标 | v3AG | v3AH repeat | 差值 |
|---|---:|---:|---:|
| HM | 0.2963 | 0.3342 | +0.0379 |
| rcpl_candidate_size | 1.0359 | 1.1610 | +0.1251 |
| partial_to_hard_ratio | 0.0196 | 0.0222 | +0.0026 |
| added_partial_on_base_ignore | 0.0241 | 0.0249 | +0.0008 |
| base_reject_ratio | 0.3161 | 0.3952 | +0.0791 |
| candidate_confidence_mean | 0.2540 | 0.2488 | -0.0052 |
| candidate_margin_mean | 0.0441 | 0.0447 | +0.0006 |

ScanNet++ 的反弹更有“候选覆盖和 base 防护变强”的影子：`rcpl_candidate_size` 和 `base_reject_ratio` 明显增加。但 confidence 并没有变高，说明这不是简单的“更高置信候选带来更好结果”，而是候选覆盖、base-conflict 防护、随机采样路径共同作用。

## 5. 类别级变化

ScanNet200 regis4 的主要提升类别：
```text
toilet: 0.5150 -> 0.6736, +0.1586
bathtub: 0.6017 -> 0.7571, +0.1554
paper towel dispenser: 0.2615 -> 0.4000, +0.1385
plant: 0.4115 -> 0.5462, +0.1347
shower curtain: 0.3589 -> 0.4831, +0.1242
```

ScanNet++ regis5 的主要提升类别：
```text
sink: 0.3004 -> 0.5478, +0.2474
ceiling lamp: 0.6193 -> 0.7825, +0.1632
blinds: 0.1356 -> 0.2480, +0.1124
window: 0.3769 -> 0.4726, +0.0957
shelf: 0.3933 -> 0.4765, +0.0832
```

类别级结论：
```text
低尾主要来自少数 novel/稀有/局部结构类别的 IoU 波动，而不是所有类别整体下沉。
这类类别的监督点少、候选质量不稳定，容易被随机增强、batch 顺序和 partial loss 路径放大。
```

## 6. 系统性原因判断

### 6.1 不是 v3J 结构性失败

如果 v3J 在 `regis4/regis5` 上结构性失败，exact repeat 不应在相同配置、相同 init、相同 bs/chunk 下大幅反弹。现在两个低尾都反弹，而且都过 paper，所以结构性失败假设被削弱。

更合理的判断是：
```text
v3J 平均有效，但单次训练存在显著低尾方差。
```

### 6.2 v3J 是保护机制，不是方差消除机制

v3J 的核心是 `singleton_block`：
```text
挡掉 base-conflict singleton；
保留大多数非 singleton partial candidate；
不主动扩大高质量 novel supervision；
不做 class quota、prototype fusion 或 teacher agreement。
```

因此它能抬高平均值，但不能保证每次训练都稳定压住低尾。尤其当收益来自少数稀有类时，单次训练结果会被这些类的采样和优化路径明显影响。

### 6.3 当前最大风险从“方法是否有效”转为“统计口径是否可靠”

到 `v3AH` 为止，问题已经变了：
```text
不再是 v3J 能不能超过 paper；
而是应该用什么统计口径汇报 v3J，才能避免被单次低尾或单次高点误导。
```

所以下一阶段必须做 repeat distribution，而不是继续堆新机制。

## 7. 当前主线判断

当前主线升级为：
```text
v3J base-singleton-guard 是论文主结果候选；
但最终表格应使用 full5 多次 repeat 的均值/标准差，而不是单次 v3AF 高点或单次 v3AG 均值。
```

暂时不建议马上启动 v3AI 之外的新机制实验。原因是：
```text
v3AH 已经证明低尾可由 exact repeat 反弹；
如果不先量化方差，任何新机制的 first 高点都可能再次误导判断；
十个 repeat stage 能直接给出更可靠的均值和低尾概率。
```

## 8. 十个实验规划：v3AI full5 variance repeat

新实验名：
```text
v3AI / v3j_full5_variance_repeat
```

目标：
```text
对 v3J full5 的 10 个 dataset-split 点全部做一次 exact repeat；
估计每个 split 的运行方差；
估计 full5 平均的更可信区间；
决定是否进入论文表格定稿，或是否需要轻量稳定化。
```

十个具体实验：

| 编号 | 数据集 | split | GPU 队列 | 目的 |
|---|---|---|---|---|
| v3AI-01 | ScanNet200 | regis1 | GPU0 | 检查贴 paper 的 regis1 是否稳定 |
| v3AI-02 | ScanNet200 | regis2 | GPU0 | 检查高点 regis2 是否可复现 |
| v3AI-03 | ScanNet200 | regis3 | GPU7 | 检查高点 regis3 是否可复现 |
| v3AI-04 | ScanNet200 | regis4 | GPU7 | 低尾 repeat 后再复核一次 |
| v3AI-05 | ScanNet200 | regis5 | GPU7 | 检查中高点 regis5 是否稳定 |
| v3AI-06 | ScanNet++ | regis1 | GPU5 | 检查正样本 regis1 是否稳定 |
| v3AI-07 | ScanNet++ | regis2 | GPU5 | 检查最高点 regis2 是否可复现 |
| v3AI-08 | ScanNet++ | regis3 | GPU6 | 检查贴 paper 的 regis3 是否低尾 |
| v3AI-09 | ScanNet++ | regis4 | GPU6 | 检查正样本 regis4 是否稳定 |
| v3AI-10 | ScanNet++ | regis5 | GPU6 | 低尾 repeat 后再复核一次 |

执行口径：
```text
配置：semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard
run tag：v3ai_full5_variance_repeat_20260520
bs=12
chunk=32768
epoch=20
eval_epoch=20
不启用 logging-only 诊断
不启用新机制
不降 bs，不改 chunk
```

判读规则：
```text
如果 v3AI full5 repeat 均值继续双数据集过 paper：v3J 进入论文主表定稿阶段。
如果均值过 paper 但 std 大：主表报告 mean/std，并增加低尾风险说明。
如果某些 split 多次低于 paper：只针对这些 split 做最小稳定化，不全局堆模块。
如果 v3AI 重复出现大幅掉线：回头审计随机种子、数据增强、loader 顺序和 checkpoint resume 路径。
```

## 9. 已准备挂起方式

启动脚本：
```text
/duqifei/duqifei/fewshot/scripts/run_v3ai_full5_variance_repeat_20260520.sh
```

计划挂起为四个队列：
```text
ScanNet200 regis1,regis2 -> GPU0
ScanNet200 regis3,regis4,regis5 -> GPU7
ScanNet++  regis1,regis2 -> GPU5
ScanNet++  regis3,regis4,regis5 -> GPU6
```

状态目录：
```text
/duqifei/duqifei/fewshot/exp_chains/cqg_v3_base_singleton_guard_v3ai_full5_variance_repeat_20260520_scannet200_gpu0
/duqifei/duqifei/fewshot/exp_chains/cqg_v3_base_singleton_guard_v3ai_full5_variance_repeat_20260520_scannet200_gpu7
/duqifei/duqifei/fewshot/exp_chains/cqg_v3_base_singleton_guard_v3ai_full5_variance_repeat_20260520_scannetpp_gpu5
/duqifei/duqifei/fewshot/exp_chains/cqg_v3_base_singleton_guard_v3ai_full5_variance_repeat_20260520_scannetpp_gpu6
```

## 10. 一句话结论

`v3AH` 把 `v3AG` 的两个低尾都拉回 paper 以上，说明 v3J 的低尾更像方差问题而不是结构性失败。下一步 `v3AI` 不改方法，只做 10 个 full5 exact repeat stage，用统计分布决定 v3J 是否进入论文主表定稿，以及是否还需要最小稳定化。
