# 原因分析54（v3AM低尾三split结果复盘与v3AN双方法full5计划）

生成时间：2026-05-21

本文承接：
- `原因分析53（v3AL双数据集通过与v3AM低尾三split扩展计划）.md`
- `原因分析52（v3AK方差量化结果与v3AL双数据集v3U复验计划）.md`

统一口径：
```text
官方 baseline 只使用论文原文 GFS-VL (ours)
ScanNet200 paper:  mIoU/Base/Novel/HM = 0.3923/0.6757/0.3167/0.4312
ScanNet++ paper:   mIoU/Base/Novel/HM = 0.3702/0.6005/0.2166/0.3182
batch size = 12
rcpl_similarity_chunk_size = 32768
epoch = 20
eval_epoch = 20
后续实验只使用 GPU6/GPU7
```

## 1. 本轮结论

`v3AM / v3u_lowtail3_dual_dataset_gpu67` 已全部完成。GPU6 跑 ScanNet200 的 `regis1/regis4/regis5`，GPU7 跑 ScanNet++ 的 `regis1/regis4/regis5`，六个任务均 `rc=0`，六个 `train.log` 均有正式 `Val result`。

核心判断：
```text
ScanNet200: v3U 在低尾三 split 上强通过，三 split 全部高于 paper，平均 HM=0.4475。
ScanNet++: v3U 平均仍略高于 paper，平均 HM=0.3236，但不是稳定单调升级。
ScanNet++ regis4 明显收益，regis5 小幅过线，regis1 本轮回落到 HM=0.3046。
因此 v3U 不能直接宣布替代 v3J；下一步必须做 full5 paired 对照。
```

最重要的一句话：
```text
v3U 已经证明它不是 ScanNet++ 专属技巧，但还没有证明它是跨 split 稳定优于 v3J 的主线方法。
```

## 2. v3AM 结果汇总

### 2.1 ScanNet200

| 数据集 | 方法 | split | mIoU | Base | Novel | HM | mAcc | allAcc | ΔHM vs paper |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | v3U | regis1 | 0.4047 | 0.6693 | 0.3341 | 0.4457 | 0.5549 | 0.8113 | +0.0145 |
| ScanNet200 | v3U | regis4 | 0.4036 | 0.6831 | 0.3290 | 0.4441 | 0.5533 | 0.8163 | +0.0129 |
| ScanNet200 | v3U | regis5 | 0.4114 | 0.6951 | 0.3357 | 0.4527 | 0.5591 | 0.8231 | +0.0215 |

三 split 均值：
```text
mIoU/Base/Novel/HM/mAcc/allAcc = 0.4066/0.6825/0.3329/0.4475/0.5558/0.8169
相对 ScanNet200 paper: HM +0.0163
```

### 2.2 ScanNet++

| 数据集 | 方法 | split | mIoU | Base | Novel | HM | mAcc | allAcc | ΔHM vs paper |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| ScanNet++ | v3U | regis1 | 0.3677 | 0.6159 | 0.2023 | 0.3046 | 0.4712 | 0.8176 | -0.0136 |
| ScanNet++ | v3U | regis4 | 0.3915 | 0.6223 | 0.2376 | 0.3439 | 0.4885 | 0.8392 | +0.0257 |
| ScanNet++ | v3U | regis5 | 0.3694 | 0.5913 | 0.2214 | 0.3222 | 0.4993 | 0.8062 | +0.0040 |

三 split 均值：
```text
mIoU/Base/Novel/HM/mAcc/allAcc = 0.3762/0.6098/0.2204/0.3236/0.4863/0.8210
相对 ScanNet++ paper: HM +0.0054
```

## 3. 与关键历史参照对比

### 3.1 ScanNet200：v3U 低尾三 split 强于 v3J 近期 full5 对应 split

近期 `v3AI / v3J full5 variance repeat` 中，ScanNet200 对应低尾三 split：
```text
v3J regis1 HM = 0.4365
v3J regis4 HM = 0.4441
v3J regis5 HM = 0.4423
均值 HM = 0.4410
```

本轮 v3U：
```text
v3U regis1 HM = 0.4457，较 v3J +0.0092
v3U regis4 HM = 0.4441，基本持平
v3U regis5 HM = 0.4527，较 v3J +0.0104
均值 HM = 0.4475，较 v3J +0.0065
```

ScanNet200 上，v3U 已经不是单点偶然。它在低尾三 split 上表现为：
```text
Novel 稳定抬升，Base 没有被明显打穿，HM 连续过 paper。
```

这说明静态 partial soft-retain 在 ScanNet200 上更像一个轻量正则项，而不是强干预。

### 3.2 ScanNet++：v3U 与 v3J 近似持平，但 split 形态更不稳定

`v3AK / v3J dual repeat` 的低尾三 split 均值：
```text
mIoU/Base/Novel/HM = 0.3757/0.6074/0.2211/0.3241
```

本轮 v3U 低尾三 split 均值：
```text
mIoU/Base/Novel/HM = 0.3762/0.6098/0.2204/0.3236
```

也就是说，在 ScanNet++ 低尾三 split 的均值上：
```text
v3U 与 v3J 几乎持平，HM 还略低 0.0005。
```

但 split 级别差异很大：
```text
regis1: v3U HM 0.3046，接近 v3AK 低尾均值 0.3051，低于 v3AL 的 0.3289。
regis4: v3U HM 0.3439，高于 v3AK regis4 均值 0.3290，收益明显。
regis5: v3U HM 0.3222，低于 v3AK regis5 均值 0.3383，但仍略高于 paper。
```

ScanNet++ 的结论不是“v3U 失败”，而是：
```text
v3U 的收益依赖候选证据质量；它能救某些 split，但也会在另一些 split 上把 Novel evidence 稀释掉。
```

## 4. 深层原因分析

### 4.1 为什么 ScanNet200 更稳定

v3AM 的训练统计显示，ScanNet200 的 partial 干预非常轻：
```text
ScanNet200 regis1: rcpl_candidate_size=0.3132, partial_to_hard_ratio=0.0067
ScanNet200 regis4: rcpl_candidate_size=0.4288, partial_to_hard_ratio=0.0111
ScanNet200 regis5: rcpl_candidate_size=0.4197, partial_to_hard_ratio=0.0075
```

这意味着 v3U 在 ScanNet200 上主要是在 hard supervision 外补少量 soft evidence。它没有大规模改写训练目标，所以风险较低；当这些补充证据命中局部物体或边界类别时，Novel/HM 就能被温和抬升。

这也解释了为什么 v3AM 的 ScanNet200 三 split 全部稳定：
```text
候选规模小，partial 比重低，错误候选即使存在也不容易主导梯度。
```

### 4.2 为什么 ScanNet++ 更敏感

ScanNet++ 的 partial 干预明显更强：
```text
ScanNet++ regis1: rcpl_candidate_size=1.0258, partial_to_hard_ratio=0.0347
ScanNet++ regis4: rcpl_candidate_size=1.0375, partial_to_hard_ratio=0.0322
ScanNet++ regis5: rcpl_candidate_size=1.0610, partial_to_hard_ratio=0.0196
```

对比 v3AL 的 ScanNet++ regis1：
```text
v3AL regis1: rcpl_candidate_size=0.9284, partial_to_hard_ratio=0.0469, HM=0.3289
v3AM regis1: rcpl_candidate_size=1.0258, partial_to_hard_ratio=0.0347, HM=0.3046
```

这说明“候选更多”并不等价于“Novel 更好”。v3AM regis1 候选规模更大，但 Novel 从 0.2229 降到 0.2023，HM 从 0.3289 降到 0.3046。更合理的解释是：
```text
v3AL 的 partial evidence 更集中，虽然比例更高，但命中了有效 Novel/边界类。
v3AM 的候选更宽，实际有效监督被稀释，甚至部分候选把局部物体拉向错误上下文。
```

ScanNet++ 的类别结构更细、更依赖几何边界和实例上下文，partial evidence 一旦不够准，就比 ScanNet200 更容易出现 split 级波动。

### 4.3 regis4 的强收益说明 v3U 方向仍有价值

如果 v3U 只是噪声放大器，ScanNet++ regis4 不应达到：
```text
mIoU/Base/Novel/HM = 0.3915/0.6223/0.2376/0.3439
```

这个结果高于 paper，也高于 v3AK regis4 均值。它说明 v3U 的窄桶机制确实能在某些 split 上把候选证据转化为 Novel 增益。

所以当前不应该把 v3U 丢掉。正确动作是：
```text
进入 full5 paired evaluation，看它在 5 个 split 的总分、方差和失败分布。
```

### 4.4 为什么不能直接升级 v3U

v3U 的当前证据：
```text
ScanNet200: 强通过。
ScanNet++: 均值略过 paper，但对 v3J 没有明显优势。
ScanNet++ regis1: v3AL 高，v3AM 又低，说明 repeat 方差或候选路径敏感仍存在。
```

如果现在直接升级主线，会有一个隐患：
```text
论文结果可能在 ScanNet200 上漂亮，但在 ScanNet++ full5 上被 regis1/regis5 的波动抵消。
```

所以 v3U 目前定位应为：
```text
候选升级线，而不是已确认主线。
```

v3J 仍然是稳定主线，v3U 需要通过 full5 双方法同窗对照后才能决定是否写入最终方法。

## 5. 下一步行动：v3AN 双数据集双方法 full5 paired 评估

用户要求这次实验数量可以多一点，`ScanNet++` 和 `ScanNet200` 各 10 个，并且只在 6/7 显卡运行。因此 v3AN 设计为：

```text
GPU6: ScanNet200，串行 10 个任务
GPU7: ScanNet++，串行 10 个任务
每个数据集 = 5 个 v3J 主线控制 + 5 个 v3U 候选升级
总计 = 20 个实验
```

### 5.1 ScanNet200 十个实验

| 编号 | GPU | 数据集 | split | 方法 | 目的 |
|---|---:|---|---|---|---|
| v3AN-200-01 | 6 | ScanNet200 | regis1 | v3J | 同窗稳定主线控制 |
| v3AN-200-02 | 6 | ScanNet200 | regis2 | v3J | 同窗稳定主线控制 |
| v3AN-200-03 | 6 | ScanNet200 | regis3 | v3J | 同窗稳定主线控制 |
| v3AN-200-04 | 6 | ScanNet200 | regis4 | v3J | 同窗稳定主线控制 |
| v3AN-200-05 | 6 | ScanNet200 | regis5 | v3J | 同窗稳定主线控制 |
| v3AN-200-06 | 6 | ScanNet200 | regis1 | v3U | full5 候选升级验证 |
| v3AN-200-07 | 6 | ScanNet200 | regis2 | v3U | full5 候选升级验证 |
| v3AN-200-08 | 6 | ScanNet200 | regis3 | v3U | full5 候选升级验证 |
| v3AN-200-09 | 6 | ScanNet200 | regis4 | v3U | full5 候选升级验证 |
| v3AN-200-10 | 6 | ScanNet200 | regis5 | v3U | full5 候选升级验证 |

### 5.2 ScanNet++ 十个实验

| 编号 | GPU | 数据集 | split | 方法 | 目的 |
|---|---:|---|---|---|---|
| v3AN-PP-01 | 7 | ScanNet++ | regis1 | v3J | 同窗稳定主线控制 |
| v3AN-PP-02 | 7 | ScanNet++ | regis2 | v3J | 同窗稳定主线控制 |
| v3AN-PP-03 | 7 | ScanNet++ | regis3 | v3J | 同窗稳定主线控制 |
| v3AN-PP-04 | 7 | ScanNet++ | regis4 | v3J | 同窗稳定主线控制 |
| v3AN-PP-05 | 7 | ScanNet++ | regis5 | v3J | 同窗稳定主线控制 |
| v3AN-PP-06 | 7 | ScanNet++ | regis1 | v3U | full5 候选升级验证 |
| v3AN-PP-07 | 7 | ScanNet++ | regis2 | v3U | full5 候选升级验证 |
| v3AN-PP-08 | 7 | ScanNet++ | regis3 | v3U | full5 候选升级验证 |
| v3AN-PP-09 | 7 | ScanNet++ | regis4 | v3U | full5 候选升级验证 |
| v3AN-PP-10 | 7 | ScanNet++ | regis5 | v3U | full5 候选升级验证 |

## 6. v3AN 判定标准

最低通过：
```text
ScanNet200 v3U full5 mean HM >= 0.4312
ScanNet++ v3U full5 mean HM >= 0.3182
两个数据集都不能出现多个 split 明显低于 paper
```

候选升级：
```text
ScanNet200 v3U mean HM >= 同窗 v3J mean HM + 0.003
ScanNet++ v3U mean HM >= 同窗 v3J mean HM
v3U 在两个数据集上的 worst split 不低于 v3J 太多
```

停止升级：
```text
如果 ScanNet++ v3U full5 mean 不高于 v3J，v3U 不作为主线。
如果 ScanNet++ regis1/regis5 同时低于 paper，说明 v3U 的 partial evidence 质量风险仍未解决。
如果 ScanNet200 v3U 继续强、ScanNet++ 不强，则保留 v3U 作为数据集敏感诊断线，不做单数据集特异优化。
```

下一轮可能动作：
```text
若 v3AN 双数据集都过并优于 v3J：进入论文表格整理与类别级可视化。
若仅 ScanNet200 过：转向 ScanNet++ 候选质量审计，而不是调 ScanNet++ 专属阈值。
若 ScanNet++ regis1 继续低：做 candidate persistence logging 或 bucket partial weight，不扩大 partial 候选。
```

## 7. 执行信息

执行脚本：
```text
/duqifei/duqifei/fewshot/scripts/run_v3an_full5_v3j_vs_v3u_dual_dataset_gpu67_20260521.sh
```

启动 tag：
```text
v3an_full5_v3j_vs_v3u_dual_dataset_20260521
```

日志目录：
```text
/duqifei/duqifei/fewshot/logs/v3an_full5_v3j_vs_v3u/
```

主日志：
```text
/duqifei/duqifei/fewshot/logs/v3an_full5_v3j_vs_v3u/v3an_v3an_full5_v3j_vs_v3u_dual_dataset_20260521.log
```

监控建议：
```bash
cd /duqifei/duqifei/fewshot
python3 scripts/watch_progress.py
```

本轮原则：
```text
同一配置、同一 split、同一数据集成对比较。
不对 ScanNet++ 单独调阈值。
不并发挤占 GPU6/GPU7，每张卡只串行跑一个训练任务。
```
