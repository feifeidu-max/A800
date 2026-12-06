# 原因分析45：v3AB 复跑失败复盘与 v3AE 方差控制计划

生成时间：2026-05-20

本文承接：

- `原因分析42（v3O-v3U阶段总结与十方向方法规划）.md`
- `原因分析43（七方向结果复盘与v3AB单点repeat计划）.md`
- `原因分析44（v3AB与v3J指标对比及主线判断）.md`
- `行动路线5（论文调研后的八方向实验路线）.md`

统一口径继续固定：

```text
官方 baseline 只使用论文原文 GFS-VL (ours)
ScanNet200 paper:  mIoU/Base/Novel/HM = 0.3923/0.6757/0.3167/0.4312
ScanNet++ paper:   mIoU/Base/Novel/HM = 0.3702/0.6005/0.2166/0.3182
batch size = 12
rcpl_similarity_chunk_size = 32768
OOM 也不降 bs，不改 chunk
先 regis1，双数据集同方法验证
评价优先 HM，其次 Novel；允许 Base trade-off，但 HM 不能低于官方 baseline
first 高点必须 exact repeat 后才能进入主线
```

## 1. 本轮方法探究历程

这轮不是继续开新方向，而是对 `v3AB prototype_fusion_candidate` 做 exact repeat：

```text
v3AB first：双数据集都过 paper，尤其 ScanNet200 HM 到 0.4511；
v3AB rerun：双数据集都掉到 paper 以下，ScanNet++ Novel/HM 明显崩塌；
结论：v3AB first 只能作为上限信号，不能升级为主线。
```

这个结果把问题又往前推了一步：

```text
v3J 的保守 singleton guard 是稳定收益；
v3AB 的 dynamic/static prototype fusion 有能力打出高点；
但 prototype fusion 目前没有 repeat 稳定性，特别容易把 Novel 收益漂移掉；
下一步不能放大 v3AB，也不能马上 full5，应该先做方差控制参照。
```

## 2. 关键结果总览

| 方法 | ScanNet200 mIoU/Base/Novel/HM | ScanNet++ mIoU/Base/Novel/HM | 结论 |
|---|---|---|---|
| paper GFS-VL | 0.3923/0.6757/0.3167/0.4312 | 0.3702/0.6005/0.2166/0.3182 | 官方 baseline |
| v3J first | 0.4002/0.6627/0.3303/0.4408 | 0.3766/0.6118/0.2198/0.3234 | first 双数据集正向 |
| v3J rerun | 0.3988/0.6733/0.3256/0.4389 | 0.3848/0.6200/0.2280/0.3334 | 当前最稳已复跑主线 |
| v3AB first | 0.4095/0.6763/0.3384/0.4511 | 0.3797/0.6051/0.2295/0.3328 | first 很强，但未证明稳定 |
| v3AB rerun | 0.3872/0.6796/0.3093/0.4251 | 0.3574/0.6092/0.1895/0.2891 | repeat 失败，不能升主线 |

最重要的读法：

```text
1. v3AB first 看起来比 v3J first 更强；
2. v3AB rerun 不只是小回落，而是双数据集 HM 都低于 paper；
3. v3AB 的失败形态是 Base 保住或上升，但 Novel 明显下降；
4. 这和 M03/M04 repeat 的教训一致：first 高点可能是 online candidate 轨迹高点；
5. 当前主线必须退回 v3J / v3AE 方差控制，而不是继续放大 v3AB。
```

## 3. v3AB first 到 rerun 发生了什么

### 3.1 ScanNet200：Base 更高，但 Novel 掉穿 paper

```text
v3AB first:
mIoU/Base/Novel/HM = 0.4095/0.6763/0.3384/0.4511

v3AB rerun:
mIoU/Base/Novel/HM = 0.3872/0.6796/0.3093/0.4251
```

差值：

| 数据集 | 对比 | ΔmIoU | ΔBase | ΔNovel | ΔHM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | v3AB rerun - v3AB first | -2.23pp | +0.33pp | -2.91pp | -2.60pp |

这个结果不是普通过拟合或整体训练失败。Base 反而从 `0.6763` 到 `0.6796`，说明模型没有整体崩；真正崩的是 Novel，`0.3384 -> 0.3093`，直接低于 paper 的 `0.3167`。

### 3.2 ScanNet++：Novel/HM 大幅崩塌

```text
v3AB first:
mIoU/Base/Novel/HM = 0.3797/0.6051/0.2295/0.3328

v3AB rerun:
mIoU/Base/Novel/HM = 0.3574/0.6092/0.1895/0.2891
```

差值：

| 数据集 | 对比 | ΔmIoU | ΔBase | ΔNovel | ΔHM |
|---|---|---:|---:|---:|---:|
| ScanNet++ | v3AB rerun - v3AB first | -2.23pp | +0.41pp | -4.00pp | -4.37pp |

ScanNet++ 的形态更清楚：

```text
Base 没掉，反而略升；
Novel 大幅下降；
HM 跌到 paper 以下 2.91pp。
```

这说明 `v3AB` 的 prototype fusion 并没有稳定地把监督送向 Novel。它 first 时可能刚好把一批高杠杆 candidate 推对了；repeat 时同样机制把 Novel evidence 稀释或错配到了 Base/ignore。

## 4. 为什么 v3AB first 高，repeat 却失败

### 4.1 它修的是 candidate 源头，但源头本身有轨迹噪声

`v3AB` 的逻辑是把 dynamic/static prototype 做 weighted fusion：

```text
rcpl_v3next_candidate_fusion_enable = True
rcpl_v3next_candidate_fusion_mode = "weighted"
rcpl_v3next_candidate_fusion_alpha = 0.50
```

这个方向在机制上是合理的，因为它比单纯调 loss 更早地校准 candidate。但问题是：prototype fusion 也会放大 prototype 本身的轨迹差异。

换句话说，`v3AB` 的上限高，是因为它能改变 candidate 归因；它的方差大，也是因为它改变 candidate 归因。

### 4.2 失败不是“候选太少”，而是 Novel 流向不稳定

v3AB rerun 的最终指标呈现同一种结构：

```text
ScanNet200：Base +0.33pp，Novel -2.91pp
ScanNet++： Base +0.41pp，Novel -4.00pp
```

如果只是训练质量差，Base 通常也会一起掉。但现在 Base 没掉，说明候选/监督没有消失，而是方向偏了。它更像 M03/M04 repeat 的失败模式：

```text
first 中 Novel/HM 被拉高；
repeat 中监督轨迹转向 Base 或 ignore；
新增候选不是稳定 Novel evidence。
```

### 4.3 ScanNet++ 对这种漂移最敏感

ScanNet++ 一直比 ScanNet200 更容易暴露 candidate 稳定性问题。v3AB rerun 在 ScanNet++ 上的 HM 是 `0.2891`，比 paper `0.3182` 低 `2.91pp`，比 v3J rerun `0.3334` 低 `4.43pp`。

这说明：

```text
ScanNet++ 里 dynamic-only / weak-static Novel evidence 很脆；
static fusion 如果没有稳定性约束，可能不是帮助 Novel，而是把 Novel 拉回常见结构；
v3AB 不能直接进入 full5。
```

## 5. 当前主线判断

### 5.1 v3J 重新成为主线

现在的排序应该改回：

```text
v3J rerun：已复跑、双数据集过 paper，当前主线；
v3AB first：上限信号，不作为主线；
v3AB rerun：失败样本，用于分析 candidate fusion 方差；
v3AE：下一步方差控制参照实验。
```

### 5.2 v3AB 不能直接继续

当前不建议做：

```text
v3AB full5；
v3AB + v3Z；
v3AB + static-partial 权重；
继续调 v3AB fusion alpha。
```

原因是 repeat 已经证明基础版本不稳。如果继续叠加新机制，结果即使变好也难以解释；如果变差，更无法判断是 fusion、partial 权重还是普通 repeat 方差造成。

## 6. 下一步只做一个实验：v3AE 方差控制

新的单点实验：

```text
方法：v3AE repeat_variance_control
本质：v3J base_singleton_guard + v3R/v3T logging
目标：确认当前环境下 v3J 类保守主线是否仍能稳定复跑，并提供和 v3AB rerun 可比的 candidate bucket 诊断
```

为什么选 v3AE：

```text
1. 它继承 v3J，不引入 prototype fusion 的高方差机制；
2. 它带 v3R/v3T 日志，可以对照 v3AB rerun 的 candidate 漂移；
3. 它仍然是单个实验，耗时接近 v3J/v3AB，不展开成一批；
4. 如果 v3AE 稳，说明问题主要来自 v3AB fusion；
5. 如果 v3AE 也不稳，说明当前训练/eval 方差比我们以为的大，需要先做环境或随机性排查。
```

## 7. v3AE 的成功与失败判据

### 7.1 成功判据

| 数据集 | 最低要求 | 理想结果 |
|---|---|---|
| ScanNet200 | HM >= 0.4312，Novel >= 0.3167 | 接近 v3J rerun：HM 约 0.4389 |
| ScanNet++ | HM >= 0.3182，Novel >= 0.2166 | 接近 v3J rerun：HM 约 0.3334 |

如果 v3AE 成功：

```text
v3J / v3AE 继续作为当前主线；
v3AB 降级为不稳定上限信号；
后续方法必须先解决 candidate fusion 稳定性，不能只追 first 高点。
```

### 7.2 失败判据

如果 v3AE 也低于 paper，尤其 ScanNet++ 再次掉到 paper 以下：

```text
先不继续方法创新；
回查 v3J current / v3J rerun / v3AE 的配置、初始化、随机性和评估一致性；
确认是否存在环境漂移或数据顺序问题。
```

## 8. 已挂起的实验

当前已挂起：

```text
ScanNet++: GPU6
exp/scannetpp/scannetpp_k5_rcpl_cqg_v3ae_repeat_variance_control_regis1_bs12_chunk32768_v3ae_variance_control_20260520

ScanNet200: GPU7
exp/scannet200/scannet200_k5_rcpl_cqg_v3ae_repeat_variance_control_regis1_bs12_chunk32768_v3ae_variance_control_20260520
```

运行脚本：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/scripts/run_single_v3ae_variance_control_20260520.sh
```

日志：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/logs/single_v3ae/scannetpp_gpu6_v3ae_variance_control_20260520.log
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/logs/single_v3ae/scannet200_gpu7_v3ae_variance_control_20260520.log
```

启动状态：

```text
started_at = 2026-05-20 01:56:37
batch_size = 12
rcpl_similarity_chunk_size = 32768
GPU6/GPU7 均已进入 tools/train.py
```

## 9. 当前一句话结论

`v3AB` 的 first 高点被 exact repeat 否定；当前不能接班 `v3J`。  
下一步只做 `v3AE` 方差控制实验，用一个稳定参照判断问题到底是 `v3AB prototype fusion` 的机制方差，还是当前训练环境下 v3J 类方法也出现了更大随机波动。
