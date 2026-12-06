# 原因分析46（v3AE方差控制结果复盘与v3AF纯v3J复跑计划）

生成时间：2026-05-20

本文承接：
- `原因分析45（v3AB复跑失败复盘与v3AE方差控制计划）.md`
- `原因分析44（v3AB与v3J指标对比及主线判断）.md`
- `原因分析43（七方向结果复盘与v3AB单点repeat计划）.md`
- `行动路线5（论文调研后的八方向实验路线）.md`

统一口径继续固定：
```text
官方 baseline 只使用论文原文 GFS-VL (ours)
ScanNet200 paper:  mIoU/Base/Novel/HM = 0.3923/0.6757/0.3167/0.4312
ScanNet++ paper:   mIoU/Base/Novel/HM = 0.3702/0.6005/0.2166/0.3182
batch size = 12
rcpl_similarity_chunk_size = 32768
OOM 也不降 bs，不改 chunk
只跑 regis1，双数据集同方法验证
评价优先 HM，其次 Novel；允许 Base trade-off，但 HM 不能低于官方 baseline
first 高点必须 exact repeat 后才能进入主线
```

## 1. 本轮实验结论

本轮 `v3AE repeat_variance_control` 已完成，两个数据集均为一次 attempt 正常结束：
```text
ScanNet++:  status=success, GPU6, bs=12, chunk=32768, 01:56:37 -> 02:53:37
ScanNet200: status=success, GPU7, bs=12, chunk=32768, 01:56:37 -> 03:07:40
```

没有 OOM、BrokenPipe、supervisor kill、rebatch 或 chunk fallback。因此本轮结果可以作为有效实验结果，而不是运行故障样本。

最终指标：

| 方法 | ScanNet200 mIoU/Base/Novel/HM | ScanNet++ mIoU/Base/Novel/HM | 判定 |
|---|---|---|---|
| paper GFS-VL | 0.3923/0.6757/0.3167/0.4312 | 0.3702/0.6005/0.2166/0.3182 | 官方 baseline |
| v3J first | 0.4002/0.6627/0.3303/0.4408 | 0.3766/0.6118/0.2198/0.3234 | 双数据集过 paper |
| v3J rerun | 0.3988/0.6733/0.3256/0.4389 | 0.3848/0.6200/0.2280/0.3334 | 当前历史最稳主线 |
| v3AB first | 0.4095/0.6763/0.3384/0.4511 | 0.3797/0.6051/0.2295/0.3328 | first 高点 |
| v3AB rerun | 0.3872/0.6796/0.3093/0.4251 | 0.3574/0.6092/0.1895/0.2891 | repeat 失败 |
| v3AE | 0.3838/0.6650/0.3088/0.4217 | 0.3736/0.5996/0.2229/0.3250 | ScanNet++ 过线，ScanNet200 掉线 |

一句话结论：
```text
v3AE 没有复现 v3J 的双数据集稳定性：它证明当前环境没有整体坏掉，但也证明 v3J 类保守路线存在比预期更大的低尾方差，尤其 ScanNet200 Novel/HM 会跌破 paper。
```

## 2. 与 paper 和历史主线的差值

### 2.1 v3AE 对 paper

| 数据集 | ΔmIoU | ΔBase | ΔNovel | ΔHM | 判定 |
|---|---:|---:|---:|---:|---|
| ScanNet200 | -0.0085 | -0.0107 | -0.0079 | -0.0095 | 不过 paper |
| ScanNet++ | +0.0034 | -0.0009 | +0.0063 | +0.0068 | HM/Novel 过 paper |

ScanNet++ 的结果不是崩溃样本：Novel/HM 均高于 paper，说明 `v3AE` 至少在一个数据集上保持了 v3J 类机制的有效性。

ScanNet200 的结果更关键：Base/Novel/HM 全部低于 paper，尤其 HM 为 `0.4217`，比 paper `0.4312` 低 `0.95pp`，比 v3J rerun `0.4389` 低 `1.72pp`。

### 2.2 v3AE 对 v3J rerun

| 数据集 | ΔmIoU | ΔBase | ΔNovel | ΔHM |
|---|---:|---:|---:|---:|
| ScanNet200 | -0.0150 | -0.0083 | -0.0168 | -0.0172 |
| ScanNet++ | -0.0112 | -0.0204 | -0.0051 | -0.0084 |

这说明 `v3AE` 不是比 v3J 更强的确认实验，而是 v3J 类路线的一次低位复跑。它没有像 v3AB rerun 那样在 ScanNet++ 出现 Novel/HM 大崩，但也没有支撑“v3J 已经稳定到可直接 full5”的判断。

### 2.3 v3AE 对 v3AB rerun

| 数据集 | ΔmIoU | ΔBase | ΔNovel | ΔHM |
|---|---:|---:|---:|---:|
| ScanNet200 | -0.0034 | -0.0146 | -0.0005 | -0.0034 |
| ScanNet++ | +0.0162 | -0.0096 | +0.0334 | +0.0359 |

这个对比保留了原因分析45的核心判断：`v3AB prototype fusion` 的问题仍然成立，尤其 ScanNet++ 上 v3AE 比 v3AB rerun 高 `+3.34pp Novel / +3.59pp HM`。也就是说，v3AB 的 ScanNet++ 崩塌不是单纯环境问题，而更像 fusion 候选轨迹的高方差。

但 ScanNet200 上 v3AE 也没有过 paper，说明问题不能只归因到 v3AB。v3J 类保守机制本身也存在低尾风险。

## 3. 训练信号解释

`v3AE` 的配置本质是：
```text
v3J base_singleton_guard
+ v3R proto stability logging
+ v3T singleton bucket logging
```

也就是说，v3AE 没有引入新的 candidate 接受机制，理论上是对 v3J 的方差控制与诊断复跑。

关键训练末尾统计：

| 数据集/方法 | rcpl_candidate_size | partial_to_hard_ratio | added_partial_on_baseline_ignore | rcpl_partial_loss_scale | effective_beta_pl |
|---|---:|---:|---:|---:|---:|
| ScanNet200 v3J rerun | 0.3250 | 0.0053 | 0.0126 | 0.0053 | 0.1000 |
| ScanNet200 v3AE | 0.3250 | 0.0060 | 0.0140 | 0.0060 | 0.1000 |
| ScanNet++ v3J rerun | 0.9425 | 0.0457 | 0.0548 | 1.0000 | 0.0500 |
| ScanNet++ v3AE | 0.9892 | 0.0419 | 0.0495 | 1.0000 | 0.0500 |

这个表很重要：

1. ScanNet200 的 v3J rerun 和 v3AE 训练统计几乎同构，尤其 `rcpl_candidate_size=0.3250`，`partial_to_hard_ratio` 只有约 `0.5% - 0.6%`。这说明 v3AE 的指标下降不是候选规模突然变坏，也不是 logging 让监督比例发生明显变化。
2. ScanNet200 的 RCPL 额外监督非常弱。`rcpl_partial_loss_scale="hard_points"` 后，partial loss 被缩到约 `0.006`，额外梯度对最终决策边界的推动很轻。弱监督路线天然更容易被训练随机性、采样顺序、AMP 数值差异或 loader 顺序影响。
3. ScanNet++ 的 partial 信号明显更强，`partial_to_hard_ratio` 约 `4% - 5%`，`rcpl_partial_loss_scale=1.0`。这解释了为什么 v3AE 在 ScanNet++ 还能过 paper，而 ScanNet200 反而掉线。
4. v3AE 的 ScanNet200 失败不是“Base 被破坏导致 HM 掉”，而是 Novel 不够。它的 Base 为 `0.6650`，低于 paper `0.6757`，Novel 为 `0.3088`，低于 paper `0.3167`。这更像 RCPL 信号没有稳定提供正向 Novel 增益，而不是 aggressive novel supervision 误伤 Base。

## 4. 当前主线判断

### 4.1 v3J 仍是最干净的候选，但不能直接升级

历史上 v3J 已有 first 和 rerun 双数据集过 paper：
```text
v3J first: ScanNet200 HM 0.4408, ScanNet++ HM 0.3234
v3J rerun: ScanNet200 HM 0.4389, ScanNet++ HM 0.3334
```

但 v3AE 作为 v3J + logging 的第三次近似复跑，出现：
```text
ScanNet200 HM 0.4217 < paper 0.4312
ScanNet++ HM 0.3250 > paper 0.3182
```

所以当前不能再说“v3J 已经足够稳定，可以直接 full5”。更稳妥的表述是：
```text
v3J 是目前机制最干净、历史结果最好的保守底座，但它的低尾方差尚未被排除。
```

### 4.2 v3AB 继续降级为上限信号

v3AB first 的高点仍然有启发性，说明 prototype fusion 有机会把 Novel/HM 推高。但 exact repeat 已经证明它的高点不可直接引用：
```text
v3AB rerun ScanNet200 HM 0.4251 < paper 0.4312
v3AB rerun ScanNet++ HM 0.2891 < paper 0.3182
```

v3AE 在 ScanNet++ 显著优于 v3AB rerun，进一步说明 v3AB 的 fusion 机制比 v3J 类保守路线更不稳定。后续不应继续调 v3AB alpha，也不应把 v3AB 与其他增强机制叠加。

### 4.3 现阶段问题从“找高点”转为“确认低尾”

现在最危险的不是缺少 first 高点，而是：
```text
一个方法 first/rerun 过 paper，但第三次近似复跑可能跌破 paper。
```

因此下一步必须优先回答：
```text
v3AE 的 ScanNet200 掉线，是 v3R/v3T logging 带来的意外扰动，还是纯 v3J 也有同样低尾？
```

只有回答这个问题，才能决定 v3J 是主线、底座，还是需要降级为诊断参考。

## 5. 下一步实验：v3AF 纯 v3J 复跑对照

新实验命名：
```text
v3AF / v3j_pure_repeat_control
```

实验本质：
```text
使用纯 v3J base_singleton_guard
不启用 v3R/v3T logging
保持与 v3AE 完全相同的 init_from、bs、chunk、regis、epoch、eval_epoch
```

目的：
```text
隔离 v3AE 中 logging 诊断路径是否影响训练结果。
```

成功判据：

| 数据集 | 最低要求 | 理想结果 |
|---|---|---|
| ScanNet200 | HM >= 0.4312 且 Novel >= 0.3167 | 回到 v3J rerun 附近，HM 约 0.4389 |
| ScanNet++ | HM >= 0.3182 且 Novel >= 0.2166 | 保持 v3J/v3AE 附近，HM 约 0.325-0.333 |

判读规则：

1. 如果 v3AF 双数据集过 paper：v3AE 的 ScanNet200 低点更可能是 logging 诊断路径扰动或单次低尾；v3J 恢复为当前主线，但仍需在后续 full5 前保持 repeat 约束。
2. 如果 v3AF 也在 ScanNet200 低于 paper：v3J 的低尾方差成立，不能再作为“稳定主线”直接推进；下一步应先做 seed/loader/初始化一致性审计，或转向更强候选稳定机制。
3. 如果 v3AF ScanNet++ 也低于 paper：说明当前训练环境或随机性漂移比预期更大，应暂停新方法，优先复核 v3J old run 与当前 run 的命令、配置快照和数据顺序。

## 6. 已准备挂起的实验

脚本：
```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/scripts/run_single_v3af_v3j_pure_repeat_20260520.sh
```

计划实验：
```text
ScanNet++:  GPU6
exp/scannetpp/scannetpp_k5_rcpl_cqg_v3af_v3j_pure_repeat_control_regis1_bs12_chunk32768_v3af_v3j_pure_repeat_20260520

ScanNet200: GPU7
exp/scannet200/scannet200_k5_rcpl_cqg_v3af_v3j_pure_repeat_control_regis1_bs12_chunk32768_v3af_v3j_pure_repeat_20260520
```

日志：
```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/logs/single_v3af/scannetpp_gpu6_v3af_v3j_pure_repeat_20260520.log
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/logs/single_v3af/scannet200_gpu7_v3af_v3j_pure_repeat_20260520.log
```

## 7. 当前一句话结论

`v3AE` 没有支持“v3J 已经稳定到可直接升级”的强结论；它让问题从 `v3AB fusion 是否不稳` 进一步推进到 `v3J 保守底座是否存在 ScanNet200 低尾`。下一步只做 `v3AF` 纯 v3J 复跑对照，先把 logging 影响和纯方法方差分开，再决定是否继续 full5 或转向候选稳定机制。
