# 原因分析41：v3U 静态 partial 软保留结果复盘与 repeat 确认计划

生成时间：2026-05-19

本文承接：

- `原因分析39（v3S一致性门控失败复盘与v3T分桶统计计划）.md`
- `原因分析40（v3T分桶统计复盘与v3U静态partial软保留计划）.md`
- `行动路线4（可复现性约束下的候选质量主线与v3Q计划）.md`

统一口径继续固定：

```text
官方 baseline 只使用论文原文 GFS-VL (ours)
ScanNet200 paper:  mIoU/Base/Novel/HM = 0.3923/0.6757/0.3167/0.4312
ScanNet++ paper:   mIoU/Base/Novel/HM = 0.3702/0.6005/0.2166/0.3182
batch size = 12
rcpl_similarity_chunk_size = 32768
OOM 也不降 bs，不改 chunk
先 regis1，双数据集同方法验证
评价优先 HM，其次 Novel；允许 Base 适度 trade-off，但 HM 不能低于官方 baseline
```

## 1. 本轮实验：v3U static-partial soft-retain

v3U 继承 v3J `base-singleton-guard`，只对 v3J 原本会阻断的一小类点做恢复：

```text
dynamic candidate 是 singleton；
该点存在 strong base-conflict；
static candidate 是 partial，且包含 dynamic singleton 类；
teacher novel top2 也包含 dynamic singleton 类；
满足以上条件时，把该点恢复成 static partial candidate；
partial loss weight = 0.35。
```

v3U 明确没有做：

```text
不恢复 static-empty；
不扫描 prob/margin；
不做类特化；
不改 bs/chunk；
不直接 full5。
```

## 2. 最终指标

| 数据集 | 方法 | mIoU | Base | Novel | HM | ΔHM vs paper |
|---|---|---:|---:|---:|---:|---:|
| ScanNet200 | paper GFS-VL | 0.3923 | 0.6757 | 0.3167 | 0.4312 | - |
| ScanNet200 | v3J first | 0.4002 | 0.6627 | 0.3303 | 0.4408 | +0.96pp |
| ScanNet200 | v3J rerun | 0.3988 | 0.6733 | 0.3256 | 0.4389 | +0.77pp |
| ScanNet200 | v3U first | 0.4001 | 0.6867 | 0.3236 | 0.4399 | +0.87pp |
| ScanNet++ | paper GFS-VL | 0.3702 | 0.6005 | 0.2166 | 0.3182 | - |
| ScanNet++ | v3J first | 0.3766 | 0.6118 | 0.2198 | 0.3234 | +0.52pp |
| ScanNet++ | v3J rerun | 0.3848 | 0.6200 | 0.2280 | 0.3334 | +1.52pp |
| ScanNet++ | v3U first | 0.3588 | 0.5515 | 0.2303 | 0.3250 | +0.68pp |

v3U first 通过原因分析40里预设的最低门槛：

```text
ScanNet200：HM 高于 paper，Novel 高于 paper；
ScanNet++：HM 高于 paper，Novel 高于 paper；
bs=12，chunk=32768，旧初始化，regis1。
```

但它还不能直接升级为 full5 主线，因为 ScanNet++ 的 Base 明显下降：

```text
Base: 0.6005 -> 0.5515，下降 4.90pp
Novel: 0.2166 -> 0.2303，上升 1.37pp
HM: 0.3182 -> 0.3250，上升 0.68pp
```

这符合“允许牺牲 Base 换 Novel/HM”的新目标，但必须 repeat 验证它不是单次 online candidate 轨迹。

## 3. 最后 epoch 关键统计

| 数据集 | on_base_ignore | add_singleton | add_partial | base_reject | dyn singleton | static empty | static partial | partial contains | partial teacher top2 | v3U retain/base_ignore | v3U retain/base-conflict-singleton |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | 1.1126 | 0.0077 | 0.0175 | 0.2200 | 0.0081 | 0.0841 | 0.3168 | 0.7450 | 0.5600 | <0.0001 | 0.1800 |
| ScanNet++ | 1.8392 | 0.0190 | 0.0523 | 0.3605 | 0.0218 | 0.2278 | 0.3052 | 0.8736 | 0.7134 | 0.0016 | 0.5244 |

读法：

```text
1. v3U 的实际干预面很窄，不是大面积改标签；
2. ScanNet++ 的 static-partial 可恢复证据更强，partial contains 和 teacher top2 都高；
3. ScanNet++ 的 v3U retain 覆盖明显高于 ScanNet200，所以更容易把监督方向推向 Novel；
4. ScanNet200 的 v3U 结果更像落在 v3J 稳定区间里，v3U 没有明显破坏 Base/Novel 平衡。
```

## 4. 深层原因分析

### 4.1 v3S 失败，不代表 static prototype 完全无用

v3S 的错误是把 static 不支持直接解释成应该阻断 hard singleton。这个规则在 ScanNet200 上有效，但在 ScanNet++ 上失败，因为 ScanNet++ 的 `static-empty` 比例太高，很多 dynamic-only singleton 可能是真 Novel 局部证据。

v3U 改了这个激进动作：

```text
static-empty：不碰；
static-partial：如果 static partial 包含 dynamic 类，且 teacher top2 也支持，则低权重保留。
```

所以 v3U 不是“相信 static prototype”，而是只在 static prototype 给出部分支持时，把 hard/ignore 二选一改成 soft evidence。

### 4.2 为什么 ScanNet++ Novel 明显涨，但 Base 掉得多

ScanNet++ 的候选密度本来就高，partial supervision 的影响也更强。v3U 在 ScanNet++ 上恢复的点虽然比例不大，但集中在 `base-conflict singleton` 这种高杠杆区域：

```text
v3U retain/base-conflict-singleton = 0.5244
```

这意味着超过一半的 base-conflict singleton 被重新解释成低权重 partial evidence。它会减少 Base 端保守吸附，让 Novel 类获得更多梯度，因此 Novel 从 0.2166 到 0.2303。

代价也很直接：这些点本来就有 strong base evidence，恢复 Novel partial 会把一部分边界从 Base 拉走，所以 Base 从 0.6005 掉到 0.5515。当前 HM 仍然上升，说明这个 trade-off 在 first probe 中是正收益，但它属于 Novel-prior 路线，不是 Base 稳定路线。

### 4.3 为什么 ScanNet200 没有出现同样强的 Novel 拉升

ScanNet200 最后 epoch 的 v3U retain 面很小：

```text
v3U retain/base_ignore < 0.0001
```

而且 ScanNet200 本身 `static-empty` 低、candidate 稀，v3J 的 strong base-conflict singleton guard 已经切掉了最危险的硬错误。v3U 只是在很窄的 static-partial 桶里补一点软证据，因此结果基本落在 v3J first/rerun 的稳定带内：

```text
v3J first HM  = 0.4408
v3J rerun HM  = 0.4389
v3U first HM  = 0.4399
```

这不是坏事。它说明 v3U 至少没有像 v3S 那样产生跨数据集反向崩塌。

### 4.4 v3U 目前最重要的价值

v3U 的价值不是“全面超过 v3J”，而是证明了一个更细的机制：

```text
static 不支持不能直接 hard block；
但 static partial + teacher top2 支持的 singleton，确实可以作为低权重 Novel evidence；
这个 evidence 对 ScanNet++ 的 Novel/HM 有正向信号。
```

这比继续扫 prob/margin 更符合行动路线4，因为它在回答候选质量问题，而不是追单次阈值高点。

## 5. 阶段性结论

当前结论分两层：

```text
强结论：
v3U first 在官方口径下双数据集 HM/Novel 均过 paper；
static-partial soft retain 没有复现 v3S 的跨数据集崩塌。

弱结论：
v3U 可能是 Novel/HM 优先路线的候选方法；
但 ScanNet++ Base trade-off 很大，必须 exact repeat。
```

当前不能做：

```text
不能直接 full5；
不能开始扫 v3U retain weight；
不能把 ScanNet++ Base 大跌包装成无风险提升；
不能回到 M04/M05 这种阈值网格。
```

## 6. 下一步行动：v3U exact repeat

下一步只挂起一个确认实验：

```text
v3U static-partial soft-retain exact repeat
ScanNet200 + ScanNet++
regis1
bs=12
chunk=32768
旧初始化 checkpoint
不降 bs，不改 chunk
```

通过条件：

```text
1. 两个数据集 HM 都高于 paper；
2. 两个数据集 Novel 都高于 paper；
3. ScanNet++ 允许 Base 下降，但 HM 必须保持正收益；
4. v3U retain 统计必须非异常，不能变成大面积 partial 扩张。
```

如果 repeat 通过：

```text
v3U 可以作为 Novel/HM 优先候选线；
再决定是否只做一个 v3U full5，而不是开多条调参链。
```

如果 repeat 失败：

```text
v3U first 降级为上限信号；
训练主线回到 v3J；
后续只做 candidate persistence / prototype cache / epoch-level retain 分布诊断。
```

## 7. 本轮执行记录

已完成链路：

```text
exp_chains/cqg_v3u_static_partial_soft_retain_20260519_v3u_static_partial_soft_retain/chain_state.json
```

已完成日志：

```text
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3u_static_partial_soft_retain_regis1_bs12_chunk32768_20260519_v3u_static_partial_soft_retain_attempt01_bs12_chunk32768/train.log
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3u_static_partial_soft_retain_regis1_bs12_chunk32768_20260519_v3u_static_partial_soft_retain_attempt01_bs12_chunk32768/train.log
```

已挂起：

```text
scripts/run_cqg_v3u_static_partial_soft_retain_repeat_chain.py
logs/cqg_v3u_static_partial_soft_retain_repeat_detached.log
exp_chains/cqg_v3u_static_partial_soft_retain_repeat_20260519_v3u_static_partial_soft_retain_repeat1/chain_state.json

ScanNet200: GPU6, regis1, bs=12, chunk=32768
ScanNet++:  GPU7, regis1, bs=12, chunk=32768
```
