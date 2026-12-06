# 原因分析47（v3AF纯v3J复跑确认与v3AG-full5正式计划）

生成时间：2026-05-20

本文承接：
- `原因分析46（v3AE方差控制结果复盘与v3AF纯v3J复跑计划）.md`
- `原因分析45（v3AB复跑失败复盘与v3AE方差控制计划）.md`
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
评价优先 HM，其次 Novel；允许 Base trade-off，但 HM 不能低于官方 baseline
first 高点必须 exact repeat 后才能进入主线
```

## 1. 本轮实验结论

本轮 `v3AF / v3j_pure_repeat_control` 已完成，两个数据集均为一次 attempt 正常结束：
```text
ScanNet++:  status=success, GPU6, bs=12, chunk=32768, 03:24:29 -> 04:21:52
ScanNet200: status=success, GPU7, bs=12, chunk=32768, 03:25:52 -> 04:35:27
```

没有 OOM、BrokenPipe、supervisor kill、rebatch 或 chunk fallback。因此本轮结果可以作为有效复跑结果。

最终指标：

| 方法 | ScanNet200 mIoU/Base/Novel/HM | ScanNet++ mIoU/Base/Novel/HM | 判定 |
|---|---|---|---|
| paper GFS-VL | 0.3923/0.6757/0.3167/0.4312 | 0.3702/0.6005/0.2166/0.3182 | 官方 baseline |
| v3J first | 0.4002/0.6627/0.3303/0.4408 | 0.3766/0.6118/0.2198/0.3234 | 双数据集过 paper |
| v3J rerun | 0.3988/0.6733/0.3256/0.4389 | 0.3848/0.6200/0.2280/0.3334 | 历史稳定主线 |
| v3AE | 0.3838/0.6650/0.3088/0.4217 | 0.3736/0.5996/0.2229/0.3250 | ScanNet200 掉线 |
| v3AF | 0.4091/0.6931/0.3334/0.4502 | 0.3974/0.6327/0.2405/0.3485 | 双数据集强确认 |

一句话结论：
```text
v3AF 把纯 v3J 重新确认回主线：ScanNet200 和 ScanNet++ 均显著超过 paper，且优于旧 v3J rerun；v3AE 的 ScanNet200 低点更像 logging/诊断路径或单次运行扰动，不应推翻纯 v3J。
```

## 2. 与 paper 的差值

| 数据集 | ΔmIoU | ΔBase | ΔNovel | ΔHM | 判定 |
|---|---:|---:|---:|---:|---|
| ScanNet200 | +0.0168 | +0.0174 | +0.0167 | +0.0190 | 全指标过 paper |
| ScanNet++ | +0.0272 | +0.0322 | +0.0239 | +0.0303 | 全指标过 paper |

这轮结果的形态很干净：
```text
ScanNet200: Base/Novel/HM 同时上涨，不是靠牺牲 Base 换 Novel。
ScanNet++: Base/Novel/HM 同时上涨，且 HM 比 paper 高 3.03pp。
```

因此 `v3AF` 不是单一 Novel 高点，也不是只拉 Base 的假象，而是 Base-Novel 平衡同时改善。

## 3. 与 v3AE 的差值

| 数据集 | ΔmIoU | ΔBase | ΔNovel | ΔHM |
|---|---:|---:|---:|---:|
| ScanNet200 | +0.0253 | +0.0281 | +0.0246 | +0.0285 |
| ScanNet++ | +0.0238 | +0.0331 | +0.0176 | +0.0235 |

这说明 `v3AE` 的低点不能再解释为“v3J 机制本身失效”。因为 `v3AF` 和 `v3AE` 的核心训练机制同为 base-singleton-guard，差别在于：
```text
v3AE = v3J + v3R/v3T logging
v3AF = 纯 v3J，不启用 v3R/v3T logging
```

当前最合理判断是：
```text
v3R/v3T logging 相关诊断路径虽然设计为 logging-only，但可能引入了额外计算图、张量分支、候选统计路径或数据访问扰动；即使不直接改 target，也足以改变这类弱监督训练的低尾表现。
```

这里不要过度归因。我们还不能断言 logging 必然破坏训练，因为也可能是单次随机性。但从 `v3AF` 的强反弹看，纯 v3J 不应被 v3AE 的低点降级。

## 4. 训练信号解释

训练末尾关键统计：

| 数据集/方法 | rcpl_candidate_size | partial_to_hard_ratio | added_partial_on_baseline_ignore | rcpl_partial_loss_scale | effective_beta_pl |
|---|---:|---:|---:|---:|---:|
| ScanNet200 v3J rerun | 0.3250 | 0.0053 | 0.0126 | 0.0053 | 0.1000 |
| ScanNet200 v3AE | 0.3250 | 0.0060 | 0.0140 | 0.0060 | 0.1000 |
| ScanNet200 v3AF | 0.3375 | 0.0074 | 0.0178 | 0.0074 | 0.1000 |
| ScanNet++ v3J rerun | 0.9425 | 0.0457 | 0.0548 | 1.0000 | 0.0500 |
| ScanNet++ v3AE | 0.9892 | 0.0419 | 0.0495 | 1.0000 | 0.0500 |
| ScanNet++ v3AF | 0.8122 | 0.0601 | 0.0739 | 1.0000 | 0.0500 |

关键读法：

1. ScanNet200 上 `v3AF` 的 candidate size 仍然很小，但 `partial_to_hard_ratio` 从 v3AE 的 `0.0060` 提到 `0.0074`，`added_partial_on_baseline_ignore` 从 `0.0140` 提到 `0.0178`。变化不大，但方向一致，说明这条路线对小幅候选/partial 变化非常敏感。
2. ScanNet++ 上 `v3AF` 的 candidate size 反而低于 v3AE，但 `partial_to_hard_ratio` 更高。这说明“候选更多”不是充分条件；更关键的是哪些点被留下、以及 partial supervision 是否集中在更有价值的位置。
3. 纯 v3J 的 `v3AF` 不输出有效的 v3R/v3T 诊断统计，这正是本轮设计目的：把诊断路径从训练路径中拿掉。结果大幅回升，说明后续正式实验应优先使用纯 v3J 配置。

## 5. 当前主线判断

### 5.1 v3J 升回当前主线

现在纯 v3J 已有三组有效证据：
```text
v3J first: ScanNet200 HM 0.4408, ScanNet++ HM 0.3234
v3J rerun: ScanNet200 HM 0.4389, ScanNet++ HM 0.3334
v3AF:      ScanNet200 HM 0.4502, ScanNet++ HM 0.3485
```

三次纯/近纯 v3J 复跑里，两个数据集均能超过 paper。尤其 v3AF 全指标过 paper，且比 v3J rerun 更强，因此当前可以恢复判断：
```text
v3J base-singleton-guard 是当前最稳、机制最干净、最适合进入 full5 的主线。
```

### 5.2 v3AE 降级为诊断扰动样本

`v3AE` 的价值不是作为方法，而是暴露了一个工程风险：
```text
logging-only 诊断不一定完全无扰动。
```

后续正式结果不应引用 v3AE，也不应把 v3R/v3T logging 混在正式训练口径里。诊断统计可以单独跑，但不能和正式方法验证合并。

### 5.3 v3AB 继续作为上限信号，不进主线

v3AB first 高，但 rerun 失败，且机制上改的是 candidate 源头，方差明显大于 v3J。现在 v3AF 已经提供了更强、更干净的结果，继续调 v3AB 的收益不如推进 v3J full5。

## 6. 下一步实验：v3AG full5 正式验证

新实验命名：
```text
v3AG / v3j_full5_official_after_v3af
```

实验目标：
```text
将 v3J base-singleton-guard 从 regis1 推进到 regis1-5 的正式 full5 口径。
```

执行原则：
```text
使用纯 v3J base-singleton-guard
不启用 v3R/v3T logging
不叠加 v3AB/v3U/v3X 等机制
每个数据集 regis1-5 顺序链式执行
bs=12, chunk=32768, batch_size_val=1, batch_size_test=1
每个 regis 使用对应 legacy init checkpoint
```

成功判据：

| 数据集 | 最低要求 | 理想结果 |
|---|---|---|
| ScanNet200 full5 | 平均 HM > 0.4312，平均 Novel > 0.3167 | 接近或高于 v3AF regis1，HM 约 0.44+ |
| ScanNet++ full5 | 平均 HM > 0.3182，平均 Novel > 0.2166 | 接近或高于 v3J/v3AF，HM 约 0.33+ |

判读规则：

1. 如果两个数据集 full5 平均均过 paper：v3J 可以升级为论文主线候选，后续进入表格整理、消融设计和方法描述阶段。
2. 如果只有 regis1 高、full5 平均回落：说明 v3J 对 split 有依赖，主线需要转为“regis1 正信号 + full5 稳定性不足”，下一步做 per-regis candidate 分布分析。
3. 如果某个数据集 full5 明显低于 paper：暂停新方法叠加，先查对应 regis 的 legacy init、数据顺序和候选规模，不再追 first 高点。

## 7. 已准备挂起的实验

启动脚本：
```text
/duqifei/duqifei/fewshot/scripts/run_v3ag_full5_after_v3af_20260520.sh
```

计划运行：
```text
ScanNet++ full5:  GPU6
python scripts/run_cqg_v3_base_singleton_guard_full5_chain.py --dataset scannetpp --gpu 6 --run-tag v3ag_full5_after_v3af_20260520

ScanNet200 full5: GPU7
python scripts/run_cqg_v3_base_singleton_guard_full5_chain.py --dataset scannet200 --gpu 7 --run-tag v3ag_full5_after_v3af_20260520
```

链路状态目录：
```text
/duqifei/duqifei/fewshot/exp_chains/cqg_v3_base_singleton_guard_v3ag_full5_after_v3af_20260520_scannetpp_gpu6
/duqifei/duqifei/fewshot/exp_chains/cqg_v3_base_singleton_guard_v3ag_full5_after_v3af_20260520_scannet200_gpu7
```

## 8. 当前一句话结论

`v3AF` 强力确认纯 `v3J base-singleton-guard` 仍是当前主线，`v3AE` 降级为 logging 诊断扰动样本；下一步进入 `v3AG full5`，用 regis1-5 的正式口径决定 v3J 是否能从“稳定 regis1 方法”升级为论文主结果候选。
