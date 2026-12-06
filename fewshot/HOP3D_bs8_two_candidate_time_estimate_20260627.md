# HOP3D bs8 fallback 两候选阶段结论（ScanNet200 5-shot regis1）

## 官方 w_orth

HOP3D 官方 ScanNet200 Phase 2 配置 `configs/scannet200/phase2_entropy_256_k5_5.py` 中写明：

```python
w_orth = 0.1  # orthogonal loss weight
```

因此，本轮最终精度对比应优先采用官方默认/推荐的 `w_orth=0.1`，而不是继续把五个 `w_orth` 全部跑完后选最好。

补充：ScanNet++ 的官方 Phase 2 配置中 `w_orth=1.0`，本报告当前只讨论已经跑完的 ScanNet200 5-shot regis1。

## 已完成候选

| 候选 | mIoU | Base | Novel | HM | GPU-hours | 用途 |
|---|---:|---:|---:|---:|---:|---|
| official `w_orth=0.1` | 0.3411 | 0.5291 | 0.2910 | 0.3755 | 31.37 | 官方默认最终精度对比 |
| probe `w_orth=0` | 0.3498 | 0.5510 | 0.2961 | 0.3852 | 31.52 | 估算 exhaustive search 成本 |

两个完整候选的平均单候选成本约 `31.44` GPU-hours。若按五候选 exhaustive configuration search 估算，总成本约：

```text
31.44 * 5 = 157.22 GPU-hours
```

## 为什么停止完整 w_orth grid

1. 官方 Phase 2 默认值已经确认是 `w_orth=0.1`，最终精度对比采用官方推荐配置更合理。
2. 当前目标是比较 HOP3D exhaustive configuration search 与 LiBRA 候选筛选成本；成本可由两个完整候选的真实 wall-clock/GPU-hours 推算。
3. 继续跑 `0.5, 2, 10` 预计还要额外约 `94.33` GPU-hours，但不会改变“官方默认单次运行”的精度口径。
4. 若论文或报告讨论 exhaustive search，只能写成“基于两个完整候选的五候选成本估算”，不能声称已经完成五候选真实全扫。

## bs8 fallback 的影响

HOP3D 官方 ScanNet200 5-shot Phase 2 配置原本使用 `batch_size=16`。本机/服务器在官方 bs16 下出现显存不可行，相关失败记录已写入远程：

```text
/duqifei/duqifei/fewshot/results/hop3d_libra_compare_20260626/hop3d_official_bs16_feasibility_audit.csv
```

所以当前可完成结果采用 `batch_size=8` fallback。这个口径需要主动说明：

- 精度不能严格等同于 HOP3D 官方 bs16 设置；
- 时间成本也不能直接代表官方 bs16 的精确成本；
- 但这是当前 A800 环境中可复现、完整训练和完整测试的 HOP3D Phase 2 运行；
- 与 LiBRA 比较时必须标注为 `HOP3D bs8 fallback`，并把 bs16 OOM 作为实验约束说明。

## 建议对比口径

最终表格建议这样写：

| 项目 | 口径 |
|---|---|
| HOP3D official default single run | `w_orth=0.1`, bs8 fallback, HM=0.3755 |
| HOP3D exhaustive search cost estimate | 两个完整候选平均成本推算五候选，总计约 157.22 GPU-hours |
| HOP3D two-candidate observed best | `w_orth=0`, HM=0.3852，仅作为观察值，不称为 full exhaustive best |
| LiBRA 对比 | 若使用 deployable LiBRA，必须与 HOP3D bs8 fallback 口径分开标注 |

当前结论：停止继续全扫是合理的。后续如果需要写论文，核心说法应是“官方 HOP3D 默认配置在本环境下以 bs8 fallback 完整复现；五候选 exhaustive search 的成本用两个完整候选实测均值推算”，而不是“我们完成了 HOP3D 五候选 exhaustive best”。
