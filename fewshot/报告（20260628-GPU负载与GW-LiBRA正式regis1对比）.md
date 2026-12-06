# GPU 负载与 GW/LiBRA 正式 regis1 对比报告（2026-06-28）

## 1. GPU 负载是否正常

当前检查到 GPU4/5/6/7 均为空载或近空载，这是正常的：本轮 ScanNet200 5-shot regis1 的 formal LiBRA 补跑、full diagnostics 与汇总已经完成，当前没有应继续占用 GPU 的训练或诊断进程。

但中间确实出现过一次不正常的“秒退导致空载”：

- full diagnostics 首次启动在 GPU4；
- 进程很快退出，GPU4 因此无负载；
- 日志报错为缺少 reference full20 checkpoint：
  `/exp/scannet200/...ref_full20.../model/regis1_model_last.pth`

原因不是 GPU 调度失败，而是 full diagnostics 需要成对比较 selected candidate full20 与 reference full20。此前 selected c05 full20 已完成，但 reference 只有 short5，没有 full20。

修复方式：

- 修改 formal wrapper，使 `reference-full` 优先从 `reference short5` checkpoint 续训到 epoch20，而不是从 epoch0 重训；
- 保持 `batch_size=12`；
- 在 GPU4 上真实启动并确认：
  - `tools/train.py` 子进程存在；
  - 命令含 `resume=True weight=...ref_short5...regis1_model_last.pth`；
  - 日志出现 `Train: [6/20]... loss`；
  - GPU4 显存与 util 有实际波动。

reference full20 已完成，最终：

```text
mIoU 0.3891, Base 0.6648, Novel 0.3156, HM 0.4280
```

随后 full diagnostics 成功写出：

```text
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis1/diagnostics/full/k5_scannet200_regis1_c05.csv
```

因此，现在 GPU4 没负载是“任务已经结束”的正常状态，不是空跑。

## 2. 当前 formal regis1 结果

范围只包括：

- dataset：ScanNet200
- shot：5-shot
- split：regis1
- benchmark：GFS-VL / Pointcept / PTv3
- GPU：4/5/6/7

不能扩展解读为 full5，也不能混用旧 ScanNet20 migration 结果。

### GW-PTv3 adapted baseline

| 方法 | 候选 | HM | GPU-hours |
|---|---:|---:|---:|
| GW-PTv3 default | H=180 | 0.4257 | 3.5589 |
| GW-PTv3 exhaustive best | H=400 | 0.4258 | 18.4044 |

H-search 的收益极小：H=400 只比 H=180 高约 `+0.0001 HM`。

### LiBRA formal routed selection

| 项目 | 结果 |
|---|---:|
| short 阶段候选数 | 5 |
| selected short candidate | c05 / `nbmix_fgtight_halo_bgcap2` |
| deployable final action | reference fallback / `baseline_original_k5` |
| final HM | 0.4280 |
| deployable candidate-selection GPU-hours | 6.6975 |

LiBRA full reroute 使用无标签 full diagnostics 后拒绝 c05，并回退到 reference。拒绝原因不是读取 HM，而是 diagnostics 中 `delta_novel_mass=+0.00354` 超出当前 gate 的保守范围。

需要特别区分：

| 结果 | HM | 是否可作为主结果 |
|---|---:|---|
| LiBRA deployable protocol, full reroute 后 reference fallback | 0.4280 | 是 |
| short-lock no-FR，直接保留 c05 | 0.4313 | 否，仅 analysis-only 对照 |

## 3. 时间与精度对比

| 对比项 | HM | GPU-hours | 相对 GW exhaustive |
|---|---:|---:|---:|
| GW-PTv3 default H=180 | 0.4257 | 3.5589 | 不适用，单次默认训练 |
| GW-PTv3 exhaustive best H=400 | 0.4258 | 18.4044 | baseline |
| LiBRA formal deployable | 0.4280 | 6.6975 | 节省约 63.6% |

LiBRA formal deployable 相比 GW-PTv3 exhaustive best：

```text
HM: +0.0022
GPU-hours: 6.6975 vs 18.4044
节省: 1 - 6.6975 / 18.4044 = 63.6%
```

相比 GW-PTv3 default 单次训练：

```text
HM: +0.0023
GPU-hours: 6.6975 vs 3.5589
```

这个比较要谨慎表述：LiBRA 解决的是“五候选配置选择”问题，成本应主要和 GW exhaustive 五候选搜索比；不能说 LiBRA 比单次默认 GW 更省。

## 4. 数据来源

GW-PTv3：

```text
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/comparison_summary.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/metrics_per_candidate.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/metrics_per_split.csv
```

LiBRA formal regis1：

```text
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis1/final_metrics.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis1/cost_accounting.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis1/full_top3_diagnostics.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis1/same_budget_baselines.csv
```

## 5. 当前结论

当前可以保守得出：

1. GPU4 此刻没有负载是正常的，因为本轮任务已结束。
2. 中间的 GPU4 空载异常来自 full diagnostics 缺 reference full20 checkpoint，已经补跑修复。
3. 在 ScanNet200 5-shot regis1 上，LiBRA formal deployable 用约 6.70 GPU-hours 达到 HM 0.4280。
4. 相比 GW-PTv3 五候选 exhaustive search，LiBRA 在该 split 上节省约 63.6% candidate-selection GPU-hours，同时 HM 高约 0.22 pp。
5. 这仍只是 regis1 闭环，不能当作 full5 或跨数据集最终结论。

## 6. 下一步

如果继续推进正式对比，应先扩展 ScanNet200 5-shot regis2-regis5，仍按“一阶段验证通过再扩展”的纪律执行。每次启动后必须先确认真实 GPU 负载、日志 iteration/loss 增长，再进入阻塞等待。
