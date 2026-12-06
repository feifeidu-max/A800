# GW-PTv3 vs LiBRA-3D 同 benchmark 阶段报告：regis1-regis2 与 Novel-Contraction Veto 回放

生成时间：2026-06-29

## 1. 当前范围

本报告只覆盖同一 benchmark 下的正式对比进展：

- Dataset：ScanNet200
- Shot：5-shot
- Splits：regis1、regis2
- Backbone/protocol：GFS-VL / Pointcept / PTv3
- GPU：物理 GPU 4/5/6/7
- Batch size：12

本报告不混用旧的 ScanNet20 migration 结果，也不把当前结果称为 full5。

## 2. GPU 与任务状态

当前远端 GPU 状态：

```text
GPU4: 1 MB, util 0%
GPU5: 1 MB, util 0%
GPU6: 4 MB, util 0%
GPU7: 4 MB, util 0%
```

这表示当前阶段任务已经结束，而不是训练空跑。regis2 的 GW-PTv3 H400 已经补跑完成，启动时确认过 PID、训练迭代、日志 loss 与 GPU4 真实显存负载。

## 3. GW-PTv3 H-search 结果

### regis1

| 方法 | HM | GPU-hours |
|---|---:|---:|
| GW-PTv3 default H=180 | 0.4257 | 3.5589 |
| GW-PTv3 exhaustive best H=400 | 0.4258 | 18.4044 |

H-grid 收益只有 +0.0001 HM，说明当前 GW-PTv3 adapted baseline 的 H 敏感性很弱。

### regis2

| H | HM | GPU-hours |
|---:|---:|---:|
| 100 | 0.4334 | 3.7553 |
| 150 | 0.4337 | 3.7436 |
| 180 default | 0.4335 | 3.7283 |
| 250 | 0.4336 | 3.7394 |
| 400 | 0.4334 | 3.6000 |

regis2 exhaustive best 是 H=150，HM=0.4337；相比 default H=180 只高 +0.0002 HM。五候选 exhaustive 总成本为 18.5667 GPU-hours。

## 4. Frozen LiBRA-3D 结果

| split | deployed source | action | HM | deployable GPU-hours | 对 GW exhaustive best |
|---|---|---|---:|---:|---:|
| regis1 | reference_fallback | baseline_original_k5 | 0.4280 | 6.6975 | +0.0022 |
| regis2 | full_gate | ps055_aioff | 0.4128 | 7.2581 | -0.0209 |

regis1 结论是正的：LiBRA deployable 以 6.6975 GPU-hours 超过 GW exhaustive best 0.0022 HM，candidate-selection 成本节省约 63.6%。

regis2 结论是负的：旧 frozen full_gate 误选 classwise calibration candidate，HM 从 reference 的 0.4391 掉到 0.4128。这个失败不能掩盖，必须作为 router 风险样本处理。

## 5. regis2 失败机制

regis2 被选中的 c02 / `ps055_aioff` full diagnostics：

```text
delta_novel_mass = -0.0660
delta_entropy    = -0.1759
delta_abs_margin = +0.0581
rb2n             = 0.0093
rhbf             = 0.00037
full_gate_pass   = true
```

旧 full_gate 把 entropy 降低、margin 上升、base-to-novel flip 很低解释为稳定信号。但这里真实发生的是 novel mass 明显收缩，candidate 变得更 confident，却牺牲了 Novel：

| model | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| selected candidate c02 | 0.3770 | 0.6777 | 0.2968 | 0.4128 |
| reference fallback | 0.3989 | 0.6713 | 0.3262 | 0.4391 |

所以问题不是训练失败，而是 label-free router 对 classwise calibration 的“过度自信但 Novel 收缩”缺少 veto。

## 6. Novel-Contraction Veto 回放

新增只读回放脚本：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/scripts/replay_gw_libra_novel_contraction_veto.py
```

输出：

```text
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/novel_contraction_veto_replay.csv
```

规则：

```text
如果 full diagnostics 中 delta_novel_mass < -0.05，
则 veto candidate，回退 reference。
```

该规则只使用无标签 diagnostics，不读取 HM、IoU、dataset id、split id 或 query/test labels。

| split | old HM | delta_novel_mass | veto | replay action | replay HM | 变化 |
|---|---:|---:|---|---|---:|---:|
| regis1 | 0.4280 | +0.0035 | 否 | 保持 reference fallback | 0.4280 | +0.0000 |
| regis2 | 0.4128 | -0.0660 | 是 | reference fallback | 0.4391 | +0.0263 |

这说明 Novel-Contraction Veto-v1 在 regis1/regis2 sanity 上满足两个条件：

- 不破坏 regis1 的已有正结果；
- 修复 regis2 的旧 full_gate 失败。

但这仍然是 replay 证据，不是已经冻结的正式主结果。下一步若继续推进，应把该 veto 固化为下一版 router，并在 regis3 先做小规模验证。

## 7. 当前可说与不可说

可以说：

- GW-PTv3 regis1/regis2 的 H-search 已完成，且 H-grid 带来的 HM 收益极小。
- LiBRA frozen 在 regis1 显著省 GPU-hours 且 HM 略高于 GW exhaustive best。
- LiBRA frozen 在 regis2 失败，暴露出 classwise calibration 下 Novel 收缩的 router 风险。
- Novel-Contraction Veto-v1 用无标签诊断可在 replay 中修复 regis2，且不影响 regis1。

不能说：

- ScanNet200 5-shot full5 已完成。
- 当前 frozen LiBRA 已跨 split 稳定优于 GW。
- veto-v1 已经是正式主协议结果。

## 8. 下一步建议

不要直接挂 regis3-regis5。先做下一版 router 的 regis3 单 split 验证：

1. 将 Novel-Contraction Veto-v1 固化到下一轮 LiBRA route-final 逻辑。
2. 只跑 ScanNet200 5-shot regis3。
3. 启动前确认 batch_size=12、GPU 分配、日志路径和候选池。
4. 任务启动后必须确认 PID、真实训练迭代、loss、GPU4-7 显存/利用率，再进入阻塞等待。
5. regis3 完成后比较：
   - frozen/veto selected vs reference；
   - selected vs GW-PTv3 default/exhaustive，若 GW regis3 尚无结果，则先只做 LiBRA 内部风险判断；
   - delta_novel_mass 是否继续是有效风险信号。

只有 regis3 也证明 veto 不伤害结果，才进入 regis4/regis5 或更完整的 full5。

## 9. 数据来源

```text
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/metrics_per_split.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/gpu_hours.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/novel_contraction_veto_replay.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis1/final_metrics.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis1/cost_accounting.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis2/final_metrics.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis2/cost_accounting.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis2/full_top3_diagnostics.csv
```
