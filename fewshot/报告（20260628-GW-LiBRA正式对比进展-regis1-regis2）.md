# GW-PTv3 vs LiBRA 正式同 benchmark 对比进展（regis1-regis2）

## 1. 当前范围

本报告只覆盖：

- dataset：ScanNet200
- shot：5-shot
- splits：regis1、regis2
- benchmark：GFS-VL / Pointcept / PTv3
- GPU：4/5/6/7
- batch size：12

不能把这里的结果当作 full5，也不能与旧 ScanNet20 migration 结果混成主表。

## 2. 已完成内容

regis1：

- GW-PTv3 H={100,150,180,250,400} exhaustive search 已完成。
- LiBRA formal routed selection 已完成。

regis2：

- LiBRA formal routed selection 已完成。
- 五个 short5 candidate、reference short5、selected candidate full20、reference full20、short diagnostics、full diagnostics、final route、final metrics、cost accounting 均已完成。
- 当前还没有 regis2 的 GW-PTv3 H-search，因此 regis2 暂不能与 GW exhaustive 做同 split 精度/时间主对比。

## 3. GPU 与运行真实性

regis2 全流程每个训练阶段启动后均检查：

- PID 存活；
- `tools/train.py` 子进程存在；
- 命令中 `batch_size=12`；
- full20 continuation 含 `resume=True weight=...short5...model_last.pth`；
- 日志从 `Train: [6/20]` 开始，说明从 epoch5 续训；
- 日志持续出现 `Train: ... loss`；
- GPU4/5/6/7 对应显存和 util 有实际变化；
- 未发现 OOM/Traceback。

当前 GPU4/5/6/7 为空载，原因是 regis2 当前阶段已经结束，不是空跑。

## 4. regis1 结果

### GW-PTv3 regis1

| 方法 | HM | GPU-hours |
|---|---:|---:|
| GW-PTv3 default H=180 | 0.4257 | 3.5589 |
| GW-PTv3 exhaustive best H=400 | 0.4258 | 18.4044 |

### LiBRA regis1

| 项目 | 结果 |
|---|---:|
| short route selected | c05 / `nbmix_fgtight_halo_bgcap2` |
| final deployed action | reference fallback / `baseline_original_k5` |
| HM | 0.4280 |
| deployable candidate-selection GPU-hours | 6.6975 |

regis1 上，LiBRA formal deployable 相比 GW-PTv3 exhaustive best：

```text
HM: +0.0022
GPU-hours: 6.6975 vs 18.4044
candidate-selection cost saving: 63.6%
```

注意：`short-lock no-FR` 的 c05 HM 是 0.4313，但它是 analysis-only，对主结果不能替代 frozen deployable protocol。

## 5. regis2 结果

### LiBRA regis2

| 项目 | 结果 |
|---|---:|
| short route selected | c02 / `ps055_aioff` |
| final deployed action | c02 / `ps055_aioff` |
| deployed source | full_gate |
| selected candidate full20 HM | 0.4128 |
| reference full20 HM | 0.4391 |
| deployable candidate-selection GPU-hours | 7.2581 |

regis2 的 frozen deployable route 出现失败：

```text
LiBRA deployed HM: 0.4128
reference HM:      0.4391
gap:              -0.0263
```

这说明当前 full_gate 对 regis2 的 classwise calibration action 过于乐观，不能直接扩展到 regis3-regis5 或 full5。

## 6. regis2 失败原因

regis2 full diagnostics 对 c02 的无标签特征是：

```text
delta_novel_mass = -0.0660
delta_entropy    = -0.1759
delta_abs_margin = +0.0581
rb2n             = 0.0093
rhbf             = 0.00037
full_gate_pass   = true
```

从现有 gate 看，它将“novel mass 下降、entropy 下降、margin 上升、base-to-novel flip 很低”解释为更稳定，因此通过 c02。

但真实 metric 显示：

- candidate 的 Base 很高：0.6777；
- candidate 的 Novel 明显低：0.2968；
- reference 的 Novel 更高：0.3262；
- 因此 HM 被 Novel 端拖低。

机制上，这不是 OOM 或训练失败，而是 label-free diagnostics 的几何误判：

1. c02 是 classwise calibration 类动作，容易让预测更 confident；
2. entropy 下降和 margin 上升不一定代表 novel 端变好，可能只是 base/seen pattern 更强；
3. `delta_novel_mass=-0.0660` 已经提示 novel mass 大幅收缩，但当前 gate 把它仍视为允许范围；
4. full_gate 缺少“novel mass excessive contraction veto”，导致 reference 明显更强时仍选择 candidate。

## 7. 当前结论

可以说：

1. regis1 上 LiBRA formal deployable 取得了比 GW-PTv3 exhaustive best 更高 HM，并显著减少 candidate-selection GPU-hours。
2. regis2 上当前 frozen full_gate 失败，说明现规则还不能宣称跨 split 稳定。
3. regis2 失败不是训练调度或 GPU 问题，而是 router 对 classwise calibration 的无标签风险判断不足。

不能说：

1. ScanNet200 5-shot full5 已完成。
2. LiBRA 已在所有 split 上稳定优于 GW-PTv3。
3. 当前 full_gate 可以直接作为最终论文主规则。

## 8. 下一步建议

在继续 regis3-regis5 前，应先做一个很小的规则修复验证：

```text
Novel-Contraction Veto:
若 full diagnostics 中 delta_novel_mass < -0.05，
则不允许部署 candidate，回退 reference。
```

这个 veto 的依据不是 HM，而是 regis2 暴露出的系统性模式：candidate 让 novel mass 明显收缩，虽然 entropy/margin 看起来更稳，但 HM 实际被 Novel 端拖低。

需要验证：

- 在 regis1 上，c05 的 `delta_novel_mass=+0.0035`，不会触发 veto，仍 reference fallback；
- 在 regis2 上，c02 的 `delta_novel_mass=-0.0660`，触发 veto，回退 reference，HM 从 0.4128 修正为 0.4391；
- 这个规则只使用无标签 diagnostics，不读 HM/IoU；
- 然后再进入 regis3 小规模验证。

若该 veto 通过 regis1/regis2 sanity，再继续跑 regis3，而不是直接挂 regis3-regis5。

## 9. 数据来源

regis1：

```text
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis1/final_metrics.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis1/cost_accounting.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis1/route_manifest.jsonl
```

regis2：

```text
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis2/final_metrics.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis2/cost_accounting.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis2/full_top3_diagnostics.csv
/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/libra_formal_regis2/route_manifest.jsonl
```
