# 阶段汇报：Route32 本地 baseline 与 LFER/ACIL-inspired 最新汇总

生成时间：2026-06-03

## 0. 结论先行

当前可以形成一个比较清晰且更保守的阶段性结论：

```text
以 Route32 clean bs12 full5 本地复跑 GFS-VL 作为 baseline，
当前 frozen LFER/ULFR full5 在 1-shot 和 5-shot、ScanNet200 和 ScanNet++ 四个设置上 HM 均为正提升。

ACIL-inspired 部分不再是 direct analytic head replacement，
而是训练预算分配与候选预筛：ep15 约半成本生成候选近似，
再由 LFER/ULFR 做 label-free 风险路由。Route50/53 的 selective continuation 作为探索性证据保留，
不进入当前 frozen 主表。
```

文章当前最强亮点不是单纯“换了一个 head”，而是：

```text
1. 统一的 label-free routing 能在无 query/test label、无 HM/IoU feedback 下提升 HM；
2. ACIL-inspired 思想被改造成适配 dense 3D GFS-VL 的训练预算管理；
3. 在本地 clean bs12 GFS-VL full5 baseline 上，frozen full5 四个 shot-dataset HM 全部为正；
4. 候选训练成本可以通过 ep15 预筛降低约一半，并通过 BCS/LFER 进一步减少无效候选 full BP。
```

## 1. 当前 baseline 口径

以后本地实验默认 baseline 使用 `agent.md` 中已经注明的 Route32 clean bs12 full5 复跑结果。

来源：

```text
remote root = /duqifei/duqifei/fewshot
k1 summary = logs/route32_k1_gfsvl_baseline_full5/summary_route32_k1_gfsvl_baseline_full5_gpu45_20260602_run1.txt
k5 summary = logs/route32_k5_gfsvl_baseline_full5/summary_route32_k5_gfsvl_baseline_full5_gpu45_20260602_run1.txt
batch_size = 12
rcpl_similarity_chunk_size = 32768
done markers = 0 / 0
```

Route32 local GFS-VL baseline full5：

| shot | dataset | mIoU | Base | Novel | HM |
|---|---|---:|---:|---:|---:|
| 1-shot | ScanNet200 | 0.3644 | 0.6843 | 0.2791 | 0.3965 |
| 1-shot | ScanNet++ | 0.3590 | 0.6157 | 0.1879 | 0.2878 |
| 5-shot | ScanNet200 | 0.3864 | 0.6765 | 0.3091 | 0.4242 |
| 5-shot | ScanNet++ | 0.3657 | 0.6067 | 0.2050 | 0.3063 |

禁用口径：

```text
早期 baseline_original full5 错误复跑结果继续禁用。
尤其不要再使用：
ScanNet200 baseline_original full5 avg HM = 0.4320
ScanNet++ baseline_original full5 avg HM = 0.3372

原因：错误 batch size / 非原文一致 bs 口径。
```

## 2. 当前方法相对 Route32 local baseline 的主结果

这里的“当前方法”指 **frozen LFER/ULFR full5**，来源统一为 Route26 P4 replay / Route32 current summary。Route50/53 低尾补训后的 `0.40922` 不再作为主表结果，只作为探索性后续证据。

### 2.1 四个设置的 HM 总览

| shot | dataset | Route32 local GFS-VL HM | 当前方法 HM | Delta HM |
|---|---|---:|---:|---:|
| 1-shot | ScanNet200 | 0.3965 | 0.4042 | +0.0077 |
| 1-shot | ScanNet++ | 0.2878 | 0.3005 | +0.0127 |
| 5-shot | ScanNet200 | 0.4242 | 0.4472 | +0.0230 |
| 5-shot | ScanNet++ | 0.3063 | 0.3274 | +0.0211 |

结论：

```text
在新的本地 clean bs12 full5 baseline 口径下，
frozen LFER/ULFR full5 四个 HM 全部为正。
```

### 2.1.1 数据来源明细

Baseline 全部来自 Route32 clean bs12 full5：

| baseline item | source |
|---|---|
| 1-shot ScanNet200 0.3965 | `/duqifei/duqifei/fewshot/logs/route32_k1_gfsvl_baseline_full5/summary_route32_k1_gfsvl_baseline_full5_gpu45_20260602_run1.txt` |
| 1-shot ScanNet++ 0.2878 | `/duqifei/duqifei/fewshot/logs/route32_k1_gfsvl_baseline_full5/summary_route32_k1_gfsvl_baseline_full5_gpu45_20260602_run1.txt` |
| 5-shot ScanNet200 0.4242 | `/duqifei/duqifei/fewshot/logs/route32_k5_gfsvl_baseline_full5/summary_route32_k5_gfsvl_baseline_full5_gpu45_20260602_run1.txt` |
| 5-shot ScanNet++ 0.3063 | `/duqifei/duqifei/fewshot/logs/route32_k5_gfsvl_baseline_full5/summary_route32_k5_gfsvl_baseline_full5_gpu45_20260602_run1.txt` |

当前方法来源：

| setting | 当前 HM | source file | 说明 |
|---|---:|---|---|
| 1-shot ScanNet200 | 0.4042 | `tmp/route26_current/route26_p4_final_ulfr_replay.csv` 和 `tmp/route26_current/route26_p4_final_ulfr_summary.csv` | Route26 P4 frozen LFER/ULFR full5 replay |
| 1-shot ScanNet++ | 0.3005 | `tmp/route26_current/route26_p4_final_ulfr_replay.csv` 和 `tmp/route26_current/route26_p4_final_ulfr_summary.csv` | Route26 P4 frozen LFER/ULFR full5 replay |
| 5-shot ScanNet200 | 0.4472 | `tmp/route26_current/route26_p4_final_ulfr_replay.csv` 和 `tmp/route26_current/route26_p4_final_ulfr_summary.csv` | Route26 P4 full5 LFER/ULFR replay |
| 5-shot ScanNet++ | 0.3274 | `tmp/route26_current/route26_p4_final_ulfr_replay.csv` 和 `tmp/route26_current/route26_p4_final_ulfr_summary.csv` | Route26 P4 full5 LFER/ULFR replay |

1-shot ScanNet200 frozen HM = 0.4042 的组成：

| split | selected action | HM | source |
|---|---|---:|---|
| regis1 | `upr_ai095_nbmix_fgtight_expand125_bgcap2` | 0.4136 | Route26 P4 replay, from `route23_family_diag_regis1_scannet200` |
| regis2 | `upr_ai095_nbmix_fgtight` | 0.4128 | Route26 P4 replay, `route21_p6_reference` |
| regis3 | `BaseCW_0p50` | 0.4032 | Route26 P4 replay, frozen LFER/ULFR action |
| regis4 | `expand125_bgcap1` | 0.3871 | Route26 P4 replay, frozen LFER/ULFR action |
| regis5 | `expand125_bgcap1` | 0.4043 | Route26 P4 replay, frozen LFER/ULFR action |

```text
(0.4136 + 0.4128 + 0.4032 + 0.3871 + 0.4043) / 5 = 0.4042
```

1-shot ScanNet++ frozen HM = 0.30052 的组成：

| split | selected action | HM | source |
|---|---|---:|---|
| regis1 | `upr_ai095_nbmix_fgtight_expand1375_bgcap2` | 0.3144 | Route26 P4 replay, from `route23_family_diag_regis1_scannetpp` |
| regis2 | `upr_ai095_nbmix_fgtight` | 0.2695 | Route26 P4 replay, `route21_p6_reference` |
| regis3 | `expand125_bgcap1` | 0.3567 | Route26 P4 replay, frozen LFER/ULFR action |
| regis4 | `expand125_bgcap1` | 0.2733 | Route26 P4 replay, frozen LFER/ULFR action |
| regis5 | `upr_ai095_nbmix_fgtight` | 0.2887 | Route26 P4 replay, `route21_p6_reference` |

```text
(0.3144 + 0.2695 + 0.3567 + 0.2733 + 0.2887) / 5 = 0.30052
```

5-shot ScanNet200 当前 HM = 0.44718 的组成：

| split | selected action | HM | source |
|---|---|---:|---|
| regis1 | v3U_vs_v3J | 0.4444 | Route26 P4 replay, from `route25_k5_v3u_vs_v3j_pair_diag_scannet200_b12.csv` |
| regis2 | BudgetCW_top3 | 0.4478 | Route26 P4 replay, `route25_family_lfer_reference` |
| regis3 | CW_0.10 | 0.4578 | Route26 P4 replay, `route25_family_lfer_reference` |
| regis4 | CW_0.50 | 0.4446 | Route26 P4 replay, `route25_family_lfer_reference` |
| regis5 | v3U_vs_v3J | 0.4413 | Route26 P4 replay, from `route25_k5_v3u_vs_v3j_pair_diag_scannet200_b12.csv` |

```text
(0.4444 + 0.4478 + 0.4578 + 0.4446 + 0.4413) / 5 = 0.44718
```

5-shot ScanNet++ 当前 HM = 0.3274 的组成：

| split | selected action | HM | source |
|---|---|---:|---|
| regis1 | BudgetCW_top2 | 0.3381 | Route26 P4 replay, `route25_family_lfer_reference` |
| regis2 | v3U_vs_v3J | 0.3392 | Route26 P4 replay, from `route25_k5_v3u_vs_v3j_pair_diag_scannetpp_b12.csv` |
| regis3 | CW_0.50 | 0.3400 | Route26 P4 replay, `route25_family_lfer_reference` |
| regis4 | v3U_vs_v3J | 0.3184 | Route26 P4 replay, from `route25_k5_v3u_vs_v3j_pair_diag_scannetpp_b12.csv` |
| regis5 | v3U | 0.3013 | Route26 P4 replay, `route25_family_lfer_reference` |

```text
(0.3381 + 0.3392 + 0.3400 + 0.3184 + 0.3013) / 5 = 0.3274
```

### 2.2 四指标对比

| shot | dataset | method | mIoU | Base | Novel | HM |
|---|---|---|---:|---:|---:|---:|
| 1-shot | ScanNet200 | Route32 baseline | 0.3644 | 0.6843 | 0.2791 | 0.3965 |
| 1-shot | ScanNet200 | frozen LFER/ULFR | N/A | 0.6854 | 0.2905 | 0.4042 |
| 1-shot | ScanNet200 | delta | N/A | +0.0011 | +0.0114 | +0.0077 |
| 1-shot | ScanNet++ | Route32 baseline | 0.3590 | 0.6157 | 0.1879 | 0.2878 |
| 1-shot | ScanNet++ | frozen LFER/ULFR | N/A | 0.6337 | 0.1790 | 0.3005 |
| 1-shot | ScanNet++ | delta | N/A | +0.0180 | -0.0089 | +0.0127 |
| 5-shot | ScanNet200 | Route32 baseline | 0.3864 | 0.6765 | 0.3091 | 0.4242 |
| 5-shot | ScanNet200 | current LFER | 0.4064 | 0.6886 | 0.3311 | 0.4472 |
| 5-shot | ScanNet200 | delta | +0.0200 | +0.0121 | +0.0220 | +0.0230 |
| 5-shot | ScanNet++ | Route32 baseline | 0.3657 | 0.6067 | 0.2050 | 0.3063 |
| 5-shot | ScanNet++ | current LFER | 0.3747 | 0.5982 | 0.2256 | 0.3274 |
| 5-shot | ScanNet++ | delta | +0.0090 | -0.0085 | +0.0206 | +0.0211 |

注意：

```text
1-shot 的 Route26 frozen summary 没有完整记录 mIoU 字段，因此 1-shot 四指标表中 mIoU 写为 N/A。
主表以 HM 为主，Base/Novel 作为校准参考。

Route50/53 的 1-shot ScanNet200 0.40922 属于探索性 low-tail continuation aggregate，
不进入当前 frozen 主表。
```

## 3. 刚完成的 Route53 实验

Route53 目的：

```text
验证 ACIL-inspired tiny continuation budget 是否能修复 ScanNet200 1-shot regis4 低尾。
```

运行纪律：

```text
GPU = 6, 7
batch_size = 12
stage3e2: GPU6, extra epoch = 2
stage3e3: GPU7, extra epoch = 3
已确认 GPU6/GPU7 有真实负载，不是空跑。
当前 GPU6/GPU7 已空载，done status = 0。
```

结果：

| branch | extra epoch | mIoU | Base | Novel | HM | 判断 |
|---|---:|---:|---:|---:|---:|---|
| stage3e2 | 2 | 0.3717 | 0.6917 | 0.2864 | 0.4050 | 可部署 |
| stage3e3 | 3 | 0.3627 | 0.7005 | 0.2726 | 0.3925 | 拒绝 |

关键机制判断：

```text
2 epoch 能恢复 Novel 并提升 HM；
3 epoch 继续强化 Base，但 Novel 明显下降，HM 反而崩。

这说明 ACIL-inspired 加速不是“训练越少越好”或“继续训练越多越好”，
而是诊断驱动的 budget allocation：
只给可恢复低尾 split 适量预算，并由 LFER/base-floor veto 阻止过训和跨数据集误伤。
```

Route53 对 1-shot ScanNet200 的影响：

```text
使用 stage3e2 替换 regis4 后：
1-shot ScanNet200 探索性 low-tail continuation aggregate HM = 0.40922
相对 Route32 local baseline 0.3965：+0.01272
相对 paper GFS-VL 1-shot 0.4092：约 +0.00002
该数值不进入当前 frozen 主表，只作为下一步可冻结验证的候选结果。
```

## 4. ACIL-inspired 加速证据

Route30 短训加速复盘显示：

| candidate group | dataset | ep15 HM | full20 HM | wall ratio |
|---|---|---:|---:|---:|
| BCS-best | ScanNet200 | 0.4004 | 0.4134 | 0.534 |
| BCS-best | ScanNet++ | 0.3125 | 0.3143 | 0.443 |
| fgtight | ScanNet200 | 0.3997 | 0.4064 | 0.535 |
| fgtight | ScanNet++ | 0.2880 | 0.2940 | 0.447 |

平均：

```text
平均 wall ratio ≈ 0.496
约等价于候选短训阶段 wall-clock 减少 50.4%
```

但结论必须写稳：

```text
ep15 不能无条件替代 full20；
ep15 是候选预筛 / 粗排工具。

最终高精度仍依赖：
BCS top2/pass screening
selective full20 / tiny continuation
LFER/ULFR final routing
```

Route29 BCS 候选筛选也支持“少训无效候选”：

| scope | keep/pass | decision accuracy | mean deployed delta | training reduction |
|---|---:|---:|---:|---:|
| large candidate pool top2 | top2/10 | best hit = 1.000 | +0.0111 | 0.800 |
| k1 small pool gate | 0.417 | 0.750 | +0.0056 | 0.583 |
| k5 v3U vs reference gate | 0.400 | 0.900 | +0.0054 | 0.600 |
| all candidate pass gate | 0.405 | 0.857 | +0.0031 | 0.595 |

可以写成：

```text
ACIL-inspired acceleration reduces the cost of candidate exploration in two ways:
1. ep15 short training gives a half-cost candidate approximation;
2. BCS/LFER screening avoids full BP on many low-value or risky candidates.
```

## 5. 当前文章亮点

### 5.1 方法亮点

当前文章可以围绕下面三点讲：

```text
LFER/ULFR:
  一个 label-free diagnostic-adaptive routing 框架。
  不使用 dataset id、split id、query label、test label、validation label 或 HM/IoU feedback。
  只使用 support diagnostics 与 unlabeled query logits。

ACIL-inspired acceleration:
  不照搬 ACIL 的 closed-form classifier direct replacement。
  因为 dense 3D segmentation 需要保持 base-novel logit geometry。
  我们把 ACIL 的低成本更新思想转化成候选训练预算分配。

BCS + selective continuation:
  先筛候选，少训无效 full BP；
  再对可恢复低尾 split 给极小补训预算；
  最后由 LFER veto 保护 ScanNet++ 和 5-shot 不被误伤。
```

### 5.2 结果亮点

以 Route32 local GFS-VL full5 为 baseline：

```text
1-shot ScanNet200 HM: 0.3965 -> 0.4042, +0.77pp
1-shot ScanNet++  HM: 0.2878 -> 0.3005, +1.27pp
5-shot ScanNet200 HM: 0.4242 -> 0.4472, +2.30pp
5-shot ScanNet++  HM: 0.3063 -> 0.3274, +2.11pp
```

这比之前“相对 paper / 相对旧 local baseline”混合口径更清楚：

```text
当前主表建议使用 Route32 local clean bs12 full5 baseline。
paper GFS-VL 指标保留为外部参考。
```

### 5.3 机制亮点

Route53 的 stage3e2/stage3e3 对比非常适合写机制：

```text
多 2 epoch 有效；
多 3 epoch 伤 Novel。

说明 GFS-VL 的后期训练不是简单收敛问题，
而是 base-novel calibration 的精细平衡问题。
我们的贡献是用 label-free diagnostics 管理这个平衡，
不是盲目缩短或延长训练。
```

## 6. 可写入论文的表述

英文口径：

```text
Instead of directly replacing dense GFS-VL adaptation with a closed-form analytic head,
we reinterpret the ACIL principle as a candidate-training budget allocator.
The proposed pipeline first obtains low-cost candidate approximations,
then uses label-free diagnostics to screen risky candidates and allocate additional
training only to recoverable low-tail cases.
Combined with LFER, the accelerated pipeline improves HM over our clean local
GFS-VL reproduction across both datasets and both 1-shot and 5-shot settings,
while reducing the candidate-training wall-clock of the pre-screening stage by
approximately 50%.
```

中文口径：

```text
我们没有直接用 ACIL 解析头替代 GFS-VL 的 dense adaptation。
相反，我们将 ACIL 的低成本更新思想转化为候选训练预算分配：
用约半成本的短训进行候选预筛，再通过 LFER 的无标签诊断决定哪些候选需要补训、哪些候选应被拒绝。
在 Route32 clean bs12 本地 GFS-VL full5 baseline 上，该流程在 1-shot 和 5-shot、ScanNet200 和 ScanNet++ 四个设置中均获得 HM 正提升。
```

## 7. 当前限制与下一步

当前限制：

```text
1. ep15 不能直接宣称替代 full20；
2. Route50/53 给出的 1-shot ScanNet200 0.40922 是探索性 per-split continuation aggregate，不进入当前 frozen 主表；
3. ScanNet++ 的额外训练容易伤，必须继续由 LFER/base-floor veto 保护；
4. 5-shot ScanNet++ 当前 HM 提升明显，但 Base 相对 Route32 baseline 有 -0.0085 的 trade-off，需要在论文中同时报告 Base/Novel/HM。
```

下一步建议：

```text
1. 把 Route32 local baseline 固定为所有本地实验主对比；
2. 主表优先报告 Route32 baseline vs frozen LFER/ULFR full5；
3. 论文中把 ACIL-inspired 写成 efficiency contribution，而不是 direct head replacement；
4. 如果时间允许，可补一个 frozen final manifest / unified replay，把 Route50/53 低尾补训组合预先固定后再验证；通过前不要放主表；
5. 不再对 ScanNet++ 做额外 continuation，保持 LFER veto。
```
