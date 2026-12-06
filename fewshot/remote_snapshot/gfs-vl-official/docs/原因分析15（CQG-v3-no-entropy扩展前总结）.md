# 原因分析15：CQG-v3 no-entropy 扩展前总结

生成时间：2026-05-13

本文整理当前已完成的 `CQG-v3 point` 与 `CQG-v3 no-entropy` 结果，并给出下一步全量训练安排。注意：本文里的 ScanNet200 CQG 结果目前仍是 `regis1` 单点结果，不能直接替代 5-regis 平均结论。

## 1. 已完成结果

### 1.1 ScanNet200 regis1

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 |
| Risk-Gated Entropy v2 regis1 | 0.4046 | 0.6776 | 0.3318 | 0.4455 | 0.5465 | 0.8196 |
| Risk-Gated Entropy v2 5-regis avg | 0.4020 | 0.6780 | 0.3284 | 0.4425 | 0.5561 | 0.8149 |
| CQG-v3 point regis1 | 0.4003 | 0.6798 | 0.3257 | 0.4404 | 0.5497 | 0.8148 |
| CQG-v3 no-entropy regis1 | 0.4022 | 0.6835 | 0.3272 | 0.4425 | 0.5453 | 0.8189 |

差值统一写成百分点：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| no-entropy - point | +0.19 | +0.37 | +0.15 | +0.21 | -0.44 | +0.41 |
| no-entropy - Risk-Gated v2 regis1 | -0.24 | +0.59 | -0.46 | -0.30 | -0.12 | -0.07 |
| point - Risk-Gated v2 regis1 | -0.43 | +0.22 | -0.61 | -0.51 | +0.32 | -0.48 |
| no-entropy regis1 - baseline 5-regis avg | +0.91 | +0.45 | +1.03 | +1.05 | -0.32 | +0.64 |

ScanNet200 的结论是：`CQG-v3 no-entropy` 比 `CQG-v3 point+entropy` 更稳，但还没有超过 `Risk-Gated Entropy v2 regis1`。它对 Base/allAcc 更友好，对 Novel/HM 略弱。

### 1.2 ScanNet++

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| ScanNet++ baseline regis1 | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 |
| ScanNet++ Risk-Gated v2 regis1 | 0.3725 | 0.6178 | 0.2089 | 0.3123 | 0.4808 | 0.8058 |
| ScanNet++ CQG-v3 point regis1 | 0.3590 | 0.5843 | 0.2088 | 0.3077 | 0.4915 | 0.7859 |
| ScanNet++ CQG-v3 no-entropy regis1 | 0.3770 | 0.6146 | 0.2186 | 0.3225 | 0.5097 | 0.8063 |

差值：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| no-entropy - baseline | -0.07 | -0.45 | +0.19 | +0.14 | +3.48 | -2.23 |
| no-entropy - Risk-Gated v2 | +0.45 | -0.32 | +0.97 | +1.02 | +2.89 | +0.05 |
| no-entropy - point | +1.80 | +3.03 | +0.98 | +1.48 | +1.82 | +2.04 |

ScanNet++ 的结论更明确：`point+entropy` 不适合继续扩展，`no-entropy` 明显更健康。它仍然没有解决 allAcc 低于 baseline 的问题，但已经把 mIoU/HM 拉回 baseline 附近，并让 Novel/HM 有小幅正信号。

## 2. 底层原因分析

### 2.1 CQG 后 entropy 的边际收益变小

`CQG-v3 point` 的目标是先过滤 candidate，再对留下的点做 entropy sharpening。但日志显示 CQG 后候选覆盖已经很低，尤其 ScanNet++ 上多数 baseline ignore 区域仍然保持 ignore。此时 entropy 不再是“大量弱监督的校准器”，而是在少量候选点上放大残余偏差。

这解释了两个现象：

1. ScanNet200 上 `point+entropy` 没有超过 `no-entropy`。
2. ScanNet++ 上 `point+entropy` 比 `no-entropy` 明显差。

换句话说，CQG 把候选量压小以后，继续加 entropy 的收益上限下降，但错误放大的风险还在。

### 2.2 ScanNet200 和 ScanNet++ 的最优策略不完全一致

ScanNet200 当前最好版本仍是 `Risk-Gated Entropy v2 5-regis avg`。它没有使用 CQG 这么强的点级过滤，因此保留了更多 candidate 覆盖；轻量 entropy + 风险门控可以转化成 Novel/HM 的净收益。

但 ScanNet++ 上同样的 entropy 思路会伤 Base/allAcc。原因仍然是数据集层面的 candidate quality 差异：

- ScanNet++ baseline ignore 区域更大；
- 家具类和结构类边界更混；
- table/chair/cabinet/office chair 这类高频类对 allAcc 权重很敏感；
- 错候选一旦被 entropy 推尖，会改变共享 backbone/classifier 的边界。

因此，ScanNet200 上“轻量 entropy 有用”，不等价于 ScanNet++ 上“entropy 也有用”。

### 2.3 no-entropy 的价值是稳定性，不是强涨点

`CQG-v3 no-entropy` 的核心价值是止损：保留 baseline hard pseudo-label，不让 partial-label 分支覆盖已有强监督，同时去掉最容易放大错误的 entropy 项。

它的问题也很清楚：新增监督太少。ScanNet++ regis1 里它能让 Novel/HM 略高于 baseline，但 allAcc 仍低 `-2.23pp`。这说明当前 candidate gate 太保守，尚不足以提供大幅涨点。

所以 no-entropy 不是最终方法形态，更像是一个稳定基线：

```text
它回答的是：只保留 CQG 过滤后的 partial/singleton 信号，去掉 entropy 后，跨 regis 是否仍有稳定正信号？
```

只有这个问题回答清楚，后续才值得继续做 teacher/region gate。

## 3. 当前判断

第一，`CQG-v3 point+entropy` 不应继续全量扩展。ScanNet++ regis1 已经足够说明它会系统性伤 Base/allAcc。

第二，`CQG-v3 no-entropy` 是当前最适合扩成 5-regis 的 CQG 版本。它不是因为涨点最大，而是因为跨数据集风险最低。

第三，ScanNet200 单 regis 上 no-entropy 低于 Risk-Gated v2 regis1 `-0.24pp mIoU / -0.30pp HM`，所以不能期待它必然超过 v2 5-regis。全量扩展的意义是验证稳定性和方差，而不是直接宣布新 SOTA。

第四，ScanNet++ 的关键验收标准不是只看 Novel/HM。allAcc 必须同时纳入，因为当前损失主要发生在高频 base 区域。

## 4. 下一步行动

下一步执行 `CQG-v3 no-entropy` 的完整 5-regis 链，覆盖 ScanNet200 与 ScanNet++。

执行顺序：

```text
1. ScanNet200 no-entropy regis1  已完成，纳入链状态
2. ScanNet++  no-entropy regis1  已完成，纳入链状态
3. ScanNet200 no-entropy regis2
4. ScanNet200 no-entropy regis3
5. ScanNet200 no-entropy regis4
6. ScanNet200 no-entropy regis5
7. ScanNet++  no-entropy regis2  从已有中断 checkpoint 继续
8. ScanNet++  no-entropy regis3
9. ScanNet++  no-entropy regis4
10. ScanNet++ no-entropy regis5
```

初始化规则：

```text
ScanNet200 regis1-5: 从对应 lossfix checkpoint 初始化；
ScanNet++ regis1: 从已完成 baseline regis1 初始化结果复用；
ScanNet++ regis2-5: 从对应 baseline checkpoint 初始化；
已存在未完成 checkpoint 的 stage 优先 resume。
```

训练规则继续沿用现有 supervisor：

```text
bs 初始 12；
OOM 后 fallback 到 bs=2；
recovery ladder = 2,4,6,8,10,12；
空闲时允许直接升到 12；
epoch rebatch 启用 checkpoint wait，避免 .pth.tmp 被 SIGTERM 打断；
GPU 在 0/1 之间自动选择，综合显存和计算负载。
```

最终汇总时只接受完整 5-regis 平均。单 regis 只能用于诊断，不再单独作为最终涨点结论。

## 5. 数据来源

- `scannet200_k5_rcpl_cqg_v3_point_regis1_from_lossfix_restart_20260513_attempt01_bs12_chunk32768/train.log`
- `scannet200_k5_rcpl_cqg_v3_no_entropy_regis1_from_lossfix_20260513_attempt04_bs12_chunk32768/train.log`
- `scannetpp_k5_rcpl_cqg_v3_point_regis1_from_baseline_confcalib_20260513_attempt01_bs12_chunk32768/train.log`
- `scannetpp_k5_rcpl_cqg_v3_no_entropy_regis1_from_baseline_restart_20260513_attempt01_bs12_chunk32768/train.log`
- `原因分析12（阶段性总结-Risk-Gated Entropy v2）.md`
- `原因分析14（CQG-v3-no-entropy阶段总结）.md`
