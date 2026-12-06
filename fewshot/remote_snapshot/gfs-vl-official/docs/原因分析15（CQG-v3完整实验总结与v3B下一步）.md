# 原因分析15：CQG-v3 完整实验总结与 v3B 下一步

生成时间：2026-05-14

本文承接：

- `行动路线2（Candidate Quality Gate v3轻量实验路线）.md`
- `原因分析13（全网论文调研-Candidate Quality Gate v3）.md`
- `原因分析14（CQG-v3-no-entropy阶段总结）.md`

当前 `CQG-v3 no-entropy` 已经完成 ScanNet200 `regis1-5` 和 ScanNet++ `regis1-5`。因此可以把上一版只基于单 regis 的判断升级成完整 5-regis 结论。

## 1. 结论先行

`CQG-v3 no-entropy` 在 ScanNet200 上是当前最强的轻量版本，但在 ScanNet++ 上没有转正。

ScanNet200 5-regis 平均：

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 |
| Risk-Gated Entropy v2 5-regis avg | 0.4020 | 0.6780 | 0.3284 | 0.4425 | 0.5561 | 0.8149 |
| CQG-v3 no-entropy 5-regis avg | 0.4049 | 0.6878 | 0.3294 | 0.4455 | 0.5545 | 0.8190 |

ScanNet200 差值（百分点）：

| 对比 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| CQG no-entropy - baseline | +1.18 | +0.88 | +1.26 | +1.35 | +0.60 | +0.65 |
| CQG no-entropy - Risk-Gated v2 | +0.29 | +0.99 | +0.10 | +0.30 | -0.16 | +0.41 |

ScanNet++ 5-regis 平均：

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| baseline 5-regis avg | 0.3876 | 0.6219 | 0.2315 | 0.3372 | 0.4923 | 0.8264 |
| CQG-v3 no-entropy 5-regis avg | 0.3729 | 0.6085 | 0.2158 | 0.3184 | 0.4932 | 0.8029 |
| CQG no-entropy - baseline（百分点） | -1.48 | -1.33 | -1.56 | -1.87 | +0.09 | -2.35 |

这个结果把当前路线的分界线划得很清楚：

```text
ScanNet200：点级 CQG + 关闭 entropy 是正收益，且超过 Risk-Gated v2。
ScanNet++：点级 CQG + 关闭 entropy 仍然伤 Base/allAcc，说明问题已经不只是 entropy sharpening。
```

## 2. 完整结果

### 2.1 ScanNet200 CQG-v3 no-entropy

| regis | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| regis1 | 0.4022 | 0.6835 | 0.3272 | 0.4425 | 0.5453 | 0.8189 |
| regis2 | 0.4059 | 0.6887 | 0.3305 | 0.4467 | 0.5696 | 0.8180 |
| regis3 | 0.4099 | 0.6932 | 0.3343 | 0.4511 | 0.5462 | 0.8219 |
| regis4 | 0.4032 | 0.6815 | 0.3289 | 0.4437 | 0.5562 | 0.8175 |
| regis5 | 0.4033 | 0.6923 | 0.3262 | 0.4435 | 0.5551 | 0.8186 |
| 5-regis avg | 0.4049 | 0.6878 | 0.3294 | 0.4455 | 0.5545 | 0.8190 |

对 baseline 的百分点差：

| regis | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| regis1 | +2.45 | +1.49 | +2.71 | +2.82 | +2.53 | +1.10 |
| regis2 | +0.78 | +0.83 | +0.77 | +0.88 | +1.00 | +0.30 |
| regis3 | +1.85 | +1.13 | +2.03 | +2.11 | -0.64 | +1.26 |
| regis4 | +1.27 | +0.29 | +1.52 | +1.47 | +0.21 | +0.56 |
| regis5 | -0.45 | +0.68 | -0.75 | -0.54 | -0.09 | +0.01 |

regis5 是唯一 mIoU/HM 回退的 split，但它的 allAcc 和 Base 没有崩。5-regis 平均仍然稳过 baseline 和 v2，说明 ScanNet200 的 no-entropy 正收益不是单 split 偶然。

### 2.2 ScanNet++ CQG-v3 no-entropy

| regis | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| regis1 | 0.3770 | 0.6146 | 0.2186 | 0.3225 | 0.5097 | 0.8063 |
| regis2 | 0.3657 | 0.6063 | 0.2053 | 0.3067 | 0.4692 | 0.8066 |
| regis3 | 0.3879 | 0.6282 | 0.2277 | 0.3342 | 0.4898 | 0.8159 |
| regis4 | 0.3822 | 0.6057 | 0.2333 | 0.3368 | 0.5119 | 0.8154 |
| regis5 | 0.3516 | 0.5878 | 0.1942 | 0.2920 | 0.4852 | 0.7702 |
| 5-regis avg | 0.3729 | 0.6085 | 0.2158 | 0.3184 | 0.4932 | 0.8029 |

对 baseline 的百分点差：

| regis | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| regis1 | -0.07 | -0.45 | +0.19 | +0.14 | +3.48 | -2.23 |
| regis2 | -1.91 | -0.98 | -2.53 | -2.89 | -2.16 | -2.07 |
| regis3 | -0.68 | +1.83 | -2.35 | -2.16 | -0.10 | -0.83 |
| regis4 | -1.20 | -2.91 | -0.05 | -0.50 | +2.30 | -1.78 |
| regis5 | -3.52 | -4.16 | -3.08 | -3.95 | -3.08 | -4.86 |

ScanNet++ 的失败不是只有 regis5。regis1 看起来几乎打平，但 allAcc 仍低 `-2.23pp`；regis2、regis5 全面下滑；regis3 虽然 Base 涨了，但 Novel/HM 掉。完整平均说明 no-entropy 只能缓解 point+entropy 的伤害，不能真正解决 ScanNet++ 的 candidate 质量问题。

## 3. 类别层面的信号

ScanNet200 相对 baseline 的 5-regis 类均值提升主要来自：

| 类别 | baseline IoU | CQG no-entropy IoU | 差值（百分点） |
|---|---:|---:|---:|
| lamp | 0.3074 | 0.3884 | +8.11 |
| book | 0.1911 | 0.2685 | +7.73 |
| toilet | 0.5621 | 0.6337 | +7.16 |
| shower wall | 0.2591 | 0.3192 | +6.01 |
| shower curtain | 0.3771 | 0.4281 | +5.09 |
| cabinet | 0.2854 | 0.3316 | +4.62 |

主要失血类：

| 类别 | baseline IoU | CQG no-entropy IoU | 差值（百分点） |
|---|---:|---:|---:|
| tv | 0.7460 | 0.6721 | -7.40 |
| box | 0.2015 | 0.1612 | -4.02 |
| shoe | 0.1920 | 0.1606 | -3.14 |
| radiator | 0.2371 | 0.2092 | -2.79 |
| bag | 0.0433 | 0.0211 | -2.22 |

这说明 ScanNet200 的收益来自“多个中小类和结构类共同补强”，不是单个类暴涨。`tv/radiator/bag` 仍然是风险类，后续如果要继续优化 ScanNet200，应优先做风险类保护，而不是再打开全局 entropy。

ScanNet++ 相对 baseline 的类均值提升很少：

| 类别 | baseline IoU | CQG no-entropy IoU | 差值（百分点） |
|---|---:|---:|---:|
| window | 0.3826 | 0.4457 | +6.31 |
| box | 0.4075 | 0.4395 | +3.19 |
| door | 0.6387 | 0.6494 | +1.07 |
| windowsill | 0.1028 | 0.1112 | +0.84 |
| monitor | 0.7069 | 0.7124 | +0.55 |

主要失血类集中在高频家具和结构小类：

| 类别 | baseline IoU | CQG no-entropy IoU | 差值（百分点） |
|---|---:|---:|---:|
| office chair | 0.5411 | 0.4466 | -9.45 |
| ceiling lamp | 0.7595 | 0.6742 | -8.52 |
| table | 0.6622 | 0.5871 | -7.51 |
| trash can | 0.4402 | 0.3870 | -5.31 |
| chair | 0.7610 | 0.7081 | -5.28 |
| shelf | 0.4158 | 0.3889 | -2.69 |
| sink | 0.4975 | 0.4721 | -2.54 |
| cabinet | 0.3985 | 0.3749 | -2.37 |

这正好对应 `原因分析13` 的判断：ScanNet++ 的瓶颈不是缺少更强 regularization，而是 candidate set 在 `table / chair / office chair / cabinet / shelf / sink / bag` 这些类上仍然不可靠。

## 4. 为什么两个数据集方向相反

### 4.1 ScanNet200：CQG 过滤刚好变成“稳态增益”

ScanNet200 的 baseline 已经比较强，RCPL 新增监督不能太猛。CQG-v3A 做了三件事：

```text
低置信 candidate 过滤；
低 margin candidate 过滤；
风险 singleton 不转 hard。
```

这些操作让新增监督只留在相对干净的 baseline-ignore 区域。关闭 entropy 后，模型不再把不确定 candidate 强行锐化，反而更像一种“低剂量 partial-label 补充”。这就是为什么 Base、Novel、HM、allAcc 同时涨。

Risk-Gated v2 仍然有 entropy 分支，虽然已经做风险门控，但对部分高风险类仍可能产生过度校准。CQG no-entropy 的结果说明：在 ScanNet200 上，当前最有效的不是继续增强 entropy，而是保留少量更干净的 partial/singleton 信号。

### 4.2 ScanNet++：关闭 entropy 只能止损，不能修 candidate

ScanNet++ 的 no-entropy 比 point+entropy 健康，但完整 5-regis 仍然低于 baseline。原因有三层。

第一，ScanNet++ 的 baseline-ignore 区域更难。这里的未知区域更多来自薄物体、小物体、家具边界和类别语义重叠。即使 CQG 过滤很严，留下来的候选仍可能落在 `table/chair/office chair/cabinet` 的交界上。

第二，当前 CQG-v3A 只看点级 VLM-prototype confidence 和 margin，没有问“这个点是不是已经被 base 类稳定解释”。所以它无法保护 ScanNet++ 的大面积 base/high-frequency 区域。allAcc 平均低 `-2.35pp` 就是这个问题的直接证据。

第三，当前实现还没有 `原因分析13` 中建议的 class-balanced quota、teacher agreement 和 region consistency。也就是说，CQG-v3A 实际只完成了 “Stage 1 低置信过滤 + 部分风险过滤”，还没有完成真正的 “Stage 2 错误过滤”。

## 5. 对行动路线2的修正

`行动路线2` 原先把 v3A point gate 作为第一层、teacher base reject 作为第二层。现在完整实验给出的修正是：

```text
ScanNet200：
  v3A no-entropy 已经足够强，可以作为当前主结果保留。

ScanNet++：
  v3A no-entropy 没有通过 5-regis 验收，不能扩写成正收益。
  下一步必须进入 v3B base reject / teacher agreement。
```

这里不建议继续扫 `rcpl_cqg_min_confidence` 或 `rcpl_cqg_min_margin`。原因是当前 ScanNet++ 失败不是“过滤不够严”或“过滤太严”单一问题：regis1/3/4 有局部正信号，regis2/5 明显负；这说明点级阈值无法稳定区分好 candidate 和高置信错 candidate。

`原因分析13` 里提到的 PLOVIS 两阶段过滤、superpoint/region consistency、teacher agreement，当前实验后优先级应调整为：

```text
P0: 保留 ScanNet200 CQG-v3 no-entropy 作为当前最好轻量结果。
P1: ScanNet++ 先做 base reject，保护 Base/allAcc。
P2: 如果 base reject 有效，再做 class quota 或 region consistency。
P3: 如果 base reject 无效，再考虑离线 teacher cache，而不是继续训同一套 candidate gate。
```

## 6. 下一步已经启动的训练

我已经新增 `CQG-v3B-lite` 的最小实现：

```text
rcpl_cqg_base_reject_enable = True
rcpl_cqg_base_reject_prob
rcpl_cqg_base_reject_margin
rcpl_cqg_base_reject_require_top1
```

实现逻辑：

```text
在 target_calibrate_rcpl() 里读取冻结 3D VLM 的原始 seg_scores；
如果某点 VLM top-1 是 base 类；
且 base top probability 足够高；
且 base top prob - novel top prob 足够大；
则阻断该点的 novel candidate，不让它进入 singleton/partial。
```

这不是完整 teacher cache，而是低成本 base reject 代理。它的目的不是最终定版，而是快速验证：

```text
ScanNet++ 的 allAcc/Base 是否可以通过“候选进入 novel 监督前的 base 证据拦截”恢复。
```

新增文件：

```text
gfs-vl-rcpl-incremental-exp/configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_reject.py
gfs-vl-rcpl-incremental-exp/configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_reject.py
scripts/run_cqg_v3_base_reject_probe_chain.py
```

训练顺序：

```text
1. ScanNet++ CQG-v3B-lite base-reject regis1
2. ScanNet200 CQG-v3B-lite base-reject regis1
```

验收标准：

```text
ScanNet++ regis1：
  allAcc 必须比 CQG no-entropy 的 0.8063 明显恢复；
  Base 不能继续低于 baseline 太多；
  Novel/HM 至少不能比 no-entropy 明显更差。

ScanNet200 regis1：
  不应明显低于 CQG no-entropy regis1；
  如果 base reject 伤害 ScanNet200，则后续只对 ScanNet++ 使用 v3B。
```

如果 v3B-lite regis1 能改善 ScanNet++ allAcc/Base，再扩展到 ScanNet++ regis2；否则应直接做真正的离线 teacher agreement cache，而不是继续调这个 proxy gate。

