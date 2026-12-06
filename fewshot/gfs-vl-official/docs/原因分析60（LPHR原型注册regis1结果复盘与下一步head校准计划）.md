# 原因分析60（LPHR原型注册regis1结果复盘与下一步head校准计划）

生成时间：2026-05-23

承接文档：
- `方案59（跳出候选监督的GFS-VL全链路重构路线）.md`
- `调研报告58（创新性与涨点突破：Evidence-Calibrated RCCS路线）.md`
- `原因分析56（v3AN双方法full5结果复盘与v3AO软保留权重机制实验）.md`

本轮实验：
```text
tag = lphr_protoinit_regis1_gpu67_20260523_run2
method = LPHR-lite / segmentor support prototype initialization
split = regis1
shot = 5-shot
GPU = ScanNet200 on GPU6, ScanNet++ on GPU7
script = /duqifei/duqifei/fewshot/scripts/run_lphr_protoinit_regis1_gpu67_20260523.sh
```

完成状态：
```text
ScanNet++ train rc=0, eval rc=0
ScanNet200 train rc=0, eval rc=0
supervisor finish rc=0
```

## 1. 本轮最重要结论

`LPHR-lite` 这一步没有达到“跨数据集 HM 上涨”的通过条件，暂时不能扩展到 full5，也不应继续直接堆更多 split。

更准确地说，本轮实验给出了一个很有价值的机制结论：

```text
只在训练开始前用 support feature prototype 覆盖 novel classifier head，可以改善或保持一部分 base/logit 几何，但不足以稳定提升 novel/HM。
```

它不是无效方向，但当前实现过于“瞬时”：只在 epoch 0 前注册一次 novel head，之后训练仍然回到原 GFS-VL 的 hard-label fine-tuning 和 pseudo-label calibration 逻辑。也就是说，LPHR-lite 改的是初始位置，没有持续约束 novel head 的运动轨迹。

## 2. 完整结果

### 2.1 本轮 LPHR-lite regis1

采用独立 evaluate 的结果作为最终口径：

| 数据集 | split | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---|---:|---:|---:|---:|---:|---:|
| ScanNet200 | regis1 | 0.3769 | 0.6635 | 0.3004 | 0.4136 | 0.5230 | 0.8070 |
| ScanNet++ | regis1 | 0.3713 | 0.6105 | 0.2119 | 0.3146 | 0.4869 | 0.8247 |

训练结束时自动评估与独立 evaluate 基本一致：

| 数据集 | 来源 | mIoU | Base | Novel | HM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | train.log eval | 0.3762 | 0.6628 | 0.2997 | 0.4128 |
| ScanNet200 | test.log eval | 0.3769 | 0.6635 | 0.3004 | 0.4136 |
| ScanNet++ | train.log eval | 0.3716 | 0.6106 | 0.2123 | 0.3150 |
| ScanNet++ | test.log eval | 0.3713 | 0.6105 | 0.2119 | 0.3146 |

### 2.2 与 paper baseline 对比

paper baseline：

| 数据集 | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| ScanNet200 paper | 0.3923 | 0.6757 | 0.3167 | 0.4312 |
| ScanNet++ paper | 0.3702 | 0.6005 | 0.2166 | 0.3182 |

差值 `LPHR-lite - paper`：

| 数据集 | ΔmIoU | ΔBase | ΔNovel | ΔHM | 判断 |
|---|---:|---:|---:|---:|---|
| ScanNet200 | -0.0154 | -0.0122 | -0.0163 | -0.0176 | 明确低于 paper |
| ScanNet++ | +0.0011 | +0.0100 | -0.0047 | -0.0036 | mIoU/Base 略高，但 Novel/HM 未过 |

### 2.3 与近期强点对比

可比 regis1 强点：

| 数据集 | 方法 | mIoU | Base | Novel | HM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | v3J regis1 | 0.3934 | 0.6662 | 0.3206 | 0.4329 |
| ScanNet200 | v3U regis1 | 0.4036 | 0.6767 | 0.3308 | 0.4444 |
| ScanNet++ | v3J regis1 | 0.3748 | 0.5800 | 0.2379 | 0.3374 |
| ScanNet++ | v3U regis1 | 0.3775 | 0.6133 | 0.2202 | 0.3241 |

差值：

| 数据集 | 对比对象 | ΔmIoU | ΔBase | ΔNovel | ΔHM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | vs v3J regis1 | -0.0165 | -0.0027 | -0.0202 | -0.0193 |
| ScanNet200 | vs v3U regis1 | -0.0267 | -0.0132 | -0.0304 | -0.0308 |
| ScanNet++ | vs v3J regis1 | -0.0035 | +0.0305 | -0.0260 | -0.0228 |
| ScanNet++ | vs v3U regis1 | -0.0062 | -0.0028 | -0.0083 | -0.0095 |

这个对比很关键：ScanNet++ 的 Base 比 v3J 高了 `+0.0305`，但 Novel 低了 `-0.0260`，HM 低了 `-0.0228`。这说明 LPHR-lite 的主要效果不是提升 novel 识别，而是改变了 base/novel 决策边界，使 base evidence 更强，novel recall 没有同步跟上。

## 3. 代码机制复盘

当前 LPHR-lite 的实现位置：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/pointcept/engines/train.py
class GFS_VL_LPHR_Trainer(GFS_VL_Trainer)
```

核心流程：

```text
1. 加载 GFS-VL 原始 backbone 和 base head。
2. 用 regis1 support 数据过一次 segmentor backbone。
3. 对每个 novel 类，把 support 点的 segmentor feature 平均成 prototype。
4. 对 prototype 做 L2 normalize。
5. 用 base head weight 的平均 norm 作为 novel head 的尺度。
6. 直接将 novel_seg_head.weight[valid] 替换为 support_proto * base_norm。
7. 后续训练流程保持 GFS-VL 原样。
```

日志确认：

| 数据集 | valid_ratio | base_norm | novel_norm_mean | novel_norm_min | novel_norm_max |
|---|---:|---:|---:|---:|---:|
| ScanNet200 | 1.0000 | 1.435405 | 1.435405 | 1.435405 | 1.435405 |
| ScanNet++ | 1.0000 | 1.530101 | 1.530101 | 1.530101 | 1.530101 |

因此这轮不是“初始化没有生效”。所有 novel 类都有 support prototype，head norm 也被成功对齐到 base head 的平均尺度。

问题出在更深层：`norm 对齐` 不等于 `logit 分布对齐`，`support prototype 对齐` 也不等于 `训练后 novel head 仍沿正确方向更新`。

## 4. 深层原因分析

### 4.1 support prototype 是少样本局部原型，不一定是可泛化分类权重

本轮用的是 regis1 的 5-shot support。对于每个 novel 类，prototype 来自少量场景内的点特征平均。它能表达“这些 support 点长什么样”，但未必表达“验证集里这个 novel 类的完整分布”。

这一点在 class-wise IoU 上很明显。

ScanNet200 中低尾类包括：

```text
bag 0.0127
toilet paper 0.0000
recycling bin 0.0555
telephone 0.0525
keyboard 0.0144
shoe 0.0661
jacket 0.0000
```

ScanNet++ 中低尾类包括：

```text
bottle 0.0172
window frame 0.0109
mouse 0.0000
paper 0.0020
telephone 0.0107
book 0.0006
smoke detector 0.0038
```

这些类别有一个共同特点：小物体、细粒度、外观上下文依赖强、support 覆盖面不足。把少量 support 点平均成一个线性分类权重，很容易得到“局部正确但全局不稳”的方向。

### 4.2 LPHR-lite 只注册 head，不约束 feature space

方案59 的本意不是只改一个权重初始化，而是希望把语言/原型/支持集信息注入到最终 segmentor 的分类几何里。

但本轮实现只做了：

```text
novel head weight initialization
```

没有做：

```text
feature-to-prototype alignment
prototype regularization
class-wise logit calibration
base/novel bias calibration
training-time head update control
```

因此训练开始以后，novel head 仍然被原始 GFS-VL 的伪标签和 support 混合训练牵引。只要伪标签中有系统性偏差，或者 base class evidence 更稳定，novel head 就会被重新推向更保守的位置。

### 4.3 Base 增强和 Novel 下降说明边界被推向 novel 侧

ScanNet++ 是最有信息量的案例：

```text
LPHR-lite vs v3J regis1:
Base +0.0305
Novel -0.0260
HM -0.0228
```

这不是随机噪声能轻易解释的模式。更合理的解释是：support prototype 初始化让 novel head 和 base head 的 norm 更整齐，但也让 base/novel logits 的竞争更偏向 base。对于 ScanNet++ 这种 base 类结构更强、novel 类更细碎的数据集，base head 经过预训练更稳定，novel head 仅靠 support prototype 初始化无法在后续训练中保持 recall。

换句话说，LPHR-lite 解决的是“novel head 从哪里开始”，没有解决“base/novel 谁更容易赢”。

### 4.4 ScanNet200 全面下降说明当前 prototype 不是无条件好先验

如果 LPHR-lite 是强通用方法，至少应该在 ScanNet200 上保持 v3J/v3U 的水平。但本轮 ScanNet200 相比 paper 和近期强点都下降：

```text
vs paper: HM -0.0176
vs v3J regis1: HM -0.0193
vs v3U regis1: HM -0.0308
```

这说明“support feature mean 直接变 classifier weight”并不是天然更优。尤其在 ScanNet200 中，base/novel 类数更多、novel tail 更长，单一 prototype 更容易把类内多模态结构压扁。

### 4.5 这轮证明的有效信息

虽然本轮没有通过，但它排除了几个不确定性：

```text
1. 不是 backbone 权重路径问题，run2 已修复并完整 rc=0。
2. 不是 novel 类缺 support，valid_ratio=1.0。
3. 不是 head norm 没对齐，novel_norm_mean = base_norm。
4. 问题不在“能不能注册 head”，而在“注册以后如何保持和校准”。
```

这非常重要，因为下一步不应该继续做简单 prototype 变体，而应该进入 head calibration 和 training-time constraint。

## 5. 阶段判断

本轮判断：

```text
LPHR-lite proto-init = 不通过，不能 full5。
LPHR 主线 = 保留，但必须从 one-shot initialization 升级到 calibrated / regularized head learning。
```

原因：

```text
当前版本只改初值，不改训练动力学；
只对齐 weight norm，不对齐 logit distribution；
只用 support feature mean，不利用 text/VLM prototype 的语义补充；
只注册 head，不约束 feature space；
最终表现为 Base 可被托住，但 Novel/HM 不稳定。
```

## 6. 下一步行动规划

下一阶段仍然只做 regis1，仍然必须同时覆盖 ScanNet200 和 ScanNet++，暂时不挂起实验。

### 6.1 优先级 A：先做诊断，不急着新方法扩展

目标是判断 LPHR-lite 失败来自哪一类机制：

| 诊断项 | 要回答的问题 | 操作 |
|---|---|---|
| head drift | 注册后的 novel head 是否很快偏离 support prototype | 记录 epoch 0/5/10/20 的 novel head 与初始 prototype cosine |
| base/novel scale | base logits 是否系统性压过 novel logits | 评估时统计 base max logit、novel max logit、margin 分布 |
| prototype quality | support prototype 与 VLM prototype 是否一致 | 统计 support-proto/text-proto/VLM-proto 三者 cosine |
| low-tail collapse | 低 IoU 类是否对应低 support 覆盖或低 prototype 相似度 | 输出 class-wise support count、prototype norm、final IoU |

这一步不需要跑 full5，也不需要大规模训练。可以先在当前已有 checkpoint 上加 eval-time 统计，避免浪费 GPU。

### 6.2 优先级 B：下一轮小实验只做 3 个方向

如果诊断确认是 logit/scale 问题，做：

```text
LPHR-Calib-A: base/novel logit bias calibration
固定 head 初始化不变，只在 inference 或训练中加入 class-wise/branch-wise bias。
目标：恢复 Novel recall，不牺牲太多 Base。
```

如果诊断确认是 head drift 问题，做：

```text
LPHR-Reg-B: prototype anchoring regularization
训练过程中加入 novel head 与 support prototype 的 cosine regularization。
目标：不是把 prototype 当一次性初值，而是作为持续几何约束。
```

如果诊断确认是 support prototype 质量不足，做：

```text
LPHR-Fuse-C: support prototype + text/VLM prototype fusion
不要只用 segmentor support mean，而是融合 3D VLM prototype 或 text-derived classifier direction。
目标：补足小物体、低尾类 support 覆盖不足的问题。
```

建议下一轮最多只挂 2 个任务级别：

```text
ScanNet200 regis1 + ScanNet++ regis1
先跑 LPHR-Calib-A 或 LPHR-Reg-B 中诊断最支持的一条
GPU6/GPU7
epoch=20, eval_epoch=20, batch_size=12
```

### 6.3 不建议立即做的事

```text
不建议扩到 full5。
不建议继续扫 prototype norm 系数。
不建议只换 support pooling 方式就开跑。
不建议回到 RCCS/ECCS/candidate supervision 旧路线。
不建议只用 ScanNet++ 单独优化。
```

## 7. 下一步具体执行顺序

推荐顺序：

1. 在现有 checkpoint 上补一个诊断脚本，输出 base/novel logit 分布、head-prototype cosine、class-wise IoU 对照表。
2. 根据诊断结果选择 `LPHR-Calib-A` 或 `LPHR-Reg-B`。
3. 只在 regis1 上跑双数据集小实验。
4. 通过条件设为：

```text
ScanNet200 HM 至少不低于 paper 0.4312，且 Novel 不低于 0.3167；
ScanNet++ HM 至少不低于 paper 0.3182，且 Novel 不低于 0.2166；
更理想目标：相比 v3J/v3U regis1 至少有一个数据集明显增益，另一个不显著退化。
```

如果下一轮仍然表现为 Base 上涨、Novel 下降，则说明 LPHR 的主要问题不在初始化，而在训练损失和决策校准，需要优先转向 `feature alignment / logit calibration`，而不是继续改初始化。

