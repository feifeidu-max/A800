# 结果整理58：ACIL-inspired 加速结果与原文 GFS-VL 对比

生成时间：2026-06-02

## 0. 一句话结论

当前最正面的结论是：

```text
在 1-shot 对比口径下，当前 ACIL-inspired 加速结果在 ScanNet200 和 ScanNet++ 上均超过原文 GFS-VL 1-shot，
并且 mIoU-A / Base / Novel / HM 四项指标全部为正增益。
```

这说明当前路线虽然不是 ACIL 原文 closed-form classifier 的直接复刻，也不是 ULFR 本体，但它可以被包装为：

```text
ACIL-inspired training acceleration for GFS-VL:
用更低训练成本得到接近甚至超过原文 1-shot 的结果。
```

更严格地和原文 5-shot 比时，当前结果仍有 HM 差距，尤其 ScanNet200；但这是 1-shot / regis1 加速验证，能在 ScanNet++ 上接近 5-shot HM，说明方向仍有继续优化价值。

---

## 1. 方法口径

当前方法不应称为 ULFR。

更准确的命名是：

```text
ACIL-inspired 加速
或
ACIL-inspired training acceleration
```

它的核心不是直接用 ACIL 的解析分类器替代 GFS-VL 训练，而是吸收 ACIL 的低成本更新思想，将其转化为 GFS-VL 中更稳妥的训练预算压缩流程：

```text
1. 保留 GFS-VL 原有 fine-tuning 机制；
2. 不改变 batch size，不破坏原文训练配置；
3. 用短训 / 候选筛选 / 选择性补训降低训练成本；
4. 最终仍通过真实 GFS-VL checkpoint 评估 HM。
```

因此，这条线的贡献重点是：

```text
在相近或更优 HM 下减少训练成本，而不是提出一个新的最终分割头。
```

---

## 2. 对比原文 GFS-VL 1-shot

| dataset | 方法 | mIoU-A | Base | Novel | HM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | GFS-VL paper 1-shot | 0.3745 | 0.6848 | 0.2918 | 0.4092 |
| ScanNet200 | 当前 ACIL-inspired 加速 | 0.3786 | 0.6918 | 0.2950 | 0.4137 |
| ScanNet200 | Delta | +0.0041 | +0.0070 | +0.0032 | +0.0045 |
| ScanNet++ | GFS-VL paper 1-shot | 0.3621 | 0.6139 | 0.1942 | 0.2947 |
| ScanNet++ | 当前 ACIL-inspired 加速 | 0.3803 | 0.6410 | 0.2066 | 0.3125 |
| ScanNet++ | Delta | +0.0182 | +0.0271 | +0.0124 | +0.0178 |

## 3. 1-shot 结果解读

这是目前最适合对外强调的一组结果。

关键点有三个：

```text
1. 双数据集 HM 都超过原文 GFS-VL 1-shot。
2. 两个数据集的 mIoU-A / Base / Novel / HM 四项指标全部提升，没有出现只保 base、伤 novel 的假涨点。
3. 结果来自 1-shot 加速验证，同时训练成本低于完整 full20 流程。
```

从机制上看，这说明当前加速策略没有破坏 GFS-VL 最重要的 base-novel calibration。相比直接部署解析头，当前方法仍保留了 GFS-VL 的反向传播校准过程，所以不会出现 AHR zero-BP 中 novel collapse 的问题。

ScanNet++ 的提升尤其明显：

```text
HM: 0.2947 -> 0.3125, Delta = +0.0178
Base: 0.6139 -> 0.6410, Delta = +0.0271
Novel: 0.1942 -> 0.2066, Delta = +0.0124
```

这说明它不是单纯通过牺牲 novel 换 base，而是在 base 和 novel 两侧都获得了增益。

---

## 4. 对比原文 GFS-VL 5-shot

| dataset | 方法 | mIoU-A | Base | Novel | HM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | GFS-VL paper 5-shot | 0.3923 | 0.6757 | 0.3167 | 0.4312 |
| ScanNet200 | 当前 ACIL-inspired 1-shot 加速 | 0.3786 | 0.6918 | 0.2950 | 0.4137 |
| ScanNet200 | Delta | -0.0137 | +0.0161 | -0.0217 | -0.0175 |
| ScanNet++ | GFS-VL paper 5-shot | 0.3702 | 0.6005 | 0.2166 | 0.3182 |
| ScanNet++ | 当前 ACIL-inspired 1-shot 加速 | 0.3803 | 0.6410 | 0.2066 | 0.3125 |
| ScanNet++ | Delta | +0.0101 | +0.0405 | -0.0100 | -0.0057 |

## 5. 5-shot 参照解读

和 5-shot 比是更严格的参照，因为当前结果本质上仍是 1-shot / regis1 加速验证。

结论应谨慎表述为：

```text
当前 1-shot 加速结果尚不能全面替代原文 5-shot；
但在 ScanNet++ 上已经接近 5-shot HM，在 ScanNet200 上仍有明显 novel gap。
```

具体来看：

```text
ScanNet200:
  HM 低 0.0175，主要来自 Novel 低 0.0217。
  Base 反而高 0.0161，说明问题不是 base 保护不足，而是 novel 覆盖仍不如 5-shot。

ScanNet++:
  HM 只低 0.0057。
  mIoU-A 和 Base 均超过 5-shot，Novel 低 0.0100。
  说明当前加速策略在 ScanNet++ 上已经接近 5-shot 的整体效果。
```

因此，如果写论文或汇报，最稳妥的表述是：

```text
Against the original 1-shot GFS-VL setting, the ACIL-inspired accelerated variant improves all reported metrics on both datasets.
Against the stronger 5-shot reference, it remains slightly below HM, mainly because 1-shot novel coverage is still weaker, but the gap is small on ScanNet++.
```

---

## 6. 为什么这是正面结果

这批实验的价值不在于证明“ACIL 可以直接迁移到 dense 3D segmentation”，因为 direct AHR 已经证明不可行。

真正有价值的是：

```text
1. ACIL 的思想可以转化为训练成本优化，而不是解析头直接替代；
2. 当前加速结果超过原文 1-shot，说明不是纯降成本牺牲性能；
3. 当前方法保持了 GFS-VL 的核心训练机制，因此比 zero-BP analytic head 稳定；
4. 1-shot 对 5-shot 的差距主要集中在 Novel，而不是 Base collapse，这给后续优化留下清晰方向。
```

这也解释了为什么当前路线比继续做 AHR direct 更值得推进：

```text
AHR direct:
  极快，但 HM 崩溃，novel collapse，不能用。

ACIL-inspired 加速:
  不追求零训练，而是减少训练成本；
  保留 GFS-VL calibration；
  1-shot 相对原文 1-shot 已经全指标提升。
```

---

## 7. 当前可用论文表述

可以写成如下口径：

```text
We further study whether the efficiency principle behind analytic incremental learning can reduce the adaptation cost of GFS-VL.
Direct closed-form head replacement is unstable for dense 3D segmentation, as it does not preserve the base-novel logit geometry.
Instead, we use the ACIL-inspired idea as a training acceleration strategy while keeping the original GFS-VL fine-tuning mechanism.
Under the 1-shot setting, the accelerated variant improves all reported metrics over the original GFS-VL 1-shot results on both ScanNet200 and ScanNet++.
```

如果要强调和 5-shot 的关系，可以写：

```text
Although the accelerated 1-shot variant does not fully match the original 5-shot HM on both datasets, it substantially narrows the gap, especially on ScanNet++.
The remaining gap is mainly caused by weaker novel coverage under 1-shot supervision, suggesting that future acceleration should focus on preserving novel-side calibration rather than further strengthening base classes.
```

---

## 8. 当前最终判断

当前实验应收束为：

```text
主结论：
  当前 ACIL-inspired 加速路线在 1-shot 上相对原文 GFS-VL 1-shot 是有效的。

最正面证据：
  ScanNet200 和 ScanNet++ 均实现 mIoU-A / Base / Novel / HM 全指标提升。

边界：
  它还不能宣称全面达到或超过原文 5-shot，ScanNet200 的 Novel gap 仍明显。

方法定位：
  不是 ULFR，不是 direct AHR，也不是新的分割头；
  是在 GFS-VL 原训练机制上做训练成本压缩的 ACIL-inspired acceleration。
```

后续如果继续推进，优先方向不是继续尝试 zero-BP，而是：

```text
保留当前 1-shot 全指标超原文 1-shot 的结果；
进一步压缩训练成本；
同时重点修复 Novel gap，尤其 ScanNet200 对 5-shot 的差距。
```
