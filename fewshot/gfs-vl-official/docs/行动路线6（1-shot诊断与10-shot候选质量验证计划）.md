# 行动路线6：1-shot诊断与10-shot候选质量验证计划

生成时间：2026-05-22

## 0. 当前判断

当前主线已经在 5-shot 上形成了比较清楚的证据：

- ScanNet200 上，RCCS guard 主线的 full5 平均 HM 达到 `0.4425`，高于原文 GFS-VL paper 的 `0.4312`。
- ScanNet++ 上，soft-retain 版本的平均 HM 为 `0.3193`，略高于 paper 的 `0.3182`，同时 HM 标准差从 `0.0207` 降到 `0.0125`。
- 现有实验主要说明：当候选信号已经有一定质量时，RCCS 的风险分流可以提升稳定性，尤其能减少错误 hard label 对 base/novel 边界的伤害。

但论文完整性上还有一个缺口：原文 GFS-VL 报了 1-shot 和 5-shot。如果我们只报 5-shot，容易被审稿人质疑是否选择性回避更困难的 1-shot。因此下一阶段必须补 1-shot 诊断。

## 1. 核心目标

下一阶段不是盲目追更高分，而是回答一个论文层面的关键问题：

> RCCS 的收益到底来自“监督风险控制”，还是只是在特定 5-shot 口径下碰巧有效？

因此计划分成两条线：

1. 补全 1-shot：检验极低支持样本下，RCCS 与原文 baseline 的差距。
2. 构造 10-shot：当支持样本更多、候选质量更高时，验证 RCCS 是否能更充分发挥风险控制优势。

这两条线合起来可以形成一个更完整的论证：

```text
1-shot: 候选生成质量不足时，RCCS 的作用边界在哪里。
5-shot: 当前主实验，证明候选信号基本可用时，风险控制有效。
10-shot: 候选质量进一步提高时，RCCS 是否获得更明显收益。
```

## 2. 必须坚持的论文口径

如果 1-shot 很差，不能直接写成“因为 1-shot 差，所以我们改做 10-shot”。

更稳的叙事是：

```text
RCCS 解决的是候选监督进入训练时的风险控制问题，而不是从极少支持样本中凭空生成可靠候选的问题。
在 1-shot 中，支持样本过少，类别原型本身可能不稳定，候选生成质量成为主导瓶颈。
当 shot 数从 1 提升到 5 或 10，候选质量更可靠，RCCS 的监督分流机制才更容易发挥作用。
```

因此，1-shot 如果不好，不应被藏起来，而应作为边界分析：

- 1-shot 说明候选源不可靠时，仅靠监督路由不能完全补救。
- 5-shot 说明候选质量达到基本可用时，风险控制可以稳定超过或接近原文。
- 10-shot 说明候选质量进一步提升后，RCCS 是否呈现更强优势。

这比单纯“我们在 10-shot 更高”更有说服力。

## 3. 阶段一：补全 1-shot 诊断

### 3.1 目的

1-shot 的主要目的不是立刻追最好结果，而是建立三类证据：

1. 原文 GFS-VL baseline 在 1-shot 下的本地可比结果。
2. RCCS guard 在 1-shot 下是否仍能保护 base 类。
3. 1-shot 下的失败是否主要来自候选源质量不足，而不是风险门机制本身失效。

### 3.2 推荐实验矩阵

优先做最小但可解释的矩阵，不要一开始铺太大：

| 数据集 | shot | 方法 | split | 目的 |
|---|---:|---|---|---|
| ScanNet200 | 1-shot | 原文 GFS-VL baseline | regis1-5 | 建立本地 paper 口径对照 |
| ScanNet200 | 1-shot | RCCS guard | regis1-5 | 看风险门是否仍稳定 |
| ScanNet200 | 1-shot | soft-retain 低权重版 | regis1-5 可选 | 看弱保留是否因候选差而伤害训练 |
| ScanNet++ | 1-shot | 原文 GFS-VL baseline | regis1-5 | 建立第二数据集对照 |
| ScanNet++ | 1-shot | RCCS guard | regis1-5 | 看困难数据集是否 collapse |
| ScanNet++ | 1-shot | soft-retain 低权重版 | regis1-5 可选 | 看是否只在高质量候选下有效 |

如果资源紧张，可以先做 `regis1/regis3/regis5` 三个 split：

```text
先用 3 split 判断方向；
如果结果不是灾难性，再补满 regis1-5；
如果结果明显很差，先做候选统计，不急着全量扩展。
```

### 3.3 需要收集的指标

除常规 `mIoU/Base/Novel/HM/mAcc/allAcc` 外，还要记录以下训练统计：

- 候选集合平均大小。
- 未确定区域上的候选覆盖率。
- 单候选转强标签比例。
- 被风险门拦截的比例。
- 强监督比例。
- 弱监督比例。
- 候选置信度均值。
- 候选边际差距。
- 每个 split 的 Novel/HM 方差。

这些统计用于判断：

```text
1-shot 差，是因为候选不够多？
还是候选很多但质量差？
还是风险门拦截过多导致 novel 学不到？
还是 soft-retain 引入了更多错误弱监督？
```

## 4. 阶段二：1-shot 结果的解释模板

### 4.1 如果 1-shot 结果接近或超过 baseline

这是最理想情况，可以直接写：

```text
RCCS 在 1-shot、5-shot 下均保持有效，说明候选监督风险控制不是依赖较多支持样本的特例。
```

论文上可以把 1-shot 放入主表。

### 4.2 如果 1-shot 小幅低于 baseline

这是可以接受的情况，但要解释清楚：

```text
1-shot 下支持样本过少，候选生成质量不稳定，RCCS 的保守风险门减少错误 hard label 的同时，也可能拦截一部分真实 novel evidence。
这说明极低样本下的主要瓶颈从“如何监督候选”前移到“如何生成可靠候选”。
```

论文上建议把 1-shot 放主表或附录，并明确写成 stress test。

### 4.3 如果 1-shot 明显很差

这种情况不能硬圆成方法仍然全面有效。应转为边界分析：

```text
RCCS does not aim to solve prototype estimation under a single support example.
It controls the training risk of candidate supervision once candidate evidence is reasonably informative.
The poor 1-shot result reveals that candidate generation quality becomes the dominant bottleneck in the ultra-low-support regime.
```

中文论文叙事：

```text
1-shot 暴露了候选源质量瓶颈。
当支持样本只有一个时，类别原型容易受场景、遮挡、采样点分布影响。
此时风险门能减少错误强监督，但无法凭空制造可靠的新类候选。
```

这时 10-shot 的作用就不是“逃避 1-shot”，而是验证一个机制假设：

```text
如果候选源质量提高，RCCS 的优势是否会更明显？
```

## 5. 阶段三：构造 10-shot 训练集

### 5.1 为什么做 10-shot

10-shot 的论文意义不是为了多一个实验表，而是验证方法的适用区间：

```text
RCCS 是候选监督治理方法。
它要求候选证据不是完全随机的。
shot 数增加时，support prototype 更稳定，候选集合质量更高。
如果 RCCS 在 10-shot 上收益更明显，就能支持“候选质量越可用，风险控制越能发挥作用”的判断。
```

### 5.2 构造原则

10-shot 训练集必须保证公平：

1. 原文 GFS-VL baseline 和 RCCS 使用完全相同的 10-shot support 列表。
2. 10-shot 列表应由现有 regis 划分扩展而来，不能人为挑选容易样本。
3. 每个 novel 类固定 10 个 support 样本。
4. 保留 `regis1-5` 或至少 `regis1/regis3/regis5` 三个随机划分。
5. 记录构造脚本、随机种子、类别覆盖、样本路径。

### 5.3 推荐 10-shot 实验矩阵

| 数据集 | shot | 方法 | split | 目的 |
|---|---:|---|---|---|
| ScanNet200 | 10-shot | 原文 GFS-VL baseline | regis1-5 | 10-shot 原文公平基线 |
| ScanNet200 | 10-shot | RCCS guard | regis1-5 | 验证高质量候选下风险门收益 |
| ScanNet200 | 10-shot | soft-retain 低权重版 | regis1-5 | 验证弱保留是否更受益 |
| ScanNet++ | 10-shot | 原文 GFS-VL baseline | regis1-5 | 第二数据集公平基线 |
| ScanNet++ | 10-shot | RCCS guard | regis1-5 | 验证困难数据集趋势 |
| ScanNet++ | 10-shot | soft-retain 低权重版 | regis1-5 | 看方差是否继续下降 |

如果资源不够，优先顺序：

```text
P0: ScanNet200 10-shot baseline vs RCCS guard, regis1-5
P1: ScanNet++ 10-shot baseline vs RCCS guard, regis1-5
P2: 两数据集 soft-retain 低权重版
```

## 6. 阶段四：shot 曲线分析

最终最有说服力的图不是单独 10-shot，而是：

```text
1-shot → 5-shot → 10-shot
```

建议画三条曲线：

1. 原文 GFS-VL baseline。
2. RCCS guard。
3. RCCS soft-retain 低权重版。

横轴：

```text
shot 数：1, 5, 10
```

纵轴：

```text
HM
Novel mIoU
Base mIoU
```

预期最好的论文故事：

```text
1-shot: RCCS 未必明显优于 baseline，因为候选源太不稳定。
5-shot: RCCS 开始稳定优于或接近 baseline，说明候选源基本可用后，风险控制有效。
10-shot: RCCS 优势进一步扩大，说明候选质量提升后，监督路由机制更能发挥作用。
```

这个故事比“只在某个 shot 上涨点”强很多，因为它描述了方法的适用条件和机制边界。

## 7. 论文写法建议

### 7.1 标题和摘要不要过度承诺

如果 1-shot 差，不要写：

```text
We improve generalized few-shot 3D segmentation under all low-shot settings.
```

更稳的写法：

```text
We study how to safely use candidate novel supervision when VLM-derived candidate evidence is available but unreliable.
```

中文意思：

```text
我们研究的是：当视觉语言模型能提供新类候选，但这些候选并不完全可靠时，如何安全地把它们用于训练。
```

### 7.2 主文叙事

建议这样组织：

1. 原文 GFS-VL 把 3D VLM 的 dense knowledge 引入 GFS-PCS。
2. 但原文主要使用筛选和补全后的 hard pseudo-label。
3. 我们发现 hard pseudo-label 的关键风险来自 base-conflicting novel singleton。
4. RCCS 把 candidate evidence 分流到 hard、partial、ignore 三个训练通道。
5. shot 曲线显示：RCCS 的收益随候选质量提升更明显。

### 7.3 如果 10-shot 明显更好

可以写成：

```text
The improvement becomes more pronounced as the number of support examples increases.
This indicates that RCCS is particularly effective when candidate proposals become informative enough, because its main contribution is not candidate discovery itself but risk-controlled supervision routing.
```

中文表达：

```text
随着支持样本增加，候选标签质量提升，RCCS 的优势更加明显。
这说明 RCCS 的核心贡献不是凭空发现新类，而是在候选证据已经具有一定信息量时，控制它以合适强度进入训练。
```

## 8. 风险和注意事项

### 8.1 不能把 10-shot 写成替代 1-shot

10-shot 可以做，但不能用来掩盖 1-shot。

正确姿势：

```text
1-shot 是 stress test；
5-shot 是标准主实验；
10-shot 是候选质量增强后的机制验证。
```

### 8.2 10-shot 必须有原文 baseline

如果只跑 RCCS 10-shot，不跑原文 GFS-VL 10-shot，就无法说明收益来自方法，而可能只是 shot 更多。

必须保证：

```text
同一数据集；
同一 split；
同一 10-shot support list；
同一训练轮数和基础权重；
只改变监督机制。
```

### 8.3 10-shot 构造不能挑样本

如果手动挑选“更干净”的支持样本，审稿风险很大。应该写成可复现的随机构造：

```text
固定随机种子；
每类随机采样 10 个 support；
保存列表；
所有方法共享列表。
```

## 9. 推荐执行顺序

### Step 1：确认 1-shot 配置口径

- 检查远端是否已有 `k1` baseline 和 RCCS 配置。
- 如果没有，则从 `k5` 配置复制并改成 `k1`。
- 确保数据列表、注册列表、训练轮数、评估口径与原文一致。

### Step 2：跑 1-shot 最小诊断

优先：

```text
ScanNet200: baseline vs RCCS guard, regis1/regis3/regis5
ScanNet++: baseline vs RCCS guard, regis1/regis3/regis5
```

如果结果有希望，再补满 regis1-5。

### Step 3：整理 1-shot 分析

输出一份原因分析：

```text
原因分析57（1-shot诊断与候选源质量瓶颈分析）.md
```

重点比较：

- 1-shot 与 5-shot 的 candidate_size。
- 1-shot 与 5-shot 的 base_reject。
- 1-shot 与 5-shot 的 hard supervision。
- 1-shot 与 5-shot 的 Novel/HM 方差。

### Step 4：构造 10-shot 列表

输出：

```text
datasets/register/scannet200/*_k10_*.txt
datasets/register/scannetpp/*_k10_*.txt
```

或按当前项目实际注册目录命名。

必须写 README：

```text
10-shot_support_lists_README.md
```

内容包括：

- 构造脚本。
- 随机种子。
- 每个数据集类别数。
- 每类 support 数。
- 与 1-shot/5-shot 的关系。

### Step 5：跑 10-shot baseline 与 RCCS

优先级：

```text
P0: ScanNet200 baseline vs RCCS guard
P1: ScanNet++ baseline vs RCCS guard
P2: soft-retain 低权重版
```

### Step 6：形成 shot 曲线和论文素材

输出：

```text
原因分析58（1-5-10-shot曲线与RCCS适用区间分析）.md
论文素材4（shot-scaling与候选质量机制分析）.md
```

## 10. 最终希望得到的结论形态

最理想结论：

```text
RCCS 在 1-shot 不一定显著提升，但在 5-shot 和 10-shot 中随候选质量提升表现更稳定。
这说明 RCCS 的核心价值在于监督风险控制，而不是替代候选生成。
```

可接受结论：

```text
RCCS 在 1-shot 下暴露候选源质量瓶颈，在 5-shot 下稳定超过原文，在 10-shot 下收益进一步扩大。
这形成了一个清楚的方法边界：候选源越可靠，风险分流越有效。
```

如果 10-shot 也不提升，则说明：

```text
当前瓶颈不只是 support 数量，而可能是候选构造方式、阈值机制或 teacher 证据本身。
下一步应转向候选源重构，而不是继续增加 shot。
```

## 11. 一句话行动纲领

先补 1-shot，把困难设定下的失败或收益讲清楚；再构造公平的 10-shot，对原文 baseline 与 RCCS 做同口径比较；最后用 1/5/10-shot 曲线证明 RCCS 的方法定位：它不是凭空创造新类知识，而是在候选质量逐步提高时，更安全、更有效地使用新类监督。
