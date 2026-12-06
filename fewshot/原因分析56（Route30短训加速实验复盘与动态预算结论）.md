# 原因分析56（Route30短训加速实验复盘与动态预算结论）

生成时间：2026-06-02

## 0. 结论先行

Route30 的短 epoch 训练加速方向 **部分有效，但不能直接替代 full20 最终训练**。

最可靠的结论是：

```text
ACIL-inspired zero-BP / head-only 直接部署不可行；
但 ACIL 的“少量递归更新 + 预算分配”思想可以转化为：
  先用 BCS 缩小候选池；
  再用 15 epoch BP 做半成本候选预筛 / 粗排；
  最后只对高价值或高风险候选补 full20。
```

如果目标是“相近 HM”，统一 ep15 还不够稳；如果目标是“减少候选训练成本”，ep15 很有价值。

## 1. 实验范围

本轮只做 regis1 小规模验证，覆盖两个数据集：

```text
ScanNet200
ScanNet++
```

训练纪律：

```text
batch_size = 12
epoch / eval_epoch = 5, 10, 15
GPU = 6, 7
单卡单任务
每次均确认 GPU 有真实负载后阻塞等待
OOM 关键词监控
```

核心候选：

```text
BCS-best:
  ScanNet200: upr_ai095_nbmix_fgtight_expand125_bgcap2
  ScanNet++ : upr_ai095_nbmix_fgtight_expand1375_bgcap2

BCS-top2 另一候选:
  upr_ai095_nbmix_fgtight
```

## 2. BCS-best 短训结果

| dataset | epoch | HM | full20 HM | delta | wall ratio | 判断 |
|---|---:|---:|---:|---:|---:|---|
| ScanNet200 | 5 | 0.3187 | 0.4134 | -0.0949 | 0.213 | 明显不够 |
| ScanNet200 | 10 | 0.3761 | 0.4134 | -0.0375 | 0.372 | 仍不够 |
| ScanNet200 | 15 | 0.4004 | 0.4134 | -0.0130 | 0.534 | 接近但未达标 |
| ScanNet++ | 5 | 0.2739 | 0.3143 | -0.0405 | 0.171 | 不够 |
| ScanNet++ | 10 | 0.2778 | 0.3143 | -0.0366 | 0.305 | 不够 |
| ScanNet++ | 15 | 0.3125 | 0.3143 | -0.0018 | 0.443 | 基本达标 |

关键观察：

```text
5 epoch 与 10 epoch 都不能作为最终替代；
15 epoch 在 ScanNet++ 上已经接近 full20；
15 epoch 在 ScanNet200 上仍有约 0.013 HM 缺口。
```

## 3. 第二候选 fgtight 验证

| dataset | candidate | ep15 HM | full20 HM | delta | wall ratio |
|---|---|---:|---:|---:|---:|
| ScanNet200 | fgtight | 0.3997 | 0.4064 | -0.0067 | 0.535 |
| ScanNet++ | fgtight | 0.2880 | 0.2940 | -0.0060 | 0.447 |

这说明 ep15 不是只对某个候选偶然有效。它在 BCS top2 的另一候选上也能把 HM 拉到 full20 附近，但仍存在 0.006 左右损失。

## 4. 系统性原因分析

### 4.1 为什么 ep5 / ep10 不够

短训失败不是 OOM、配置错误或 batch size 变化导致的。

证据：

```text
所有训练均 batch_size=12；
训练日志正常完成；
没有 OOM；
5/10 epoch 的 loss 明显高于 full20。
```

BCS-best 的 loss gap：

| dataset | ep5 loss gap | ep10 loss gap | ep15 loss gap |
|---|---:|---:|---:|
| ScanNet200 | +0.1591 | +0.0674 | +0.0233 |
| ScanNet++ | +0.1431 | +0.0910 | +0.0046 |

GFS-VL 的训练不是简单拟合 novel head。后期 epoch 仍在完成：

```text
base-novel calibration；
novel head norm / support alignment；
dense query 分布上的边界稳定；
少数 novel 类和 base 类之间的细粒度边界修正。
```

所以 ACIL 的“固定特征解析更新”假设在 dense 3D segmentation 里不能直接成立。

### 4.2 为什么 ScanNet++ ep15 可以，ScanNet200 ep15 不够

ScanNet++ 在 ep15 后 loss 已接近 full20：

```text
ep15 loss = 0.4138
full20 loss = 0.4092
gap = +0.0046
```

ScanNet200 仍明显未收敛：

```text
ep15 loss = 0.4573
full20 loss = 0.4340
gap = +0.0233
```

类级别差异也支持这个判断。ScanNet200 ep15 相比 full20 有 16 个类别低于 -0.02 IoU，且低尾主要集中在：

```text
cabinet -0.1379
toilet -0.1095
dresser -0.0626
tv -0.0505
nightstand -0.0496
armchair -0.0484
mirror -0.0467
bathtub -0.0463
keyboard -0.0442
```

这说明最后 5 epoch 对 ScanNet200 的 base/novel 细粒度边界仍有实质作用。

### 4.3 为什么 ULFR 三特征不适合直接做 early-stop

我们跑了 ep15 与 full20 的 label-free diagnostics：

```text
support_margin_mean
support_negative_count
base_win_ratio
query novel-minus-base margin
head norm
```

结果显示：传统 ULFR 三特征能描述校准形态，但不能直接判断“剩余训练收益”。

例子：

```text
ScanNet++ ep15:
  support_negative_count = 10
  base_win_ratio = 0.8148
  但 HM 已经接近 full20

ScanNet200 ep15:
  support_negative_count = 11
  base_win_ratio = 0.7256
  HM 仍差 0.013
```

因此 early-stop / budget allocation 更应该看训练内部 proxy：

```text
loss_last
loss_gap / loss plateau
last-5-epoch loss slope
以及候选筛选 proxy
```

而不是直接复用 ULFR 的最终动作路由特征。

## 5. 当前最优效率策略

### 5.1 不推荐：统一 ep5 / ep10

ep5 和 ep10 都明显伤 HM，不能作为最终方法。

### 5.2 可保留：统一 ep15 作为半成本候选预筛

四个 ep15 验证点汇总：

| candidate group | dataset | ep15 HM | full20 HM | delta | wall ratio |
|---|---|---:|---:|---:|---:|
| BCS-best | ScanNet200 | 0.4004 | 0.4134 | -0.0130 | 0.534 |
| BCS-best | ScanNet++ | 0.3125 | 0.3143 | -0.0018 | 0.443 |
| fgtight | ScanNet200 | 0.3997 | 0.4064 | -0.0067 | 0.535 |
| fgtight | ScanNet++ | 0.2880 | 0.2940 | -0.0060 | 0.447 |

统一 ep15：

```text
平均 wall ratio ≈ 0.496
平均 HM delta ≈ -0.0069
最坏 HM delta ≈ -0.0130
```

这已经可以作为候选预筛 / 粗排工具，但还不能作为最终 full20 替代。

### 5.3 更合理：BCS + ep15 pretrain + selective full20

推荐的新流程：

```text
large candidate pool
-> BCS label-free screening 保留 top2
-> top2 先跑 ep15
-> 用 ep15 HM proxy / loss proxy / BCS recovery score 判断排序和风险
-> 只对最终有价值或仍未收敛的候选补 full20
-> ULFR 做最终动作选择
```

这比“所有候选 full20”更省，也比“所有候选 ep15 直接部署”更稳。

## 6. 与 ACIL / GFS-VL 的关系

ACIL 给我们的有效启发不是：

```text
解析头直接替代 dense segmentation training
```

而是：

```text
把训练拆成递归预算阶段；
先做低成本近似；
再对高风险样本 / 候选追加训练预算。
```

在 GFS-VL 里，这对应：

```text
0 epoch AHR: 不成立
5/10 epoch BP: 不够
15 epoch BP: 可作为近似候选模型
full20 BP: 仍是高精度最终校准手段
```

## 7. 下一步建议

不建议继续盲跑 ep18 或大网格。

更有价值的下一步是：

```text
P1: 固定 ep15 作为 candidate pre-screening budget；
P2: 用已有 full20 候选回放验证 ep15 排名是否能保住最终 top1/top2；
P3: 若 ep15 排名可靠，则未来候选池只 full20 top1/top2；
P4: 若 ep15 排名不可靠，则保留 BCS screening，放弃 short-epoch ranking。
```

具体通过线：

```text
ep15 top2_contains_full20_best >= 0.80
ep15 selected candidate full20 HM >= full20 oracle - 0.003
candidate full20 training reduction >= 0.50
最终 ULFR HM 不低于当前 reference - 0.001
```

当前阶段不应声称：

```text
ep15 可以直接替代 full20；
ACIL 解析更新在 GFS-VL 中等价成立；
ULFR 三特征可以直接做 early-stop。
```

当前可以声称：

```text
短训 BP 能以约半数 wall-clock 生成可用候选近似；
但 dense 3D base-novel calibration 仍需要后期 BP；
因此最优使用方式是训练预算分配和候选预筛，而不是最终模型替代。
```
