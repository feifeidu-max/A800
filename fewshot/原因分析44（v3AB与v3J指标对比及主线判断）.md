# 原因分析44：v3AB 与 v3J 指标对比及主线判断

生成时间：2026-05-20  
工作台：`D:\Ai\a800`  
对比目标：回答“`v3AB prototype_fusion_candidate` 和原来的 `v3J base_singleton_guard` 到底谁更好”

## 1. 先给结论

如果只看当前已经拿到的 `first` 结果，`v3AB` 比 `v3J` 更强。

如果按“能不能直接当主线”的标准看，现阶段还不能说 `v3AB` 已经取代 `v3J`，因为：

```text
v3J 已经有 rerun 正向复现；
v3AB 目前只有 first 官方结果；
v3AB 的 exact repeat 还在跑。
```

所以当前最准确的判断不是“v3AB 已经赢了 v3J”，而是：

```text
v3AB 是当前最强 first 方法；
v3J 是当前最稳、已复跑成立的方法；
如果 v3AB repeat 还能站住，它就应该接替 v3J 成为新的主线。
```

## 2. 官方口径总表

| 数据集 | 方法 | mIoU | Base | Novel | HM | ΔHM vs paper |
|---|---|---:|---:|---:|---:|---:|
| ScanNet200 | paper GFS-VL | 0.3923 | 0.6757 | 0.3167 | 0.4312 | - |
| ScanNet200 | v3J first | 0.4002 | 0.6627 | 0.3303 | 0.4408 | +0.96pp |
| ScanNet200 | v3J rerun | 0.3988 | 0.6733 | 0.3256 | 0.4389 | +0.77pp |
| ScanNet200 | v3AB first | 0.4095 | 0.6763 | 0.3384 | 0.4511 | +1.99pp |
| ScanNet++ | paper GFS-VL | 0.3702 | 0.6005 | 0.2166 | 0.3182 | - |
| ScanNet++ | v3J first | 0.3766 | 0.6118 | 0.2198 | 0.3234 | +0.52pp |
| ScanNet++ | v3J rerun | 0.3848 | 0.6200 | 0.2280 | 0.3334 | +1.52pp |
| ScanNet++ | v3AB first | 0.3797 | 0.6051 | 0.2295 | 0.3328 | +1.46pp |

## 3. v3AB 对 v3J 的直接差值

### 3.1 相对 v3J first

| 数据集 | 方法对比 | ΔmIoU | ΔBase | ΔNovel | ΔHM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | v3AB first - v3J first | +0.0093 | +0.0136 | +0.0081 | +0.0103 |
| ScanNet++ | v3AB first - v3J first | +0.0031 | -0.0067 | +0.0097 | +0.0094 |

读法：

- ScanNet200 上，`v3AB` 对 `v3J first` 是全面提升。
- ScanNet++ 上，`v3AB` 的 `Base` 比 `v3J first` 低一点，但 `Novel` 和 `HM` 明显更高。
- 因为当前目标优先是 `HM`，其次 `Novel`，所以从 first 结果看，`v3AB` 优于 `v3J first`。

### 3.2 相对 v3J rerun

| 数据集 | 方法对比 | ΔmIoU | ΔBase | ΔNovel | ΔHM |
|---|---|---:|---:|---:|---:|
| ScanNet200 | v3AB first - v3J rerun | +0.0107 | +0.0030 | +0.0128 | +0.0122 |
| ScanNet++ | v3AB first - v3J rerun | -0.0051 | -0.0149 | +0.0015 | -0.0006 |

这张表最关键。

它说明：

1. `ScanNet200` 上，`v3AB first` 明显强于 `v3J rerun`。  
   不只是 HM 更高，Novel 也更高，而且 Base 还略高。

2. `ScanNet++` 上，`v3AB first` 和 `v3J rerun` 几乎打平，但风格不同。  
   `v3J rerun` 更偏稳，`Base` 更高，`HM` 也只高 `0.06pp`；  
   `v3AB first` 的 `Novel` 略高 `0.15pp`，但 `Base` 少了 `1.49pp`。

3. 所以如果拿“当前最稳复跑结果”做标准，`v3J rerun` 还没有被 `v3AB first` 明显甩开。  
   这也是为什么现在不能直接宣布 v3AB 取代 v3J，而必须先做 exact repeat。

## 4. 为什么 v3AB 看起来更像“上位方法”

### 4.1 它跨数据集都不偏科

`v3AB` 在两个数据集都过了 paper，而且：

- ScanNet200：HM 到 `0.4511`，是这轮非常强的结果；
- ScanNet++：HM 到 `0.3328`，也高于 paper `0.3182`。

这比很多只在单一数据集上好的方向更可靠。

### 4.2 它提升的是 candidate 归因，而不只是后端 loss 修补

`v3J` 的核心价值是：

```text
把错误的 base-conflict singleton 挡掉；
让训练更干净、更保守；
因此更容易稳定复跑。
```

`v3AB` 的核心价值是：

```text
在 candidate generation 阶段融合 dynamic/static prototype；
先把候选类别本身校准得更准；
再把更好的 candidate 送到后续监督里。
```

这就是为什么 `v3AB` 不只是“更保守地删错点”，而更像是在源头上修 candidate。

### 4.3 它对 ScanNet++ Novel 更友好

相对 `v3J first`，`v3AB first` 在 ScanNet++ 上：

```text
Novel: 0.2198 -> 0.2295  (+0.97pp)
HM:    0.3234 -> 0.3328  (+0.94pp)
```

这很重要，因为 ScanNet++ 一直是更脆弱的数据集。能在这里把 Novel/HM 拉起来，说明 `v3AB` 触到的不是小修小补，而是更接近真正瓶颈。

## 5. 为什么现在还不能直接废掉 v3J

### 5.1 v3J 已经完成了“复跑成立”

`v3J rerun` 的意义不是数值一定最高，而是它已经证明：

```text
first 不是偶然高点；
同一方法在 exact repeat 下仍然双数据集过 paper；
因此它具备主线资格。
```

这件事 `v3AB` 现在还没有完成。

### 5.2 v3AB 在 ScanNet++ 上还没明确压过 v3J rerun

对最关键的 `ScanNet++`：

| 方法 | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| v3J rerun | 0.3848 | 0.6200 | 0.2280 | 0.3334 |
| v3AB first | 0.3797 | 0.6051 | 0.2295 | 0.3328 |

这不是“v3AB 大胜”，而是：

```text
Novel 几乎持平，v3AB 略高；
HM 几乎持平，v3J rerun 略高；
Base 则是 v3J rerun 更稳。
```

所以只看 ScanNet++，两者目前还处在伯仲之间。

### 5.3 当前最缺的不是更多 first，而是 repeat

我们前面已经被 `M03/M04` 教训过一次：

```text
first 很高，不代表方法成立；
必须 repeat，才能分辨“真实提升”还是“轨迹高点”。
```

因此对 `v3AB` 最合理的下一步不是继续叠新 trick，而是先看 exact repeat。

## 6. 现阶段的最终判断

### 6.1 如果问“谁的 first 更强”

答案是：

```text
v3AB stronger than v3J.
```

尤其在 ScanNet200 上，优势很清楚；在 ScanNet++ 上，也至少不弱于 v3J first。

### 6.2 如果问“谁现在更适合作为主线”

答案是：

```text
现在仍然是 v3J 更稳；
但 v3AB 是最有希望接班 v3J 的方法。
```

更准确地说：

- `v3J`：当前稳定主线
- `v3AB`：当前最强候选主线

### 6.3 如果问“v3AB repeat 成功后谁更好”

那时判断会非常清楚：

如果 `v3AB rerun` 满足：

- ScanNet200 继续高于 paper；
- ScanNet++ 继续高于 paper；
- HM 不明显掉出 `v3AB first` 区间；

那它就应该取代 `v3J` 成为新的主线。

## 7. 一句话版本

`v3J` 是目前最稳的已复跑主线，`v3AB` 是目前最强的 first 候选；  
从现有指标看，`v3AB` 已经比 `v3J first` 更好，但还没有用 repeat 彻底证明自己比 `v3J rerun` 更值得接班。
