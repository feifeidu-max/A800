# 原因分析26：region 路线阶段总结与官方口径收束计划

生成时间：2026-05-18

本文承接：

- `原因分析23（CQG-v3G-bs12-regis1总结与v3H-prior-only计划）.md`
- `原因分析24（CQG-v3H-bs12-regis1总结与no-region加速复核计划）.md`
- `原因分析25（no-entropy-bs12-speedprobe总结与chunk控制计划）.md`

这份文档的目标有三个：

1. 把最近这几个 `region` 相关实验整理成一个阶段性报告；
2. 用统一口径复盘最新已完成结果，尤其是 `bs=12 + 官方 chunk=32768`；
3. 给出下一步的收束路线，避免继续在不稳定变量上消耗训练成本。

本文只使用当前已经完成、并且训练口径可核验的结果。后续是否继续挂训练，不反过来影响这里的结论。

## 1. 先说结论

第一，最近这一阶段的 `region` 路线可以阶段性收束了。`v3G region-consistency` 和 `v3H region-prior-only` 都没有证明自己比 `no-entropy` 更强，更没有证明可以在双数据集上稳定扩成 full5。

第二，`region` 系列的主要价值不是“带来最终涨点”，而是帮我们把问题定位得更清楚：

```text
不是简单的 entropy 问题；
不是简单的 batch size 问题；
也不只是 region gate 太硬的问题；
真正的瓶颈是：当前 online region 证据没有把 candidate 质量提升到足以稳定换来 Novel/HM 增益，同时它本身又显著拖慢训练。
```

第三，最新完成的 `ScanNet++ no-entropy bs12 chunk32768 control` 结果进一步收紧了结论。它说明：

```text
在官方口径（bs=12, chunk=32768）下，
当前服务器/当前代码/当前旧初始化的 ScanNet++ no-entropy regis1
并没有复现早期“接近 baseline”的那组乐观结果。
```

第四，这意味着当前阶段最稳妥的判断不再是“继续在线 region 创新”，而是：

```text
1. 正式训练和正式结论全部回到官方口径；
2. 把 no-entropy 作为参考线，而不是默认最终答案；
3. 暂停在线 region 系列 full5；
4. 下一步优先做更干净的 candidate-quality 提升路线，而不是继续做在线 gate/prior 小修补。
```

## 2. 本阶段纳入总结的实验

以下实验都已经完成，且 supervisor state 可核验为 `attempt01_bs12_chunk32768` 或明确记录的 `attempt01_bs12_chunk65536`，无 OOM、无 batch fallback、无 rebatch。

### 2.1 region 系列主实验

| 代号 | 数据集 | exp | 参数口径 | 状态 |
|---|---|---|---|---|
| v3G | ScanNet200 | `scannet200_k5_rcpl_cqg_v3_region_consistency_regis1_bs12_20260516_v3g` | `bs=12, chunk=32768` | success |
| v3G | ScanNet++ | `scannetpp_k5_rcpl_cqg_v3_region_consistency_regis1_bs12_20260516_v3g` | `bs=12, chunk=32768` | success |
| v3H | ScanNet200 | `scannet200_k5_rcpl_cqg_v3_region_prior_only_regis1_bs12_20260516_v3h` | `bs=12, chunk=32768` | success |
| v3H | ScanNet++ | `scannetpp_k5_rcpl_cqg_v3_region_prior_only_regis1_bs12_20260516_v3h` | `bs=12, chunk=32768` | success |

### 2.2 作为阶段参照的前后实验

| 代号 | 数据集 | exp | 参数口径 | 用途 |
|---|---|---|---|---|
| v3E | ScanNet200 | `...teacher_agreement...v3e` | `bs=12, chunk=32768` | 负向 teacher-agreement 参照 |
| v3E | ScanNet++ | `...teacher_agreement...v3e` | `bs=12, chunk=32768` | 负向 teacher-agreement 参照 |
| v3F | ScanNet200 | `...base_soft_keep...v3f_retry1` | `bs=12, chunk=32768` | region 之前的保守 keep 参照 |
| v3F | ScanNet++ | `...base_soft_keep...v3f` | `bs=12, chunk=32768` | region 之前的保守 keep 参照 |
| no-entropy speedprobe | ScanNet200 | `...no_entropy_regis1_bs12_chunk65536_20260517_speedprobe` | `bs=12, chunk=65536` | no-region 快速参照 |
| no-entropy speedprobe | ScanNet++ | `...no_entropy_regis1_bs12_chunk65536_20260517_speedprobe` | `bs=12, chunk=65536` | no-region 快速参照 |
| no-entropy control | ScanNet++ | `...no_entropy_regis1_bs12_chunk32768_20260518_control` | `bs=12, chunk=32768` | 官方 chunk 控制实验 |

## 3. 核心结果汇总

### 3.1 ScanNet200

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 证据等级 |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline 5-regis avg | 0.3931 | 0.6790 | 0.3169 | 0.4320 | 0.5485 | 0.8125 | 主基线 |
| v3E teacher-agreement regis1 | 0.3962 | 0.6761 | 0.3215 | 0.4358 | 0.5527 | 0.8081 | 强 probe |
| v3F base-soft-keep regis1 | 0.3959 | 0.6741 | 0.3217 | 0.4355 | 0.5475 | 0.8031 | 强 probe |
| v3G region-consistency regis1 | 0.3944 | 0.6727 | 0.3202 | 0.4339 | 0.5353 | 0.8089 | 强 probe |
| v3H region-prior-only regis1 | 0.4001 | 0.6897 | 0.3229 | 0.4399 | 0.5438 | 0.8197 | 强 probe |
| no-entropy regis1，chunk65536 | 0.4018 | 0.6753 | 0.3288 | 0.4423 | 0.5423 | 0.8169 | 强 probe |
| 历史 no-entropy regis1，chunk32768 | 0.4022 | 0.6835 | 0.3272 | 0.4425 | 0.5453 | 0.8189 | 高价值参考 |

对 ScanNet200 的阶段结论：

```text
v3G 明显不够好；
v3H 比 v3G 好，但仍没有明显超过 no-entropy；
no-entropy 仍是当前最强的 regis1 参考线之一；
region 带来的主要收益更偏向 Base/allAcc 修复，而不是 Novel/HM 提升。
```

### 3.2 ScanNet++

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 证据等级 |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline regis1 | 0.3777 | 0.6191 | 0.2167 | 0.3211 | 0.4749 | 0.8286 | 主基线 |
| v3E teacher-agreement regis1 | 0.3543 | 0.5748 | 0.2072 | 0.3046 | 0.4495 | 0.8088 | 强 probe |
| v3F base-soft-keep regis1 | 0.3549 | 0.5818 | 0.2036 | 0.3016 | 0.4684 | 0.7980 | 强 probe |
| v3G region-consistency regis1 | 0.3625 | 0.5978 | 0.2056 | 0.3060 | 0.5131 | 0.8002 | 强 probe |
| v3H region-prior-only regis1 | 0.3659 | 0.6082 | 0.2043 | 0.3058 | 0.4689 | 0.8123 | 强 probe |
| no-entropy regis1，chunk65536 | 0.3724 | 0.5916 | 0.2263 | 0.3274 | 0.5090 | 0.7620 | 强 probe |
| no-entropy regis1，chunk32768 control | 0.3636 | 0.5869 | 0.2146 | 0.3143 | 0.4991 | 0.7959 | 本轮最重要控制实验 |
| 历史 no-entropy regis1，chunk32768 | 0.3770 | 0.6146 | 0.2186 | 0.3225 | 0.5097 | 0.8063 | 高价值参考 |

对 ScanNet++ 的阶段结论：

```text
v3E / v3F 明显不成立；
v3G / v3H 只能算“比前几版少坏一些”，但仍没有回到 baseline/no-entropy；
no-entropy 65536 speedprobe 的 Novel/HM 很亮眼，但 Base/allAcc 很差；
最新官方 chunk=32768 控制实验进一步说明，当前 no-entropy 也不能直接当最终答案。
```

## 4. 这一阶段真正说明了什么

### 4.1 v3G 失败，不是因为训练口径脏

`v3G` 两个实验都是最干净的 `attempt01_bs12_chunk32768`，所以它的失败是机制层面的，不是 batch fallback、OOM 恢复、旧初始化缺失这些工程噪声造成的。

最终训练统计：

| 数据集 | candidate_size | base_conflict | region_agreement | region_entropy | region_accept | region_downweight | partial_to_hard |
|---|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | 0.3316 | 0.2202 | 0.1951 | 0.5308 | 0.0819 | 0.9181 | 0.0067 |
| ScanNet++ | 0.9142 | 0.4739 | 0.2551 | 0.5693 | 0.1503 | 0.8497 | 0.0671 |

这组数说明：

1. `accept` 太少，`downweight` 太多。  
   v3G 的主行为不是“找到高质量 region 并增强”，而是“把大多数 region 都判成 downweight”。

2. `region agreement` 不够高，`region entropy` 不够低。  
   也就是说，region 内候选本身并没有形成足够干净的局部一致性。

3. ScanNet++ 上 `base_conflict` 仍接近 0.47。  
   这说明 region 统计看到的很多候选，仍然在和强 base evidence 冲突。

所以 v3G 的问题不是“方向完全错”，而是它把一个还不够可靠的证据源直接拿来在线重分配训练权重，结果既没真正提高 Novel 监督质量，又压掉了太多新增信号。

### 4.2 v3H 失败，说明问题不只是 gate 太硬

`v3H` 已经把 v3G 里最激进的动作拿掉了：

```text
不再 downweight partial loss；
不再 block singleton；
只保留一个更轻的 region prior。
```

最终统计：

| 数据集 | candidate_size | base_conflict | region_agreement | region_entropy | region_accept | partial_to_hard |
|---|---:|---:|---:|---:|---:|---:|
| ScanNet200 | 0.3249 | 0.2293 | 0.1999 | 0.5225 | 0.0849 | 0.0073 |
| ScanNet++ | 1.0187 | 0.4944 | 0.2256 | 0.6136 | 0.1318 | 0.0349 |

v3H 的结果告诉我们：

1. 不是简单把 gate 放松，Novel/HM 就会回来。  
   ScanNet++ 的 Novel/HM 仍然没有被救回来。

2. region prior 的主要作用更像“保 Base”，不是“造新监督”。  
   这就是为什么 v3H 在 ScanNet++ 上比 v3G 稍微稳一点，但仍然明显低于 baseline/no-entropy。

3. online region 统计本身没有把候选变干净。  
   它只是拿现有候选做了再加权，而不是实质提高 candidate precision。

这一步很关键，因为它把一个常见误判排除了：

```text
问题不是 v3G 太硬、v3H 太软之间选哪个；
问题是 online region 这类训练期证据，本身还不足以成为主监督控制器。
```

### 4.3 no-entropy 的价值和上限，现在都更清楚了

no-entropy 的阶段价值已经很明确：

1. 它证明去掉 online entropy/region 的复杂再分配后，训练可以大幅加速；
2. 它证明 Novel 信号确实存在，尤其在 ScanNet++ 上可以看到 Novel/HM 恢复；
3. 它说明当前 candidate 里并不是完全没有有用信息。

但它的上限也同样更清楚：

1. `ScanNet200` 上它仍然是强参考线；
2. `ScanNet++` 上它对 Base/allAcc 的侵蚀还没有解释清楚；
3. 最新 `chunk32768 control` 没有复现早期那组相对乐观的结果。

最新 `ScanNet++ no-entropy bs12 chunk32768 control`：

```text
0.3636 / 0.5869 / 0.2146 / 0.3143 / 0.4991 / 0.7959
```

相对 baseline regis1：

```text
mIoU  -1.41
Base  -3.22
Novel -0.21
HM    -0.68
mAcc  +2.42
allAcc -3.27
```

这个结果说明，当前在官方口径下，ScanNet++ 的 no-entropy 也没有资格被直接写成“稳定主线”。

### 4.4 这一阶段最大的收获，其实是把变量拆干净了

经过 `v3E -> v3F -> v3G -> v3H -> no-entropy control` 这一串实验，现在可以比较明确地说：

```text
teacher-agreement 不是答案；
online region-consistency 不是答案；
online region-prior 也不是答案；
纯粹把 region gate 放松或加硬，都解决不了核心问题；
当前真正缺的不是“更复杂的在线 gate”，而是更高质量的 candidate 来源。
```

## 5. 为什么 region 路线应当阶段性停下

原因有三条，而且三条都很硬。

第一，效果没有过线。  
无论看 ScanNet200 还是 ScanNet++，v3G/v3H 都没有稳定超过 no-entropy，更没有成为可以放心扩 full5 的路线。

第二，成本太高。  
v3H 的 wall time：

```text
ScanNet200: 10h30m30s
ScanNet++ : 18h05m36s
```

对比 no-entropy speedprobe：

```text
ScanNet200: 1h11m51s
ScanNet++ : 1h00m11s
```

这说明 online region 分支的训练期成本非常高，而且这个成本没有换来对应的结果收益。

第三，机制上已经暴露出上限。  
这一阶段所有 region 版本的共同特点都是：

```text
诊断价值 > 训练收益
Base 保护收益 > Novel 提升收益
在线重加权能力 < candidate 质量瓶颈
```

所以继续在当前这条线上调 accept/downweight、prior strength、singleton block，只会越来越像局部打补丁，而不是推进主问题。

## 6. 当前阶段的正式结论

可以作为当前阶段强结论保留的内容：

```text
1. 所有正式训练与正式比较，统一回到官方口径：bs=12, chunk=32768。
2. v3G 和 v3H 都不扩 full5。
3. online region 系列阶段性暂停，不再作为下一轮主训练线。
4. no-entropy 继续保留为重要参考线，但 ScanNet++ 上不能直接当最终答案。
5. 当前最该解决的是 candidate quality，而不是继续做在线 gate/prior 的小改动。
```

不能继续写成强结论的内容：

```text
1. “region 方向已经找到突破口”
2. “只要继续调 region 参数就能稳定转正”
3. “no-entropy 在 ScanNet++ 上已经稳定接近 baseline”
4. “chunk65536 的结果可以直接当正式结果”
5. “单个 regis1 的 Novel/HM 小涨就足够启动 full5”
```

## 7. 下一步行动计划

### P0：正式训练全部锁死官方口径

从现在开始，所有正式训练和正式结论统一使用：

```text
batch_size = 12
rcpl_similarity_chunk_size = 32768
OOM 时不改 bs
OOM 时不改 chunk
不做 rebatch
不做自动 speedup
```

这一步已经落到监督器逻辑里，后续不再接受“参数漂移后的好结果”作为强证据。

### P1：停止 online region 系列新训练

本阶段不再启动：

```text
v3G full5
v3H full5
新的 region threshold 扫描
新的 region prior 小改版 regis1
```

原因很简单：这条线的机制问题已经看清楚了，再跑下去边际信息很低。

### P2：下一步优先做更干净的 candidate-quality 路线

下一步应当把重点放到“先提升 candidate，再进入训练”，而不是“把当前不够干净的 candidate 在训练中继续在线加工”。

建议顺序：

```text
1. 先整理 no-entropy / baseline / region 阶段总结，固化当前报告口径；
2. 下一轮机制探索优先考虑离线 teacher cache / pseudo-label cache；
3. 如果做新 probe，仍然只做 regis1；
4. 任何新 probe 先过 ScanNet200 和 ScanNet++ 双数据集，再考虑是否扩 full5。
```

### P3：如果短期只追“稳结果”，就不要再押 region

如果当前目标是尽快拿到最稳的阶段性结果，而不是继续发明新机制，那么路线应当收成：

```text
ScanNet200：继续把 no-entropy 当主参考线；
ScanNet++ ：baseline 仍是主基线，no-entropy 只保留为机制参考；
region 系列：阶段总结完成后暂停。
```

## 8. 本文涉及的关键数据来源

```text
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_region_consistency_regis1_bs12_20260516_v3g/supervisor_state.json
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_region_consistency_regis1_bs12_20260516_v3g/supervisor_state.json
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_region_prior_only_regis1_bs12_20260516_v3h/supervisor_state.json
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_region_prior_only_regis1_bs12_20260516_v3h/supervisor_state.json
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk65536_20260517_speedprobe/supervisor_state.json
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk65536_20260517_speedprobe/supervisor_state.json
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_no_entropy_regis1_bs12_chunk32768_20260518_control/supervisor_state.json
```
