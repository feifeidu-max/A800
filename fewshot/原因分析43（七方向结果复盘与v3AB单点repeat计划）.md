# 原因分析43：七方向结果复盘与 v3AB 单点 repeat 计划

生成时间：2026-05-20  
本地工作台：`D:\Ai\a800`  
远端项目：`/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp`  
当前决策：废弃 E08/region 弱先验，只保留一个下一步实验：`v3AB prototype_fusion_candidate` exact repeat。

## 1. 统一口径

论文 baseline：

| 数据集 | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| ScanNet200 paper | 0.3923 | 0.6757 | 0.3167 | 0.4312 |
| ScanNet++ paper | 0.3702 | 0.6005 | 0.2166 | 0.3182 |

实验约束继续固定：

- `batch_size = 12`
- `rcpl_similarity_chunk_size = 32768`
- 不通过降 bs 或 chunk 换稳定性
- 先做 `regis1`
- 双数据集同方法验证
- 优先看 HM，其次 Novel
- first 高点必须 exact repeat 后才能作为主线

## 2. 前七个实验结果

### 2.1 ScanNet++

| 优先级 | 方法 | mIoU | Base | Novel | HM | 判断 |
|---:|---|---:|---:|---:|---:|---|
| P01 | v3AA persistence logging | 0.3587 | 0.5814 | 0.2102 | 0.3088 | 全面低于 paper |
| P02 | v3X adaptive static-partial | 0.3696 | 0.6067 | 0.2115 | 0.3137 | Base 过线，但 Novel/HM 不过 |
| P03 | v3AD top2 soft label | 0.3690 | 0.6038 | 0.2126 | 0.3144 | Base 过线，但 Novel/HM 不过 |
| P04 | v3AB prototype fusion | 0.3797 | 0.6051 | 0.2295 | 0.3328 | 唯一四项全过 paper |
| P05 | v3V EMA proxy | 0.3694 | 0.6151 | 0.2056 | 0.3082 | Base 高，Novel 明显掉 |
| P06 | v3W consistency proxy | 0.3676 | 0.5997 | 0.2129 | 0.3143 | 接近但 HM 不过 |
| P07 | v3Z bucket partial weight | 0.3666 | 0.6077 | 0.2058 | 0.3075 | 对 ScanNet++ 伤 Novel/HM |

ScanNet++ 是这轮筛选的硬门槛。只有 v3AB 同时超过 paper 的 mIoU/Base/Novel/HM，并且 HM 相对 paper 提升 `+0.0146`。这说明当前最可靠的正信号不是“更强的 static-partial 权重”，而是候选生成阶段的 prototype fusion。

### 2.2 ScanNet200

| 优先级 | 方法 | mIoU | Base | Novel | HM | 判断 |
|---:|---|---:|---:|---:|---:|---|
| P01 | v3AA persistence logging | 0.3883 | 0.6363 | 0.3222 | 0.4278 | HM 低于 paper |
| P02 | v3X adaptive static-partial | 0.4021 | 0.6521 | 0.3354 | 0.4430 | 过 paper |
| P03 | v3AD top2 soft label | 0.4028 | 0.6783 | 0.3294 | 0.4434 | 过 paper |
| P04 | v3AB prototype fusion | 0.4095 | 0.6763 | 0.3384 | 0.4511 | 跨数据集最稳 |
| P05 | v3V EMA proxy | 0.3984 | 0.6718 | 0.3255 | 0.4385 | 过 paper 但弱 |
| P06 | v3W consistency proxy | 0.3989 | 0.6852 | 0.3226 | 0.4386 | 过 paper 但弱 |
| P07 | v3Z bucket partial weight | 0.4120 | 0.6848 | 0.3393 | 0.4537 | ScanNet200 单项最佳 |

ScanNet200 上 v3Z 的 HM 比 v3AB 高 `0.0026`，但 v3Z 在 ScanNet++ 上 HM 只有 `0.3075`，低于 paper `0.3182`。按当前规则，ScanNet++ HM 低于 paper 的方向不能作为主线。因此，单点投入时不能选 v3Z。

## 3. 深层原因判断

这七个实验把问题边界收得更清楚了：

1. static-partial 确实有信号，但它是数据集敏感的。  
   v3Z 在 ScanNet200 上最好，却在 ScanNet++ 上伤 Novel/HM，说明静态证据权重一旦变强，会把 ScanNet++ 中的 dynamic-only Novel evidence 压掉。

2. 只改变 hard target 形状不够。  
   v3AD 的 top2 soft label 在两个数据集都不差，但 ScanNet++ 仍然过不了 paper。它缓解了 hard singleton 过尖的问题，却没有从源头修正候选类别归因。

3. 当前 v3V 不是有效的 true EMA。  
   v3V 在 ScanNet++ 上 Base 高、Novel 低，说明它更像把模型推回常见/base 类，而不是稳定 Novel 候选。后续若做 EMA，需要重新设计 temporal state，但这不是现在唯一实验的最佳选择。

4. v3AB 的优势在候选生成阶段。  
   它用 dynamic/static prototype fusion 先改善 candidate，再进入后续 loss。相比在 loss 端调权重，它更早地修正类别归因，所以同时提升 ScanNet++ Novel 和 ScanNet200 Novel。

结论：当前首要矛盾不是“该给 partial 多大权重”，而是“candidate 本身是否更准、更稳定”。v3AB 是目前唯一直接命中这个矛盾且双数据集表现都强的方向。

## 4. 为什么只做 v3AB repeat

不做新组合的原因：

- v3AB + v3Z 可能把两个机制混在一起，若失败无法判断是 prototype fusion 问题还是 static-partial 权重问题。
- v3Z 虽然 ScanNet200 最好，但已经在 ScanNet++ 触发硬停止条件。
- v3AB first 已经足够强，下一步最有价值的是确认稳定性，而不是继续扩大搜索面。
- v3AB 单次耗时约 1 到 1.3 小时，满足单实验 3 小时内完成的要求。

因此本轮只挂一个实验：

```text
方法：v3AB prototype_fusion_candidate exact repeat
目标：验证 P04 first 高点是否可复现
ScanNet++ GPU：6
ScanNet200 GPU：7
bs：12
chunk：32768
epoch/eval_epoch：20/20
```

## 5. 已执行操作

1. 已停止 E08 `v3ac_region_weak_prior_only`：
   - ScanNet++ P08 已释放 GPU6
   - ScanNet200 P08 已释放 GPU7
   - E08 本轮废弃，不进入结果判断

2. 已清理旧优先队列的残留影响。

3. 已挂起单点 v3AB repeat：

```text
scannetpp_k5_rcpl_cqg_v3ab_prototype_fusion_candidate_regis1_bs12_chunk32768_v3ab_rerun1_20260520
scannet200_k5_rcpl_cqg_v3ab_prototype_fusion_candidate_regis1_bs12_chunk32768_v3ab_rerun1_20260520
```

脚本：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/scripts/run_single_v3ab_repeat_20260520.sh
```

日志：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/logs/single_v3ab/scannetpp_gpu6_v3ab_rerun1_20260520.log
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/logs/single_v3ab/scannet200_gpu7_v3ab_rerun1_20260520.log
```

auto-resume 策略：

- OOM 或意外失败后仍使用当前参数续训
- batch size 固定 12
- chunk 固定 32768
- 优先从当前实验最新 checkpoint 续训
- 外层 watchdog 为 3 小时，超时停止该单点实验

## 6. repeat 判据

### 6.1 成功

满足以下条件则把 v3AB 升为当前主线：

| 数据集 | 最低要求 |
|---|---|
| ScanNet++ | HM >= 0.3182，Novel >= 0.2166 |
| ScanNet200 | HM >= 0.4312，Novel >= 0.3167 |
| 稳定性 | repeat HM 相对 first 不出现明显坍塌，理想跌幅 <= 0.005 |

如果 repeat 成功，下一步不再做横向扫法，直接进入 v3AB 的 full5 或少量 repeat 方差确认。

### 6.2 失败

如果 ScanNet++ repeat 掉回 paper 以下，说明 P04 first 仍可能是候选轨迹偶然高点。此时不应马上换新方法，而应只围绕 v3AB 做一件事：

```text
对比 first 与 repeat 的 v3r/v3t candidate bucket 日志，
找出 prototype fusion 后 candidate 是否仍发生 label flip，
尤其检查 static-empty、static-partial、base-conflict singleton 的 Novel 流向。
```

失败后的修正方向仍然围绕 v3AB，而不是重新打开八方向 sweep。

## 7. 当前核心假设

v3AB 若能 repeat 成功，说明：

```text
候选生成阶段的 prototype fusion 比 loss 端调权重更关键；
static 信息应该作为 candidate calibration，而不是 hard gate 或强 partial 权重；
ScanNet++ 的主要风险是 dynamic-only Novel 被 static 权重压掉，而不是 Novel 证据完全不存在；
下一阶段应围绕“更稳的候选融合”深挖，而不是扩大方法面。
```

这就是当前要专注做好的一个点。
