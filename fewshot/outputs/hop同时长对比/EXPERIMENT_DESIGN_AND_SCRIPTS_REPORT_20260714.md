# LiBRA-3D vs HOP3D 等算力实验设计与脚本报告

日期：2026-07-14  
协议：`equalcompute_libra_hop_s200k5_20260712_v1`

## 1. 报告目的

本报告记录本次 LiBRA-3D 与 HOP3D 等算力实验的目录、训练脚本、等待和评估脚本、预算定义、路由规则、结果以及解释边界。

本次实验回答的是：

> 在预先冻结的实现和成本核算规则下，LiBRA-3D 与 HOP3D 的部署端点是否能在相近 GPU-hours 下比较？

本次实验没有证明“LiBRA 在相同时间下必然优于 HOP3D”。完整配对结果只有 `regis2` 和 `regis3`，并且 HOP3D 的共享 Phase-1 初始化与 LiBRA 的候选搜索路径并不相同。

## 2. 实验位置

### 2.1 等算力工作目录

```text
D:\AI\A800\equal_compute_work
```

主要文件：

```text
EXPERIMENT_PROTOCOL.md
COMMANDS_20260714.md
EQUAL_COMPUTE_REPORT_20260714.md
results_regis2345_20260714.json
aggregate_equal_compute_results.py
aggregate_20260714\completed_rows.csv
aggregate_20260714\paired_hm.csv
aggregate_20260714\summary_mean_sd.csv
aggregate_20260714\hm_gpu_hours_curve.csv
```

### 2.2 LiBRA-3D 协议脚本

```text
D:\AI\A800\equal_compute_work\libra3d_equal_compute_protocol.py
```

该脚本负责：

- 生成 reference 和 candidate manifest；
- 生成 short/full 训练任务；
- 启动训练和 label-free pair diagnostic；
- 合并 short diagnostics；
- 执行 short-stage route lock；
- 启动 top-3 candidate continuation；
- 执行 final route audit 和最终指标解析；
- 记录 GPU-hours、wall time 和部署成本。

对应的历史冻结副本为：

```text
D:\AI\A800\routelock_work\scripts\routelock_scannet200_regis2345_protocol_20260710.py
```

### 2.3 HOP3D Phase-1

原始配置和冻结配置：

```text
D:\AI\A800\equal_compute_work\formal_hop_phase1\phase1_ogd_256.py
D:\AI\A800\equal_compute_work\formal_hop_phase1\equalcompute_phase1_ogd_256_seed2607120.py
D:\AI\A800\equal_compute_work\formal_hop_phase1\manifest.json
```

配置特点：

- Base-class Phase-1，原始计划 `800` epoch；
- `enable_ogd_collection=True`；
- 收集 `500` 个 OGD gradient samples；
- 生成 `model_best.pth` 和 OGD gradient basis；
- 本次 Phase-1 实测：`39707 s`，`44.11888889 GPU-hours`。

生成器：

```text
D:\AI\A800\equal_compute_work\hop_phase1_config_generator.py
```

### 2.4 HOP3D Phase-2

官方源配置和每个 split 的冻结配置：

```text
D:\AI\A800\equal_compute_work\hop_phase2_official.py
D:\AI\A800\equal_compute_work\hop_phase2_config_generator.py

D:\AI\A800\equal_compute_work\formal_hop_phase2\regis2\phase2_entropy_256_k5_5.py
D:\AI\A800\equal_compute_work\formal_hop_phase2\regis2\equalcompute_phase2_regis2_seed2607122.py
D:\AI\A800\equal_compute_work\formal_hop_phase2\regis2\manifest.json

D:\AI\A800\equal_compute_work\formal_hop_phase2\regis3\phase2_entropy_256_k5_5.py
D:\AI\A800\equal_compute_work\formal_hop_phase2\regis3\equalcompute_phase2_regis3_seed2607123.py
D:\AI\A800\equal_compute_work\formal_hop_phase2\regis3\manifest.json

D:\AI\A800\equal_compute_work\formal_hop_phase2\regis4\phase2_entropy_256_k5_5.py
D:\AI\A800\equal_compute_work\formal_hop_phase2\regis4\equalcompute_phase2_regis4_seed2607124.py
D:\AI\A800\equal_compute_work\formal_hop_phase2\regis4\manifest.json
```

Phase-2 的预声明机械修改：

- 官方 `batch_size=16` 在四张 A800 上 OOM，因此冻结为 `batch_size=8`；
- 每 5 epoch 保存 checkpoint；
- 去掉训练内评估，改为外部计时评估；
- 加入 checkpoint-boundary `ComputeBudgetStopHook`；
- 每个 split 使用固定 seed；
- 使用 Phase-1 的 `model_best.pth` 作为 `backbone_weight`。

预算 hook：

```text
D:\AI\A800\equal_compute_work\hop_compute_budget.py
```

### 2.5 异步启动、阻塞等待和评估

```text
D:\AI\A800\equal_compute_work\hop_async_launcher.sh
D:\AI\A800\equal_compute_work\hop_eval_async_launcher.sh
D:\AI\A800\routelock_work\wait_remote_experiment.py
D:\AI\A800\equal_compute_work\collect_hop_metrics.py
```

长任务流程为：

```text
异步提交 -> 核验 PID/GPU -> wait_remote_experiment.py 阻塞等待
-> 检查 exit/end/checkpoint/log -> 解析 metrics.csv
```

`wait_remote_experiment.py` 的 idle 状态只表示 GPU 空闲，不被当作任务成功；成功必须同时有退出状态、checkpoint 和指标证据。

## 3. 实验设计

### 3.1 数据和 split

- 数据集：ScanNet200 generalized few-shot segmentation；
- shot：5-shot；
- 正式 split：`regis2`、`regis3`、`regis4`、`regis5`；
- `regis1` 仅为 smoke，不进入正式均值；
- 最终因用户要求取消，`regis5` 未提交。

### 3.2 GPU 和并行方式

- 使用 GPU `4,5,6,7`；
- LiBRA：最多四个独立的 one-GPU worker 并行；
- HOP：一个 four-GPU DDP 任务；
- 成本统一按 `wall_seconds * allocated_gpu_count / 3600` 计算。

这保证了 GPU-hours 可审计，但不保证两种实现拥有相同的 optimizer step 数、总 batch 或训练噪声。

### 3.3 LiBRA-3D 的训练和路由路径

LiBRA 使用冻结的 `LiBRA-3D-5E-K3-RouteLock`：

1. reference 和 6 个候选各训练到 epoch 5；
2. 对 candidate/reference 执行 label-free paired-logit diagnostics；
3. 按预声明 gate 和 route score 排序；
4. 取 top-3 frontier；
5. 在 short stage 锁定 top-1 identity；
6. top-3 candidate 继续训练到 epoch 20；
7. final diagnostics 只做审计，不能改变已经锁定的部署 identity；
8. 部署锁定 identity 的 full20 checkpoint。

LiBRA 的每个 split 成本包含：

- reference short run；
- 全部 candidate short runs；
- short diagnostics 和模型加载；
- CPU combine/routing；
- reference full run；
- top-3 continuation；
- full diagnostics；
- train-integrated terminal evaluation。

因此 LiBRA 的 GPU 预算有较大的候选搜索和路由固定开销，不是全部用于训练最终部署模型。

### 3.4 HOP3D 的训练路径

HOP 的每个 split 成本包含：

1. 共享 Phase-1 + OGD basis 的四分之一成本；
2. 该 split 的 Phase-2 训练；
3. 外部 four-GPU checkpoint evaluation。

HOP Phase-2 直接训练一个模型，使用官方配置中的 OGD、entropy、conditional entropy、pseudo-label 和相关损失设置；预算 hook 在不超过 LiBRA 成本的位置选择最后一个合法 epoch checkpoint。

Phase-1 的共享成本分摊：

```text
44.11888889 GPU-hours / 4 = 11.02972222 GPU-hours per split
```

HOP 实际预算端点：

- `regis2`：epoch 14；
- `regis3`：epoch 13；
- `regis4`：budget hook 未产生 event，任务超时后停止，不纳入配对结果。

## 4. 实际结果

完整配对结果：

| split | LiBRA HM | HOP HM | LiBRA GPU-h | HOP GPU-h | LiBRA-HOP |
|---|---:|---:|---:|---:|---:|
| regis2 | 0.4126 | 0.4405 | 18.0986 | 17.0216 | -0.0279 |
| regis3 | 0.4272 | 0.4269 | 17.4696 | 16.6258 | +0.0003 |

配对均值（`n=2`，sample SD）：

```text
LiBRA HM: 0.4199 ± 0.0103
HOP HM:   0.4337 ± 0.0096
差值:     -0.0138 ± 0.0199
```

分解后的均值：

```text
LiBRA base mIoU:  0.6820
HOP base mIoU:    0.6698
LiBRA novel mIoU: 0.3034
HOP novel mIoU:   0.3207
```

差距主要来自 novel mIoU，而不是 base mIoU。LiBRA 的 base 结果平均更高，但 novel 结果平均低 `0.0173`，导致 HM 低于 HOP。

未完成状态：

- `regis4` HOP：budget hook 缺少 `.end`、`.exit` 和 budget event，已停止，不报告同预算指标；
- `regis5`：按用户要求未提交；
- HOP 80-epoch reference 和完整中间 checkpoint 曲线：本次收尾未执行。

## 5. 为什么 LiBRA 没有超过 HOP

### 5.1 两者不是相同初始化

HOP 先使用额外的 800-epoch Base Phase-1 和 OGD basis，再进入 Phase-2。LiBRA 直接从 `ptv3_bk` 进入候选/route pipeline。虽然 Phase-1 成本被按四分之一计入 HOP split 预算，但两者获得的模型状态并不等价。

### 5.2 LiBRA 把大量预算用于搜索

LiBRA 需要训练 6 个短候选、做 diagnostics、生成 frontier、继续训练 top-3，并锁定部署 identity。HOP 在相同量级的 GPU-hours 下主要用于单模型的直接优化，因此有效训练比例更高。

### 5.3 5-epoch 无标签 route score 与最终 HM 不完全一致

LiBRA 的路由依据是 novel mass、entropy、margin、base-to-novel ratio 等 logit-flow proxy，而不是最终 HM。该 proxy 在短阶段可能无法可靠预测 full20 的 novel mIoU。

### 5.4 short-stage top-1 锁定不可回退

为了避免测试标签泄漏，协议规定 full-stage diagnostics 只能审计，不能重新选择部署 identity。这提高了可审计性，却牺牲了利用 full-stage 信息纠正误选的能力。

此前同一 frozen RouteLock 机制的 held-out audit 已记录：4 个 split 中 3 个 top-1 低于 reference，top-3 oracle hit 为 `2/4`。这说明当前问题是路由器的部署 top-1 可靠性，而不是候选池完全没有更好模型。

### 5.5 GPU-hours 相近但训练形状不同

LiBRA 使用 one-GPU workers 和 `batch_size=12`；HOP 使用 four-GPU DDP，Phase-2 冻结为总 `batch_size=8`。GPU-hours 相近不等价于相同的 optimizer steps、梯度噪声和数据吞吐。

### 5.6 证据量仍然不足

当前只有两个完整配对 split，且 `regis4`、`regis5` 没有完整的 HOP 配对结果。因此当前数据可以否定“本次运行已经证明 LiBRA 更高”，但不能稳定估计跨 split 的真实方法差异。

## 6. 若要验证“LiBRA 同时长更高”的下一版设计

下一版应在训练前固定以下方案之一：

### 方案 A：同一初始化，比较 adaptation 效率

- LiBRA 和 HOP 都从同一个 `ptv3_bk` 开始；
- 不给 HOP 额外 Phase-1；
- 两者使用同一 per-split GPU budget；
- 固定总 batch、optimizer step 预算和评估成本。

该方案回答的是 LiBRA 的候选路由/adaptation 是否比 HOP 的直接 adaptation 更有效。

### 方案 B：同等预适配，比较完整方法

- HOP 保留 Phase-1 + OGD；
- LiBRA 也分配同等的预适配预算，或把 LiBRA 的公共 reference/backbone 阶段明确计为同类成本；
- 然后对剩余预算进行候选搜索和 Phase-2 adaptation。

该方案回答的是完整方法在相同初始化投资下谁更强。

两种方案都应增加：

- reference-only 对照；
- LiBRA locked top-1；
- LiBRA top-3 oracle（仅 analysis-only）；
- HOP 去掉 OGD/entropy 的消融；
- 至少 3 个预声明 seed；
- novel mIoU、HM、route activation rate、fallback rate、top-1 regret 和 GPU-hours。

## 7. 当前结论

本次实验是一次严格成本审计和失败诊断，不支持把 LiBRA 描述为“同等时间下优于 HOP”。当前最明确的技术瓶颈是：

1. HOP 的额外 Phase-1/OGD 初始化优势；
2. LiBRA 候选搜索带来的固定成本；
3. short-stage 无标签 route score 对 novel mIoU 的预测能力不足；
4. top-1 锁定后无法纠正错误部署。

在修正初始化和预算定义前，不应继续盲目增加 regis5 或重复同一协议；应先确定要验证的是“路由效率”还是“完整方法性能”。
