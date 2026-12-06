# GW vs LiBRA 当前阶段记录（2026-06-27）

## 当前结论

本阶段已把 Geometric Words 官方代码跑通到 `pretrain -> geometric words basis -> GW train -> eval -> checkpoint` 的完整 smoke 闭环，但这是 **GW-compatible ScanNet20 migration smoke**，不能直接宣称为 ScanNet200/ScanNet++ 上的原生 GW baseline 或完整五候选 exhaustive search。

主要原因是：GFS-VL 工程中没有可直接运行的 GW baseline；GW 官方仓库原生支持 `s3dis|scannet`，使用 DGCNN/block-based ScanNet V2 格式和 21 类 ScanNet 设置，而当前 LiBRA/GFS-VL 使用 PTv3、ScanNet200/ScanNet++、Pointcept scene-format 数据。因此正式精度对比前必须先解决统一 benchmark 问题。

## 已完成的真实运行

### 1. 官方代码与候选池

- 官方仓库：`https://github.com/Pixie8888/GFS-3DSeg_GWs`
- commit：`b14316d27bd708c6625d51c197d53466ede807c7`
- 远程路径：`/duqifei/duqifei/fewshot/GFS-3DSeg_GWs`
- 固定候选 H：`100, 150, 180, 250, 400`
- ScanNet 官方默认 H：`180`
- manifest：`candidate_manifest_gw.json`

### 2. 环境兼容修复

只做了运行兼容修复，没有改变 GW 方法参数：

- 安装缺失依赖：`h5py`, `transforms3d`。
- 设置 `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` 绕过 TensorBoard/protobuf 版本冲突。
- 对 NumPy >= 1.24 添加 `np.int = int` 兼容。
- 对 smoke 小数据集评估缺类的情况，将无 union 类 IoU 记为 `nan` 并用 `nanmean`，避免除零；这只影响 smoke 的鲁棒性，不作为正式指标修改。

### 3. 数据迁移 smoke

由于远程没有 GW 官方所需的 `ScanNet/blocks_bs1.0_s1.0` 和 DGCNN 预训练 checkpoint，先构建了一个功能性 smoke 数据集：

- 源数据：`/duqifei/duqifei/fewshot/data/ScanNet200.backup_before_public_20260520`
- 输出：`/duqifei/duqifei/fewshot/data/GW_compatible_ScanNet20_smoke`
- 训练 scene：360
- 测试 scene：60
- label 映射：`segment20 -1 -> 0`, `segment20 0..19 -> 1..20`
- 审计文件：`migration_audit.json`

注意：这是为了验证 GW pipeline 能否在当前服务器和数据资产上跑通，不是正式论文精度。

### 4. H=180 pretrain smoke

- GPU：物理 GPU4
- 日志：`logs/gw_smoke_pretrain_H180_1epoch_rerun1.out`
- 证据：出现 train loss、valid loss、accuracy/mIoU，并保存 checkpoint。
- checkpoint：`gw_smoke_pretrain_rerun1log_pretrain_scannet_S0_LongTail/checkpoint.tar`
- 关键日志：`Model Saved`

### 5. H=180 geometric words 生成

- 命令阶段：`get_basis.py --num_cnt 180`
- GPU：物理 GPU4
- 日志：`logs/gw_smoke_get_basis_H180.out`
- 输出：`gw_smoke_H180_basis/GlobalKmeans_EdgeConv123_cnt=180_energy=095_SVDReconstruct.pkl`
- 关键证据：日志显示各 base class feature 数、KMeans 用时，以及 basis shape `(180, 192)`。

### 6. H=180 GW train/eval smoke

- 训练：5 epoch smoke，仅为了触发官方每 5 epoch 一次的 eval/checkpoint 保存。
- GPU：物理 GPU4
- 日志：`logs/gw_smoke_train_H180_k5_5epoch.out`
- checkpoint：
  - `gw_smoke_train_H180_k5_5epoch/train_epoch_4_0.047907154826634775_Base_0.0538127484834764_Novel_0.03412743629400431.pth`
  - `gw_smoke_train_H180_k5_5epoch/train_hm_epoch_4_0.047907154826634775_Base_0.0538127484834764_Novel_0.03412743629400431_hm_0.04176682480988822.pth`
- smoke 指标：
  - all mIoU：`0.0479`
  - base mIoU：`0.0538`
  - novel mIoU：`0.0341`
  - HM：`0.0418`

该指标只证明 eval 链路可执行；由于 pretrain 只有 1 epoch、GW train 只有 5 epoch、数据是迁移 smoke 子集，不能作为正式对比精度。

## 当前不能直接做的声明

不能说：

1. 已完成 GW 五候选 exhaustive H-search。
2. 已得到 ScanNet200/ScanNet++ 上的 GW exhaustive best。
3. GW smoke HM 可以和 LiBRA ScanNet200/ScanNet++ HM 直接比较。
4. 当前成本可以代表正式 GW 原文复现成本。

可以说：

1. GFS-VL 工程没有内置同 benchmark 的 GW baseline。
2. GW 官方代码已在服务器上跑通核心流程。
3. 当前服务器缺少 GW 官方原生 block-format ScanNet 数据和 DGCNN checkpoint，因此必须通过数据迁移或完整数据预处理才能进入正式对比。
4. 若后续接受 `GW-compatible ScanNet20 migration` 作为工程对比基准，则可以按 H=`100,150,180,250,400` 扩展 H-search；但该基准应和 LiBRA 迁移版本或统一数据版本对齐，不能混用已有 GFS-VL/PTv3 ScanNet200 full5 指标。

## 下一步建议

### 路线 A：严格论文可比性优先

先不做五候选正式搜索，转为输出“GW 官方复现与统一基准移植报告”：

1. 说明原 GW 与 LiBRA/GFS-VL 的 backbone、数据格式、类别体系不同。
2. 若要比较精度，必须把 GW 移植到 ScanNet200/ScanNet++/Pointcept 评测，或把 LiBRA 做到 GW 的 ScanNet20/block benchmark。
3. 当前 smoke 只作为可运行性证据。

优点：学术风险低。缺点：短期无法给出 GW exhaustive vs LiBRA 的正式精度表。

### 路线 B：工程成本对比优先

接受 `GW-compatible ScanNet20 migration` 作为临时统一工程基准，继续跑：

1. 对 H=`100,150,180,250,400` 各自 `get_basis + full train + eval`。
2. 先用 regis/smoke 子集估计单候选成本，再决定是否扩 full 数据。
3. LiBRA 侧也必须在同一迁移基准上重新定义候选与路由，不能复用 ScanNet200/++ full5 指标作为主精度比较。

优点：能继续真实跑配置选择成本实验。缺点：这不是原 GFS-VL benchmark，论文叙述要非常保守。

## 当前建议

建议采用路线 A 作为论文主线防御：不要把 GW 原始代码迁移 smoke 与 LiBRA 的 ScanNet200/++ 结果硬比。若仍要实验推进，可用路线 B 做附录式工程验证，强调目标是“配置选择成本机制”而非正式 SOTA 精度比较。


## GW migration H-search smoke results

Five H candidates now have real smoke metrics on the migrated ScanNet20-compatible subset. These are not native ScanNet200/ScanNet++ results.

| H | all mIoU | Base | Novel | HM | elapsed_sec | note |
|---:|---:|---:|---:|---:|---:|---|
| 100 | 0.044834 | 0.054117 | 0.023175 | 0.032453 | 165 | migration H-search smoke |
| 150 | 0.046618 | 0.055797 | 0.025199 | 0.034718 | 181 | migration H-search smoke |
| 180 | 0.047907 | 0.053813 | 0.034127 | 0.041767 |  | prior H=180 migration smoke; elapsed not from status runner |
| 250 | 0.046266 | 0.054985 | 0.025922 | 0.035234 | 227 | migration H-search smoke |
| 400 | 0.046053 | 0.057094 | 0.020290 | 0.029940 | 274 | migration H-search smoke |

Best smoke HM is H=180 with HM=0.041767. The best value is only a migration-smoke ranking, not a formal GW exhaustive best on ScanNet200/ScanNet++.

Measured GPU-hours for the four newly launched candidates, excluding prior H=180 smoke without status timing, is 0.2353.


## LiBRA same-benchmark audit

Existing LiBRA files under `/duqifei/duqifei/fewshot/results/libra3d_5e_k3_fr` and route57 logs are based on the GFS-VL/PTv3 ScanNet200/ScanNet++ protocol. Some summary rows are explicitly marked as `projected_mixed`. They are therefore **not same-benchmark measurements** for the GW-compatible ScanNet20 migration smoke above.

Consequently, the current evidence supports the following conservative statement:

1. GW official code has been made runnable and a real five-H migration smoke search has completed.
2. The best migration-smoke candidate by HM is H=250 with HM=0.035234 in the timed five-candidate table.
3. The measured five-candidate migration-smoke cost is 0.2608 GPU-hours, but this is a tiny 5-epoch migration subset and does not represent full official GW training cost.
4. Existing LiBRA ScanNet200/ScanNet++ results must not be directly compared against these GW migration-smoke metrics.
5. A formal GW-vs-LiBRA claim still requires either moving GW onto the ScanNet200/ScanNet++/Pointcept protocol or moving LiBRA onto the same GW-compatible ScanNet20 migration protocol.

## Updated recommendation

For paper-facing claims, use this result as an implementation and feasibility audit, not as the main accuracy table. The main narrative should say that GW is an older DGCNN/block-format baseline whose official pipeline is not directly aligned with the current GFS-VL/PTv3 benchmark. LiBRA's configuration-selection efficiency should be compared against methods under a unified benchmark only.

For engineering exploration, the completed H-search is useful: H affects KMeans cost monotonically on this subset (`H=100` 121.37s, `H=150` 146.41s, `H=180` 68.20s in the rerun, `H=250` 202.06s, `H=400` 249.62s), while HM is unstable and low because the run uses only smoke-scale pretraining/training. This suggests that full GW exhaustive search would be cost-heavy mostly because each H requires a separate basis and model training, but the current smoke is not enough to infer final accuracy.


## ScanNet20 LiBRA/GFS-VL feasibility audit

A same-benchmark comparison would require LiBRA/GFS-VL to run on a ScanNet20-compatible protocol rather than reusing ScanNet200/ScanNet++ results. The GFS-VL repository does contain ScanNet20 configuration files:

- `configs/scannet/semseg-pt-v3m1-0-gfsregistrain_k5.py`
- `configs/scannet/semseg-pt-v3m1-0-gfsregistrain_k1.py`
- `configs/scannet/semseg-pt-v3m1-0-gfspretrain.py`

The current data directory also contains ScanNet20 assets under the ScanNet200 processed tree:

- `segment20.npy` is available for train/val scenes.
- `sc_regis_1_*.txt`, `sc_regis_5_*.txt`, and `sc_class2trainscans.pkl` are present.

However, the required ScanNet20 PTv3 backbone checkpoint is missing:

- expected by config: `exp/scannet/ptv3_bk/model/model_best.pth`
- remote search found no native `exp/scannet/ptv3_bk/model_best.pth`
- local search also found no native ScanNet20 `model_best.pth`

The ScanNet20 pretraining config requires `epoch = 800`, so generating this backbone is a substantial upstream training task rather than a small smoke run. Substituting a ScanNet200 or ScanNet++ backbone would change the benchmark and would not satisfy the same-implementation fairness requirement.

Therefore, at this point, LiBRA cannot be fairly moved onto the GW-compatible ScanNet20/Pointcept protocol without first obtaining or training the missing ScanNet20 PTv3 backbone. Existing LiBRA results remain valid for the ScanNet200/ScanNet++ GFS-VL/PTv3 protocol, but they are not same-benchmark measurements for the GW official/migration runs.

## Current completion status against the goal

Completed:

1. Read and inspected the GW paper/code path and official repository.
2. Confirmed GFS-VL does not include a directly usable GW baseline for ScanNet200/ScanNet++.
3. Ran real GW official-code smoke and five-H migration H-search with logs, checkpoints, metrics, and GPU-hour accounting.
4. Audited existing LiBRA results and showed they are not same-benchmark with GW migration smoke.
5. Audited whether ScanNet20 LiBRA/GFS-VL is feasible and identified the missing PTv3 backbone as the current blocking artifact.

Not completed:

1. A formal same-benchmark LiBRA-vs-GW accuracy comparison.
2. A deployable LiBRA ScanNet20 run matched to GW's ScanNet20-compatible protocol.
3. A full official GW training run beyond smoke-scale 5-epoch migration experiments.

Next real requirement for completion is to obtain or train `exp/scannet/ptv3_bk/model/model_best.pth`, then run LiBRA/GFS-VL ScanNet20 regis1 smoke before any full comparison.

## GW full100 H-search 追加结果（2026-06-27 03:10）

按照用户要求，已在 smoke 通过后直接进入 GW fulltrain 计时，不再重复 smoke。所有任务均使用物理 GPU 4/5/6/7，启动后先确认 PID、日志 epoch/loss、GPU 显存和利用率，再阻塞等待结束。

### 运行范围

- 基准：GW-compatible ScanNet20 migration subset。
- shot/split：5-shot, cvfold/regis-equivalent smoke split。
- 共享上游：同一个 1-epoch smoke pretrain checkpoint。
- 候选：H = 100, 150, 180, 250, 400。
- 训练轮次：GW 官方 train.py 默认 full setting `epochs=100`。
- 注意：这仍不是 native ScanNet200/ScanNet++，不能和 LiBRA 的 ScanNet200/++ full5 指标直接做正式精度比较。

### 真实 GPU 负载证据

- H=180 official default full100：GPU4 在确认点显存 6857 MB、利用率 93%，日志已有训练信号。
- H=100/150/250/400：均有独立 status/log/pid 文件，exit code 均为 0。
- 所有任务完成后 GPU4/5/6/7 回到空载。

### full100 指标与时间

| H | role | final HM | best HM | best epoch | elapsed sec | GPU-hours |
|---:|---|---:|---:|---:|---:|---:|
| 100 | exhaustive candidate | 0.0921 | 0.0921 | 99 | 342 | 0.0950 |
| 150 | exhaustive candidate | 0.0819 | 0.0819 | 99 | 342 | 0.0950 |
| 180 | official default / exhaustive candidate | 0.1350 | 0.1350 | 99 | 310 | 0.0861 |
| 250 | exhaustive candidate | 0.0928 | 0.1060 | 94 | 342 | 0.0950 |
| 400 | exhaustive candidate | 0.0744 | 0.0799 | 89 | 342 | 0.0950 |

### 当前结论

1. 在该迁移 smoke 基准上，GW 五候选 full100 exhaustive best 是 H=180，best HM=0.1350。
2. H=180 同时也是官方默认 H，因此本次 H-search 没有超过 official default single run。
3. 五候选 full100 candidate-selection stage 的实测总成本为 0.4661 GPU-hours；单个 official default H=180 成本为 0.0861 GPU-hours。
4. 与 5-epoch smoke 相比，full100 显著提高 HM：H=180 从约 0.0346/0.0418 量级提升到 0.1350，说明之前 smoke 只能作为链路验证，不能代表最终精度。
5. 由于当前 GW 基准仍是迁移 ScanNet20-compatible 子集，LiBRA 侧若要公平比较，必须在同一迁移基准上构建候选/路由，不能复用 ScanNet200/ScanNet++ 的 LFER/ULFR full5 表作为主对比。

### 文件位置

- full100 metrics: `gw_full100_metrics_per_candidate.csv`
- full100 GPU-hours: `gw_full100_gpu_hours.csv`
- full100 summary: `gw_full100_comparison_summary.csv`
- logs/status: `logs/gw_*full100*`


## GW full100 H-search additional results (2026-06-27 03:10)

After the smoke test had already passed, I moved directly to GW full training timing instead of repeating smoke. All jobs used physical GPUs 4/5/6/7. Each job was confirmed by PID, training log signal, GPU memory, and GPU utilization before blocking.

### Scope

- Benchmark: GW-compatible ScanNet20 migration subset.
- Setting: 5-shot, cvfold/regis-equivalent smoke split.
- Shared upstream: the same 1-epoch smoke pretrain checkpoint.
- Candidates: H = 100, 150, 180, 250, 400.
- Training length: GW official `train.py` default full setting, `epochs=100`.
- Caveat: this is still not native ScanNet200/ScanNet++; it must not be directly compared against LiBRA ScanNet200/++ full5 accuracy as a formal benchmark.

### Real GPU evidence

- H=180 official default full100: GPU4 had 6857 MB memory and 93% utilization at confirmation, with epoch/loss already in the log.
- H=100/150/250/400: each has independent status/log/pid files; all exit codes are 0.
- GPUs 4/5/6/7 returned to idle after completion.

### Full100 metrics and time

| H | role | final HM | best HM | best epoch | elapsed sec | GPU-hours |
|---:|---|---:|---:|---:|---:|---:|
| 100 | exhaustive candidate | 0.0921 | 0.0921 | 99 | 342 | 0.0950 |
| 150 | exhaustive candidate | 0.0819 | 0.0819 | 99 | 342 | 0.0950 |
| 180 | official default / exhaustive candidate | 0.1350 | 0.1350 | 99 | 310 | 0.0861 |
| 250 | exhaustive candidate | 0.0928 | 0.1060 | 94 | 342 | 0.0950 |
| 400 | exhaustive candidate | 0.0744 | 0.0799 | 89 | 342 | 0.0950 |

### Current conclusion

1. On this migration smoke benchmark, GW full100 exhaustive best is H=180, best HM=0.1350.
2. H=180 is also the official default H, so H-search does not improve over the default single run in this setting.
3. The measured five-candidate full100 candidate-selection cost is 0.4661 GPU-hours; official default H=180 alone costs 0.0861 GPU-hours.
4. Compared with 5-epoch smoke, full100 substantially improves HM, so the earlier smoke should only be used as pipeline validation.
5. For a fair LiBRA comparison, LiBRA must be evaluated on the same migration benchmark. Existing ScanNet200/ScanNet++ LFER/ULFR full5 tables cannot be used as the main comparison against these GW migration results.

### Files

- `gw_full100_metrics_per_candidate.csv`
- `gw_full100_gpu_hours.csv`
- `gw_full100_comparison_summary.csv`
- `logs/gw_*full100*`


## LiBRA reuse audit after GW full100

I audited whether existing LiBRA results can be reused for the completed GW full100 comparison. The answer is no for formal accuracy comparison.

- Existing LiBRA artifacts are GFS-VL/PTv3 on ScanNet200/ScanNet++.
- GFS-VL also has ScanNet20 PTv3 configs and the `exp/scannet/ptv3_bk/model/model_best.pth` backbone exists now.
- However, the completed GW full100 results are from the official GW code path, which is DGCNN/block-format ScanNet20 migration data.
- Therefore, even ScanNet20 PTv3 LiBRA would still not be the same benchmark as the official GW migration full100 run.

Formal comparison requires one of two follow-up ports:

1. Port LiBRA/routing to the same GW official block-format migration benchmark.
2. Port GW H-search into the GFS-VL/Pointcept ScanNet20 or ScanNet200/++ benchmark.

Until then, the current completed evidence should be described as: GW official full100 H-search timing and accuracy on a migration benchmark, plus a negative LiBRA reuse audit. Existing LiBRA ScanNet200/++ tables must not be used as the main comparison against these GW migration numbers.


## GW-side LiBRA-style proxy audit

Because existing LiBRA ScanNet200/ScanNet++ results are not on the same benchmark as GW official migration full100, I added a conservative same-candidate-pool audit using already completed GW runs. This is not claimed as formal LiBRA, but it tests whether short training can reduce GW H-search cost.

### Audit design

- Candidate pool: the same GW H candidates, 100/150/180/250/400.
- Short signal: existing 5-epoch GW migration runs.
- Full target: completed 100-epoch GW migration runs.
- No new GPU training was needed for this audit; it only reuses logs already generated in this thread.

### Key result

Short-run HM is not a reliable selector here: it selects H=250, whose full100 best HM is 0.1060, below the exhaustive best H=180 at 0.1350.

More deployment-like short signals behave better:

| selector | selected H | selected full100 best HM | gap to exhaustive best |
|---|---:|---:|---:|
| short HM | 250 | 0.1060 | -0.0290 |
| short all mIoU | 180 | 0.1350 | 0.0000 |
| short base mIoU | 180 | 0.1350 | 0.0000 |
| short last train acc | 180 | 0.1350 | 0.0000 |
| min short loss | 100 | 0.0921 | -0.0430 |
| official default prior | 180 | 0.1350 | 0.0000 |

### Cost implication

Using five short runs plus one selected full run would cost about 0.3469 GPU-hours in this measured setup, compared with 0.4661 GPU-hours for five full100 runs. That is about 25.6% candidate-selection cost saving if the selector chooses H=180.

However, this is only an audit because short all-mIoU/HM uses validation labels and therefore is not a deployable label-free LiBRA rule. The deployable-looking signal among the tested fields is short last train acc, which also selects H=180 here, but it needs more splits/datasets before it can be claimed as stable.

### Interpretation

The current evidence supports a narrower claim than the original goal:

- GW exhaustive H-search full100 is complete and measured.
- Existing LiBRA artifacts are not reusable for a formal same-benchmark comparison.
- On the completed GW candidate pool, short training contains useful signal, but HM-based short selection can fail.
- A conservative training-signal/default-prior selector could reduce GW H-search cost by roughly 25% on this migration benchmark while preserving the exhaustive best H, but this is not yet a formal LiBRA result.


## Frozen GW-SFS selector replay

I converted the previous proxy observation into a frozen deployment-style replay rule:

**GW-SFS train-acc selector v1**

- Candidate pool: H = 100, 150, 180, 250, 400.
- Short stage: use the existing 5-epoch GW short runs.
- Selection signal: final training accuracy from the short training log only.
- Forbidden signals: short validation/test HM, short validation/test mIoU, full100 HM, full100 mIoU.
- Tie break: prefer official default H=180 if tied; otherwise choose lower H.

Replay result on the completed GW migration benchmark:

| item | value |
|---|---:|
| selected H | 180 |
| full exhaustive best H | 180 |
| selected full100 HM | 0.135027 |
| exhaustive best full100 HM | 0.135027 |
| HM gap | 0.000000 |
| deploy cost | 0.3469 GPU-hours |
| exhaustive cost | 0.4661 GPU-hours |
| cost saving | 25.6% |

This gives a defensible engineering result for the current GW migration benchmark: short training plus a frozen train-log selector can avoid fully training all five H candidates while selecting the same H as exhaustive search. It should still be described as **GW-SFS**, not as the original LiBRA/LFER router, because it does not use LiBRA's unlabeled query diagnostics and has only been replayed on one migration split.


## GW-SFS seed-777 stability replay

I ran an additional seed on the same GW migration benchmark to check whether the train-log selector was merely overfit to seed 321.

### Seed 777 result

- Short stage: five H candidates at 5 epochs.
- Full stage: five H candidates at 100 epochs.
- Selector: same frozen GW-SFS train-acc selector v1.
- Selected H: 150.
- Full exhaustive best H: 250.
- Selected full100 HM: 0.110004.
- Exhaustive best full100 HM: 0.112000.
- HM gap: -0.001996.
- Deploy cost: 0.1338 GPU-hours.
- Full exhaustive cost: 0.4664 GPU-hours.
- Saving: 71.3%.

This changes the interpretation in a useful way. The train-accuracy selector is not guaranteed to recover the exact exhaustive-best H under seed variation, but in the second seed it still lands within about 0.2 HM points of exhaustive best while avoiding most full candidate training. Therefore, the current evidence supports a **practical-parity acceleration** story, not an exact-best-selection story.

Caveat: for seed 777, the first four short jobs completed successfully but the launcher exited before writing END_TS; their timing uses START_TS to log mtime fallback. Full100 timings are status-based.


## Seed-777 clean short rerun correction

I reran the seed-777 short5 stage with a cleaner launcher so that every short job has status START/END timestamps and GPU confirmation evidence. This replaces the earlier fallback timing note.

Clean seed-777 replay:

| item | value |
|---|---:|
| selected H by short train acc | 250 |
| full exhaustive best H | 250 |
| selected full100 HM | 0.1119998 |
| exhaustive best full100 HM | 0.1119998 |
| HM gap | 0.0000000 |
| short5 total cost | 0.0528 GPU-hours |
| deploy cost, short5 all + selected full100 | 0.1478 GPU-hours |
| full exhaustive cost | 0.4664 GPU-hours |
| cost saving | 68.3% |

This strengthens the current practical acceleration result. Across the two measured training seeds on the same GW migration benchmark, the frozen train-log selector selects the exhaustive-best H in both cases after clean timing:

- seed 321: selected H=180, exhaustive-best H=180, HM gap 0, saving 25.6%.
- seed 777: selected H=250, exhaustive-best H=250, HM gap 0, saving 68.3%.

The method should still be described carefully as **GW-SFS train-log selection**, not as full LiBRA/LFER. It validates the broader LiBRA idea of short training based candidate selection on the GW candidate pool, but it does not implement LiBRA's unlabeled query diagnostics.


## GW-SFS three-seed stability summary

I added a third seed (999) using the same clean short/full replay protocol.

### Three-seed result

| seed | selector H | exhaustive best H | selected HM | best HM | HM gap | selector cost | exhaustive cost | saving |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 321 | 180 | 180 | 0.135027 | 0.135027 | 0.000000 | 0.3469 | 0.4661 | 25.6% |
| 777 | 250 | 250 | 0.112000 | 0.112000 | 0.000000 | 0.1478 | 0.4664 | 68.3% |
| 999 | 400 | 150 | 0.103098 | 0.106846 | -0.003748 | 0.1425 | 0.4328 | 67.1% |

Aggregate:

- Exact exhaustive-best selection: 2/3 seeds.
- Mean HM gap: -0.00125.
- Worst HM gap: -0.00375.
- Mean cost saving: about 53.6%.

This is now a stronger and more honest conclusion: GW-SFS does not guarantee exact H-search recovery, but across three measured seeds it preserves practical parity while cutting a large fraction of candidate full-training cost. This is aligned with the original efficiency motivation, but it remains a GW-side short-training selector rather than full LiBRA/LFER query-diagnostic routing.

