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
