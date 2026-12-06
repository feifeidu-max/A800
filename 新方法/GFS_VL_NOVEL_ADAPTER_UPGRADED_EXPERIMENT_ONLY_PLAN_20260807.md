# GFS-VL Novel-Class Adapter 升级后续实验方案（仅实验）

> 更新：2026-08-07  
> 数据集：ScanNet200，5-shot，`regis1`  312 个 validation scenes  
> 远端仓库：`/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp`  
> 实验根目录：`/duqifei/duqifei/fewshot`

本文件只规定升级版 Novel-Class Adapter（UCGRA）的后续实验执行、门槛、命令、产物和结果记录。不重复说明方法或文献，不重新训练已有 baseline，也不把 train audit 当作 held-out 证据。

## 1. 实验目标

正式比较只保留两组：

1. 已有 strict GFS-VL/V3U baseline，直接复用既有 checkpoint 和结果。
2. GFS-VL + 完整 UCGRA Adapter，保留原始 PS、AI、target builder、candidate 拓扑和最终 PTv3 student 流程，只在验证通过后训练原始 student 20 epochs。

冻结审计阶段额外使用 F0--F5 诊断开关，用于定位增益来自哪里；F0--F4 不单独训练 student，也不作为额外正式模型报告。

必须回答四个问题：

- PTv3 与 VLM 的同类 Novel prototype 是否在 held-out support 上保持可区分；
- Adapter 是否改善进入 PS 之前的 Novel membership，而不是只在 Novel 类之间换类别；
- PS、AI 和 candidate bridge 是否保留这部分增益，并形成 student 可消费的 partial supervision；
- full20 后 `mIoU-N` 和 `HM` 是否提高，同时 `mIoU-B` 不明显下降。

## 2. 当前状态与下一步起点

| 项目 | 状态 | 处理规则 |
|---|---|---|
| rank/shared-dim/KNN | `8/64/8` | 固定，不扩 rank |
| trainable parameter count | `5,704` | 固定，不增加独立 Novel classifier |
| CPU identity/correspondence smoke | 已通过 | source hash 变化后必须从 P0 重跑 |
| 10+10 support fit | 已完成 | 固定复用 Adapter checkpoint，不用 validation 选点 |
| view-wiring 修正 | 已完成 | side view 使用同一次 UCGRA `adapted_logits`、`boundary_delta_logits` 和 proposal gate |
| P1 `data.val` frozen audit smoke | 已通过 | `312` scenes，四卡 activity，origin 对齐 `8/8` |
| P2 F0 no-op control | 已完成 | `ucgra_v1_val_F0_k5_regis1_20260807_run3`，报告已生成 |
| P2 F1--F5 | 待执行 | 必须逐个新 tag、逐个等待、逐个核对门槛 |
| P3 matched full20 | 未启动 | 只有 F5 全部 entry gate 通过后允许启动 |

P1 已通过的报告：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
ucgra_v1_val_heldout_smoke_k5_regis1_20260807_run1/
v3u_fusion_frozen_quality_audit.json
```

P1 已核对：

```text
evaluation_data_key = val
samples = 312
world_size = 4
parameter_count = 5704
origin_segment_available_batches = 8
origin_segment_aligned_batches = 8
origin_segment_misaligned_batches = 0
hard_target_changes = 0
final_target_hard_changes = 0
candidate_removed_points = 0
adapter_supported_partial_loss_mass_ratio = 0.16752356476790617
all four GPU activity markers = true
```

当前执行起点是 P2 F1。F0 报告只用于 no-op 对照，完整指标需与 F1--F5 的报告统一解析；P3 尚未启动。

## 3. 固定实验协议

### 3.1 数据、模型和随机性

| 项目 | 固定值 |
|---|---|
| dataset/split | ScanNet200 / 现有 `regis1` split |
| few-shot | 5-shot |
| support seed | `5032528` |
| support registration | `regis1` |
| PTv3 geometry | Base-pretrained checkpoint，冻结 |
| 3D VLM | 冻结 |
| Adapter | rank `8`，shared dimension `64`，KNN `8` |
| Adapter 参数量 | `5,704` |
| student | 只有 matched full20 阶段训练 |
| student epochs | `20`，`eval_epoch=20` |
| `rcpl_k_max` | `3` |
| full20 batch | `batch_size=12`，`batch_size_val=4`，`batch_size_test=4` |

### 3.2 GPU 约束

所有 support fit、伪标签生成、frozen audit、student 训练和测试只允许使用物理 GPU 4、5、6、7：

```text
CUDA_VISIBLE_DEVICES=4,5,6,7
NUM_GPUS=4
```

禁止使用 GPU 0--3。启动前只读检查显存、利用率和进程；不终止、不暂停、不修改其他用户进程。GPU5 若被其他用户占用，等待资源，不改用 GPU0--3。

Support fit 可以使用 4--7 中确认空闲的一张卡；frozen audit 和 full20 固定使用四卡 DDP，并且四张卡都必须出现本实验的 activity marker。

### 3.3 必须保持的不变量

```text
PTv3 requires_grad == False
VLM requires_grad == False
rank/shared_dim/edge_k == 8/64/8
trainable_parameter_count == 5704
identity residual == 0
original VLM logits are retained
PS/AI use original VLM point features and original VLM prototypes
labels == -1 never enter positive, negative, or Base-safe loss
hard target changes == 0
hard checksum delta == 0
candidate_count=1 never becomes partial
audit and full20 use the same Adapter forward and bridge implementation
```

不得把 PTv3 feature 与离散伪标签对齐，不得把 Adapter 改成独立 K-way Novel 分类头，不得把 VLM/PTv3 backbone 改为 LoRA 微调。

### 3.4 数据使用边界

- Stage A/B support fit 只使用 support 内的 shot/region split。
- `data.val` 和 `origin_segment` 只用于 frozen held-out 评估，不参与反向传播、阈值拟合、early stopping 或 checkpoint selection。
- validation scene 中的 Novel mask 只能用于评估指标，不得进入 Adapter 参数或 calibration buffer。
- `-1` 只表示 unknown/ignore，不默认作为背景或 Novel 负样本。

## 4. 冻结资产与 provenance

### 4.1 Checkpoint

```text
Base-pretrained PTv3 geometry:
/duqifei/duqifei/fewshot/exp/scannet200/ptv3_bk/model/model_best.pth
SHA256: 09f5f6ceb08c2b93c657349e66f45bfbe9c59bc78235a1d4ec66bd55b4233301

V3U/base student initialization:
/duqifei/duqifei/fewshot/REQUIRED_CHECKPOINTS_FOR_NEW_SERVER_20260515/flat/
scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_regis1_20260509_attempt01_bs12_chunk32768__model_regis1_model_last.pth
SHA256: 027c04214764e2568ce2eda8e57b85c7d9b3bb3fbf62219a88a7776b6ac8bfb8

UCGRA Adapter:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
ucgra_v1_support_full_k5_regis1_20260807_run1/
novel_class_adapter_ucgra_v1_last.pth
SHA256: 6da65122012ef589f0ae26470be2f23c8b713497bda1f8ac709ba2d40a532926
```

当前审计 provenance：

```text
held-out val config SHA256:
3ba140c79e7635a091210680e45150cbf1b8622c8cf705747454e1002081a649

view-wiring trainer SHA256:
eb25ddfa4b62769134791f509de35a824f2c0de1f84d8eff687d8a60cc6d9c85

frozen audit trainer SHA256:
f29554c922d337c8d5b13cafc6a8687650ec7e0bd781a49d4bc2e13abee2e22a

variant runner SHA256:
4275723d575c9be71c54648120908b7bfd3352da4b7344f836fd02a23497a64
```

### 4.2 Baseline

已有 strict baseline 直接复用，不重新训练：

```text
summary:
/duqifei/duqifei/fewshot/logs/v3u_identity_strict_full20_20260803/
summary_codex_v3u_identity_strict_full20_20260803_run1.txt
```

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Strict V3U baseline | 0.6768 | 0.3309 | 0.4037 | 0.4445 |
| 历史 preserve-first Adapter | 0.6767 | 0.3310 | 0.4038 | 0.4446 |
| 完整 UCGRA | 待测 | 待测 | 待测 | 待测 |

历史 preserve-first 结果只作为诊断背景，不能替代本轮 UCGRA 的 matched full20。

## 5. 总体执行顺序

| 阶段 | 内容 | 是否训练 | 进入下一阶段的条件 |
|---|---|---:|---|
| P0 | 静态检查、CPU identity、对应关系 | 否 | 所有断言通过 |
| P1 | `data.val` frozen audit smoke | 否 | 已通过；后续只在 source hash 变化时重跑 |
| P2 | 312-scene F0--F5 variant audit | 否 | F5 全部 full20 entry gate 通过 |
| P3 | `regis1` matched full20 + final test | 只训练 student | `mIoU-N/HM` 和 Base safety 达标 |
| P4 | `regis2`--`regis5` 最小复验 | Adapter + student | 仅 P3 通过后执行 |

任何阶段未通过时停止该版本，不通过增加 rank、增加 epoch、放宽 bridge 阈值或重复挑选最优结果来补救。

## 6. Stage P0：静态与 CPU 验证

### 6.1 检查内容

- 编译 model、trainer、audit trainer 和 config。
- 确认 PTv3、VLM 均冻结。
- 确认参数量为 `5,704`，没有 class-specific trainable weight。
- 确认 epoch-0 residual 为零，`adapted_logits == original_logits`。
- 确认 PTv3/VLM 点数、坐标或 offset 对应关系显式成立。
- 确认 audit/full 共用同一 forward 和 bridge。
- 确认 hard target、hard checksum、singleton 和 `-1` 语义保护有效。

### 6.2 命令

```powershell
$repo = "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp"
$py = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
$gpus = "4,5,6,7"

ssh a800 "nvidia-smi -i 4,5,6,7 --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv"
ssh a800 "nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name,used_memory --format=csv"

ssh a800 "cd $repo && CUDA_VISIBLE_DEVICES=$gpus $py -m py_compile pointcept/models/novel_class_adapter_ucgra.py pointcept/engines/novel_adapter_ucgra_trainer.py pointcept/engines/novel_adapter_ucgra_v3u_trainer.py pointcept/engines/novel_adapter_ucgra_audit_trainer.py configs/scannet200/novel_adapter_ucgra_v1_k5_regis1.py configs/scannet200/novel_adapter_ucgra_v1_heldout_audit.py"

ssh a800 "cd $repo && CUDA_VISIBLE_DEVICES=$gpus $py tools/smoke_ucgra_adapter.py --rank 8 --shared-dim 64 --edge-k 8"
```

当前远端 smoke 工具不接受 `--require-zero-identity` 和 `--require-hard-checksum` 两个可选参数，因此命令不带这两个参数；identity 和 hard checksum 必须从 smoke report、日志和静态断言中人工核对。若工具后续新增参数，先执行 `--help` 再更新命令。

### 6.3 P0 产物

```text
resolved config and SHA256
model/trainer/audit trainer SHA256
parameter and requires_grad report
identity report
point/voxel correspondence report
hard target/checksum report
```

P0 任一断言失败，必须新建 source hash 和新 tag，修复后从 P0 重新开始。

## 7. Stage P1：`data.val` frozen audit smoke（已完成）

### 7.1 固定评估数据选择

P1 已使用显式的 validation 配置，不能把旧的 `evaluation_data_key=train` 结果混入本轮证据：

```text
config: configs/scannet200/novel_adapter_ucgra_v1_heldout_val_audit_20260807.py
audit_data_key = val
audit_mask_novel_labels = True
audit_capture_origin_segment = True
validation scenes = 312
origin_segment alignment = 8/8 batches
```

若后续修改 evaluator、config、label masking 或 origin capture，必须新建 source hash 和新 tag，并从 P0 重新开始。

### 7.2 P1 重跑命令（仅 source hash 变化时使用）

```powershell
$repo = "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp"
$root = "/duqifei/duqifei/fewshot"
$gpus = "4,5,6,7"
$adapter = "$repo/exp/scannet200/ucgra_v1_support_full_k5_regis1_20260807_run1/novel_class_adapter_ucgra_v1_last.pth"
$tag = "ucgra_v1_val_heldout_smoke_k5_regis1_20260807_run1"

ssh a800 "mkdir -p $root/logs/$tag"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpus NUM_GPUS=4 ADAPTER_CHECKPOINT=$adapter AUDIT_MAX_BATCHES=-1 nohup bash tools/run_ucgra_frozen_audit_val_20260807.sh > $root/logs/$tag/launcher.out 2>&1 < /dev/null &"
```

启动后只读检查，不重复启动同一 tag：

```powershell
ssh a800 "cat $root/logs/$tag/start_$tag.status"
ssh a800 "ps -ef | grep $tag"
ssh a800 "nvidia-smi -i 4,5,6,7 --query-gpu=index,memory.used,utilization.gpu --format=csv"
ssh a800 "tail -n 160 $root/logs/$tag/$tag.audit.out"
```

长任务等待器：

```powershell
python .\wait_remote_experiment.py --host a800 `
  --tag $tag `
  --root $root `
  --repo $repo `
  --log-dir "$root/logs/$tag" `
  --gpu-ids 4,5,6,7 `
  --interval 60 `
  --no-gpu-idle-exits `
  --gpu-load-blocks `
  --oom-exits `
  --strict-completion
```

### 7.3 P1 已核对结果与通过条件

```text
evaluation_data_key == val
samples == 312
origin_segment alignment == 100%
parameter_count == 5704
all four GPU activity markers exist
start status records CUDA_VISIBLE_DEVICES=4,5,6,7 and NUM_GPUS=4
model adapted_logits == side-view adapted_logits
hard target changes == 0
hard checksum delta == 0
candidate_count1_partial_violations == 0
quality audit JSON contains all required fields
```

P1 已通过。若新版本再次出现 `evaluation_data_key=train`、origin misalignment 或 GPU activity 缺失，立即停止该 tag，不得运行 P2，也不得复用该 JSON。

## 8. Stage P2：312-scene frozen audit

### 8.1 固定评估链

F0--F5 使用同一个 Adapter checkpoint、同一个 `data.val` evaluator、同一 scene 顺序和相同 batch 配置；每个 variant 使用独立 tag 和独立报告，按顺序运行，不并行占用四卡：

```text
original raw VLM
-> UCGRA pre-PS
-> original PS with adapted mask
-> original AI with adapted mask
-> capacity-preserving candidate bridge
```

整个 P2 不训练 student，不重新拟合 calibration，不使用 validation 指标选择 checkpoint。F0/F1 是控制组，F2--F5 逐步打开升级后的开关。

### 8.2 F0--F5 开关矩阵

| ID | calibration | Base->Novel boundary | PTv3 affinity | candidate bridge | 目的 |
|---|---:|---:|---:|---:|---|
| F0 | off | off | off | off | original VLM reference |
| F1 | identity | off | off | off | 验证严格复现 |
| F2 | on | off | off | off | 验证 Novel-to-Novel calibrated residual |
| F3 | on | on | off | off | 验证 Novel membership 是否改善 |
| F4 | on | on | on | off | 验证已有候选上的 PTv3 affinity/reweight |
| F5 | on | on | on | on | 验证完整 Adapter、bridge 和 student bandwidth |

F0--F5 不需要合并成一个 JSON；必须在最终汇总表中按 variant 对齐。不能为任何 variant 重新训练 Adapter、重新选择 checkpoint 或使用 validation GT 调参。

### 8.3 P2 命令

F0 已完成。下一步从 F1 开始，严格一次只启动一个 variant：

```powershell
$repo = "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp"
$root = "/duqifei/duqifei/fewshot"
$gpus = "4,5,6,7"
$adapter = "$repo/exp/scannet200/ucgra_v1_support_full_k5_regis1_20260807_run1/novel_class_adapter_ucgra_v1_last.pth"
$variant = "F1"
$tag = "ucgra_v1_val_${variant}_k5_regis1_20260807_run1"

ssh a800 "mkdir -p $root/logs/$tag"
ssh a800 "cd $repo && VARIANT=$variant TAG=$tag CUDA_DEVICES=$gpus NUM_GPUS=4 AUDIT_MAX_BATCHES=-1 ADAPTER_CHECKPOINT=$adapter nohup bash tools/run_ucgra_val_audit_variant_20260807.sh > $root/logs/$tag/launcher.out 2>&1 < /dev/null &"

python .\wait_remote_experiment.py --host a800 `
  --tag $tag `
  --root $root `
  --repo $repo `
  --log-dir "$root/logs/$tag" `
  --gpu-ids 4,5,6,7 `
  --interval 60 `
  --no-gpu-idle-exits `
  --gpu-load-blocks `
  --oom-exits `
  --strict-completion
```

F1 完成并通过后，将同一命令中的 `$variant` 和 `$tag` 依次替换为：

```text
F2 / ucgra_v1_val_F2_k5_regis1_20260807_run1
F3 / ucgra_v1_val_F3_k5_regis1_20260807_run1
F4 / ucgra_v1_val_F4_k5_regis1_20260807_run1
F5 / ucgra_v1_val_F5_k5_regis1_20260807_run1
```

每个 variant 启动后必须先执行只读检查，再进入等待器：

```powershell
ssh a800 "ps -ef | grep -E 'ucgra_v1_val_${variant}|run_ucgra_val_audit_variant|tools/train.py' | grep -v grep"
ssh a800 "nvidia-smi -i 4,5,6,7 --query-gpu=index,memory.used,utilization.gpu --format=csv"
ssh a800 "cat $root/logs/$tag/start_$tag.status"
```

确认 GPU4、GPU5、GPU6、GPU7 都有本实验的 activity marker 后，才执行 `wait_remote_experiment.py`。SSH 启动返回超时不代表任务未启动，禁止在同一 tag 上重复启动。

### 8.4 P2 必须记录的指标

Prototype/alignment：

```text
point/origin alignment count and ratio
diagonal cosine and off-diagonal maximum/mean
diagonal-off-diagonal margin: mean and P5
macro/per-class cross-modal Recall@1
per-class prototype dispersion and reliability
raw cosine, raw/scaled LLR quantiles
VLM margin quantiles
scaled LLR / VLM margin Q75 ratio
calibration AUROC, Brier score, ECE
```

Pseudo-label quality：

```text
raw, pre-PS, PS, AI 的 Novel membership precision/recall/F1
raw, pre-PS, PS, AI 的 Novel exact-class precision/recall/F1
known-point benefit, harm, benefit/harm
Base->Novel false-positive count/rate
pre-PS flip count/fraction
per-class Novel recall delta
boundary/interior benefit and harm
```

Bridge/student bandwidth：

```text
candidate_count before/after: 0/1/2/3/>3
candidate added/replaced/removed
known-Novel candidate hit
known-Base candidate false positive
partial loss mass before/after
adapter-supported partial mass ratio
student-consumed partial mass ratio
candidate weight KL
hard target changes
hard checksum delta
candidate_count1_partial_violations
```

### 8.5 P2 顺序停止规则

- F1 与 F0 不完全一致：停止，修复 identity/wiring。
- F2 出现 score-scale 爆炸或 safety gate 失败：停止，不运行 F3。
- F3 的 raw Novel membership recall delta `<= 0`：停止，不用 F4/F5 掩盖 membership 失败。
- F4 的 boundary harm 超过安全限值：保留诊断结果，不启动 full20。
- F5 未达到 full20 entry gate：不训练 student。

### 8.6 Full20 entry gate

以下条件必须同时满足：

```text
point/origin alignment                         = 100%
hard_target_changes                            = 0
hard_checksum_delta                            = 0
candidate_count1_partial_violations            = 0
raw Novel membership recall delta              > 0
known-point benefit/harm                       >= 1.5
post-AI benefit/harm                           >= 1.2
Base-to-Novel FP increase                      <= 0.30 percentage points
adapter-supported partial mass ratio           >= 0.05
known-Novel bridge evidence                    > 0
```

旧版 bridge 的 partial mass ratio 曾为 `0.003004`，低于 `0.05`，因此不能把旧版结果当作 full20 入场依据。P2 必须明确证明当前 F5 的 Adapter evidence 已经进入足量且合法的 candidate/partial 通道；P1 smoke 的 `0.16752356476790617` 只证明 smoke 数据流，不替代 F5 全量 gate。

## 9. P2 失败时的有限诊断分支

该分支不是当前正式结果，不得绕过 entry gate 进入 full20。

### 9.1 Base--Novel boundary proposal 诊断

如果 F3 的 membership 没有变化，增加一次 frozen diagnosis，区分 top-2 结构性限制和 proposal score 失败：

```text
诊断 A：保持 require_novel_top2=True，记录 proposal gate 各拒绝原因
诊断 B：仅在 frozen audit 中临时设 require_novel_top2=False
```

两次诊断都必须记录：

```text
raw Base -> adapted Novel
raw Novel -> adapted Base
Novel -> different Novel
proposal pass/fail by rejection reason
proposal known-Novel hit
proposal known-Base FP
proposal before/after candidate cardinality
```

诊断 B 不训练、不产生正式 checkpoint、不替代安全版本。

### 9.2 class-conditioned selective residual

只有在 boundary proposal 证据非零且 Base safety 可控时，才允许实现下一版 selective residual。其 support fit 仍只能使用 support region，按 Novel class 记录：

```text
support benefit/harm
prototype margin distribution
Base-conflict rate
PS/AI downstream harm
```

新版本必须使用新 source hash、新 checkpoint、新 tag，并重新执行 P0、P1、P2；不得在同一 held-out audit 上调参后继续沿用旧 JSON。

### 9.3 capacity-preserving bridge

bridge 只能采用以下顺序：

```text
candidate_count = 0:
  只有两个相互独立且通过 Novel evidence gate 的候选同时存在时才进入 partial

candidate_count = 1/2/3:
  通过 boundary + geometry + Base-safe gate 后替换或重加权，且总数不超过 3

candidate_count > 3:
  第一版不新增候选，保留原拓扑
```

禁止把单个 Adapter Novel proposal 直接变成 singleton partial，禁止把 `rcpl_k_max` 改为 4，禁止改写原始 hard target。

## 10. Stage P3：`regis1` matched full20

### 10.1 启动条件

只有 P2 的 F5 同时通过所有 entry gate 后启动。正式 full20 只运行完整 F5，不为 F0--F4 分别训练 student。

### 10.2 启动命令

```powershell
$repo = "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp"
$root = "/duqifei/duqifei/fewshot"
$gpus = "4,5,6,7"
$adapter = "$repo/exp/scannet200/ucgra_v1_support_full_k5_regis1_20260807_run1/novel_class_adapter_ucgra_v1_last.pth"
$tag = "ucgra_v1_matched_full20_k5_regis1_20260807_run1"

ssh a800 "mkdir -p $root/logs/$tag"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpus NUM_GPUS=4 EPOCHS=20 ADAPTER_CHECKPOINT=$adapter nohup bash tools/run_ucgra_full20_20260807.sh > $root/logs/$tag/launcher.out 2>&1 < /dev/null &"
```

启动后只检查一次，不因 SSH 超时重复启动同一 tag：

```powershell
ssh a800 "cat $root/logs/$tag/start_$tag.status"
ssh a800 "ps -ef | grep $tag"
ssh a800 "nvidia-smi -i 4,5,6,7 --query-gpu=index,memory.used,utilization.gpu --format=csv"
ssh a800 "tail -n 120 $root/logs/$tag/$tag.train.out"
```

确认四卡真实显存、utilization 和本实验 activity marker 后，再进行小时级前台等待：

```powershell
Start-Sleep -Seconds 3600
```

每次等待结束后检查：

```powershell
ssh a800 "tail -n 160 $root/logs/$tag/$tag.train.out"
ssh a800 "cat $root/logs/$tag/done_$tag.status"
ssh a800 "nvidia-smi -i 4,5,6,7 --query-gpu=index,memory.used,utilization.gpu --format=csv"
ssh a800 "find $repo/exp/scannet200/$tag -maxdepth 4 -type f -name '*.pth' -printf '%p %s bytes\\n'"
```

若 `done` 尚未显示成功，继续执行：

```powershell
Start-Sleep -Seconds 3600
```

训练完成前不得启动第二个同 tag 进程。发生 OOM 或异常退出时，先保存现场，再从最近合法 checkpoint 恢复；恢复前核对 source、config、Adapter checkpoint、student init、seed、world size 和 batch 均未变化。

### 10.3 full20 最终指标与接受标准

从同一个 final test 输出记录：

```text
mIoU-B
mIoU-N
mIoU-A
HM = 2 * mIoU-B * mIoU-N / (mIoU-B + mIoU-N)
Delta B/N/A/HM vs strict baseline
student-consumed partial mass ratio
```

正式接受标准：

```text
Delta mIoU-B >= -0.002
and
(Delta mIoU-N >= +0.003 or Delta HM >= +0.003)
```

若 `mIoU-N` 和 `HM` 均未达到 `+0.003`，或 `mIoU-B` 下降超过 `0.002`，停止当前版本，不通过增加 epoch/rank 或搜索 threshold 继续扩展。

## 11. Stage P4：`regis2`--`regis5` 最小复验

仅当 `regis1` full20 同时通过 Novel/HM 和 Base safety 后执行。

每个 registration 独立完成：

1. support fit；
2. P1 smoke；
3. 312-scene frozen gate；
4. matched full20；
5. final test。

固定 rank、loss、gate、calibration、bridge、checkpoint selection 和 student protocol，只替换 support list/seed 与对应 registration 配置。复用各 registration 已有 strict baseline，不重新训练 baseline。最终报告 mean ± std，并计算 scene-level 和 per-class paired bootstrap 95% CI；CI 跨 0 时只报告趋势，不宣称稳定提升。

## 12. 日志、checkpoint 和结果路径

### 12.1 本轮预定目录

```text
Support full:
$repo/exp/scannet200/ucgra_v1_support_full_k5_regis1_20260807_run1/

Val-corrected smoke:
$repo/exp/scannet200/ucgra_v1_val_heldout_smoke_k5_regis1_20260807_run1/

F0 control audit:
$repo/exp/scannet200/ucgra_v1_val_F0_k5_regis1_20260807_run3/

F1--F5 variant audits:
$repo/exp/scannet200/ucgra_v1_val_F{1..5}_k5_regis1_20260807_run1/

Matched full20:
$repo/exp/scannet200/ucgra_v1_matched_full20_k5_regis1_20260807_run1/

Logs:
$root/logs/<same-tag>/
```

### 12.2 每个新 tag 必须保存

```text
exact launch command
resolved config and SHA256
model/trainer/audit source SHA256
input checkpoint SHA256
support manifest and SHA256
runtime and environment report
GPU activity markers for all ranks
selection/calibration report
quality audit JSON
train/test/audit logs
latest checkpoint and SHA256
final metric summary
failure status and traceback, if any
```

禁止覆盖旧实验目录。任何代码、配置、阈值、数据选择或统计口径变化都必须创建新版本和新 tag。

## 13. 失败恢复协议

| 失败位置 | 处理 |
|---|---|
| P0 | 保存断言和 source hash；修复后从 P0 重跑 |
| P1 | 重点检查 `data.val`、`origin_segment`、DDP batch 和 checkpoint schema；新 tag 重跑 |
| P2 | 不改 Adapter checkpoint；若改 evaluator，使用新 source hash、新 tag 全量重跑 |
| P3 | 保存最后 300 行日志、OOM/traceback、status、GPU marker 和最新 student checkpoint；同 provenance 从最近 checkpoint 恢复 |
| P4 | 只在对应 registration 内恢复；不得用其他 registration 的 checkpoint 拼接结果 |

现场保留命令：

```powershell
ssh a800 "tail -n 300 $root/logs/$tag/$tag.train.out"
ssh a800 "cat $root/logs/$tag/launcher.out"
ssh a800 "cat $root/logs/$tag/start_$tag.status"
ssh a800 "cat $root/logs/$tag/done_$tag.status"
ssh a800 "nvidia-smi -i 4,5,6,7 --query-gpu=index,memory.used,utilization.gpu --format=csv"
```

full20 恢复只允许在 provenance 完全一致时使用：

```powershell
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpus NUM_GPUS=4 EPOCHS=20 ADAPTER_CHECKPOINT=$adapter RESUME=1 nohup bash tools/run_ucgra_full20_20260807.sh > $root/logs/$tag/launcher_resume.out 2>&1 < /dev/null &"
```

## 14. 结果记录模板

### 14.1 Frozen F0--F5

| View | Membership P/R/F1 | Exact P/R/F1 | B->N FP | Benefit/Harm | Post-AI Benefit/Harm | Partial mass ratio | Hard changes | 结论 |
|---|---|---|---:|---:|---:|---:|---:|---|
| F0 raw VLM | 待填 | 待填 | 待填 | reference | reference | reference | 0 | 待填 |
| F1 identity | 待填 | 待填 | 待填 | 待填 | 待填 | N/A | 待填 | 待填 |
| F2 calibrated residual | 待填 | 待填 | 待填 | 待填 | 待填 | N/A | 待填 | 待填 |
| F3 + Base->Novel boundary | 待填 | 待填 | 待填 | 待填 | 待填 | N/A | 待填 | 待填 |
| F4 + PTv3 affinity | 待填 | 待填 | 待填 | 待填 | 待填 | N/A | 待填 | 待填 |
| F5 + candidate bridge | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |

### 14.2 最终结果

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM | Delta B | Delta N | Delta A | Delta HM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Strict baseline | 0.6768 | 0.3309 | 0.4037 | 0.4445 | 0 | 0 | 0 | 0 |
| Full UCGRA regis1 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |

### 14.3 Provenance

```text
P1 smoke tag:
P2 full audit tag:
P3 full20 tag:
physical GPUs:
model source SHA256:
trainer source SHA256:
audit source SHA256:
resolved config SHA256:
Adapter checkpoint SHA256:
student initialization SHA256:
support manifest SHA256:
evaluation_data_key:
origin_segment alignment:
```

## 15. 最终判断规则

| 结果 | 判断 |
|---|---|
| P1 未通过 | 实验协议或数据流未锁定，不作方法结论 |
| P1 通过、P2 未通过 | Adapter 有无效或不安全的 held-out 证据，不启动 student |
| P2 通过、P3 未通过 | 伪标签增益没有转化为 student 增益，后续转向 candidate/student interface，不扩 Adapter 容量 |
| P3 通过、P4 CI 跨 0 | 仅支持 `regis1` 或有限正向趋势，不宣称稳定泛化 |
| P3 和 P4 均通过 | 支持继续进行更大规模复验和论文级消融 |

当前工作已经通过 P1，正在执行 P2 F1--F5。只有 F5 报告明确满足全部 entry gate，才允许启动 matched full20；F0--F4 的局部正向指标不能替代 F5 gate。

## 16. 执行清单

### 立即执行

- [x] 修正 audit evaluator/config，使其明确使用 `data.val`。
- [x] 完成 P1 held-out smoke，确认四卡 activity marker 和 `origin_segment` 100% 对齐。
- [x] 完成 F0 no-op control；保留报告和 provenance。
- [ ] 启动 F1；确认四卡真实负载后使用 `wait_remote_experiment.py` 等待完成。

### P2

- [ ] 依次运行 F1、F2、F3、F4、F5 的 312-scene frozen audit。
- [ ] 记录 prototype、calibration、raw/pre-PS/PS/AI、bridge 和 student bandwidth 指标。
- [ ] 检查全部 full20 entry gate。

### P3

- [ ] 只启动完整 F5 matched full20。
- [ ] 启动后确认四卡真实负载。
- [ ] 使用 `Start-Sleep -Seconds 3600` 小时级等待，循环检查日志、status、checkpoint 和 GPU。
- [ ] final test 报告 `mIoU-B/N/A/HM` 及相对 strict baseline 的 delta。

### P4

- [ ] 仅在 regis1 通过后执行 regis2--5。
- [ ] 汇总 mean ± std 和 paired bootstrap 95% CI。
