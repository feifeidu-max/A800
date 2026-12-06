# GFS-VL UCGRA 后续实验执行方案（仅实验）

> 日期：2026-08-07  
> 状态：执行协议冻结稿；升级版代码与结果尚待完成  
> 适用仓库：`/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp`  
> 实验目标：以最小、严格匹配的实验验证 UCGRA 是否能把 PTv3–VLM 对齐转化为更好的 Novel 伪标签，并最终提高 `mIoU-N/HM`，同时保持 Base 性能。

所有阈值、数据划分、checkpoint、GPU 约束和停止条件在正式运行前冻结。

---

## 1. 实验问题与验证假设

正式端到端比较仅包含两组：

1. 已完成的 strict V3U/GFS-VL baseline，直接复用已有结果，不重新训练；
2. 完整 UCGRA + 原始 PS + 原始 AI + 原始 PTv3 student full20。

需要按顺序验证以下假设：

| 编号 | 假设 | 主要证据 | 通过后允许的下一步 |
|---|---|---|---|
| H1 | rank=8 PTv3/VLM 投影可在未参与拟合的 support region 上保持跨模态类别结构 | macro cross-modal R@1、per-class margin、prototype dispersion | 训练 residual |
| H2 | 校准后的 residual 能改善进入 PS 前的 Novel membership，而不只是 Novel 类内换类 | raw Novel membership recall delta、known-point benefit/harm、B→N FP | 运行 affinity 与 bridge |
| H3 | pre-PS 增益经过原始 PS、AI 后仍为净正收益 | PS/AI benefit/harm、post-AI P/R/F1、per-class delta | 检查 student bandwidth |
| H4 | bridge 能把 Adapter 证据转为合法且足量的 partial supervision | partial mass ratio、known-Novel bridge hit、hard-target invariants | 启动 full20 |
| H5 | 完整方法提高最终 Novel/HM，且 Base 不明显下降 | `mIoU-B/N/A`、HM、相对 strict baseline 的 delta | regis2–5 最小复验 |

任何阶段未通过对应硬门槛，均不得跳过该阶段直接启动 full20。

---

## 2. 锁定协议与不变量

### 2.1 主实验设置

| 项目 | 固定值 |
|---|---|
| dataset | ScanNet200 |
| shot | 5-shot |
| registration/support | regis1 |
| seed | 5032528 |
| batch size | 12 |
| validation batch size | 1 |
| test batch size | 1 |
| student epochs | 20 |
| evaluation epoch | 20 |
| `rcpl_k_max` | 3 |
| execution | 单物理 GPU，优先 GPU4 |
| allowed physical GPUs | 4、5、6、7 |

只允许使用物理 GPU `4,5,6,7`。禁止使用 GPU `0-3`，不得终止其他用户进程。GPU4 被占用时，只能选择 5/6/7 中确认空闲的一张卡，并保持单卡协议；不得改成多卡 DDP。

### 2.2 模型与数据流不变量

以下条件必须在 smoke、audit、full20 和最终 test 中保持一致：

- PTv3 geometry encoder 使用 Base-pretrained checkpoint，始终冻结；
- 3D VLM 始终冻结；
- support fit 只训练新增 Adapter；
- full20 时 Adapter、PTv3 geometry encoder 和 3D VLM 全部冻结，只训练原 GFS-VL/PTv3 student；
- Adapter rank 固定为 8，共享维度固定为 64，KNN 固定为 8；
- Adapter residual 在 epoch 0 精确为 0，identity checkpoint 始终可回退；
- original VLM logits 始终保留，Adapter 只产生有界 residual；
- Adapter 只修改进入 PS 的 Novel logits/mask；
- PS/AI 始终使用原始 VLM point feature、原始 VLM support prototype 和原有逻辑；
- PTv3/VLM 点、坐标与 offset 必须显式校验，禁止假设 feature index 天然一致；
- original VLM Novel top-2 限定 Novel destination，不训练独立 K-way Novel 分类头；
- `-1` 只表示 unknown/ignore，不作为背景或 Novel 负样本；
- Base-safe 约束只允许使用可靠 Base GT 或可靠 Base head anchor；
- hard target、原始 singleton 与 hard checksum 不变；
- candidate count=1 不得被重新标为 partial；
- audit 与 full20 必须调用同一个 Adapter forward 和 bridge 实现。

### 2.3 数据使用边界

- Stage A/B 的拟合、checkpoint selection 和 calibration 只能使用 few-shot support 内的 shot/region split；
- `data.val/origin_segment` 只用于冻结后的 Stage 2 评估；
- validation scene 不得用于反向传播、阈值拟合、early stopping 或 checkpoint selection；
- Stage 2 失败后若修改代码、阈值或统计方式，必须创建新版本和新 tag，并从 Stage 0 重新执行；
- 不能在同一次 held-out audit 上反复调参后仍将其称为一次独立验证。

---

## 3. 冻结资产与已有结果

### 3.1 远端目录

```text
Repository:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp

Experiment root:
/duqifei/duqifei/fewshot
```

### 3.2 固定 checkpoint

```text
Base-pretrained PTv3 geometry:
/duqifei/duqifei/fewshot/exp/scannet200/ptv3_bk/model/model_best.pth
SHA256: 09f5f6ceb08c2b93c657349e66f45bfbe9c59bc78235a1d4ec66bd55b4233301

V3U/base student initialization:
/duqifei/duqifei/fewshot/REQUIRED_CHECKPOINTS_FOR_NEW_SERVER_20260515/flat/
scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_regis1_20260509_attempt01_bs12_chunk32768__model_regis1_model_last.pth
SHA256: 027c04214764e2568ce2eda8e57b85c7d9b3bb3fbf62219a88a7776b6ac8bfb8

Current Adapter checkpoint for diagnostics only:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
codex_psaware_frozen_projection_nbmix_full_20260806_run1/
novel_class_adapter_psaware_v2_last.pth
SHA256: 76b3c40a71c28d7ca71a6635a621b6ce58b6becdc125b85f696145b8c9fc19cf
```

当前远端对照实现的 provenance：

```text
novel_adapter_v3u_fusion_trainer.py
SHA256: 2a6c97abcf0e7be918e7b500c9a6d065abb9f7d51e4576f71e6f6d0198db1b33

novel_adapter_v3u_fusion_audit_trainer.py
SHA256: 9d5dafc97c802589528d285583de6b050cc4bc73c5a7c0855995375e434e425b
```

### 3.3 已有最终结果

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM | 用途 |
|---|---:|---:|---:|---:|---|
| Strict V3U baseline | 0.6768 | 0.3309 | 0.4037 | 0.4445 | 正式 baseline，不重训 |
| Current preserve-first Adapter | 0.6767 | 0.3310 | 0.4038 | 0.4446 | 历史诊断 |
| Fair 1-GPU fusion control | 0.6768 | 0.3309 | 0.4037 | 0.4445 | 单卡 identity 对照 |

### 3.4 当前 held-out 诊断基准

```text
prototype diagonal cosine                0.95717
diagonal-off-diagonal margin             0.16620
raw membership recall                    0.650815 -> 0.650815
pre-PS known benefit/harm                54,407 / 56,412
PS benefit/harm                          2,487 / 4,030
AI benefit/harm                          13,833 / 18,831
candidate added                          151
known-Novel bridge hits                  75
Adapter partial mass ratio               0.003004
hard target changes                      0
point/origin alignment                   312/312
```

已有结果与审计路径：

```text
Strict baseline summary:
/duqifei/duqifei/fewshot/logs/v3u_identity_strict_full20_20260803/
summary_codex_v3u_identity_strict_full20_20260803_run1.txt

Current preserve-first checkpoint:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
codex_plan31_adapter_preserve_full20_20260804_run1/model/regis1_model_last.pth

Current preserve-first test log:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
codex_plan31_adapter_preserve_full20_20260804_run1/final_test/test.log

Current full held-out audit:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
codex_heldout_bridge_audit_20260807_full_regis1_gpu6/
v3u_fusion_frozen_quality_audit.json
```

---

## 4. 总体执行顺序

| 阶段 | 内容 | 是否训练 | 进入下一阶段的条件 |
|---|---|---:|---|
| Stage 0 | 静态检查、CPU unit test、identity 与不变量检查 | 否 | 全部断言通过 |
| Stage 1a | 2-scene GPU forward + 1+1 epoch support smoke | Adapter | 无错误、identity 与冻结状态正确 |
| Stage 1b | 完整 10+10 epoch support fit | Adapter | Stage A/B support gate 全部通过 |
| Stage 2a | 2-batch frozen audit smoke | 否 | F0/F1 一致，指标字段完整 |
| Stage 2b | 312-scene F0–F5 frozen audit | 否 | F5 通过全部 full20 entry gate |
| Stage 3 | regis1 matched full20 + final test | Student | 达到最终接受标准 |
| Stage 4 | regis2–5 固定配置复验 | Adapter + Student | 仅由 Stage 3 成功触发 |

禁止省略 Stage 2 或用 support 指标替代 312-scene frozen gate。

---

## 5. Stage 0：静态检查与 CPU Unit Test

### 5.1 参数量断言

| 模块 | 参数计算 | 数量 |
|---|---:|---:|
| PTv3 low-rank projection | `64×8 + 8×64` | 1,024 |
| VLM low-rank projection | `512×8 + 8×64` | 4,608 |
| edge scorer | `8×8 + 1×8` | 72 |
| 总计 |  | **5,704** |

Stage A 训练 `5,632` 个 projection 参数；Stage B 冻结 projection，只训练 `72` 个 edge-scorer 参数。checkpoint 中可训练参数总数必须仍为 `5,704`，且不得出现 class-specific trainable weight。

### 5.2 必须通过的静态断言

```text
rank == 8
shared_dim == 64
k_neighbors == 8
trainable_parameter_count == 5704
PTv3 requires_grad == False
VLM requires_grad == False
edge_up is zero initialized
max_abs(adapted_logits - original_logits) == 0 at identity
labels == -1 never enters positive or negative loss
PS/AI prototype object identity/hash unchanged
candidate count=1 never becomes partial
audit trainer uses exact full forward/bridge implementation
```

### 5.3 Unit test 覆盖项

- [ ] 1-shot、单 region 时 deterministic split 与 variance shrinkage fallback 正常；
- [ ] 5-shot、多 region 时按 region 等权，不按点数加权；
- [ ] 缺失 Novel 类和未收缩零方差类会 fail-fast；
- [ ] PTv3/VLM 点数、坐标对应或 offset 不一致时 fail-fast；
- [ ] raw top-1 为 Base、正确类位于 VLM Novel top-2 时可产生 boundary delta；
- [ ] reliable Base anchor 能 veto Base→Novel proposal；
- [ ] `labels==-1` 不进入 hard negative 或 Base-safe loss；
- [ ] one-step affinity 不跨 scene/offset，不跨 destination class；
- [ ] candidate count=0/1/2/3/>3 均满足 bridge 规则；
- [ ] hard target 与 hard checksum 完全不变；
- [ ] F0 与 F1 identity 输出完全一致；
- [ ] 旧 checkpoint 不能通过 `strict=False` 静默载入。

Stage 0 任一断言失败时停止，不得进入 GPU support fit。

---

## 6. Stage 1：GPU Smoke 与 Support Fit

### 6.1 执行顺序

1. 在物理 GPU4 上运行 2-scene forward smoke；
2. Stage A 运行 1 epoch；
3. Stage B 运行 1 epoch；
4. 检查日志、checkpoint schema、冻结状态和 identity fallback；
5. 运行完整 Stage A 10 epoch + Stage B 10 epoch support fit。

GPU4 非空闲时，选择 GPU5/6/7 中一张空闲卡，但不得改变任何其他设置。

### 6.2 固定拟合设置

| 项目 | Stage A：projection alignment | Stage B：calibrated residual |
|---|---|---|
| trainable parameters | 两条低秩投影，5,632 | edge scorer，72 |
| frozen components | PTv3、VLM、edge output | PTv3、VLM、两条 projection |
| epochs | 10 | 10 |
| optimizer | Adam | Adam |
| learning rate | `5e-4` | `5e-4` |
| weight decay | `1e-4` | `1e-4` |
| selection unit | class-balanced held-out support region | class-balanced held-out support region |

固定 loss 权重：

```text
Stage A:
L_A = L_align + 0.5 L_cycle + 0.1 L_hardneg

Stage B:
L_B = L_odds + 0.25 L_candidate-rank + 0.10 L_hardneg
      + 0.05 L_base-safe + 0.02 L_delta
```

所有 loss 先按类平均，再跨类平均。Stage B 只在 original VLM candidate pair 范围内优化；`L_base-safe` 只能读取可靠 Base anchor。

### 6.3 Checkpoint selection

Stage A：

1. 先满足所有 per-class 安全条件；
2. 再最大化 macro leave-one-region-out cross-modal Recall@1/margin；
3. 不使用 support point micro accuracy 选择 checkpoint。

Stage B：

1. epoch 0 identity 必须保存；
2. 选择 held-out support region 上满足 Base-safe gate 且 net benefit 最大的 checkpoint；
3. 任一非零 checkpoint 的 held-out region net benefit 不为正时，回退 identity；
4. 不读取 `data.val/origin_segment` 进行选择。

### 6.4 Stage A 通过门槛

```text
mean diagonal-off-diagonal margin >= 0.10
5th percentile class margin > 0
macro cross-modal Recall@1 >= 0.80
missing Novel class count = 0
zero-variance unshrunk class count = 0
```

### 6.5 Stage B 通过门槛

```text
held-out region known-point benefit/harm >= 1.5
Base-to-Novel FP increase <= 0.30 percentage points
epoch-0 identity retained as fallback
scaled geometry LLR / VLM margin Q75 ratio in [0.5, 2.0]
```

Stage A 或 Stage B 未通过时，不得运行 312-scene audit。

### 6.6 Stage 1 必须产出

```text
adapter checkpoint
identity checkpoint
support manifest and SHA256
region split manifest
projection selection report
residual selection report
calibration buffers
per-class support metrics
resolved config and SHA256
model/trainer source SHA256
all input checkpoint SHA256
trainable/frozen parameter report
```

---

## 7. Stage 2：312-Scene Frozen Held-Out Audit

### 7.1 评估链

冻结同一个 UCGRA checkpoint，在 `data.val` 上使用 `origin_segment`，按以下顺序评估：

```text
original raw VLM
→ UCGRA pre-PS
→ original PS with adapted mask
→ original AI with adapted mask
→ capacity-preserving bridge
```

此阶段不训练、不 early-stop、不重新拟合 calibration buffer。

### 7.2 Frozen 诊断矩阵

F0–F5 必须使用同一个 Adapter checkpoint、同一 scene 顺序和同一 evaluator，不得为每个开关重新训练。

| ID | Calibration | Base→Novel | Affinity | Bridge | 目的 |
|---|---:|---:|---:|---:|---|
| F0 | off | off | off | off | original VLM reference |
| F1 | identity | off | off | off | 验证实现严格复现 F0 |
| F2 | on | off | off | off | 验证 calibrated Novel-to-Novel residual |
| F3 | on | on | off | off | 验证 Novel membership 是否首次改善 |
| F4 | on | on | on | off | 验证一步 affinity 对 interior/boundary 的净影响 |
| F5 | on | on | on | on | 验证完整方法和 student partial bandwidth |

顺序停止规则：

- F1 与 F0 不一致：停止并修复实现；
- F2 出现 score-scale 爆炸或 safety gate 失败：停止，不运行 F3；
- F3 的 raw Novel membership recall delta 不大于 0：停止，不用 affinity/bridge 掩盖失败；
- F4 的 boundary harm 超标：完整方案不得进入 F5；保留 F3 仅作为诊断，不启动 full20；
- 只有 F5 通过全部 entry gate，才能运行 Stage 3。

### 7.3 必须记录的对齐与校准指标

```text
point/origin alignment count and ratio
prototype diagonal cosine
diagonal-off-diagonal margin, mean and P5
macro/per-class cross-modal Recall@1
per-class prototype dispersion
per-class reliability
raw cosine median/MAD/Q75/Q90
raw LLR median/MAD/Q75/Q90
scaled LLR median/MAD/Q75/Q90
VLM margin median/MAD/Q75/Q90
scaled LLR / VLM margin Q75 ratio
calibration AUROC
calibration Brier score
calibration ECE
```

### 7.4 必须记录的伪标签质量

对 raw、pre-PS、PS 和 AI 四个 stage 分别记录：

```text
Novel membership precision/recall/F1
Novel exact-class precision/recall/F1
known-point benefit and harm
known-point benefit/harm ratio
Base-to-Novel false-positive count/rate
pre-PS flip count/fraction
per-class recall delta
boundary metrics
interior metrics
```

其中：

- benefit：相对上一 reference view，从错误变为正确的 known-GT 点数；
- harm：相对上一 reference view，从正确变为错误的 known-GT 点数；
- `benefit/harm` 在 harm 为 0 时记为 `+inf`，同时保留原始计数；
- B→N FP increase 使用相对 F0 的绝对 percentage-point 变化；
- membership 与 exact-class 必须分开统计，不能只报 exact recall。

### 7.5 必须记录的 bridge 与 bandwidth 指标

```text
candidate_count_before: 0/1/2/3/>3
candidate_count_after: 0/1/2/3/>3
candidate added/replaced/removed
known-Novel candidate hit
known-Base candidate FP
partial_loss_mass_before
partial_loss_mass_after
adapter_supported_partial_loss_mass
adapter_supported_partial_loss_mass_ratio
student_consumed_partial_loss_mass
student_consumed_partial_loss_mass_ratio
hard_target_changes
hard_checksum_delta
candidate_count1_partial_violations
```

### 7.6 Full20 进入硬门槛

以下条件必须同时满足：

```text
point/origin alignment                   = 100%
hard_target_changes                      = 0
hard_checksum_delta                      = 0
candidate_count1_partial_violations      = 0
raw Novel membership recall delta        > 0
known-point benefit/harm                 >= 1.5
post-AI benefit/harm                     >= 1.2
Base-to-Novel FP increase                <= 0.30 pp
adapter-supported partial mass ratio     >= 0.05
known-Novel bridge evidence              > 0
```

当前 Adapter partial mass ratio 为 `0.003004`；F5 必须达到 `0.05`，否则不启动 full20。

---

## 8. Stage 3：Regis1 Matched Full20

### 8.1 正式对照

| 组别 | 是否重训 | 说明 |
|---|---:|---|
| Strict V3U/GFS-VL baseline | 否 | 复用已有 summary 与 checkpoint |
| Full UCGRA | 是 | Adapter 固定；原 PS/AI 固定；只训练 student 20 epoch |

F0–F4 只用于冻结诊断，不分别启动 full20。不得增加额外 full20 开关组后再选择最好结果。

### 8.2 匹配要求

Full UCGRA 必须与 strict baseline 保持以下条件一致：

```text
dataset and split
regis1 support list
seed 5032528
student initialization checkpoint
single physical GPU protocol
batch_size 12
batch_size_val 1
batch_size_test 1
epoch/eval_epoch 20
optimizer and scheduler inherited from baseline config
RCPL settings including rcpl_k_max=3
final evaluator and class mapping
```

禁止通过改变 seed、DDP 卡数、batch size 或 student initialization 处理失败后仍与 strict baseline 直接比较。

### 8.3 最终指标

必须报告：

```text
mIoU-B
mIoU-N
mIoU-A
HM = 2 * mIoU-B * mIoU-N / (mIoU-B + mIoU-N)
Delta mIoU-B vs strict baseline
Delta mIoU-N vs strict baseline
Delta mIoU-A vs strict baseline
Delta HM vs strict baseline
```

`mIoU-A` 使用仓库原 evaluator 的 all-class 定义，不另行更改类别平均方式。

### 8.4 最终接受标准

```text
Delta mIoU-B >= -0.002
and
(Delta mIoU-N >= +0.003 or Delta HM >= +0.003)
```

`+0.003` 表示绝对 `+0.3` percentage point。未同时满足 Base safety 与 Novel/HM 增益时，regis1 主实验判定为未通过。

---

## 9. Stage 4：成功触发的 Regis2–5 最小复验

仅当 regis1 full20 达到第 8.4 节接受标准时执行：

1. 冻结 UCGRA 的所有超参数、loss 权重、gate 和 checkpoint selection 规则；
2. 仅替换 regis2、regis3、regis4、regis5 的 support list/seed；
3. 每个 registration 独立完成 support fit、frozen gate 和 matched full20；
4. 复用每个 registration 已有 strict baseline，不重新训练 baseline；
5. 报告 5 个 support seed 的 mean ± std；
6. 对 scene-level 和 per-class paired delta 做 bootstrap 95% CI；
7. CI 跨 0 时只报告趋势，不声明稳定提升。

若 regis1 仅接近门槛但未通过，不启动 regis2–5，也不通过多 seed 挑选正结果。

---

## 10. 完整运行命令

以下命令在升级版 model、trainer、config 和 runner 文件就绪后执行。命令从 Windows PowerShell 发起，远端 shell 为 Linux。

### 10.1 环境变量

```powershell
$repo = "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp"
$root = "/duqifei/duqifei/fewshot"
$py = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
$gpu = "4"
```

### 10.2 只读检查 GPU

```powershell
ssh a800 "nvidia-smi -i 4,5,6,7 --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv"
ssh a800 "nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name,used_memory --format=csv"
```

若 GPU4 上存在其他用户计算进程，把 `$gpu` 改为确认空闲的 `5`、`6` 或 `7`。不得 kill 任何进程。

### 10.3 复核 baseline 与固定 checkpoint

```powershell
ssh a800 "cat $root/logs/v3u_identity_strict_full20_20260803/summary_codex_v3u_identity_strict_full20_20260803_run1.txt"
ssh a800 "sha256sum $root/exp/scannet200/ptv3_bk/model/model_best.pth"
ssh a800 "sha256sum $root/REQUIRED_CHECKPOINTS_FOR_NEW_SERVER_20260515/flat/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_regis1_20260509_attempt01_bs12_chunk32768__model_regis1_model_last.pth"
```

hash 与第 3.2 节不一致时停止，不运行实验。

### 10.4 编译与 unit smoke

```powershell
ssh a800 "cd $repo && CUDA_VISIBLE_DEVICES=$gpu $py -m py_compile pointcept/models/novel_class_adapter_ucgra.py pointcept/engines/novel_adapter_ucgra_trainer.py pointcept/engines/novel_adapter_ucgra_v3u_trainer.py pointcept/engines/novel_adapter_ucgra_audit_trainer.py configs/scannet200/novel_adapter_ucgra_v1_k5_regis1.py configs/scannet200/novel_adapter_ucgra_v1_heldout_audit.py"

ssh a800 "cd $repo && CUDA_VISIBLE_DEVICES=$gpu $py tools/smoke_ucgra_adapter.py --rank 8 --shared-dim 64 --edge-k 8 --require-zero-identity --require-hard-checksum"
```

### 10.5 1+1 Epoch Support Smoke

```powershell
$tag = "ucgra_v1_support_smoke_k5_regis1_20260807"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpu ALIGN_EPOCHS=1 RESIDUAL_EPOCHS=1 bash tools/run_ucgra_support_fit_20260807.sh"
```

检查：

```powershell
ssh a800 "tail -n 160 $root/logs/$tag/$tag.train.out"
ssh a800 "cat $repo/exp/scannet200/$tag/ucgra_support_fit_report.json"
```

### 10.6 完整 10+10 Support Fit

```powershell
$tag = "ucgra_v1_support_full_k5_regis1_20260807"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpu ALIGN_EPOCHS=10 RESIDUAL_EPOCHS=10 bash tools/run_ucgra_support_fit_20260807.sh"
```

固定 Adapter checkpoint：

```powershell
$adapter = "$repo/exp/scannet200/ucgra_v1_support_full_k5_regis1_20260807/novel_class_adapter_ucgra_v1_last.pth"
ssh a800 "sha256sum $adapter"
```

### 10.7 2-Batch Frozen Audit Smoke

```powershell
$tag = "ucgra_v1_heldout_smoke_k5_regis1_20260807"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpu ADAPTER_CHECKPOINT=$adapter AUDIT_MAX_BATCHES=2 bash tools/run_ucgra_frozen_audit_20260807.sh"
```

检查：

```powershell
ssh a800 "tail -n 160 $root/logs/$tag/$tag.audit.out"
ssh a800 "cat $repo/exp/scannet200/$tag/ucgra_frozen_quality_audit.json"
```

### 10.8 312-Scene Frozen Audit

```powershell
$tag = "ucgra_v1_heldout_full_k5_regis1_20260807"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpu ADAPTER_CHECKPOINT=$adapter AUDIT_MAX_BATCHES=-1 bash tools/run_ucgra_frozen_audit_20260807.sh"
```

检查：

```powershell
ssh a800 "tail -n 200 $root/logs/$tag/$tag.audit.out"
ssh a800 "cat $repo/exp/scannet200/$tag/ucgra_frozen_quality_audit.json"
```

只有报告明确显示 `312/312` scene 对齐且第 7.6 节所有条件通过，才执行下一节。

### 10.9 Full20 启动

```powershell
$tag = "ucgra_v1_matched_full20_k5_regis1_20260807"
ssh a800 "mkdir -p $root/logs/$tag"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpu NUM_GPUS=1 EPOCHS=20 ADAPTER_CHECKPOINT=$adapter nohup bash tools/run_ucgra_full20_20260807.sh > $root/logs/$tag/launcher.out 2>&1 < /dev/null &"
```

启动后立即只检查一次：

```powershell
ssh a800 "cat $root/logs/$tag/start_$tag.status"
ssh a800 "ps -ef | grep $tag"
ssh a800 "nvidia-smi -i $gpu --query-gpu=index,memory.used,utilization.gpu --format=csv"
ssh a800 "tail -n 120 $root/logs/$tag/$tag.train.out"
```

SSH 启动返回超时时，先执行上述只读检查；确认不存在同 tag 进程后才能处理，禁止直接重复启动。

### 10.10 小时级前台等待与监控

确认训练已真实占用目标 GPU 后，Codex 前台使用：

```powershell
Start-Sleep -Seconds 3600
```

睡眠结束后检查一次：

```powershell
ssh a800 "tail -n 160 $root/logs/$tag/$tag.train.out"
ssh a800 "cat $root/logs/$tag/done_$tag.status"
ssh a800 "nvidia-smi -i $gpu --query-gpu=index,memory.used,utilization.gpu --format=csv"
```

尚未完成时，再执行：

```powershell
Start-Sleep -Seconds 3600
```

等待期间不得启动第二个同 tag 进程。训练完成前持续执行“等待一小时 → 检查日志/status/GPU”的循环。

### 10.11 最终结果检查

```powershell
ssh a800 "tail -n 240 $root/logs/$tag/$tag.train.out"
ssh a800 "cat $root/logs/$tag/done_$tag.status"
ssh a800 "find $repo/exp/scannet200/$tag -maxdepth 4 -type f -name 'test.log' -print"
ssh a800 "find $repo/exp/scannet200/$tag -maxdepth 4 -type f -name '*summary*' -print"
```

最终 summary 必须同时给出 `mIoU-B`、`mIoU-N`、`mIoU-A`、HM 和相对 strict baseline 的 delta。

---

## 11. 失败分析与恢复

### 11.1 失败现场必须保留

```text
last 300 log lines
full traceback or CUDA OOM message
launcher output
start/done status
GPU activity marker
latest student checkpoint path and SHA256
Adapter checkpoint SHA256
resolved config and SHA256
model/trainer source SHA256
support manifest SHA256
exact command and tag
```

只读检查命令：

```powershell
ssh a800 "tail -n 300 $root/logs/$tag/$tag.train.out"
ssh a800 "cat $root/logs/$tag/launcher.out"
ssh a800 "cat $root/logs/$tag/start_$tag.status"
ssh a800 "cat $root/logs/$tag/done_$tag.status"
ssh a800 "nvidia-smi -i $gpu --query-gpu=index,memory.used,utilization.gpu --format=csv"
```

### 11.2 分阶段处理

| 失败位置 | 处理方式 |
|---|---|
| Stage 0 | 修复断言对应的具体实现；使用新 source hash 重跑 Stage 0 |
| Stage 1 smoke | 检查数据对应、冻结状态、OOM 和 checkpoint schema；不得直接跑完整 fit |
| Stage 1 full fit | 仅在 runner 明确支持且 provenance 一致时恢复；否则重新运行短成本 support fit |
| Stage 2 audit | 不改变 checkpoint；修复 evaluator 时使用新 tag 完整重跑，禁止拼接不同 provenance 的 JSON |
| Stage 3 full20 | provenance 完全一致时从最近 student checkpoint 恢复 |

Full20 恢复命令：

```powershell
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpu NUM_GPUS=1 EPOCHS=20 ADAPTER_CHECKPOINT=$adapter RESUME=1 bash tools/run_ucgra_full20_20260807.sh"
```

恢复前必须确认代码、resolved config、Adapter checkpoint、student initialization、support manifest 和 seed 均未改变。不得静默降低 batch size、换 seed、换 DDP 卡数或覆盖原日志。

---

## 12. 日志、Checkpoint 与结果路径

### 12.1 UCGRA 预定路径

```text
Support smoke:
$repo/exp/scannet200/ucgra_v1_support_smoke_k5_regis1_20260807/
$root/logs/ucgra_v1_support_smoke_k5_regis1_20260807/

Support full fit:
$repo/exp/scannet200/ucgra_v1_support_full_k5_regis1_20260807/
$root/logs/ucgra_v1_support_full_k5_regis1_20260807/

Frozen audit smoke:
$repo/exp/scannet200/ucgra_v1_heldout_smoke_k5_regis1_20260807/
$root/logs/ucgra_v1_heldout_smoke_k5_regis1_20260807/

Frozen audit full:
$repo/exp/scannet200/ucgra_v1_heldout_full_k5_regis1_20260807/
$root/logs/ucgra_v1_heldout_full_k5_regis1_20260807/

Matched full20:
$repo/exp/scannet200/ucgra_v1_matched_full20_k5_regis1_20260807/
$root/logs/ucgra_v1_matched_full20_k5_regis1_20260807/
```

### 12.2 必需产物

每个正式目录按适用阶段保存：

```text
exact command
resolved config
source SHA256
input checkpoint SHA256
support manifest and SHA256
runtime/environment report
selection report
quality audit JSON
checkpoint
train/test log
final metric summary
failure status, if any
```

不得覆盖既有实验目录。任何实现或协议变化都使用新版本号和新 tag。

---

## 13. 结果记录模板

### 13.1 运行与 Provenance

| 项目 | 记录值 |
|---|---|
| physical GPU | 待填 |
| support fit tag | 待填 |
| frozen audit tag | 待填 |
| full20 tag | 待填 |
| model source SHA256 | 待填 |
| trainer source SHA256 | 待填 |
| resolved config SHA256 | 待填 |
| Adapter checkpoint SHA256 | 待填 |
| geometry checkpoint SHA256 | `09f5f6...3301`，运行时复核 |
| student initialization SHA256 | `027c04...fb8`，运行时复核 |
| support manifest SHA256 | 待填 |

### 13.2 Stage A/B Support Fit

| 指标 | Identity/Epoch 0 | Selected checkpoint | 门槛 | 通过 |
|---|---:|---:|---:|---:|
| mean diag-offdiag margin | 待填 | 待填 | ≥0.10 | 待填 |
| class margin P5 | 待填 | 待填 | >0 | 待填 |
| macro cross-modal R@1 | 待填 | 待填 | ≥0.80 | 待填 |
| missing Novel classes | 待填 | 待填 | 0 | 待填 |
| unshrunk zero-variance classes | 待填 | 待填 | 0 | 待填 |
| held-out benefit/harm | 待填 | 待填 | ≥1.5 | 待填 |
| B→N FP increase | 待填 | 待填 | ≤0.30 pp | 待填 |
| scaled LLR/VLM Q75 ratio | 待填 | 待填 | `[0.5,2.0]` | 待填 |

### 13.3 Frozen F0–F5 总表

| ID | Membership P/R/F1 | Exact P/R/F1 | B→N FP | Benefit/Harm | Post-AI Benefit/Harm | Partial Mass Ratio | Hard Changes | 结论 |
|---|---|---|---:|---:|---:|---:|---:|---|
| F0 | 待填 | 待填 | 待填 | reference | reference | reference | 0 | 待填 |
| F1 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| F2 | 待填 | 待填 | 待填 | 待填 | 待填 | N/A | 待填 | 待填 |
| F3 | 待填 | 待填 | 待填 | 待填 | 待填 | N/A | 待填 | 待填 |
| F4 | 待填 | 待填 | 待填 | 待填 | 待填 | N/A | 待填 | 待填 |
| F5 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |

### 13.4 Prototype 与 Calibration

| 指标 | 当前 Adapter | UCGRA | 门槛/用途 |
|---|---:|---:|---|
| point/origin alignment | 100% | 待填 | 100% |
| diagonal cosine | 0.95717 | 待填 | 诊断 |
| diag-offdiag margin | 0.16620 | 待填 | mean≥0.10 且 P5>0 |
| macro cross-modal R@1 | 未记录 | 待填 | ≥0.80 |
| calibration AUROC | 未记录 | 待填 | 诊断 |
| calibration Brier | 未记录 | 待填 | 诊断 |
| calibration ECE | 未记录 | 待填 | 诊断 |
| scaled LLR/VLM Q75 ratio | 未记录 | 待填 | `[0.5,2.0]` |

### 13.5 各伪标签阶段

| Stage | View | Membership P/R/F1 | Exact P/R/F1 | B→N FP | Benefit/Harm |
|---|---|---|---|---:|---:|
| raw | original VLM | 待填，已知 R=0.650815 | 待填，已知 R=0.548698 | 0.111851 | reference |
| pre-PS | current Adapter | 待填，已知 R=0.650815 | 待填，已知 R=0.548371 | 0.111851 | 54,407/56,412 |
| pre-PS | UCGRA F5 | 待填 | 待填 | 待填 | 待填 |
| PS | original VLM | 待填 | 待填 | 0.111839 | reference |
| PS | UCGRA F5 | 待填 | 待填 | 待填 | 待填 |
| AI | original VLM | 待填，已知 R=0.902615 | 待填，已知 R=0.660921 | 0.111839 | reference |
| AI | UCGRA F5 | 待填 | 待填 | 待填 | 待填 |

### 13.6 Bridge 与 Student Bandwidth

| 指标 | 当前 Adapter | UCGRA F5 | 门槛 |
|---|---:|---:|---:|
| candidate added | 151 | 待填 | 非零且净收益 |
| candidate replaced | 待填 | 待填 | 诊断 |
| candidate removed | 待填 | 待填 | 诊断 |
| known-Novel bridge hit | 75 | 待填 | >0 |
| known-Base candidate FP | 待填 | 待填 | 安全诊断 |
| Adapter partial mass ratio | 0.003004 | 待填 | ≥0.05 |
| student-consumed partial mass ratio | 未记录 | 待填 | 必须报告 |
| count=1 partial violation | 0 | 待填 | 0 |
| hard target changes | 0 | 待填 | 0 |
| hard checksum delta | 0 | 待填 | 0 |

### 13.7 最终结果

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM | Delta B | Delta N | Delta A | Delta HM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Strict V3U baseline | 0.6768 | 0.3309 | 0.4037 | 0.4445 | 0 | 0 | 0 | 0 |
| Current Adapter preserve-first | 0.6767 | 0.3310 | 0.4038 | 0.4446 | -0.0001 | +0.0001 | +0.0001 | +0.0001 |
| Full UCGRA regis1 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |

### 13.8 Regis1–5 汇总（仅成功后填写）

| Registration | Baseline mIoU-B/N/A/HM | UCGRA mIoU-B/N/A/HM | Delta B | Delta N | Delta HM | Gate |
|---|---|---|---:|---:|---:|---|
| regis1 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| regis2 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| regis3 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| regis4 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| regis5 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| mean ± std | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |

```text
Scene-level paired bootstrap 95% CI: 待填
Per-class paired bootstrap 95% CI:   待填
```

---

## 14. 停止条件与结论规则

### 14.1 立即停止当前版本

出现任一项即停止该版本，不通过扩大 rank、增加 epoch 或临时搜索 threshold 补救：

1. PTv3/VLM point/origin alignment 不是 100%；
2. F1 不能精确复现 F0；
3. scaled LLR 与 VLM margin 的 Q75 ratio 不在 `[0.5,2.0]`；
4. raw Novel membership recall delta 不大于 0；
5. known-point benefit/harm 小于 1.5；
6. post-AI benefit/harm 小于 1.2；
7. B→N FP 增幅超过 `0.30 pp`；
8. Adapter-supported partial mass ratio 小于 `0.05`；
9. count=1 partial、hard target 或 hard checksum 不变量被破坏；
10. full20 的 `mIoU-N` 与 HM 增益均小于 `+0.003`；
11. full20 的 `mIoU-B` 下降超过 `0.002`。

### 14.2 最终结论分类

| 结果 | 判定 |
|---|---|
| Stage 1 未通过 | support 对齐或校准未成立，不进入 held-out/full20 |
| Stage 1 通过、Stage 2 未通过 | 表示结构未转化为安全且可消费的伪标签增益 |
| Stage 2 通过、Stage 3 未通过 | 表示 frozen 伪标签增益未转化为最终 student 增益 |
| Stage 3 通过、regis2–5 CI 跨 0 | 仅为 regis1 正向趋势 |
| Stage 3 通过、regis2–5 mean 正且 CI 不跨 0 | 支持继续完整消融与论文级验证 |

若完整 UCGRA 通过 frozen gate 但仍未达到 final acceptance，应停止增加 Adapter 容量，后续问题转向 candidate/student interface，而不是继续扩大 rank 或延长 support fit。

---

## 15. 执行清单

### Preflight

- [ ] 确认只使用物理 GPU4/5/6/7 中的一张空闲卡；
- [ ] 确认未终止或干扰其他用户进程；
- [ ] 核对 baseline summary；
- [ ] 核对 PTv3 geometry 与 student initialization SHA256；
- [ ] 锁定 regis1 support manifest、seed 和 resolved config；
- [ ] 创建全新 tag，确认不会覆盖既有目录。

### Stage 0

- [ ] 编译 model/trainer/config；
- [ ] 参数量为 5,704；
- [ ] rank/shared dim/KNN 分别为 8/64/8；
- [ ] PTv3 与 VLM 全冻结；
- [ ] identity residual 精确为 0；
- [ ] `-1`、PS/AI prototype、hard target、singleton 与 checksum 断言通过；
- [ ] audit/full 共用核心 forward/bridge。

### Stage 1

- [ ] 2-scene forward smoke；
- [ ] 1+1 epoch support smoke；
- [ ] 完整 10+10 epoch support fit；
- [ ] Stage A gate 全通过；
- [ ] Stage B gate 全通过；
- [ ] 保存 identity 与 selected checkpoint；
- [ ] 保存 selection、calibration、manifest 与 provenance 报告。

### Stage 2

- [ ] 2-batch audit smoke；
- [ ] F0/F1 精确一致；
- [ ] 312/312 point/origin alignment；
- [ ] 使用同一 checkpoint 完成 F0–F5；
- [ ] 输出 alignment/calibration 指标；
- [ ] 输出 raw/pre-PS/PS/AI 指标；
- [ ] 输出 boundary/interior 与 per-class 指标；
- [ ] 输出 candidate/partial/student bandwidth 指标；
- [ ] 全部 full20 entry gate 通过。

### Stage 3

- [ ] 以固定 Adapter 启动单卡 matched full20；
- [ ] 使用 `Start-Sleep -Seconds 3600` 做小时级等待；
- [ ] 持续检查日志、status、checkpoint 和 GPU；
- [ ] 失败时先保存现场，再按 provenance 从最近 checkpoint 恢复；
- [ ] 完成 final test；
- [ ] 报告 mIoU-B/N/A、HM 和全部 delta；
- [ ] 按第 8.4 节判定通过或失败。

### Stage 4

- [ ] 仅在 regis1 通过后执行 regis2–5；
- [ ] 不改变任何方法超参数；
- [ ] 复用对应 baseline；
- [ ] 汇总 mean ± std；
- [ ] 计算 paired bootstrap 95% CI；
- [ ] 按 CI 给出最终结论。
