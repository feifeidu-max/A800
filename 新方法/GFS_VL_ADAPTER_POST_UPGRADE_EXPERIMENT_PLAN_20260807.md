# GFS-VL Novel-Class Adapter 升级后续实验方案

日期：2026-08-07  
数据集：ScanNet200  5-shot  `regis1`  312 个 validation scene  
实验目标：在不重训已有 GFS-VL baseline 的前提下，验证升级后的 UCGRA Adapter 是否能够把 PTv3 几何证据安全地转化为 VLM 伪标签增益，并最终改善 student 的 `mIoU-N` 和 HM。

本文件只规定后续实验，不重复方法背景和文献说明。所有实验必须保留原始 GFS-VL 的 PS、AI、hard target、类别映射和最终 PTv3 student 流程。

## 1. 实验起点

### 1.1 已完成并固定的实验

| 项目 | 状态 | 产物或结果 |
|---|---|---|
| CPU identity/correspondence smoke | 已完成 | rank/shared-dim/KNN = `8/64/8`；zero-init residual = `0` |
| UCGRA 参数量检查 | 已完成 | `5,704` 个可训练参数 |
| 1+1 epoch support smoke | 已完成 | `ucgra_v1_support_smoke_k5_regis1_20260807_run1` |
| 10+10 epoch support fit | 已完成 | `ucgra_v1_support_full_k5_regis1_20260807_run1`；region 数 `225` |
| Stage B support 诊断 | 已完成 | edge AUC 约 `0.835`；known-point net benefit 约 `324`；B→N FP delta 约 `0.00252` |
| 2-batch frozen audit smoke | 已完成 | `ucgra_v1_heldout_smoke_k5_regis1_20260807_run3`；四卡 DDP 成功 |

固定 Adapter checkpoint：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
ucgra_v1_support_full_k5_regis1_20260807_run1/
novel_class_adapter_ucgra_v1_last.pth
```

Checkpoint SHA256：

```text
6da65122012ef589f0ae26470be2f23c8b713497bda1f8ac709ba2d40a532926
```

已确认 checkpoint 包含：

```text
version
state_dict
rank
num_parameters
adapter_ptv3_region_proto
adapter_vlm_region_proto
adapter_region_class_id
adapter_region_shot_id
calibration_buffers
projection_selection_report
residual_selection_report
```

### 1.2 当前后续工作的唯一阻塞点

当前 UCGRA model 已能产生自己的 `adapted_logits` 和 Base→Novel boundary residual，但 V3U fusion 的 `_attach_adapter_view()` 仍存在重新计算 fusion logits 的路径。下一轮必须先验证并修正以下数据流：

```text
UCGRA model output["adapted_logits"]
    -> V3U adapted side view
    -> 原始 PS/AI 的 target-calibration 接口
    -> capacity-preserving candidate bridge
    -> student partial loss
```

在该连接关系通过 smoke 前，不启动 312-scene full audit，也不启动 student full20。

## 2. 固定实验协议

### 2.1 数据、模型和随机性

| 项目 | 固定值 |
|---|---|
| dataset/split | ScanNet200，仓库既有 `regis1` split |
| few-shot setting | 5-shot，support seed `5032528` |
| geometry encoder | Base-pretrained PTv3，冻结 |
| VLM | 冻结 3D VLM |
| Adapter | rank `8`，shared dim `64`，KNN `8` |
| Adapter 参数量 | `5,704`；不得出现独立 Novel classifier weight |
| student | 只在最后 matched full20 中训练 |
| `rcpl_k_max` | `3`，不扩大到 `4` |
| unknown label | `-1` 只表示 unknown/ignore，不作为默认背景负样本 |

### 2.2 GPU 和 DDP

所有训练、伪标签生成和评估只能使用物理 GPU `4,5,6,7`：

```text
CUDA_VISIBLE_DEVICES=4,5,6,7
```

约束如下：

- GPU0–3 永远不得使用；
- 不得终止、暂停或修改其他用户进程；
- support fit 使用 4、5、6、7 中一张确认可用的物理卡；
- frozen audit 和 matched full20 使用当前 runner 锁定的四卡协议：`NUM_GPUS=4`；
- audit/full20 使用 `batch_size_val=4`、`batch_size_test=4`，保证每张卡实际验证/测试 batch 为 1；
- 启动前必须读取显存、利用率、进程列表和本实验 activity marker；没有真实 GPU activity 时不得认为任务已开始。

### 2.3 不变量

以下条件在每个新 tag 中都必须重新记录：

```text
point/origin correspondence = 100%
PTv3 requires_grad = False
VLM requires_grad = False
rank/shared_dim/edge_k = 8/64/8
trainable_parameter_count = 5704
identity residual = 0
PS/AI 使用原始 VLM point feature 和 prototype
hard target changes = 0
hard checksum delta = 0
candidate_count=1 不得变为 partial
audit/full 使用同一个 forward 和 bridge 实现
```

## 3. Stage P0：view-wiring 修正后的静态与 CPU 验证

这一阶段不使用 validation GT 选择参数，不训练 Adapter，不改变 support checkpoint。

### 3.1 必查的数据流

1. Adapter model forward 输出的 `adapted_logits` 是 side view 的唯一 logits 来源；
2. V3U `_attach_adapter_view()` 不再独立重算另一份 residual；
3. `fusion_adapter_adapted_logits` 与 model output 的 `adapted_logits` 数值一致；
4. bridge 只读取同一份 adapted side view，不重新生成类别身份；
5. PS/AI 仍读取原始 VLM point feature、原始 VLM prototype 和原逻辑；
6. `origin_segment` 只用于 held-out audit 指标，不进入 Adapter 参数选择；
7. `labels == -1` 不进入 positive、negative 或 Base-safe loss；
8. audit trainer 和 full trainer 只通过统计 hook 区分，核心 forward/bridge 不能分叉。

### 3.2 静态命令

```powershell
$repo = "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp"
$root = "/duqifei/duqifei/fewshot"
$py = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
$gpus = "4,5,6,7"
$supportGpu = "4"

ssh a800 "nvidia-smi -i 4,5,6,7 --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv"
ssh a800 "nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name,used_memory --format=csv"

ssh a800 "cd $repo && CUDA_VISIBLE_DEVICES=$gpus $py -m py_compile pointcept/models/novel_class_adapter_ucgra.py pointcept/engines/novel_adapter_ucgra_trainer.py pointcept/engines/novel_adapter_ucgra_v3u_trainer.py pointcept/engines/novel_adapter_ucgra_audit_trainer.py configs/scannet200/novel_adapter_ucgra_v1_k5_regis1.py configs/scannet200/novel_adapter_ucgra_v1_heldout_audit.py"

ssh a800 "cd $repo && CUDA_VISIBLE_DEVICES=$gpus $py tools/smoke_ucgra_adapter.py --rank 8 --shared-dim 64 --edge-k 8 --require-zero-identity --require-hard-checksum"
```

### 3.3 P0 通过条件

P0 任一断言失败时停止。修复后必须使用新的 source hash 和新的实验 tag，不能覆盖既有结果。

## 4. Stage P1：2-batch frozen audit smoke

### 4.1 目的

验证修正后的 adapted logits 确实进入 PS/AI side view 和 bridge，并确认四卡 DDP、checkpoint schema、origin 对齐和结果字段完整。

### 4.2 新 tag 和命令

不得复用 `ucgra_v1_heldout_smoke_k5_regis1_20260807_run3`。建议使用：

```powershell
$adapter = "$repo/exp/scannet200/ucgra_v1_support_full_k5_regis1_20260807_run1/novel_class_adapter_ucgra_v1_last.pth"
$tag = "ucgra_v1_viewwire_fix_heldout_smoke_k5_regis1_20260807_run1"

ssh a800 "mkdir -p $root/logs/$tag"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpus NUM_GPUS=4 ADAPTER_CHECKPOINT=$adapter AUDIT_MAX_BATCHES=2 nohup bash tools/run_ucgra_frozen_audit_20260807.sh > $root/logs/$tag/launcher.out 2>&1 < /dev/null &"
```

启动后只做只读检查：

```powershell
ssh a800 "cat $root/logs/$tag/start_$tag.status"
ssh a800 "ps -ef | grep $tag"
ssh a800 "nvidia-smi -i 4,5,6,7 --query-gpu=index,memory.used,utilization.gpu --format=csv"
ssh a800 "tail -n 160 $root/logs/$tag/$tag.audit.out"
```

### 4.3 P1 必须检查

```text
四张 GPU 均出现本实验 activity marker
start status 的 CUDA_VISIBLE_DEVICES = 4,5,6,7
F0 与 F1 identity 输出完全一致
model adapted_logits 与 side-view adapted_logits 一致
origin_segment 对齐率 = 100%
hard target changes = 0
hard checksum delta = 0
candidate_count1_partial_violations = 0
quality audit JSON 字段齐全
```

P1 未通过时不得运行全量 audit。修复后必须使用新 tag 重跑，不能拼接旧 JSON。

## 5. Stage P2：312-scene frozen audit

### 5.1 固定评估链

同一个 Adapter checkpoint、同一个 evaluator、同一 scene 顺序下，冻结运行：

```text
F0 original raw VLM
F1 identity control
F2 calibrated Novel-to-Novel residual
F3 calibrated Base-to-Novel boundary residual
F4 F3 + one-step PTv3 affinity
F5 F4 + capacity-preserving candidate bridge
```

F0–F5 都是 frozen diagnostic，不训练 student，不重新拟合 calibration，不使用 validation GT 选择 checkpoint。

### 5.2 F0–F5 开关矩阵

| ID | calibration | Base→Novel | affinity | bridge | 用途 |
|---|---:|---:|---:|---:|---|
| F0 | off | off | off | off | original VLM reference |
| F1 | identity | off | off | off | 实现复现检查 |
| F2 | on | off | off | off | 校准 residual 的独立效果 |
| F3 | on | on | off | off | Base→Novel membership 是否改善 |
| F4 | on | on | on | off | affinity 对 interior/boundary 的影响 |
| F5 | on | on | on | on | 完整 Adapter side view 和 student bandwidth |

### 5.3 全量命令

```powershell
$tag = "ucgra_v1_viewwire_fix_heldout_full_k5_regis1_20260807_run1"

ssh a800 "mkdir -p $root/logs/$tag"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpus NUM_GPUS=4 ADAPTER_CHECKPOINT=$adapter AUDIT_MAX_BATCHES=-1 nohup bash tools/run_ucgra_frozen_audit_20260807.sh > $root/logs/$tag/launcher.out 2>&1 < /dev/null &"
```

预期产物：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
ucgra_v1_viewwire_fix_heldout_full_k5_regis1_20260807_run1/
v3u_fusion_frozen_quality_audit.json

/duqifei/duqifei/fewshot/logs/
ucgra_v1_viewwire_fix_heldout_full_k5_regis1_20260807_run1/
```

### 5.4 必须记录的指标

对 raw、pre-PS、PS、AI 分别记录：

```text
Novel membership precision/recall/F1
Novel exact-class precision/recall/F1
known-point benefit
known-point harm
benefit/harm ratio
Base→Novel false-positive count/rate
pre-PS flip count/fraction
per-class Novel recall delta
boundary metrics
interior metrics
```

对 prototype/calibration 记录：

```text
point/origin alignment count and ratio
diagonal cosine
diagonal-off-diagonal margin mean/P5
macro and per-class cross-modal Recall@1
prototype dispersion
class reliability
raw cosine and scaled LLR quantiles
VLM margin quantiles
scaled LLR / VLM margin Q75 ratio
calibration AUROC/Brier/ECE
```

对 bridge/student interface 记录：

```text
candidate_count before/after: 0/1/2/3/>3
candidate added/replaced/removed
known-Novel candidate hit
known-Base candidate FP
partial loss mass before/after
adapter-supported partial mass ratio
student-consumed partial mass ratio
candidate weight KL
hard target changes
hard checksum delta
candidate_count1_partial_violations
```

### 5.5 顺序停止规则

- F1 与 F0 不一致：停止，修复 identity/wiring；
- F2 出现 score-scale 爆炸或安全门失效：停止，不运行 F3；
- F3 的 raw Novel membership recall delta `<= 0`：停止，不用 F4/F5 掩盖 membership 失败；
- F4 的 boundary harm 超过安全门：保留 F3 诊断，不进入 full20；
- F5 未达到 full20 entry gate：不启动 student full20。

如果 F3 因 `require_novel_top2=True` 仍没有 proposal，只允许增加一个 frozen diagnosis：将该开关临时设为 `False`，用于判断 top-2 约束是否结构性阻塞。该诊断不训练、不进入最终结果、不替代安全版本。

## 6. Full20 进入门槛

以下条件必须全部满足：

```text
point/origin alignment                         = 100%
hard_target_changes                            = 0
hard_checksum_delta                            = 0
candidate_count1_partial_violations            = 0
raw Novel membership recall delta              > 0
known-point benefit/harm                       >= 1.5
post-AI benefit/harm                           >= 1.2
Base→Novel FP increase                         <= 0.30 percentage points
adapter-supported partial mass ratio           >= 0.05
known-Novel bridge evidence                    > 0
```

当前历史 Adapter 的 partial mass ratio 为 `0.003004`，不能作为 full20 入口。升级版本必须证明有效带宽至少提高到 `0.05`。

## 7. Stage P3：matched full20

### 7.1 正式比较

| 组别 | 是否重训 | 用途 |
|---|---:|---|
| strict GFS-VL/V3U baseline | 否 | 复用已有 baseline summary/checkpoint |
| historical preserve-first Adapter | 否 | 仅作为历史诊断，不重新选择最优结果 |
| full UCGRA Adapter | 是 | 只训练原始 PTv3 student，Adapter/PTv3 geometry/VLM 冻结 |

不得因为 F0–F4 的诊断结果额外启动多个 full20 再挑选最好结果。正式 full20 只运行 F5 对应的完整版本。

### 7.2 固定设置

```text
dataset/split        = ScanNet200 / regis1
support seed         = 5032528
student init         = 已固定 regis1 student checkpoint
batch_size           = 12
batch_size_val       = 4
batch_size_test      = 4
epoch/eval_epoch     = 20
NUM_GPUS             = 4
CUDA_VISIBLE_DEVICES = 4,5,6,7
RCPL k_max           = 3
optimizer/scheduler  = 继承 strict baseline config
```

### 7.3 启动命令

```powershell
$tag = "ucgra_v1_viewwire_fix_matched_full20_k5_regis1_20260807_run1"

ssh a800 "mkdir -p $root/logs/$tag"
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpus NUM_GPUS=4 EPOCHS=20 ADAPTER_CHECKPOINT=$adapter nohup bash tools/run_ucgra_full20_20260807.sh > $root/logs/$tag/launcher.out 2>&1 < /dev/null &"
```

启动后只做一次初始检查，SSH 超时也先查状态，禁止直接重复启动同一 tag：

```powershell
ssh a800 "cat $root/logs/$tag/start_$tag.status"
ssh a800 "ps -ef | grep $tag"
ssh a800 "nvidia-smi -i 4,5,6,7 --query-gpu=index,memory.used,utilization.gpu --format=csv"
ssh a800 "tail -n 120 $root/logs/$tag/$tag.train.out"
```

确认四卡有真实显存和 utilization 后，在 Codex 前台按小时等待：

如使用当前工作区的远程任务守护脚本，启动后在单独的前台等待会话执行以下命令，直到任务完成或出现 OOM/异常退出。该脚本用于确认四张目标卡都出现过本实验 activity，并不改变训练命令：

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

若由 Codex 主会话执行小时级阻塞，仍固定使用：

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

任务未完成时继续：

```powershell
Start-Sleep -Seconds 3600
```

不得用短周期 sleep 替代小时级等待，不得在等待期间启动第二个同 tag 进程。

### 7.4 full20 最终指标

必须从同一 final test 输出中记录：

```text
mIoU-B
mIoU-N
mIoU-A
HM = 2 * mIoU-B * mIoU-N / (mIoU-B + mIoU-N)
Delta mIoU-B/N/A/HM vs strict baseline
```

主接受标准：

```text
Delta mIoU-B >= -0.002
and
(Delta mIoU-N >= +0.003 or Delta HM >= +0.003)
```

## 8. Stage P4：regis2–5 最小复验

只有 `regis1` full20 同时通过 Base safety 和 Novel/HM 增益标准后才执行。

执行规则：

1. 固定 rank、loss、gate、calibration、bridge 和 checkpoint selection；
2. 只替换 support list/seed 和对应 registration 配置；
3. 每个 registration 独立完成 support fit、312-scene frozen gate 和 matched full20；
4. 复用已有对应 strict baseline，不重训 baseline；
5. 汇报 5 个 registration 的 mean ± std；
6. 对 scene-level 和 per-class paired delta 计算 bootstrap 95% CI；
7. CI 跨 0 时只报告趋势，不声明稳定提升。

若 regis1 未通过，不启动 regis2–5，也不通过多 seed 挑选正结果。

## 9. 日志、checkpoint 和 provenance

### 9.1 目录

```text
Support full:
$repo/exp/scannet200/ucgra_v1_support_full_k5_regis1_20260807_run1/

View-wiring smoke:
$repo/exp/scannet200/ucgra_v1_viewwire_fix_heldout_smoke_k5_regis1_20260807_run1/

View-wiring full audit:
$repo/exp/scannet200/ucgra_v1_viewwire_fix_heldout_full_k5_regis1_20260807_run1/

View-wiring full20:
$repo/exp/scannet200/ucgra_v1_viewwire_fix_matched_full20_k5_regis1_20260807_run1/

Logs:
$root/logs/<same-tag>/
```

### 9.2 每个新 tag 必须保存

```text
exact command
resolved config and SHA256
model/trainer source SHA256
input checkpoint SHA256
support manifest and SHA256
runtime/environment report
GPU activity markers
selection/calibration report
quality audit JSON
train/test log
latest checkpoint and SHA256
final metric summary
failure status and traceback, if any
```

## 10. 失败和恢复

### 10.1 允许的处理

| 失败位置 | 处理 |
|---|---|
| P0 | 修复具体断言对应的 wiring/实现，更新 source hash，重跑 P0 |
| P1 smoke | 检查 DDP batch、checkpoint schema、冻结状态和对应关系；新 tag 重跑 |
| P2 audit | 不修改 Adapter checkpoint；修复 evaluator 后用新 tag 全量重跑 |
| P3 full20 | 仅在 code/config/checkpoint/seed/world-size 完全一致时从最近 student checkpoint 恢复 |

### 10.2 失败现场检查

```powershell
ssh a800 "tail -n 300 $root/logs/$tag/$tag.train.out"
ssh a800 "cat $root/logs/$tag/launcher.out"
ssh a800 "cat $root/logs/$tag/start_$tag.status"
ssh a800 "cat $root/logs/$tag/done_$tag.status"
ssh a800 "nvidia-smi -i 4,5,6,7 --query-gpu=index,memory.used,utilization.gpu --format=csv"
```

full20 只有在 provenance 完全一致时允许：

```powershell
ssh a800 "cd $repo && TAG=$tag CUDA_DEVICES=$gpus NUM_GPUS=4 EPOCHS=20 ADAPTER_CHECKPOINT=$adapter RESUME=1 bash tools/run_ucgra_full20_20260807.sh"
```

禁止用换 seed、改 batch、改 DDP 卡数、降低阈值或扩大 `rcpl_k_max` 的方式掩盖失败。

## 11. 结果汇总模板

### 11.1 Frozen pseudo-label quality

| stage | view | Membership P/R/F1 | Exact P/R/F1 | B→N FP | Benefit/Harm | Partial mass ratio |
|---|---|---|---|---:|---:|---:|
| raw | original VLM | 待填 | 待填 | `0.111851` reference | reference | reference |
| pre-PS | historical Adapter | 待填 | 待填 | `0.111851` | `54407/56412` historical | `0.003004` historical |
| pre-PS | UCGRA F5 | 待填 | 待填 | 待填 | 待填 | 待填 |
| PS | original VLM | 待填 | 待填 | 待填 | reference | N/A |
| PS | UCGRA F5 | 待填 | 待填 | 待填 | 待填 | 待填 |
| AI | original VLM | 待填 | 待填 | 待填 | reference | N/A |
| AI | UCGRA F5 | 待填 | 待填 | 待填 | 待填 | 待填 |

### 11.2 Final segmentation

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM | ΔB | ΔN | ΔA | ΔHM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| strict V3U baseline | `0.6768` | `0.3309` | `0.4037` | `0.4445` | 0 | 0 | 0 | 0 |
| historical preserve-first Adapter | `0.6767` | `0.3310` | `0.4038` | `0.4446` | `-0.0001` | `+0.0001` | `+0.0001` | `+0.0001` |
| full UCGRA, regis1 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |

### 11.3 结论分类

| 结果 | 结论 |
|---|---|
| P0/P1 未通过 | 当前实现不能进入正式 frozen audit |
| P2 未通过 | 表示 Adapter 证据未转成安全、可消费的伪标签增益 |
| P2 通过、P3 未通过 | 表示 frozen 伪标签增益未转化为 student 增益 |
| P3 通过但 regis2–5 CI 跨 0 | 只支持 regis1 正向趋势 |
| P3 通过且 regis2–5 mean 为正、CI 不跨 0 | 才进入完整消融和论文级验证 |

## 12. 执行清单

### P0

- [ ] 只读确认 GPU4–7 和其他用户进程；不使用 GPU0–3；
- [ ] view-wiring source hash 已更新；
- [ ] py_compile 通过；
- [ ] rank/shared-dim/KNN = `8/64/8`；
- [ ] 参数量 = `5,704`；
- [ ] identity residual、correspondence、hard checksum 断言通过。

### P1

- [ ] 2-batch audit 使用四卡 `4,5,6,7`；
- [ ] 四张 GPU 出现本实验 activity marker；
- [ ] model adapted logits 与 side view 一致；
- [ ] F0/F1 完全一致；
- [ ] origin 对齐率为 `100%`；
- [ ] hard target/checksum 和 singleton 不变量通过。

### P2

- [ ] 完成 312-scene F0–F5；
- [ ] 输出 raw/pre-PS/PS/AI 指标；
- [ ] 输出 boundary/interior 和 per-class 指标；
- [ ] 输出 candidate/partial/student bandwidth；
- [ ] 所有 full20 entry gate 通过。

### P3

- [ ] 使用 `CUDA_VISIBLE_DEVICES=4,5,6,7`、`NUM_GPUS=4`、`EPOCHS=20`；
- [ ] 启动后确认进程、显存、利用率和 activity marker；
- [ ] 使用 `Start-Sleep -Seconds 3600` 进行小时级等待；
- [ ] 每小时检查日志、done status、checkpoint 和 GPU；
- [ ] 完成 final test；
- [ ] 报告 `mIoU-B/N/A`、HM 和全部 delta；
- [ ] 按接受标准决定是否进入 regis2–5。
