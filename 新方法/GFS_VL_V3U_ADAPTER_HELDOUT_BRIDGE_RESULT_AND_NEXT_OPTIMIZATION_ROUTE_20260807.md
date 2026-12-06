# GFS-VL + V3U Adapter Held-out Bridge Audit 与下一步优化路线

日期：2026-08-07  
数据：ScanNet200，5-shot，`regis1`，312 个 val scene  
审计范围：冻结 PTv3、冻结 3D VLM、冻结 rank=8 Adapter，只审计 V3U target/candidate 数据流，不训练学生。

## 1. 结论先行

当前问题已经可以定性为：

> Adapter 的跨模态表示和 residual 确实产生了可重复的语义修正，但当前 V3U fusion 接口几乎没有把这些修正转成 PTv3 可消费的 candidate/partial supervision。因此瓶颈主要在 candidate topology、Base-Novel 边界通路和 PS/AI 后的 selective routing，而不是 rank=8 表达能力不足。

这次 held-out audit 不支持下面两个极端结论：

1. 不能说 Adapter 没有学到东西。prototype alignment、pre-PS flips 和若干 Novel 类的 recall 改善都是真实存在的。
2. 不能说当前 Adapter+V3U 已经优于 V3U。Adapter 进入学生 loss 的有效带宽太小，且在 PS/AI side view 上存在净 harm；已有 matched full20 结果也基本保持不变。

当前最重要的行动不是继续降低 target bridge 阈值、增大 rank 或扩大训练 epoch，而是先让 Adapter 在 Base-Novel 边界上产生可审计、可消费、不会破坏 singleton/hard target 的 bounded candidate evidence。

## 2. 本轮实验与可复现路径

### 2.1 使用的 checkpoint

```text
Adapter:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/codex_psaware_frozen_projection_nbmix_full_20260806_run1/novel_class_adapter_psaware_v2_last.pth

Base-pretrained PTv3 geometry:
/duqifei/duqifei/fewshot/exp/scannet200/ptv3_bk/model/model_best.pth

V3U/base student:
/duqifei/duqifei/fewshot/REQUIRED_CHECKPOINTS_FOR_NEW_SERVER_20260515/flat/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_regis1_20260509_attempt01_bs12_chunk32768__model_regis1_model_last.pth
```

Adapter 参数量为 `5,704`，rank 为 `8`。本轮只使用物理 GPU6；GPU5 当时有其他用户占用，GPU0-4 未使用。

### 2.2 新增的 held-out audit 数据流

原有 frozen audit 实际审计的是 `data.train = ScanNet200Dataset_REGISTrain` 的 NB-Mix 训练样本，不能单独作为严格 held-out 证据。本轮增加了 `audit_data_key`，将评估数据切换为 `data.val`，并且：

```text
regis1 support -> 提取 few-shot VLM prototype / Adapter prototype
val scene      -> 保留 origin_segment 作为评估 GT
             -> 将 Novel label mask 为 -1 后进入原始 target builder
             -> 原始 VLM raw/PS/AI/V3U candidate
             -> Adapter residual side view
             -> bounded target bridge / candidate reweight
```

`origin_segment` 在 312/312 个 batch 中可用且完全对齐，没有把 `-1` 当作默认背景负样本。

关键代码和配置：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/pointcept/engines/novel_adapter_v3u_fusion_audit_trainer.py
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/configs/scannet200/novel_adapter_v3u_target_reweight_heldout_audit_20260807.py
```

### 2.3 结果与日志

```text
JSON:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/codex_heldout_bridge_audit_20260807_full_regis1_gpu6/v3u_fusion_frozen_quality_audit.json

日志目录:
/duqifei/duqifei/fewshot/logs/codex_heldout_bridge_audit_20260807_full_regis1_gpu6

启动标记:
/duqifei/duqifei/fewshot/logs/codex_heldout_bridge_audit_20260807_full_regis1_gpu6/start_codex_heldout_bridge_audit_20260807_full_regis1_gpu6.status

完成标记:
/duqifei/duqifei/fewshot/logs/codex_heldout_bridge_audit_20260807_full_regis1_gpu6/done_codex_heldout_bridge_audit_20260807_full_regis1_gpu6.status
```

审计共处理 `34,219,919` 点，`fusion_calls=312`。GPU6 在运行期间约为 4.8 GB、74% utilization，之后由 `wait_remote_experiment.py --interval 60` 阻塞等待至任务结束，无 OOM。

## 3. Held-out 定量结果

### 3.1 Prototype alignment

| 指标 | 结果 |
|---|---:|
| 同类 PTv3/VLM prototype diagonal cosine | 0.95717 |
| 异类最大相似度均值 | 0.79096 |
| diagonal - off-diagonal margin | 0.16620 |
| origin label 对齐率 | 312/312 = 100% |

这说明 prototype 对齐不是空操作，且本轮没有发生 PTv3/VLM 点索引错位或 origin label 错位。平均 alignment 也不是最终充分条件，因为它没有保证每个类别的 residual 都可靠。

### 3.2 VLM raw、PS、AI 的变化

| stage | Novel membership recall | Novel exact recall | Base -> Novel FP |
|---|---:|---:|---:|
| original raw VLM | 0.650815 | 0.548698 | 0.111851 |
| Adapter pre-PS | 0.650815 | 0.548371 | 0.111851 |
| original PS | 0.649894 | 0.548509 | 0.111839 |
| Adapter PS | 0.649643 | 0.547996 | 0.111822 |
| original AI | 0.902615 | 0.660921 | 0.111839 |
| Adapter AI | 0.901800 | 0.659257 | 0.111822 |
| original final target | 0.902615 | 0.660921 | 0.000000 |
| Adapter final target | 0.901800 | 0.659257 | 0.000000 |

重要变化量：

```text
pre-PS flips                         343,516 / 34,219,919 = 1.0038%
raw Novel membership benefit/harm   0 / 0
raw known-point benefit/harm        54,407 / 56,412
PS Novel membership benefit/harm    2,487 / 4,030
AI Novel membership benefit/harm    13,833 / 18,831
```

因此 Adapter raw residual 主要在 Novel 类之间换身份，没有解决 Base -> Novel membership；经过 PS/AI 后，Adapter side view 的 Novel exact recall 反而下降约 `0.166` 个百分点。

### 3.3 Candidate bridge 与 partial 带宽

| candidate | eligible known-Novel coverage | unknown coverage | candidate entries |
|---|---:|---:|---:|
| original V3U candidate | 0.682921 | 0.990679 | 20,029,787 |
| final fused candidate | 0.682921 | 0.990733 | 20,030,034 |
| Adapter target bridge | 0.000126 | 0.000292 | 885 |

补充统计：

```text
baseline-ignore eligible points       2,393,901
eligible known-Novel points             597,459
original candidate hit                  408,017
target bridge evidence                       885
target bridge known-Novel hits                75
target bridge merge points                    151
candidate added points                       151
adapter evidence points                     777
candidate reweight points                   982
candidate reweight added mass              98.2
adapter-supported partial mass ratio      0.003004
hard target changes                          0
candidate removed points                     0
```

`75/885` 只能说明 admitted bridge 中可被 held-out known-Novel GT 命中的点约为 `8.47%`，还不能把它当成完整 precision，因为 unknown 区域不含 GT 类别判断。即便如此，bridge recall 和可消费带宽都过低，不能继续只靠放宽阈值扩大它。

本轮 `candidate_count_before` 中还有 `31,845,949` 个 count=0 点和 `1,945,312` 个 `>3` 点。前者不代表都可以安全新增 candidate，后者也不能简单通过增大 `rcpl_k_max` 处理；这正是需要 capacity-preserving bridge 的原因。

## 4. 现象背后的本质

### 4.1 当前 residual 的结构性盲区是 Base-Novel 边界

当前主 residual gate 要求 VLM raw top-1 和 top-2 都是 Novel。它适合在两个 Novel 类之间做身份修正，但不允许 Adapter 处理：

```text
raw top-1 = Base
geometry/prototype = 某个可信 Novel
```

所以即使 PTv3 几何先验支持 Novel，Adapter 也不能从 Base logit 向 Novel logit 转移足够的 residual。held-out 中 raw Novel membership recall 完全不变，正是这条代码约束的直接结果。

target bridge 不是对该问题的充分修复：它依赖 adapted raw top-1 已经变成有效 Novel，且还要通过 target identity、probability、margin 和 cardinality gate。当前 proposal 分支又处于关闭状态，所以本轮 `proposal_gate_points=0` 只说明 proposal 没有被运行，不能误读为 proposal 语义必然失败。

### 4.2 Adapter 已经产生变化，但 V3U 几乎没有消费

`55,197` 个 baseline-ignore 点的 Adapter PS/AI target 发生变化，但只有 `151` 个点新增到最终 candidate，且只有 `982` 个点触发 candidate reweight。也就是说，Adapter 的表示能力与 V3U student interface 之间存在明显带宽瓶颈。

已有 matched full20 结果与此一致：

```text
strict V3U baseline: B=0.6768, N=0.3309, A=0.4037, HM=0.4445
matched Adapter:     B=0.6768, N=0.3310, A=0.4038, HM=0.4446
```

这个 `+0.01` 个百分点级别的变化不能证明 Adapter 已经改善学生；它更像是当前 candidate reweight 的极小扰动。

### 4.3 PS/AI 会放大不可靠的类别修正

当前规则要求 PS/AI 内部继续使用原始 VLM point feature、VLM prototype 和原逻辑，这是正确的边界。但 adapted logits 改变了进入 PS/AI 的 mask，原始 AI 会对这些新 mask 再做一次 prototype infilling。因此错误的类别改变会被 AI 扩散，造成：

```text
PS novel membership benefit/harm = 2,487 / 4,030
AI novel membership benefit/harm = 13,833 / 18,831
```

这不是应该把 PTv3 feature 塞进 PS/AI 的理由，而是说明 residual 必须是 selective 的，不能对所有触发点都让 adapted side view 参与后续 target construction。

### 4.4 平均 alignment 掩盖了类别条件风险

pre-PS per-class exact recall 的明显收益集中在：

```text
jacket          +7.04 pp
armchair        +7.00 pp
kitchen cabinet +6.21 pp
dresser         +3.03 pp
towel           +2.92 pp
```

明显损失集中在：

```text
kitchen counter -6.42 pp
desk            -5.64 pp
bed             -3.60 pp
radiator        -1.54 pp
mirror          -1.53 pp
coffee table    -1.09 pp
```

因此下一版本应引入 support-derived class reliability/calibration，至少对 high-harm 类降低 residual 或提高 proposal gate；不能只调一个全局 `alpha`。

## 5. 下一步优化路线

### Stage 0：冻结当前安全基线

立即固定以下不变量：

1. rank 保持 8，不通过增大 rank 掩盖接口问题。
2. PTv3 geometry 使用 Base-pretrained checkpoint，VLM 和 geometry encoder 都冻结。
3. PS/AI 继续使用原始 VLM feature、原始 VLM prototype 和原逻辑。
4. `hard_target`、hard checksum 和原始 singleton 语义不改变。
5. `-1` 只表示 unknown/ignore，不作为默认背景负样本。
6. `rcpl_k_max=3` 暂不扩大到 4。
7. 不继续盲目降低 target bridge probability/margin 阈值。

### Stage 1：先做 Base-Novel boundary proposal frozen audit

目标不是立即训练，而是回答：Adapter geometry 是否能在 raw top-1 为 Base 时，提出一个可信 Novel candidate。

建议实现一个单独的 boundary residual/proposal 分支：

```text
base_top1 = argmax(original logits over Base)
novel_proposal = argmax(shared-space PTv3/VLM Novel prototype score)

delta[base_top1] -= beta_boundary
delta[novel_proposal] += beta_boundary
adapted_logits = original_logits + alpha * delta
```

其中 `beta_boundary` 必须从零或近零初始化，并且只在以下条件同时满足时有效：

1. 原始点属于 baseline-ignore 或已有安全 partial 区域；
2. Novel prototype score、PTv3-VLM edge reliability、local activity 都过 gate；
3. Base-Novel logit gap 在 support-derived calibrated range 内；
4. 几何局部邻域或 voxel 邻域对 proposal 有一致支持；
5. Base head/可靠 Base GT 不支持明显的 Base 冲突；
6. count=0 时至少存在两个相互独立且有效的 Novel candidates，单个 proposal 不能伪装成 partial label；
7. count=1/2/3 时新增后仍然不超过 3；count>3 暂不新增。

需要新增的 audit 统计：

```text
raw Base -> adapted Novel
raw Novel -> adapted Base
Novel -> different Novel
proposal pass/fail by each rejection reason
proposal known-Novel hit / known-Base FP / unknown coverage
proposal before-cardinality / after-cardinality
```

第一轮建议做两个 frozen diagnostic：

1. 保持当前 proposal gate，确认严格方案能否产生非零 evidence。
2. 仅用于上限诊断，关闭 `require_novel_top2`，但不进入训练，用于估计 Base-Novel 候选是否被 top-2 结构性挡住。

如果第二个诊断产生很多 proposal 但 known-Base FP 高，说明需要改的是 Base-safe/local gate；如果仍然没有 proposal，才继续查 prototype score、edge activity 和 residual 输出分布。

### Stage 2：增加 class-conditioned selective residual

使用 support 内部的 class-balanced 统计，而不是 val GT，估计每个 Novel 类的：

```text
support benefit/harm
prototype margin distribution
Base-conflict rate
PS/AI downstream harm
```

对 high-harm 类采用更高 margin、更高 local consistency 或更小 beta；对稳定受益类允许正常 beta。训练损失应从单纯 Novel identity residual 扩展为：

```text
L = L_residual
  + 0.25 L_boundary_rank
  + 0.10 L_hard_negative
  + 0.05 L_base_safe
  + 0.02 ||delta||^2
```

约束如下：

- `L_boundary_rank` 只使用可靠 Base GT 和 few-shot Novel GT，不把所有 `-1` 当负样本。
- `L_hard_negative` 针对 Base-Novel 和相邻 Novel 类，而不是训练一个独立 Novel 分类头。
- `delta` 只通过 frozen Adapter 的共享空间分数生成，仍然是原始 VLM logits 的低秩残差。
- 模型选择按 macro Novel benefit/harm、Base FP 和 post-AI exact recall，不按 support micro accuracy。

### Stage 3：实现 capacity-preserving candidate bridge

Candidate bridge 的原则是“替换或加权优先于无条件新增”：

```text
count = 0:
    只有两个独立 Novel evidence 都通过时才进入 partial
    否则保持 ignore

count = 1/2/3:
    仅在新 candidate 通过 boundary + geometry + Base-safe gate
    且总数 <= 3 时加入或重加权

count > 3:
    第一版不新增；后续如必要再做 calibrated top-3 reducer
```

不允许的行为：

1. 把一个 Adapter Novel 直接变成 singleton partial。
2. 为了产生数量而把 `rcpl_k_max` 改成 4。
3. 用 target bridge 阈值降低来替代语义校准。
4. 让 Adapter 改写原始 hard target。

### Stage 4：验证 partial loss 是否真的被学生消费

frozen audit 的 `student_consumed_partial_loss_mass=0` 是预期的，因为它不训练学生；但正式 full20 必须在真实 `partial_label_loss()` 调用处记录：

```text
adapter_supported_partial_loss_mass
student_consumed_partial_loss_mass
student_consumed_partial_loss_mass_ratio
candidate_weight_kl
```

在进入 full20 前设置门槛：

```text
origin_segment alignment = 100%
hard target changes = 0
candidate_count=1 partial violations = 0
known-Novel bridge evidence > 0
held-out bridge benefit/harm >= 1.5
student_consumed_partial_loss_mass_ratio >= 0.05
Base-to-Novel FP increase <= 0.30 pp
```

`0.05` 是进入正式训练的最低带宽门槛，不是最终 mIoU 保证；当前 full held-out audit 的 `0.003004` 明显未达标。

### Stage 5：最后才运行 matched full20

只有 Stage 1-4 同时通过，才运行：

1. strict V3U baseline；
2. matched zero/identity Adapter control；
3. boundary residual + capacity-preserving bridge Adapter；
4. 需要时再做一个 replacement-only 版本。

三组必须复用同一 base checkpoint、student seed、support seed、NB-Mix 配置、batch/worker 和测试 split。

最终报告至少包括：

```text
mIoU-B, mIoU-N, mIoU-A, HM
raw VLM -> Adapter pre-PS -> PS -> AI 的 Novel precision/recall
per-class Novel recall
Base-to-Novel FP
candidate reachability
partial loss consumption
hard target/checksum invariants
```

## 6. 启动与阻塞协议

实验只能使用物理 GPU5/6/7。当前 GPU5 有其他用户占用，下一轮优先 GPU6；不得使用 GPU0-4，不得终止其他用户进程。

启动后必须先确认：

```text
start_<tag>.status 存在
命令包含 CUDA_VISIBLE_DEVICES=6（或实际允许 GPU 列表）
tools/train.py 进程存在且属于本 tag
GPU 有真实显存和 utilization
gpu_activity_<tag>_rank*.status 已生成
```

SSH 启动若返回超时，禁止立刻重复启动。先检查上面四项；本轮已经证明，SSH 脱离超时可能发生在任务已启动之后，重复重试会制造同一 tag 的多个进程。

确认任务正常运行后，前台唯一等待命令为：

```powershell
ssh a800 "cat /duqifei/duqifei/fewshot/scripts/wait_remote_experiment.py" |
python - --host a800 `
  --tag <tag> `
  --root /duqifei/duqifei/fewshot `
  --repo /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp `
  --log-dir /duqifei/duqifei/fewshot/logs/<tag> `
  --gpu-ids 6 `
  --interval 60 `
  --no-gpu-idle-exits `
  --gpu-load-blocks `
  --oom-exits
```

等待脚本运行期间不执行其他命令；只在它退出后接管日志、checkpoint 和 JSON。

## 7. 停止条件与科研判断

下列任一情况出现，应停止当前路线而不是继续扩大搜索：

1. boundary proposal 在 held-out 上没有任何正确 known-Novel evidence；
2. bridge admitted precision 低于当前约 `8.47%` 的水平，或 benefit/harm 仍低于 1；
3. `student_consumed_partial_loss_mass_ratio` 仍接近 0；
4. hard target/checksum 发生改变；
5. Base-to-Novel FP 增加超过 0.30 pp；
6. matched full20 的 mIoU-N、mIoU-A、HM 仍同时低于 strict V3U。

如果停止条件触发，正确结论应写成：

> Novel-Class Adapter 已经证明可以在 PTv3 geometry 与 VLM prototype 共享空间中产生小幅、类别条件的语义修正；但在当前 V3U candidate topology 和 PS/AI target interface 下，这些修正无法稳定转化为学生可消费的 generalized few-shot supervision。后续工作重点应是 boundary-aware candidate routing，而不是继续增加 Adapter 容量。

