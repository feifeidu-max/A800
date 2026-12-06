# GFS-VL + V3U Adapter 当前瓶颈与下一步优化路线 V4

日期：2026-08-05  
数据：ScanNet200，5-shot，regis1，Plan31/V3U hard target  
Adapter：rank=8，5,704 个可训练参数  
目标：把 Adapter 已经观察到的几何/语义纠错能力送入真实 V3U student loss，同时保持 hard target、Base 性能和原始 PS/AI 语义不被破坏。

## 1. 决策摘要

当前不应继续扩大 rank、训练 epoch 或调大 residual。现阶段的主要失败点在
candidate topology，而不是 Adapter 表达能力：

```text
PTv3/VLM prototype alignment       已经有有效信号，但 margin 仍有限
Adapter pre-PS residual            确实改变了 1,683,676 个 query 点
Adapter PS/AI side view             确实改变了 134,710 个点
V3U hard target                     0 个改变，checksum 不变
V3U candidate topology              0 个新增，final candidate 与 original 相同
```

因此当前结果不能称为“Adapter 已经优于 V3U”，也不能称为“Adapter 无效”。更准确的结论是：

> Adapter 学到了小幅但可重复的 Novel 纠错信号；当前 weight-only fusion 把该信号挡在 V3U candidate 入口之外，几乎没有形成可被 PTv3 消费的新增 partial supervision。

本轮的唯一主线是：

```text
先分解 candidate reachability
  -> 修正单候选/partial 语义
  -> 做 bounded candidate bridge 的 frozen audit
  -> 确认 partial loss 真正被 student 消费
  -> 再运行 matched full20
```

## 2. 当前证据与独立判断

### 2.1 Adapter 本身不是零信号

当前 support fit 和 query frozen audit 给出的信号如下：

| 证据 | 当前结果 | 含义 |
|---|---:|---|
| Adapter 参数量 | 5,704 | 规模确实是低秩小适配器，不是独立 Novel classifier |
| prototype diagonal cosine | 0.8910 | 同类 PTv3/VLM prototype 已建立联系 |
| off-diagonal max mean | 0.8269 | hard negative 仍然比较接近 |
| diagonal minus off-diagonal max | 0.0641 | 对齐可用，但还不够宽裕 |
| holdout Novel accuracy | 0.665727 -> 0.676827 | +1.11 pp，说明 support 泛化信号存在 |
| full-support Novel accuracy | 0.652426 -> 0.656533 | +0.41 pp，信号明显变弱但没有消失 |
| query pre-PS flips | 1,683,676 / 121,893,595 | residual 确实参与了 query |
| query PS/AI changed points | 134,710 | Adapter side view 确实运行 |

这个证据支持“接口失配/带宽不足”，不支持“rank=8 完全学不到”。

### 2.2 真实 V3U candidate 是当前硬瓶颈

冻结审计报告：

```text
original V3U candidate entries             39,550,980
candidate points                            4,575,985
eligible known-Novel points                 1,521,078
original candidate hit on eligible Novel    0
unknown candidate coverage                  0.124997
final fused candidate added points          0
hard target changes                         0
```

原始和 final candidate 完全相同，是因为当前配置明确关闭了
`adapter_fusion_rescue_enable` 和 `adapter_fusion_proposal_enable`。所以
`candidate_added_points=0` 首先说明的是配置和拓扑约束，而不是 Adapter 没有
proposal。

更严重的事实是：在当前 audit 的可评估 Novel 点上，原始 V3U candidate 命中率为
0。只做已有 candidate 内的 weight reweight，理论上不可能把一个不在 candidate
集合中的正确 Novel 类交给 partial loss。

### 2.3 当前报告还缺少决定性指标

本次 frozen report 没有可靠记录以下字段：

```text
query candidate count histogram: 0/1/2/3/>3
pre-threshold candidate reachability of GT Novel
post-CQG candidate reachability of GT Novel
partial_loss_mass_before
adapter_supported_partial_loss_mass
adapter_supported_partial_loss_mass_ratio
student_consumed_partial_loss_mass
```

因此现在不能直接判断 0 命中究竟主要来自：

1. `baseline_ignore/target_region` eligibility；
2. support-derived `q` threshold 太严格；
3. VLM feature 与 VLM Novel prototype 的真实 query 分布偏移；
4. CQG/teacher agreement 在候选生成后删除了正确类；
5. `k_max=3` 把候选变成了不可消费的 `>3` bucket。

下一轮必须先把这五个阶段拆开，否则调阈值和调 Adapter 会混在一起。

### 2.4 代码中存在一个必须先修正的语义风险

当前 rescue 逻辑允许：

```text
candidate_count == 0
  -> 添加一个 Adapter Novel candidate
  -> partial_point_mask = True
```

此时 candidate count 实际为 1，但它被标记成 partial，而不是原始 RCPL 的
singleton hard target。虽然 hard target 没有被改写，但 student 看到的是“只有一
个候选的 partial loss”，这会形成隐式 hard supervision，且不再是原始 V3U
partial-label 语义。

因此不能只把 `adapter_fusion_rescue_enable` 改成 `True` 就启动 full20。必须先
修正 candidate cardinality 语义并通过 frozen audit。

### 2.5 审计实现和 full20 实现存在双份逻辑

当前 frozen audit 使用：

```text
GFS_VL_NovelAdapterV3UFusionFrozenAudit_Trainer
  -> remote_novel_adapter_v3u_fusion_trainer.py
```

而现有 weight-only full20 wrapper 使用：

```text
GFS_VL_NovelAdapterV3UWeightFusionV2_Trainer
  -> remote_novel_adapter_v3u_weight_fusion_v2_trainer.py
```

两份 `rcpl_fusion_adjust_target()` 并非同一个实现。即使 audit 通过，也不能
默认 full20 使用了同一条 candidate 路径。下一轮必须统一 trainer，或者对两份
代码和 resolved config 做 SHA256 及行为等价审计。

## 3. 目标方案：Bounded Candidate Bridge

这不是放宽 V3U 成为任意伪标签 proposal，也不是重新训练 Novel 分类头。它是
一个受限的 Adapter-to-RCPL bridge：

```text
原始 VLM logits/features
        |                         原始 VLM feature/prototype
        +--> 原始 PS/AI --> 原始 V3U candidate/hard target
        |
        +--> Adapter residual --> Adapter PS/AI side view
                                  |
PTv3 geometry + aligned Novel proto -+
                                  |
                                  +--> bounded candidate bridge
                                         -> existing candidate reweight
                                         -> optional candidate add/replace
                                         -> original hard target authority
                                         -> PTv3 student partial loss
```

不变量：

1. PTv3 geometry encoder 和 3D VLM 都冻结；只加载 5,704 参数 Adapter。
2. Adapter 仍然是 `original_logits + alpha * delta_logits` 的低秩残差。
3. PS/AI 内部继续使用原始 VLM point feature、原始 VLM support prototype 和原有逻辑。
4. `-1` 只表示 unknown/ignore，不作为默认背景负样本。
5. 原始 singleton hard target 不重开，`hard_target` 和 checksum 必须不变。
6. query 不传 `rcpl_candidate_context_mask`；该字段只用于 hidden-Novel support proxy。
7. `rcpl_k_max=3` 第一阶段保持不变；不直接将其改成 4。
8. 新候选必须来自 Adapter residual、VLM top-2、shared prototype 和 geometry gate
   的交集，不能从离散 GT 或独立 Novel 分类头直接写入 query。

## 4. 必须先做的代码修改

### 4.1 统一 fusion authority

选择 `remote_novel_adapter_v3u_fusion_trainer.py` 作为唯一实现，或者把同一份
实现抽成共享函数。frozen audit、smoke、full20、test 必须打印并保存：

```text
trainer class name
trainer source SHA256
config/resolved config SHA256
adapter checkpoint SHA256
geometry checkpoint SHA256
base PTv3 checkpoint SHA256
```

禁止 frozen audit 通过一份 trainer、full20 又调用另一份 trainer。

### 4.2 修正 candidate cardinality

将 candidate bridge 分成三个互不混淆的情况：

#### A. 原始 count = 1

保留原始 singleton 语义。Adapter 只能做 diagnostics 或 weight-free side view，
不得重开、替换或把它变成 partial。

#### B. 原始 count = 0

Adapter 只有在能够提供至少两个可靠 Novel candidates 时，才可生成 partial
candidate set。若只能提供一个 Novel candidate，保持 ignore，不将 count=1 标成
partial。

候选来源优先级：

```text
Adapter adapted VLM top-2 Novel candidates
  + geometry shared-space top candidates
  + original VLM second Novel candidate
```

至少两个候选都要通过 Base-safe 和 local-consistency gate；否则该点不进入
student partial loss。

#### C. 原始 count = 2 或 3

只有 `candidate_count + newly_added <= 3` 时才允许加入 Adapter target。加入后
仍然是标准 partial-label target，并重新归一化 `candidate_weight`。

#### D. 原始 count > 3

第一阶段不添加候选，先单独统计。若后续必须处理，使用“bounded top-3 reducer”：

```text
union = original candidates + Adapter proposal
keep = top 3 by calibrated candidate weight
```

只有当 Adapter proposal 超过被删除候选一个明确 margin，且通过四重 gate 时才
允许替换。`candidate_count` 变成 3，不能仍然保持 >3 后声称 student 得到了
partial supervision。

### 4.3 四重 gate

每个 add/replace proposal 都必须保存独立 gate 结果：

1. VLM gate：adapted logits 的 Novel top-2、margin、temperature-scaled posterior；
2. shared-space gate：PTv3 point 与对应 VLM Novel prototype 的 cosine score/margin；
3. Base-safe gate：可靠 Base GT 或可靠 Base head 不支持该 Novel proposal；
4. geometry/local gate：PTv3 邻域或 voxel 局部一致性达到阈值。

gate 只决定“是否把 Adapter 证据接入 RCPL”，不改变 PS/AI 的特征空间。

## 5. 必须新增的诊断

### 5.1 Candidate reachability 分解

对 audit-only 的 `origin_segment` Novel GT 只做统计，不参与 Adapter 更新。每个
eligible known-Novel 点记录：

```text
eligible_by_baseline_ignore
target_region
gt_similarity
gt_nonconformity
gt_pass_pre_threshold
gt_pass_min_similarity
gt_pass_topk_fallback
gt_pass_CQG
gt_in_candidate_before
gt_in_candidate_after
```

报告必须按 Novel 类输出 macro recall，不能只输出 micro 点数。这样可以直接回答
“candidate 为 0 是 q 阈值、CQG、feature/prototype，还是 k_max”的问题。

### 5.2 Candidate histogram 和 partial bandwidth

每个 batch 及总报告记录：

```text
candidate_count_before: 0/1/2/3/>3
candidate_count_after: 0/1/2/3/>3
partial_points_before
partial_points_after
partial_loss_mass_before
adapter_supported_partial_loss_mass
adapter_supported_partial_loss_mass_ratio
student_consumed_partial_loss_mass
student_consumed_partial_loss_mass_ratio
```

其中：

```text
adapter_supported_partial_loss_mass_ratio
  = sum(partial_loss_weight_after * adapter_gate
        on original partial points)
    / sum(partial_loss_weight_before
        on original partial points)
```

`student_consumed_partial_loss_mass` 必须在真正调用
`partial_label_loss()` 的位置统计，不能用 `target_merge_ratio` 代替。新增候选
只有在该指标增加时，才算真正进入了 PTv3 训练。

## 6. 分阶段实验路线

### Stage 0：静态和 smoke，不运行 full20

检查：

```text
support-only rcpl_candidate_context_mask
fresh fit threshold source = rcpl_support_q
query hard target unchanged
query PS/AI still sees original VLM feature/prototype
PTv3 geometry checkpoint is Base-pretrained, not Novel-finetuned student
candidate_count=1 is never silently marked partial
audit trainer == full20 trainer
```

本地编译：

```powershell
python -m py_compile D:/AI/A800/remote_train.py `
  D:/AI/A800/remote_novel_adapter_psaware_v2_trainer.py `
  D:/AI/A800/remote_novel_adapter_v3u_fusion_trainer.py `
  D:/AI/A800/remote_novel_adapter_v3u_fusion_audit_trainer.py
```

### Stage 1：GPU frozen reachability audit

先运行 2 batches 的 baseline/weight-only audit，只验证分解指标；随后同一
checkpoint、同一 seed 运行 bounded bridge audit。两次只允许有以下差异：

```text
adapter_fusion_rescue_enable
bounded bridge mode
candidate audit instrumentation
```

通过条件：

```text
origin_segment 对齐率 = 100%
hard_target_changes = 0
hard_checksum_delta = 0
candidate_count=1 partial violation = 0
after candidate_count=2/3 的点数 > 0
adapter target/proposal 在 known-Novel 上有非零 reachability
Base-to-Novel candidate FP 没有明显增加
```

若 `gt_pass_pre_threshold=0`，不要继续调 rescue；先检查 q/prototype/feature
分布。若 pre-threshold 非零但 after=0，定位 CQG 或 k_max。若 after 非零但
`student_consumed_partial_loss_mass=0`，修正 target 到 loss 的传递链，不启动 full20。

### Stage 2：GPU support fit 重新选择 checkpoint

当前 5,704 参数 Adapter 可先用于 Stage 1。只有 reachability 通过后才重新 fit：

```text
同一 D2/zero 初始化
  -> class-stratified support CV
  -> 固定 epoch/gate
  -> 全部 225 条 support record 重训
  -> 导出唯一 Adapter checkpoint
```

loss 维持小规模、class-balanced：

```text
L = 1.00 L_top2_or_candidate_residual
  + 0.25 L_proxy_candidate_rank
  + 0.10 L_symmetric_hard_negative
  + 0.05 L_base_safe
  + 0.02 ||delta||^2
```

`L_proxy_candidate_rank` 只在 candidate 数为 2/3 且包含 hidden Novel GT 时计算；
count=0/1 不伪造 competitor。模型选择优先 macro Novel benefit/harm、Base FP 和
hard-negative margin，不按大物体点数选择。

### Stage 3：matched full20

仅当 Stage 1 和 Stage 2 同时通过，才运行：

1. strict V3U baseline；
2. matched zero/identity control；
3. bounded Adapter bridge；
4. 如有需要，再运行 top-3 reducer 版本。

三组必须复用：

```text
base checkpoint
student seed
support seed
NB-Mix split
batch/worker 配置
trainer/config SHA256
```

最终汇报：

```text
mIoU-B, mIoU-N, mIoU-A, HM
raw VLM -> Adapter pre-PS -> PS -> AI 的 Novel precision/recall
candidate reachability
partial loss consumption
Base-to-Novel FP
hard target/checksum invariants
```

## 7. 决策门槛和停止条件

### 继续 full20 的门槛

```text
proxy candidate valid samples > 0
known-Novel candidate reachability after bridge > 0
student_consumed_partial_loss_mass_ratio >= 0.05
hard_target_changes = 0
hard_checksum_delta = 0
Base-to-Novel FP increase <= 0.30 pp
holdout benefit/harm >= 1.5
```

`0.05` 是进入 full20 的最低带宽门槛，不是最终效果门槛；最终仍要求
`mIoU-N`、`HM` 相对 matched zero 有实际增益。

### 必须停止当前路线的情况

1. `gt_pass_pre_threshold=0` 且确认 q 与 prototype 没有可校准空间；
2. bridge 产生的候选在 known-Novel 上没有正命中，只有 unknown coverage；
3. `candidate_count=1` partial 语义仍出现；
4. hard target 或 checksum 改变；
5. Base-to-Novel FP 明显上升；
6. partial loss 有名义增量但真正 student consumption 仍为 0；
7. matched full20 的 mIoU-N、mIoU-A、HM 均不如 strict V3U。

若停止，不再增加 rank 或扩大搜索空间。应把结论写成：

```text
Adapter representation is learnable, but the V3U candidate topology or
student-loss interface prevents the learned signal from becoming useful
generalized few-shot supervision.
```

## 8. 运行与阻塞协议

允许使用物理 GPU `4,5,6,7`，禁止 GPU `0,1,2,3`，不终止其他用户进程。启动远端
任务后，必须先确认：

```text
start_<tag>.status 存在
目标 PID/进程树存在
目标 GPU 显存归属于本实验 PID
目标 GPU 出现真实 utilization/activity marker
日志已经进入实际 iteration
```

确认完成后，前台只执行一次阻塞等待：

```powershell
python D:/AI/A800/wait_remote_experiment.py `
  --host a800 `
  --tag <tag> `
  --repo /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp `
  --log-dir /duqifei/duqifei/fewshot/logs/<tag> `
  --gpu-ids <实际使用的物理GPU列表> `
  --interval 60 `
  --require-seen-gpu-active `
  --strict-completion `
  --quiet
```

`wait_remote_experiment.py` 运行期间不执行任何其他命令；只有脚本退出后才检查
日志、checkpoint、report 和 GPU 状态。若发现启动后 GPU 没有归属于本实验的显存
或 activity marker，任务判为未正常挂起/未正常运行，不能进入长时间等待。

## 9. 预期科研结论

当前最值得验证的不是“Adapter 能否通过更多参数赢得一点 mIoU”，而是：

> frozen PTv3 的几何先验能否通过一个受限、可审计的 candidate bridge，改变 V3U
> partial supervision 的类别集合，并在不改 hard target 的情况下改善 Novel 学生。

如果 bounded bridge 通过 frozen audit 并在 matched full20 中提高 mIoU-N/HM，论文
故事是完整的：跨模态 prototype alignment 提供几何语义证据，低秩 residual 产生
小修正，bounded bridge 把该修正接入 V3U partial loss。若 bridge 仍无法增加有效
partial-loss consumption，则应停止继续包装 Adapter，直接把瓶颈归因于 V3U
candidate topology/threshold，而不是继续声称 Adapter 已经有效。

