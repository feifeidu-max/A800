# GFS-VL + V3U Adapter 下一步优化路线：恢复候选上下文并验证有效带宽

日期：2026-08-05  
数据：ScanNet200，5-shot，regis1，Plan31/V3U hard target  
目标：解决当前 Adapter 与 V3U 融合没有形成有效训练/推理通路的瓶颈

## 1. 当前结论

当前 v2 结果不能直接解释为“Adapter 无效”。已经确认的事实是：support fitting 阶段的 RCPL candidate context 全空，因此所谓 candidate-aware loss 实际没有覆盖任何 V3U partial candidate；训练主要退化为 VLM top-2 residual fallback。

已有审计：

~~~
support points                         921,600
candidate count = 0                    921,600
candidate count 1/2/3/>3               0/0/0/0
partial points                         0
candidate-aware valid samples          0
~~~

已有指标只说明 fallback residual 有很弱的可学习信号，不能证明完整的 V3U candidate-aware Adapter：

| 方法 | holdout Novel accuracy | full-support Novel accuracy | benefit/harm |
|---|---:|---:|---:|
| D2 Adapter 初始状态 | 0.680818 | 0.658814 | - |
| v2 holdout best epoch=1 | 0.691475 | - | 3.32 |
| v2 full-support refit | - | 0.661087 | 1.2906 |

full-support 仅约 +0.227 pp，且 benefit/harm 小于当前安全门槛 1.5。因此 v2 checkpoint 只能作为 fallback/接口诊断结果，不作为论文中的正式 candidate-aware Adapter 结果。

## 2. 瓶颈的本质

真实 query 的 RCPL 数据流是：

~~~
VLM original logits/features
  -> original PS/AI
  -> baseline_ignore_mask = (segment == -1) & (baseline_target == -1)
  -> RCPL candidate scorer
  -> singleton hard target / partial target / ignore
  -> Plan31/V3U student loss
~~~

support fitting 为了隐藏 Novel GT，实际数据流是：

~~~
Novel GT -> hidden Novel = -1
         -> original PS/AI 可能先产生临时 pseudo label
         -> old target_region 只接收 baseline_target == -1 的点
         -> candidate scorer 被临时 pseudo label 排除
~~~

因此，support 的 Novel GT mask 与 query 的 baseline_ignore_mask 不是同一种 eligibility 语义。只修改最后的 baseline_ignore_mask 不够，因为候选 scorer 更早还受到 target_region 的限制。这个问题会造成 candidate_count=0，并让 candidate rank loss、partial residual loss 和后续 student partial supervision 全部失去输入。

这不是以下问题：

1. 不是先扩大 Adapter rank 或训练 epoch 就能解决的优化问题；
2. 不是 PTv3/VLM 点索引天然错位的证据；
3. 不是需要把所有 -1 当成背景负样本；
4. 不是应该修改 query hard target 或放宽 rcpl_k_max=3 的理由。

## 3. 本轮代码修复

### 3.1 RCPL 增加显式 support proxy context

在 pointcept/engines/train.py 对应的本地镜像 D:/AI/A800/remote_train.py 的 target_calibrate_rcpl() 中增加可选输入：

~~~
rcpl_candidate_context_mask
~~~

当该字段不存在时，完全保持原始 query 行为：

~~~
baseline_ignore_mask = bg_label_mask & (baseline_target == -1)
target_region = (cur_label == -1) & (cur_baseline_target == -1)
~~~

当该字段存在时，仅用于 support proxy：

~~~
candidate_context_mask = candidate_context_mask.bool() & bg_label_mask
baseline_ignore_mask = candidate_context_mask
target_region = candidate_context_mask
~~~

这样 candidate scorer 仍然使用原始 VLM point feature、VLM prototype、RCPL threshold、teacher agreement 和 rcpl_k_max=3，但可以在 hidden Novel support 点上实际计算候选，即使原始 PS/AI 给过临时 pseudo label。

### 3.2 support cache 传入 hidden Novel eligibility

D:/AI/A800/remote_novel_adapter_psaware_v2_trainer.py 的 _cache_masked_targets() 现在只在 support cache 的 masked_input 中加入：

~~~
"rcpl_candidate_context_mask": tensors["hidden_novel"].bool()
~~~

该字段不会从 query forward、V3U fusion 或最终 PTv3 student path 传入。报告字段改为：

~~~
support_proxy_candidate_context
support_proxy_candidate_histogram
support_proxy_partial_points
support_proxy_reachable_partial_points
~~~

旧字段保留别名以兼容已有 report reader，但不能再把这些数称为真实 query V3U candidate。

### 3.3 修复 fresh fit 的 threshold provenance

第二次 proxy smoke 的分层审计结果是：

~~~
support_proxy_context ratio                         0.4101
RCPL candidate size on hidden support              0.0
CQG before-has-candidate ratio                     0.0
candidate count 0/1/2/3/>3                         921600/0/0/0/0
~~~

这说明 context 已经进入 target region，但 RCPL 初始 nonconformity threshold 之前就没有任何候选。日志进一步显示配置为 hybrid threshold、rcpl_topk_fallback=0，而 fresh Adapter fit 没有先执行原始 V3U 的 extract_3d_vlm_proto()，因此 rcpl_support_q 不存在，rcpl_thresholds() 静默回退到固定 q。

修复后的 fresh fit 顺序为：

~~~
build frozen PTv3
  -> GFS_VL_RCPL_Trainer.extract_3d_vlm_proto(support_loader)
  -> initialize rcpl_support_q
  -> Adapter support collection/cache
  -> restore reference VLM prototype and RNG state
  -> support proxy candidate audit/fitting
~~~

support manifest 必须包含：

~~~
support_proxy_threshold_source = rcpl_support_q
support_proxy_threshold_values = {min, max, mean}
~~~

若 source 仍为 fixed_fallback_q，直接判为 smoke 失败，不再解释 candidate histogram。

### 3.4 方法边界保持不变

1. PTv3 与 VLM 继续冻结，只训练 rank=8 Adapter；
2. Adapter 仍为 original_logits + alpha * adapter_delta_logits 的低秩残差；
3. PS/AI 仍在原始 VLM feature/prototype 空间完成；
4. query 继续使用原始 V3U hard target、baseline_ignore_mask 和 rcpl_k_max=3；
5. support proxy 只提供 Adapter fitting 所需的候选排序监督，不能当作 query target。

## 4. 下一步实验路线

### Stage 0：代码与数据流 smoke

本地和远端分别执行：

~~~powershell
python -m py_compile D:/AI/A800/remote_train.py D:/AI/A800/remote_novel_adapter_psaware_v2_trainer.py D:/AI/A800/remote_novel_adapter_v3u_weight_fusion_v2_trainer.py
~~~

静态检查必须确认：

~~~
query 不传 rcpl_candidate_context_mask
support cache 传 hidden_novel
fresh fit 先初始化 rcpl_support_q，manifest source 不能是 fixed_fallback_q
原始 target_calibrate_from_vlm_ret 未被替换
hard target 未在 query fusion 中改写
PS/AI 未接收 PTv3 feature
~~~

### Stage 1：GPU6 support proxy smoke

先运行 1--2 epoch、少量 support record 的 smoke。唯一目标不是看 mIoU，而是证明候选上下文真实恢复：

~~~
support_proxy_candidate_histogram["2"] + support_proxy_candidate_histogram["3"] > 0
support_proxy_partial_points > 0
support_proxy_reachable_partial_points > 0
candidate_recover > 0
loss/recover_loss/preserve_loss finite
~~~

如果仍然全空，继续沿 target_region -> threshold provenance -> local_candidate -> CQG -> k_max 逐层打印，不得启动正式 fit。若 candidate 恢复但全部为 singleton，则说明 scorer 有输出但没有可用于排序的 partial degree of freedom，下一步应检查 threshold/top-k fallback，而不是扩大 rank。

### Stage 2：GPU6 正式 Adapter support CV/refit

smoke 通过后复用当前 baseline 的 split、support seed、checkpoint 和 225 条 support record，运行 8 epoch CV/refit。候选-aware loss 建议保持当前 rank=8 和低学习率，先不改变 rank、beta、epoch：

~~~
L = 1.00 L_candidate_or_top2_residual
  + 0.25 L_candidate_rank
  + 0.10 L_proto_hard_negative
  + 0.05 L_base_safe
  + 0.02 ||delta||^2
~~~

L_candidate_rank 只在 candidate count 为 2/3 且包含 hidden Novel GT 的 support proxy 点上计算；count=0/1 只能用于 coverage 统计或 fallback，不能伪造 competitor。

模型选择优先级：

1. holdout post-PS/AI Novel benefit/harm；
2. macro Novel delta，而不是 micro 点数；
3. Base-to-Novel false positive 不增加；
4. candidate-aware valid samples 和 partial coverage 非零；
5. residual norm 保持小且 loss finite。

### Stage 3：GPU7 frozen real-query audit

用真实 Novel-Base Mix query、冻结 PTv3/VLM 和新 Adapter，只做 weight-only audit，不训练 student。必须同时记录：

~~~
query_real_candidate_histogram
query_real_partial_points
query_real_reachable_known_novel
adapter_supported_partial_loss_mass
adapter_supported_partial_loss_mass_ratio
posterior_beta_mean
candidate_weight_kl
hard_target_changes
hard_checksum_delta
~~~

关键带宽定义：

~~~
adapter_supported_partial_loss_mass_ratio
  = sum(partial_loss_weight_after * adapter_gate
        on original query partial points)
    / sum(partial_loss_weight_before
        on original query partial points)
~~~

target_merge_ratio 不能代替这个指标。候选数量很少并不代表 Adapter 没有影响；真正需要知道的是 Adapter 是否改变了 student 实际消费的 partial loss 权重。

### Stage 4：只有 audit 通过才运行 full20

匹配 zero/identity control 与 Adapter full20 必须使用相同数据划分、checkpoint、support seed 和运行协议。推荐门槛：

~~~
proxy candidate valid samples > 0
real query partial-loss mass ratio >= 0.10
hard_checksum_delta == 0
query hard_target_changes == 0
Adapter benefit/harm >= 1.5 on holdout
mIoU-B drop <= 0.30 pp
~~~

若 weight-only Adapter 满足这些门槛，再运行 student full20 并比较：

~~~
mIoU-B, mIoU-N, mIoU-A, HM
原始 VLM -> Adapter 后 -> PS 后 -> AI 后的伪标签质量
~~~

## 5. 第二瓶颈：rcpl_k_max=3 的容量限制

历史 frozen audit 显示 rescue evidence 主要需要第 4 个 candidate，但简单把 k_max 放宽到 4 会改变 V3U 的 supervision topology，不能作为第一修复。

如果 Stage 3 证明真实 query partial-loss mass 仍接近 0，下一步实现 capacity-preserving replacement：

1. 只处理原始 baseline-ignore 或原始 partial 点；
2. Adapter proposal 必须同时通过 VLM top-k、PTv3 geometry、Base-safe 和局部邻域一致性四重 gate；
3. 只替换最低 posterior 的现有 candidate，不增加第 4 个 candidate；
4. 新 posterior 必须超过旧最低 candidate 加 margin；
5. 不重新打开可靠 singleton hard target；
6. candidate_count <= 3 且 hard_target checksum 不变；
7. 记录 old/new class、old/new weight、Base conflict 和 replacement reason。

这一步必须先做 GPU7 frozen audit，再决定是否 full20。若 replacement 带来的 benefit/harm 不超过 identity control，应停止继续增加复杂度。

## 6. GPU 与阻塞协议

当前只允许使用物理 GPU5/6/7；若 GPU5 存在其他用户进程，本轮只分配 GPU6 做 support fit、GPU7 做 audit，GPU5 保持不动。不得使用 GPU0--4，不得终止其他用户进程。

每次启动远端任务后，先检查以下证据，再进入阻塞：

~~~
start_<tag>.status 存在
launcher 与 tools/train.py 进程树存在
目标 GPU 显存属于本实验 PID
目标 GPU utilization 出现真实活动
gpu_activity_<tag>_rank0.status 已写入
日志已进入实际 support/query iteration
~~~

确认后，前台唯一等待命令为：

~~~powershell
python D:/AI/A800/wait_remote_experiment.py --host a800 --tag <tag> --repo /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp --log-dir /duqifei/duqifei/fewshot/logs/<tag> --gpu-ids 6 --interval 60 --require-seen-gpu-active --strict-completion --quiet
~~~

wait_remote_experiment.py 运行期间不执行其他命令，不做短周期人工轮询；只有等待器退出后，才接管并检查日志、checkpoint、report 和 GPU 状态。若实际 audit 使用 GPU7，则将 --gpu-ids 6 改为 --gpu-ids 7；多卡任务必须列出实际使用的物理卡。

## 7. 当前执行顺序与停止条件

~~~
本地编译
  -> 上传 train.py/Adapter trainer/config/wrapper
  -> 远端编译与 bash -n
  -> GPU6 proxy smoke
  -> GPU6 8-epoch support CV/refit
  -> GPU7 frozen real-query audit
  -> [audit 通过] matched zero + Adapter full20
  -> [real partial bandwidth 过低] capacity-preserving replacement audit
~~~

停止条件：

1. proxy candidate 仍全空：停止，说明 support data-flow 修复未生效；
2. proxy 有候选但 real query partial-loss mass 为零：停止 weight-only 路线，转 capacity-preserving replacement；
3. Adapter 改变 hard target 或明显增加 Base FP：停止并回退 identity/zero control；
4. full20 的 mIoU-N、mIoU-A、HM 均低于 V3U：不再通过增大 rank 掩盖问题，优先定位 posterior gate、student loss consumption 或 PTv3 checkpoint provenance；
5. 只有在 Adapter 真实进入 query student loss 且 benefit/harm 通过门槛后，才把结果写成方法有效性结论。

## 8. 预期科研结论

本轮首先验证“Adapter 是否有机会进入 V3U 的有效 partial supervision 通路”，而不是直接追求一个漂亮的 full20 数字。若 proxy candidate、real query partial bandwidth 和 hard-target safety 三者同时成立，即使最终增益有限，也能形成可审计的 Adapter 机制证据；若 real query topology 仍不给 Adapter 可消费的容量，则应如实将瓶颈归因于 V3U candidate topology，而不是继续把问题归因于 Adapter 表达能力。
