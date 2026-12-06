# GFS-VL + Novel-Class Adapter：瓶颈定位与下一步优化路线 v2

日期：2026-08-05  
数据：ScanNet200，5-shot，regis1，Plan31/v3U hard target   
Adapter：rank=8，5,704 trainable parameters

## 结论先行

当前 v2 的主要问题不是 Adapter 没有梯度，也不是 GPU、checkpoint 或
PTv3/VLM 对应关系错误，而是 support fitting 使用了一个在数据流上不成立
的 V3U candidate context：RCPL 只在 `baseline_ignore_mask` 上生成 candidate，
而 masked Novel support 经过原始 PS/AI 后大多已经得到非 `-1` 伪标签，因而
候选构造入口被全部关闭。

正式 v2 support fit 的审计结果为：

```text
support records                         225
support points                          921,600
v3u candidate count=0                   921,600
v3u candidate count=1/2/3/>3            0/0/0/0
partial points                          0
reachable partial Novel points          0
candidate-aware valid samples           0
fallback top-2 valid samples             non-zero
```

因此当前 v2 实际训练的是 fallback VLM top-2 residual，而不是论文中所说的
“在真实 V3U candidate set 内学习排序”。这条结果不能被包装成 candidate-aware
Adapter 已经验证成功。

当前可复现结果：

| 方法 | holdout Novel accuracy | full-support Novel accuracy | benefit/harm |
|---|---:|---:|---:|
| D2 Adapter 初始状态 | 0.680818 | 0.658814 | - |
| v2 holdout best epoch=1 | 0.691475 | - | 3.32 |
| v2 full-support refit | - | 0.661087 | 1.2906 |

full-support 的绝对提升只有约 `+0.227 pp`，且 benefit/harm 低于当前安全门槛
1.5。它可以证明 fallback residual 有可学习信号，但不能作为 full20 的正式
Adapter checkpoint。

## 1. 根因：support 与 query 的 candidate 条件不一致

实际 query RCPL 流程是：

```text
VLM original logits/features
  -> original PS/AI
  -> baseline_ignore_mask
  -> V3U candidate builder
  -> hard target / partial target
  -> PTv3 student
```

`target_calibrate_rcpl()` 中 candidate mask 的语义不是“所有点的开放词表
候选”，而是“原始 PS/AI 无法给出单标签的 baseline-ignore 点的候选”。
candidate count 受到 `baseline_ignore_mask`、V3U teacher-top2 agreement、
`rcpl_k_max=3` 等条件共同约束。

当前 support fitting 的调用是：

```text
Novel support GT -> hidden Novel = -1
                  -> original PS/AI
                  -> RCPL candidate builder
```

把 GT 设为 `-1` 并不会强制 `baseline_target` 变成 `-1`。如果 VLM PS/AI
仍然给出某个 pseudo label，则：

```text
bg_label_mask = True
baseline_target != -1
baseline_ignore_mask = False
candidate_mask = all False
```

这正是本次 921,600 点全为 candidate count 0 的直接原因。它说明之前的
“support cache 直接复用真实 V3U candidate mask”设计在当前仓库中不成立。

这也解释了为什么 v2 日志曾出现：

```text
records=0 recover=0 preserve=0
```

后续加入 fallback 后，训练 record 数恢复，但 candidate-aware 主路径仍然为
零。fallback 的 holdout 增益是真实的，但它与 query V3U candidate topology
没有形成完整的训练接口。

## 2. 不应采取的修复

以下做法会掩盖问题或破坏 Plan31/v3U 的因果归因：

1. 直接把所有 support `-1` 当作 background negative。
2. 直接修改 query `hard_target`。
3. 放开 `rcpl_k_max` 到 4 或更大，只为了让 candidate added count 增加。
4. 把 PTv3 geometry prediction 当成新的独立 Novel classifier。
5. 继续扩大 Adapter rank、epoch 或 beta，而不先修复 candidate coverage。
6. 看到 holdout +1 pp 就直接启动 full20。

这些操作都不能回答“Adapter 是否真正改善了进入 PS 的 VLM 预测并被
Plan31 student 消费”这个问题。

## 3. 修正后的方法结构

下一版应明确拆成两个上下文：

### 3.1 Support training context：可训练的 proxy candidate

为 support 单独增加一个 audit-only 的 candidate context builder。它复用
原始 VLM logits、VLM features、support prototype、V3U 的 candidate scoring、
teacher agreement 和 `k_max=3`，但把 candidate eligibility 显式设为
`hidden_novel` support mask，而不是复用 query 的
`baseline_ignore_mask`。

它只返回 Adapter 训练所需的：

```text
support proxy candidate_mask
support proxy candidate_weight
support proxy partial_mask
support proxy candidate histogram
```

它不能进入 query target builder，也不能修改 query hard target。报告中必须
把它命名为 `support_proxy_candidate_context`，不能写成真实 query RCPL
candidate。

推荐在 `GFS_VL_RCPL_Trainer` 中抽出纯函数：

```text
build_rcpl_candidate_context(
    ret_dict,
    input_dict,
    eligible_mask,
    support_mode=True,
)
```

原始 query 路径继续传入真实 `baseline_ignore_mask`；support 路径传入
`hidden_novel`。这样两条路径共享候选打分规则，但不混淆 eligibility 语义。

### 3.2 Query fusion context：真实 V3U candidate

进入 NB-Mix query 后仍严格使用原始 RCPL builder：

```text
original VLM PS/AI
  -> real baseline_ignore_mask
  -> real V3U candidate_mask
  -> Adapter posterior only inside existing candidates
```

Adapter 不把 support proxy candidate 直接复制到 query，也不把 PTv3 feature
传入 PS/AI。PS/AI 仍使用原始 VLM point feature 和 VLM support prototype。

## 4. Adapter v3 训练目标

保持 rank=8 和 5,704 参数，使用四项可审计损失：

```text
L = 1.00 L_top2_residual
  + 0.25 L_proxy_candidate_rank
  + 0.10 L_proto_hard_negative
  + 0.05 L_base_safe
```

其中：

### 4.1 `L_top2_residual`

仅在原始 VLM top-2 包含 hidden Novel GT 时使用，用于保证 Adapter 在 support
上有稳定梯度。它仍然是对 original logits 的低秩残差校准，不是独立分类头。

### 4.2 `L_proxy_candidate_rank`

仅在 support proxy candidate set 中包含 GT 且 candidate 数为 2 或 3 时使用：

```text
s_i(c) = original_logit_i(c) + alpha_i * delta_i(c)

L_rank = softplus(
    margin - s_i(y) + max_{c in M_i, c != y} s_i(c)
)
```

candidate count 为 0/1 的点不能伪造 competitor。count=1 只做 coverage
统计，不产生 candidate ranking loss。

### 4.3 Prototype 和 Base-safe 约束

Prototype alignment 使用同一份 few-shot Novel GT 池化得到的 PTv3/VLM
prototype；Base-safe loss 只在可靠 Base GT 上抑制 Novel residual，不把所有
`-1` 当作背景负样本。

## 5. 必须新增的诊断指标

support 和 query 必须分开记录：

```text
support_proxy_candidate_histogram
support_proxy_partial_hidden_points
support_proxy_reachable_partial_points
query_real_candidate_histogram
query_real_partial_points
query_real_reachable_known_novel
adapter_supported_partial_loss_mass
adapter_supported_partial_loss_mass_ratio
posterior_beta_mean
candidate_weight_kl
hard_target_changes
hard_checksum_delta
```

真正的因果带宽定义为：

```text
adapter_supported_partial_loss_mass_ratio
  = sum(partial_loss_weight_after * adapter_gate
        on original query partial points)
    / sum(partial_loss_weight_before
        on original query partial points)
```

`target_merge_ratio` 不能替代这个指标。此前约 `0.01%` 的 merge ratio 已经
证明仅看 candidate add 数量会误判 Adapter 是否进入 student loss。

## 6. 第二个瓶颈：k_max=3 下 candidate topology 被封死

既有 frozen audit 已显示：Adapter proposal 的少量证据点主要需要第 4 个
candidate，`rcpl_k_max=3` 的 safe capacity 为 0，因而 rescue 没有真正添加
候选。这是一个 topology bottleneck，不是 Adapter forward 失败。

修复顺序应是：

### Stage A：先做 weight-only posterior

```text
rescue=False
proposal=False
hard target unchanged
k_max=3
```

只有在真实 query partial-loss mass 达到 10%--30%，且 Base FP、benefit/harm
通过后才进入下一阶段。

### Stage B：capacity-preserving replacement

不增加第 4 类 candidate，而是在以下条件同时满足时替换最低权重 candidate：

```text
point is baseline-ignore or original partial point
proposal is supported by Adapter geometry and VLM top-k
Base-safe gate passes
local neighborhood agreement passes
new candidate posterior > old lowest candidate posterior + margin
candidate count remains <= 3
hard_target remains unchanged
```

第一版只允许替换 baseline-ignore/partial point，不重开可靠 singleton hard
target。每个替换必须记录 old/new class、old/new weight、Base conflict 和
hard checksum。

### Stage C：只在 Stage B audit 通过后做 student full20

这样可以将“Adapter 改善已有 candidate 的权重”和“Adapter 提供缺失 candidate”
两个机制分开归因。

## 7. 模型选择和 full20 准入门槛

support CV 不能只用 micro net recovered。至少使用：

```text
primary: macro Novel post-PS/AI delta
benefit/harm >= 2.0 on holdout
full-support benefit/harm >= 1.5
Base-to-Novel FP delta <= 0
proxy candidate valid samples > 0
query real Adapter-supported loss mass ratio in [0.10, 0.30]
hard checksum delta == 0
```

若 proxy candidate valid 为 0，说明 support builder 仍未修好；若 query real
candidate coverage 或 loss mass 近零，说明 weight-only 不可能产生端到端
增益，应直接进入 capacity-preserving replacement audit，不应增加 rank。

full20 只比较：

```text
C0: matched zero / identity control
C1: Adapter v3 + posterior weight-only
C2: Adapter v3 + capacity-preserving replacement（仅在 C1 通过后）
```

准入结果：

```text
C1 mIoU-N > C0 mIoU-N
C1 HM > C0 HM
mIoU-B drop <= 0.30 pp
hard checksum delta == 0
```

## 8. 代码修改顺序

1. 从 `train.py` 抽出 eligibility 可控的 RCPL candidate context builder。
2. 为 support v3 trainer 改用 `hidden_novel` eligibility，写入 proxy context
   审计字段。
3. 保留当前 fallback top-2 residual，但将其明确标记为 coverage loss。
4. 将 candidate rank、top-2 fallback、prototype hard-negative 分开记录，
   不再让 `recover` 数量混合三类监督。
5. 完成 1--2 epoch support smoke，必须看到 proxy candidate count 2/3 和
   非零 `candidate_recover`。
6. 重新做 8 epoch support CV + 225 record refit。
7. 用真实 NB-Mix 做 frozen query audit，确认 real partial-loss mass。
8. 只有 audit 通过后启动 matched zero 和 Adapter full20。

当前已经完成并可复用的文件：

```text
D:\AI\A800\remote_novel_adapter_psaware_v2_trainer.py
D:\AI\A800\remote_novel_adapter_v3u_weight_fusion_v2_trainer.py
D:\AI\A800\remote_novel_adapter_psaware_v2_config.py
D:\AI\A800\remote_novel_adapter_v3u_weight_fusion_v2_config.py
D:\AI\A800\run_psaware_adapter_v2_20260805.sh
D:\AI\A800\run_v3u_adapter_v2_weightonly_20260805.sh
```

当前正式 v2 fit 输出，仅作为 fallback/接口诊断 checkpoint，不作为论文
最终 Adapter：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/codex_adapter_psaware_v2_k5_regis1_20260805_run1/novel_class_adapter_psaware_v2_last.pth
```

## 9. 当前阶段停止点

本轮不启动 full20。原因是：

```text
support real-V3U candidate context = all empty
candidate-aware training signal     = zero
full-support benefit/harm           = 1.2906 < 1.5
```

直接跑 full20 只能测试一个 fallback top-2 Adapter，不能验证计划中的
“V3U candidate-aware posterior Adapter”。下一轮应先修复 support proxy
candidate context，并用 frozen query audit 确认 Adapter 的 partial-loss
bandwidth；这两个条件满足后再继续学生训练，才能保持论文故事和实验归因一致。
