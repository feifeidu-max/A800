# GFS-VL：V3U 与 Novel-Class Adapter 下一步瓶颈优化路线

日期：2026-08-05  
对象：ScanNet200、k=5、regis1、Plan31/v3U + Novel-Class Vision-Language Adapter  
目标：在不破坏 V3U hard supervision、原始 VLM-space PS/AI 和 Base 性能的前提下，把已经观察到的 Adapter 局部纠错能力转化为可归因的 mIoU-N/HM 增益。

## 1. 决策摘要

当前 Adapter 不是“没有学到东西”，而是“学到的东西没有以足够正确、足够大的梯度质量进入 student”。下一轮不应增加 rank、训练 epoch 或放宽 unrestricted rescue；应优先修复以下传递链：

```text
5-shot Novel GT
  -> PTv3/VLM shared-space learning
  -> 与真实 V3U candidate 对齐的 PS-aware ranking
  -> Adapter posterior 在既有 partial candidate 内重加权
  -> 可测量的 Adapter-supported partial-loss mass
  -> student PTv3
```

主路线固定为：

1. 用 scene/class-balanced 交叉验证选择 Adapter epoch，再使用全部 225 个 support record 重训；
2. 将 PS-aware 目标从“只纠正 VLM top-2 第二类”升级为“在真实 V3U candidate set 内排序 GT”；
3. 第一阶段只做 candidate 内 class-specific weight fusion，关闭 rescue/proposal，hard target 永远不变；
4. 只有 weight-only 路径通过 frozen audit 后，才测试保持 `k_max=3` 的 bounded candidate replacement；
5. full20 只比较 matched zero control 与完整 Adapter v2，并使用 paired seed。

## 2. 当前事实与因果判断

### 2.1 端到端结果仍等价于 V3U

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| V3U strict reference | 67.68 | 33.09 | 40.37 | 44.45 |
| V3U + Adapter preserve-first | 67.67 | 33.10 | 40.38 | 44.46 |
| matched zero control | 67.67 | 33.10 | 40.38 | 44.46 |

相对 strict V3U，Adapter 的变化为 `-0.01/+0.01/+0.01/+0.01` pp；但 matched zero control 得到相同结果。因此，当前可归因的 Adapter 端到端增益约为 `0.00 pp`，不能声称优于 V3U。

### 2.2 Adapter 局部纠错能力真实存在

PS-aware support holdout：

| 指标 | 原始 PS/AI | Adapter PS/AI | 变化 |
|---|---:|---:|---:|
| hidden-Novel accuracy | 0.680818 | 0.691879 | +1.1061 pp |
| recovered | - | 1,368 | - |
| harmed | - | 465 | - |
| net recovered | - | 903 | - |
| benefit/harm | - | 2.9419 | - |

全部 225 个 support record 上，accuracy 为 `0.658814 -> 0.665648`，增益仍为 `+0.6834 pp`，benefit/harm 为 `1.9667`。这说明 holdout 信号不是完全随机，但泛化强度明显低于最佳 holdout。

### 2.3 有效信号在融合端被大幅压缩

- 最后 batch 的 pre-PS flip ratio 约为 `1.7%`；
- Adapter target merge ratio 约为 `0.01%`；
- 最后 batch 的 `target_added_count=148`；
- hard target changed count 为 `0`；
- hard checksum delta 为 `0`。

因此，Adapter 已改变 logits，但绝大部分变化没有成为 student 的有效监督。当前瓶颈不是 5,704 个参数不够，而是 Adapter-supported supervision 的覆盖率、类别正确性和梯度质量不足。

## 3. 当前六个关键瓶颈

### 3.1 matched control 已否定“当前版本有可测端到端提升”

Adapter 与 matched zero control 的最终指标相同。下一轮必须把 zero control 与 Adapter 放在完全相同的 trainer、RNG、side-forward、checkpoint 和 resolved config 中做 paired 比较，不能再将不同训练入口的 `+0.01 pp` 当作 Adapter 收益。

### 3.2 现有 PS-aware checkpoint 没有使用全部 5-shot support 拟合

当前 225 个 support record 被划分为 180 个 fit 和 45 个 holdout。最佳 checkpoint 在 180 个 record 上训练，并未在选定 epoch 后用全部 225 个 record 重训。对于 45 个 Novel 类、每类 5-shot 的设置，这相当于最终 Adapter 没有使用完整 5-shot 监督。

解决方法：使用 class-stratified cross-validation 选择 epoch 和固定门槛，然后从同一初始化重新在全部 225 个 record 上训练选定 epoch 数。holdout 只用于模型选择，最终拟合重新使用全部合法 few-shot support。

### 3.3 训练目标和融合 candidate 不一致

当前 recover 条件要求：

```text
GT 是 hidden Novel
GT == VLM top-2 的第二类 candidate
GT != raw top-1
baseline PS/AI 错误
```

但正式融合的 class authority 来自 V3U candidate mask。训练时只学习 VLM top-2 pair gap，融合时却在 V3U candidate 中寻找证据，造成 objective-interface mismatch。

解决方法：在 support record 上缓存经过同一 target builder 得到的 `v3u_candidate_mask`、`candidate_weight`、`partial_point_mask`，直接训练 Adapter 在该 candidate set 内提高 GT 的相对概率。

### 3.4 candidate reachability 形成硬上限

当前 hidden Novel 中只有约 `31.06%` 满足现有 candidate 可达条件。约 69% 的错误点无论 Adapter 表征多好，都不能通过当前 weight-only top-2 逻辑被纠正。

第一阶段先提高可达点的利用率；只有该阶段通过审计后，第二阶段才允许 bounded replacement。禁止直接增加第 4 个 candidate 或 unrestricted append。

### 3.5 类别不平衡与 hard negative 分离不足

不同 Novel 类的 support point 数从不足 1,000 到超过 60,000。当前按点计算 recover/preserve 和以 micro net-recovered 选 checkpoint，会让大物体/高频类主导训练与模型选择。

此外，最终 PS-aware checkpoint 在 hardest-negative 口径下仍有难类混淆：diagonal cosine `0.7788`、off-diagonal-max mean `0.8221`、strict margin `-0.0433`。该口径与此前 mean off-diagonal margin 不同，不能直接比较，但足以说明 hardest Novel pair 尚未被可靠分离。

解决方法：class-balanced loss、macro selection metric 和 symmetric hard-negative prototype loss。

### 3.6 resolved config 与 wrapper 存在漂移风险

本地 preserve-top2 wrapper 明确设置 `rescue=False`，而已完成的最新 preserve full20 resolved config 中 `adapter_fusion_rescue_enable=True`。虽然 hard target 未变化，但这会混淆“weight-only”与“candidate merge”的因果归因。

下一版本必须保存并校验：

- resolved config；
- trainer/config/wrapper SHA256；
- Adapter、Base PTv3、student 初始化 checkpoint SHA256；
- support seed、student seed；
- rescue/proposal/merge 的最终布尔值；
- hard-target checksum；
- RNG save/restore audit。

## 4. 不可破坏的不变量

以下规则在所有优化阶段保持不变：

1. Base-pretrained frozen PTv3 只提供逐点几何特征；
2. 3D VLM 冻结，保留 original logits 和原始 VLM point features；
3. Adapter 仍插在原始 VLM prediction 与 PS 之间；
4. 原始 PS/AI 继续使用原始 VLM features 和原始 VLM support prototype；
5. PTv3/VLM prototype 继续来自同一份合法 few-shot Novel GT；
6. Adapter 主体保持 rank=8、双分支低秩投影和 bounded residual；
7. hard target authority 属于 Plan31/v3U，hard checksum 必须完全不变；
8. `-1` 不得默认作为背景负样本；
9. 只可使用可靠 Base GT 或高置信 Base head 抑制 Base-to-Novel FP；
10. 不使用大型 cross-attention，不重新训练独立 Novel classifier；
11. 不使用 routelock；
12. 训练监督只能来自合法 k-shot support GT，NB-Mix 中保留的 `origin_segment` 只用于 frozen audit，不参与 Adapter 参数更新。

## 5. Adapter v2：训练目标改造

### 5.1 数据拆分与最终重训

当前 k=5、45 个 Novel 类，共 225 个 support record。建议使用 5-fold class-stratified split：每折每类保留 1 个 shot，剩余 4 个 shot 拟合。

流程：

```text
同一 D2/zero-init checkpoint
  -> 5-fold support CV
  -> 选择固定 best_epoch、gate 和 loss 配置
  -> 重新加载同一初始化
  -> 使用全部 225 个 support record 训练 best_epoch
  -> 导出唯一 Adapter v2 checkpoint
```

禁止从每个 fold 挑选不同超参数后再取最好结果。当前目标是一个预注册配置，不做大规模搜索。

### 5.2 缓存真实 V3U candidate context

每个 support point 至少缓存：

```text
coord / offset / scene_name
full support GT
frozen PTv3 feature
frozen VLM point feature
original VLM logits
original PS target
original AI target
V3U candidate mask
V3U candidate weight
V3U partial-point mask
reliable Base mask
```

PTv3、VLM、PS/AI 和 V3U candidate builder 全部冻结。缓存阶段继续执行点数、坐标和 index correspondence invariant。

### 5.3 Candidate-aware recover loss

对于 GT 类 `y` 已位于 V3U candidate set `M_i` 的 Novel 点，计算：

```text
s_i(c) = original_vlm_logit_i(c) + alpha_i * adapter_delta_i(c)

L_rank(i) = softplus(
    margin - s_i(y) + max_{c in M_i, c != y} s_i(c)
)
```

该损失直接优化 Adapter 在真实 downstream candidate 中的类别排序，不再只优化 raw top-1 与 VLM second candidate 的 pair gap。

### 5.4 Preserve、Base-safe 与 residual budget

保留四类约束：

```text
L_recover: baseline PS/AI 或 candidate ranking 错误且 GT 可达
L_preserve: baseline 已正确，不允许 Adapter 轻易翻转
L_base: 可靠 Base 点不允许 Novel residual 增大
L_budget: residual、gate 和投影偏移保持小幅
```

推荐的首个固定目标为：

```text
L = 1.00 * L_recover
  + 0.25 * L_preserve
  + 0.10 * L_proto_hardneg
  + 0.05 * L_base
  + 0.02 * L_budget
```

这些权重只作为第一版预注册配置。只允许在 smoke 出现数值不稳定或某一项完全无梯度时做一次有依据的修正，不进行网格搜索。

### 5.5 Symmetric hard-negative prototype loss

对每个 Novel 类 `c`：

```text
L_pt_to_vlm(c) = relu(
    m - cos(P_pt[c], P_vlm[c])
      + max_{j != c} cos(P_pt[c], P_vlm[j])
)

L_vlm_to_pt(c) = relu(
    m - cos(P_vlm[c], P_pt[c])
      + max_{j != c} cos(P_vlm[c], P_pt[j])
)

L_proto_hardneg = mean_c(
    L_pt_to_vlm(c) + L_vlm_to_pt(c)
)
```

按类平均，而不是按 point count 平均。该项解决 hardest-negative margin 为负的问题，同时保留跨模态 prototype alignment 的论文主线。

### 5.6 模型选择指标

当前以 micro `net_recovered` 最大化会偏向高频类。v2 checkpoint 选择应使用：

```text
primary_score = macro_class_delta_post_ps_ai

约束：
micro net_recovered > 0
benefit/harm >= 2.0
Base-to-Novel FP delta <= 0
hardest-negative prototype margin > 0
至少 80% 有可达点的 Novel 类不下降
```

如没有 checkpoint 同时满足约束，回退到初始化 Adapter，不得因最终 mIoU 期待而放宽审计门槛。

### 5.7 参数量

主版本不增加网络层，仍为 5,704 个可训练参数。只有在 class-balanced v2 已通过 audit、但不同类别的 residual calibration 明显失配时，才考虑加入每类 `alpha_c` 和 `temperature_c`：45 类共增加 90 个标量，总参数约 5,794。该扩展必须单独报告，不能与 5,704 参数版本混写。

## 6. Fusion v2：把局部收益转化为 student 梯度

### 6.1 第一阶段只做 weight-only

固定：

```text
adapter_fusion_rescue_enable = False
adapter_fusion_proposal_enable = False
rcpl_k_max = 3
hard target unchanged
candidate mask unchanged
```

Adapter 只能修改 V3U 已有 partial candidate 的类别分布和受控 point weight。

### 6.2 Candidate-restricted posterior fusion

对 V3U candidate set `M_i`：

```text
q_i(c) = softmax(s_i(c) / T), c in M_i

w_new_i(c) = (1 - beta_i) * w_v3u_i(c)
             + beta_i * q_i(c)
```

其中 `beta_i` 来自 Adapter reliability gate，并限制在较小范围内。第一版建议 `beta_i <= 0.20`。candidate mask、candidate 数量和 hard target 均不改变。

与现有固定 `+0.10` candidate increment 相比，这一方式保留类别间相对信息，并让 Adapter 对真实 candidate identity 产生连续、可审计的影响。

### 6.3 Reliability gate

gate 只使用部署时可得信息：

```text
Adapter candidate margin
original VLM margin/uncertainty
PTv3-VLM prototype agreement
edge reliability/activity
V3U candidate membership
reliable Base-safe mask
```

不得使用 query GT。gate 门槛从 support CV 固定，进入 NB-Mix 后不再按测试表现调整。

### 6.4 保持总 partial-loss 质量可控

不能只提高少数点的 `partial_loss_weight` 而不记录真实梯度占比。每个 batch 新增：

```text
adapter_supported_point_count
adapter_supported_partial_point_ratio
adapter_supported_candidate_kl
adapter_supported_partial_weight_mass
adapter_supported_partial_loss_mass
adapter_supported_loss_to_hard_loss_ratio
adapter_supported_class_histogram
adapter_supported_base_conflict_count
```

关键指标定义：

```text
adapter_supported_partial_loss_mass
= sum(partial_loss_weight * adapter_gate)
 / sum(partial_loss_weight on all partial points)
```

当前 raw merge ratio 约 `0.01%` 不能代表梯度贡献。下一轮应以 Adapter 占整个 V3U partial-loss mass 的比例作为真正的 causal bandwidth 指标。

Frozen audit 的首个目标区间：Adapter-supported loss mass 占现有 partial loss 的 `10%--30%`，同时 benefit/harm 和 Base FP 通过门槛。低于该范围很难影响最终模型；高于该范围则存在压过 V3U 的风险。

## 7. 第二阶段：bounded candidate replacement

只有 weight-only v2 已满足以下条件才允许进入本阶段：

- support CV 的 post-PS/AI macro gain 为正；
- frozen NB-Mix known-Novel benefit/harm `>= 2.0`；
- known Base-to-Novel FP 不增加；
- weight-only short student 结果优于 matched zero；
- hard checksum delta 始终为 0。

对于 GT 不可见的 query 点，部署时不能使用 GT。允许的 candidate replacement 规则为：

```text
仅处理原始 partial point 或 baseline-ignore point
不重开原始 singleton
候选总数始终 <= 3
Adapter proposal 必须得到 VLM top-k 与 PTv3 geometry 双重支持
Base-safe gate 必须通过
局部邻域一致性必须通过
替换最低权重 candidate，而不是增加第 4 类
hard target 永远不变
```

replacement 必须与 weight-only 分开做 frozen audit。只有 proposed candidate 在可评估 Novel 区域的 precision 显著高于被替换 candidate，且 Base FP 不增加，才能进入 full20。

## 8. 实验阶梯与准入门槛

### Stage 0：协议和 identity 审计

目标：排除 trainer、RNG、prototype 和 config 漂移。

必须通过：

- residual=0 时 logits、candidate、hard target 与 zero control 一致；
- hard target changed count 为 0；
- hard checksum delta 为 0；
- auxiliary PTv3 forward 前后 Python/NumPy/CPU/CUDA RNG 完全恢复；
- Adapter prototype 与 parent PS/AI prototype 变量和 checkpoint 字段分离；
- resolved config 中 rescue/proposal 与 wrapper 一致。

### Stage 1：support CV 与全 support refit

只训练 Adapter，不训练 student。

准入门槛：

| 指标 | 门槛 |
|---|---:|
| 5-fold macro post-PS/AI delta | 每折方向为正，均值 >= +0.50 pp |
| micro benefit/harm | >= 2.0 |
| Base-to-Novel FP delta | <= 0 |
| hardest-negative prototype margin | > 0 |
| 可达 Novel 类非下降比例 | >= 80% |

通过后，用全部 225 support record 从同一初始化重训固定 epoch。

### Stage 2：frozen NB-Mix audit

不训练 student。运行 exact original/adapted raw -> PS -> AI -> V3U candidate/weight 链，并保留 `origin_segment` 仅用于审计。

必须报告：

- raw、Adapter、PS、AI 的 Novel exact/membership precision 与 recall；
- Base-to-Novel FP；
- per-class recover/harm；
- GT-in-candidate reachability；
- candidate-weight KL；
- Adapter-supported partial-loss mass；
- hard checksum；
- known/unknown 分开统计，unknown 绝不作为负样本。

准入门槛：known Novel benefit/harm `>= 1.5`、Base FP 不增加、hard checksum delta 为 0、Adapter-supported loss mass 位于预注册安全区间。

### Stage 3：2-batch 与 2-epoch paired smoke

只比较：

```text
C0: matched zero control
C1: Adapter v2 weight-only
```

两者使用相同 student checkpoint、seed、data order、trainer 和 resolved config。smoke 只用于验证 loss/gradient 传递，不用短期 mIoU 选择超参数。

必须观察到：

- Adapter-supported candidate weights 非零；
- Adapter-supported partial loss 非零；
- candidate mask 与 hard target 未变化；
- loss finite，无显存泄漏；
- C0/C1 的差异只来自 Adapter posterior。

### Stage 4：regis1 full20 paired run

Stage 0--3 全部通过后，运行 matched zero 与 Adapter v2 各一次 full20。禁止在看到其中一个结果后修改另一个配置。

进入多 seed 的门槛：

```text
Adapter v2 > matched zero on mIoU-N
Adapter v2 > matched zero on HM
mIoU-B drop <= 0.30 pp
hard checksum delta = 0
```

### Stage 5：三个 paired seed

论文级成功标准：

```text
mean Delta mIoU-N >= +0.50 pp
mean Delta HM     >= +0.30 pp
mean Delta mIoU-B >= -0.30 pp
三个 paired seed 的 mIoU-N/HM 方向一致
```

如果只得到 `+0.01 pp` 量级或与 zero control 重合，结论仍应是“Adapter 接口成立但未证明有效提升”。

## 9. 最小实验矩阵

为避免大规模搜索，正式 full20 只保留：

| ID | Adapter training | Fusion | full20 用途 |
|---|---|---|---|
| C0 | zero/matched | identity weight path | 必需因果对照 |
| C1 | PS-aware v2，全 support refit | candidate posterior weight-only | 主方法 |
| C2 | 同 C1 | bounded replacement | 仅在 C1 通过后 |

旧版 Adapter、D2 boundary-safe、cosupport 和 rescue 结果只作为历史机制证据，不再重复 full20。

## 10. 代码修改建议

为保留当前可复现版本，新增 v2 文件，不原地覆盖已验证实现。

### 10.1 Adapter fitting

新增：

```text
pointcept/engines/novel_adapter_psaware_v2_trainer.py
configs/scannet200/novel_adapter_psaware_v2_k5_regis1.py
tools/run_novel_adapter_psaware_v2_20260805.sh
```

基于本地：

```text
D:\AI\A800\remote_novel_adapter_psaware_trainer.py
D:\AI\A800\remote_novel_adapter_psaware_config.py
```

主要修改：

1. 缓存 V3U candidate mask/weight/partial mask；
2. 实现 class-balanced 5-fold CV；
3. 实现全 225 support refit；
4. 将 pair-gap recover 改为 candidate-aware ranking；
5. 加入 symmetric hard-negative prototype loss；
6. 加入 reliable Base-safe loss；
7. selection 从 micro net count 改为 macro gain + 硬约束；
8. checkpoint 写入 CV、full-refit、classwise 和 provenance 报告。

### 10.2 Fusion

新增：

```text
pointcept/engines/novel_adapter_v3u_weight_fusion_v2_trainer.py
configs/scannet200/novel_adapter_v3u_weight_fusion_v2_k5_regis1.py
tools/run_novel_adapter_v3u_weight_fusion_v2_20260805.sh
```

基于本地：

```text
D:\AI\A800\remote_novel_adapter_v3u_fusion_trainer.py
D:\AI\A800\remote_novel_adapter_v3u_fusion_config.py
D:\AI\A800\run_psaware_v3u_preserve_top2_20260804.sh
```

主要修改：

1. 将固定 candidate increment 改为 candidate-restricted posterior interpolation；
2. 第一阶段强制 `rescue=False`、`proposal=False`；
3. 增加 Adapter-supported partial-loss mass 和 classwise 日志；
4. 保存 hard/candidate checksum before/after；
5. 增加 paired-zero identity mode；
6. bounded replacement 作为独立开关，默认关闭。

## 11. 失败诊断矩阵

| 观察现象 | 本质原因 | 下一步 |
|---|---|---|
| support CV 不提升 | Adapter objective/feature alignment 无效 | 修 hard-negative 与 class balance，不跑 student |
| CV 提升、full-support 明显下降 | fold overfit 或未使用全部 shot | 全 support refit，检查 classwise loss |
| frozen audit 提升、loss mass 近零 | fusion gate/weight 传递失败 | 修 posterior injection 和 loss attribution |
| loss mass 足够但 final 不提升 | partial-label loss 与有效 evidence 不匹配 | 检查 per-class harm、student gradient 与权重上限 |
| weight-only 提升但受 reachability 限制 | candidate set 缺失正确类 | 进入 bounded replacement |
| replacement 提升 Novel 但 Base 下降 | Base-safe gate 不足 | 收紧 Base gate，禁止扩大 `k_max` |
| Adapter 与 zero 仍重合 | 方法当前无可测端到端价值 | 停止堆开关，保留机制结果并调整论文主张 |

## 12. GPU 与等待协议

所有任务只能使用物理 GPU4-7。启动前先读取 `nvidia-smi`，只选择实际空闲 GPU，不触碰 GPU0-3 或其他用户进程。

启动后必须先确认：

```text
start_<tag>.status 存在
远端训练 PID 存在
train log 已进入数据/模型初始化
gpu_activity_<tag>_rank*.status 存在
实际 GPU 有 utilization 或显存增长
```

确认任务真实挂起后，Codex 前台只执行：

```powershell
python D:\AI\A800\wait_remote_experiment.py --host a800 --tag <tag> --repo /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp --log-dir /duqifei/duqifei/fewshot/logs/<tag> --gpu-ids <实际分配的4-7子集> --interval 60 --require-seen-gpu-active --strict-completion --quiet
```

waiter 退出前不执行其它远端命令。只有真正使用多个 GPU worker 时，才对实际 GPU 列表启用 `--require-seen-all-gpu-active`。

## 13. 推荐 tag 与结果目录

```text
Adapter v2 support CV/refit:
codex_adapter_psaware_v2_k5_regis1_20260805_run1

Frozen audit:
codex_adapter_psaware_v2_frozen_audit_20260805_run1

Matched zero full20:
codex_v3u_adapter_v2_matched_zero_full20_20260805_run1

Adapter v2 weight-only full20:
codex_v3u_adapter_v2_weightonly_full20_20260805_run1
```

统一路径：

```text
repo:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp

experiment:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/<tag>/

logs:
/duqifei/duqifei/fewshot/logs/<tag>/
```

## 14. 预期收益与停止条件

最可能产生收益的不是更大的 Adapter，而是以下三项组合：

```text
全部 5-shot support 重训
+ V3U-candidate-aware PS objective
+ candidate 内 posterior partial weighting
```

它们分别解决监督利用不足、训练/融合目标错配和 causal bandwidth 太低三个直接瓶颈。

停止条件：如果 Adapter v2 已通过 support/frozen audit，Adapter-supported partial-loss mass 也达到安全区间，但三个 paired seed 仍与 matched zero 重合，则当前 PTv3-VLM Adapter 对最终 student 的边际信息不足。此时不应继续提高 rank、放宽 rescue 或修改 hard target；应把 Adapter 定位为可审计的辅助校准接口，而不是性能主贡献。

## 15. 立即执行顺序

1. 冻结当前 preserve-first、PS-aware 和 zero-control checkpoint 及 SHA256；
2. 新建 PS-aware v2 trainer/config，不覆盖当前文件；
3. 实现 V3U candidate context 缓存与 class-balanced 5-fold CV；
4. 实现 full-support refit；
5. 实现 hard-negative prototype 与 candidate-aware ranking loss；
6. 完成 support-only smoke 和 CV report；
7. 新建 weight-fusion v2，实现 posterior interpolation 与 loss-mass 日志；
8. 运行 frozen NB-Mix audit；
9. 只有 audit 达标后运行 paired smoke；
10. 只有 paired smoke 传递链完整后启动 C0/C1 full20。

当前优先级最高的是步骤 2--6，而不是立即启动新的 full20。
