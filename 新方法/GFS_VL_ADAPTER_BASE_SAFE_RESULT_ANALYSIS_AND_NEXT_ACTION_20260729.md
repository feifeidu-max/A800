# GFS-VL Novel-Class Adapter Base-safe Audit 结果分析与下一步行动

日期：2026-07-29

仓库：`/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp`

本文件记录 Base-safe candidate-transfer 的最终冻结教师审计，并给出是否继续运行最终 PTv3 学生训练的决定。它不把一次未通过放行门槛的审计包装成成功结果。

## 1. 当前决定

**不启动 Base-safe 20-epoch final PTv3。**

原因不是 GPU 或任务失败，而是方法级证据没有达到预注册门槛：

- frozen-teacher pre-PS Novel 增益只有 `+0.1203 pp`，要求为 `>= +0.30 pp`。
- post-PS Novel 增益为 `+0.2483 pp`，要求为 `>= +0.25 pp`。
- post-AI Novel 增益为 `+0.1969 pp`，要求为 `>= +0.20 pp`。
- final Base-safe 学生尚未运行，因而没有理由假设 Base 会恢复。

直接运行 final 只会把一个冻结教师阶段已经明显收缩的信号传播到学生，不能替代缺失的 Base harm 机制证据。

## 2. 实验身份与完整性

本次有效审计 tag：

`codex_candidate_transfer_base_safe_audit_full_k5_regis1_gpu4567_20260729_run2`

远端结果：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/codex_candidate_transfer_base_safe_audit_full_k5_regis1_gpu4567_20260729_run2/adapter_candidate_transfer_audit.json
```

日志与状态：

```text
/duqifei/duqifei/fewshot/logs/adapter_candidate_transfer_base_safe_20260729/
  summary_codex_candidate_transfer_base_safe_audit_full_k5_regis1_gpu4567_20260729_run2.txt
  done_codex_candidate_transfer_base_safe_audit_full_k5_regis1_gpu4567_20260729_run2.status
  gpu_activity_codex_candidate_transfer_base_safe_audit_full_k5_regis1_gpu4567_20260729_run2_rank{0..3}.status
```

运行证据：

- `world_size=4`，312 scenes，四个 rank 各 78 scenes。
- 四个 rank 都完成了真实 VLM CUDA forward，marker 映射到物理 GPU `4,5,6,7`。
- train/audit status 为 `0`，报告正常生成，无 OOM。
- 本实验进程和四卡 marker 在任务结束后正常收尾；GPU 上若仍有其他用户负载，不计入本实验，也不会被终止。

## 3. 方法和插入位置

数据流仍然是原始 GFS-VL 数据流：

```text
Base-pretrained PTv3
  -> Novel-Base Mix
  -> frozen VLM original logits + VLM point feature
  -> candidate-transfer residual
  -> 原始 PS
  -> 原始 AI
  -> pseudo-label
  -> PTv3 student
```

Candidate-transfer 使用 VLM top-2 runner-up 提供候选类 identity。PTv3 不生成独立 Novel 分类结果，只提供局部几何 reliability。VLM Novel support prototype 提供 semantic gate。最终残差满足：

```text
adapted_logits = original_logits + delta
delta[raw_novel] -= beta
delta[candidate_novel] += beta
```

因此每个点的 logit 总和保持不变，原始 VLM logits 保留，PS/AI 仍使用原始 VLM feature、prototype 和逻辑。

Base-safe 版本增加两条规则：

1. 初始冻结 PTv3 Base head 的最大类别置信度达到 `0.90` 时，阻止 Novel-to-Novel candidate transfer。
2. AI 后若输入区域是 unknown、输出是 Novel 且 Base anchor 高置信，则将该伪标签恢复为 `-1`。`-1` 只表示 abstention，不作为负样本。

Adapter 仍为 rank=8、5,704 个参数；Base-safe 规则没有增加可训练分类头。

## 4. 冻结教师结果

| Variant | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Raw VLM | 47.4425 | 23.8542 | 28.8202 | 31.7463 |
| Base-safe candidate-transfer | 47.4425 | 23.9285 | 28.8788 | 31.8120 |
| Base-safe - Raw | 0.0000 | **+0.0743** | **+0.0586** | **+0.0657** |

作为参照，同一候选传递但不加 Base-safe veto 的 semantic audit 为：

| Variant | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Candidate-transfer v3 | 47.4425 | 24.3389 | 29.2028 | 32.1727 |
| Base-safe - candidate-transfer v3 | 0.0000 | **-0.4104** | **-0.3240** | **-0.3607** |

这说明当前 Base-safe 规则不是简单地消除 Base error，而是首先删除了大量原本可以产生 Novel 改善的 transfer。

## 5. PS/AI 阶段留存

以下 stage 指标在 Novel GT eligibility mask 上统计。它们可以比较 PS/AI 的相对传播，但不能单独测量 unknown 区域的 Base safety。

| 阶段 | Raw Novel IoU | Base-safe Novel IoU | 增益 |
|---|---:|---:|---:|
| pre-PS | 31.6234 | 31.7437 | +0.1203 pp |
| post-PS | 31.4559 | 31.7042 | +0.2483 pp |
| post-AI | 38.3970 | 38.5939 | +0.1969 pp |

AI 没有完全抹掉增益，但增益已经处于放行线以下。更重要的是，unknown abstention 不会显著改变这张表，因为这张表只用已知 Novel GT 点计算。不能用这张表声称 Base-safe 已经保护了最终学生。

## 6. Gate 和 abstention 诊断

| 统计量 | 数值 | 含义 |
|---|---:|---|
| 全部点 | 34,219,919 | 312-scene 全量审计点 |
| Base anchor 点 | 30,126,310 | 88.04% 的点被初始 PTv3 Base head 判为高置信 Base |
| 无 Base veto 的候选 gate | 613,136 | 规则应用前的候选 transfer 数 |
| 被 Base anchor 拦截的候选 gate | 430,127 | 拦截率 70.15% |
| 通过 Base-safe 的候选 gate | 183,009 | 全点比例 0.5348% |
| selected flip | 83,529 | 全点比例 0.2441% |
| wrong-to-right | 13,584 | raw prediction 被改正确的点 |
| right-to-wrong | 14,547 | raw prediction 被改错的点 |
| transition net | -963 | 点级净正确数为负 |
| unknown Novel target before abstention | 2,191,815 | AI 后位于 unknown 区域的 Novel 伪标签 |
| abstained unknown Novel target | 1,627,382 | 74.23% 被恢复为 `-1` |

关键观察：

1. `88.04%` 的 anchor 覆盖率不能等价为 `88.04%` 的候选保护率。真正作用在候选 gate 上的是 `70.15%` 的拦截率。
2. 剩余 candidate transfer 的 transition net 为 `-963`，所以当前版本不是只损失 coverage，而是剩余 transfer 本身也没有形成可靠的点级净收益。
3. `1,627,382` 个 unknown Novel 伪标签被 abstain，但冻结教师 Novel GT 表不会衡量这些点。它们的价值只能在完整 pseudo-label 到 student 的 Base confusion audit 或 final student 实验中判断。
4. Base-safe audit 的 mIoU-B 不变是预期现象：candidate-transfer 只允许 Novel-to-Novel transfer，初始 Base 预测没有改变。它不能证明学生训练后 Base 边界不会下降。

## 7. 负控制与因果边界

| Variant | mIoU-N | 相对 Raw |
|---|---:|---:|
| Base-safe candidate-transfer | 23.9285 | +0.0743 pp |
| PTv3 shuffle | 23.8660 | +0.0118 pp |
| coordinate shuffle | 23.8658 | +0.0116 pp |

主效应高于两个 shuffle control，但 control 仍为小幅正值。因此可以说 PTv3 geometry reliability 对主效应有贡献，不能说全部 Novel 增益都由 PTv3 几何因果产生。当前也只有一个 `5-shot/regis1/seed`，不能给出稳定性置信区间。

## 8. 与已有 final PTv3 的关系

已有不加 Base-safe 的 candidate-transfer final：

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| 已有 GFS-VL baseline | 67.49 | 31.26 | 38.89 | 42.73 |
| Candidate-transfer final | 67.24 | 31.79 | 39.25 | 43.17 |
| Adapter - baseline | **-0.25** | **+0.53** | **+0.36** | **+0.44** |

这个结果证明 candidate-transfer 的 Novel/HM 方向可以传递到 PTv3 student，但也证明 teacher 阶段 Base 不变不等于 student 阶段 Base 不变。Base-safe final 尚未运行，也不应从本次冻结教师审计外推其结果。

## 9. 根因判断

当前最可能的本质问题不是 rank=8 太小，也不是 GPU 或训练失败，而是安全约束的作用位置和粒度不匹配：

- Base anchor 是点级初始 Base head confidence，覆盖范围很大，但没有 boundary-aware 或 region-consistency 约束。
- 它在 candidate identity 已由 VLM top-2 提供之后，直接删除了 70.15% 的候选 transfer，损失了本来由 VLM semantic gate 支持的 Novel correction。
- 它对 unknown AI 输出做 abstention，能减少错误 Novel supervision 的风险，但当前 audit 没有将 unknown pseudo-label 的来源和后续 Base confusion 完整连接起来。
- 因此该规则同时削弱了 Novel signal，又没有在冻结教师指标中展示可测的 Base benefit。它是一个安全启发式，不是已经验证的 Base-preserving mechanism。

不能据此调大 `beta`、rank 或 flip budget。那会重新放大已经被 Base-safe 规则压低的错误 transfer，无法解决 student-stage Base harm。

## 10. 下一步行动

### P0：停止当前 Base-safe final

不运行：

```text
run_adapter_candidate_transfer_base_safe_final_20260729.sh
```

当前 audit 未达到 pre-PS、post-PS、post-AI 放行线，继续训练 final 的信息增益低于成本。

### P1：补齐 student-stage Base harm 证据

下一次只增加审计统计，不先扩大模型容量。对同一批 NB-Mix 和相同 support/checkpoint 保存逐点来源：

- raw VLM、adapted logits、PS、AI、最终 target 的预测变化；
- Base GT 的 `right->wrong`、`Base->Novel`、`Base->unknown`；
- unknown 区域的 `unknown->Novel`、`unknown->-1`；
- AI 新填充点的来源、VLM confidence、Base anchor confidence、空间邻域一致性；
- 按 scene、Base class、Novel class 和 boundary distance 分层。

目标是回答：final Base `-0.25 pp` 到底来自 candidate transfer、AI fill，还是 student 对 unknown 区域的参数扩散。没有这一步，任何 Base-safe threshold 都只是猜测。

### P2：只允许一个选择性安全修正

如果 P1 证明 Base harm 主要发生在 unknown propagation，下一版只测试一个固定的 selective rule：

- 保留 VLM top-2 candidate identity、VLM semantic gate 和 zero-sum residual；
- Base anchor 只有在局部邻域也支持 Base、且 VLM candidate semantic margin 较弱时才触发 veto/abstention；
- 不把所有高置信 Base anchor 点都视为需要 abstain 的点；
- `-1` 始终不作为负样本；
- 不做大规模 threshold sweep，只使用一个预先写入配置的设置。

该版本必须先通过冻结教师审计：pre-PS `>= +0.30 pp`、post-PS `>= +0.25 pp`、post-AI `>= +0.20 pp`、Base 不下降、transition benefit/harm `>= 1.20`。否则停止该方向，不运行 final。

### P3：只有通过 audit 才运行 final

若且仅若 P2 通过，才使用原始 GFS-VL student loop 做 20 epochs，并要求：

```text
final mIoU-N >= baseline + 0.30 pp
final HM     >= baseline + 0.20 pp
final mIoU-B >= baseline - 0.10 pp
```

否则将方法定位为有 Novel/Base trade-off 的 adapter，而不是 generalized few-shot segmentation 的无损改进。

## 11. GPU 和等待器修正

本轮已经完成的可靠性修正：

- 默认 SSH 别名为 `a800`；
- 默认 GPU 为物理 `4,5,6,7`；
- 默认轮询间隔为 `60` 秒；
- 带 tag 时，GPU PID 只按该实验进程树归属，其他用户负载不计入本实验证据；
- 每个 rank 完成真实 VLM CUDA forward 后写入 `gpu_activity_<tag>_rank*.status`；
- 完成状态出现但匹配进程仍存在时，等待器继续等待到进程退出；
- 缺少任意一张 GPU 的历史活动证据时，严格模式返回非零；
- 不终止其他用户进程，不使用 GPU 0-3。

后续长任务必须使用：

```powershell
python D:\AI\A800\wait_remote_experiment.py `
  --host a800 `
  --tag <tag> `
  --repo /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp `
  --log-dir /duqifei/duqifei/fewshot/logs/<log-group> `
  --gpu-ids 4,5,6,7 `
  --interval 60 `
  --require-seen-gpu-active `
  --require-seen-all-gpu-active `
  --startup-grace-seconds 300 `
  --gpu-activity-grace-seconds 300 `
  --strict-completion `
  --quiet
```

启动远端 launcher 后立即执行等待器。等待器退出前不执行其他命令。任务结束后 GPU 空闲是正常现象，最终成功必须同时满足 done、summary、checkpoint/report 和四卡 marker 证据。

## 12. 科研结论

candidate-transfer 的核心方向仍有研究价值：VLM 提供候选类 identity，VLM prototype 提供语义门控，PTv3 提供几何 reliability，低秩 zero-sum residual 控制改动幅度。这一组合已经在一次完整 final run 中提高 Novel 和 HM。

但当前 Base-safe 修正没有通过冻结教师放行线，也没有证明能修复 student-stage Base harm。下一步应从 pseudo-label provenance 和 AI/unknown propagation 入手，而不是继续增加 Adapter 自由度。若一个固定的选择性安全规则仍不能同时保留至少 `+0.30 pp` Novel 并将 final Base 损失压到 `0.10 pp` 以内，应停止把该方法作为无损 GFS-VL 改进继续扩展。
