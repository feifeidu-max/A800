# GFS-VL Novel-Class Adapter D2: Exact Provenance Result and Next Experiment

日期：2026-07-30

## 结论先行

当前 D2 Adapter 已完成一次严格四卡正式验证。正式学生实验使用 `reroute-locked` target policy：保留 Adapter 造成的 Novel membership 变化，撤销 unknown-source 区域中的 Novel-to-Novel class reroute。相对于同一四卡、同一 `regis1`、同一 20 epoch 流程的 baseline replay：

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| strict baseline replay | 66.95 | 30.90 | 38.49 | 42.29 |
| no-adapter custom control | 66.98 | 30.93 | 38.52 | 42.32 |
| D2 + reroute-locked student | **67.25** | **31.31** | **38.88** | **42.73** |

D2 相对 strict baseline replay 为 `+0.30/+0.41/+0.39/+0.44 pp`（B/N/A/HM），相对 no-adapter control 为 `+0.27/+0.38/+0.36/+0.41 pp`。因此当前方法已经是一个有实证支持的 Novel/HM correction adapter；它不是普通分类头、独立 Novel classifier 或伪标签蒸馏。

但这还不能表述为“无损 generalized few-shot 改进”：相对于历史 baseline replay 结果 `67.49/31.26/38.89/42.73`，当前 run 的 Base 低 `0.24 pp`，Novel 高 `0.05 pp`，HM 基本持平。后续应继续围绕 provenance-aware、Base-safe 的 target 传递，而不是扩大 Adapter 容量。

## 1. 真实数据流与实现

实际数据流为：

```text
Novel-Base Mix
  -> frozen PTv3 backbone point feature
  -> frozen 3D VLM point feature + original seg_scores
  -> rank-8 D2 Adapter / geometry reliability
  -> bounded zero-sum residual on original VLM logits
  -> original VLM-space PS
  -> original VLM-space AI
  -> label_one_hot merge
  -> PTv3 student loss
```

Adapter 仍保留原始 VLM logits，候选分数只产生有限 residual。PS 和 AI 继续使用原始 VLM `all_feats`、VLM Novel support prototype 和原始 helper；没有把 PS/AI 搬到 PTv3 空间。

实现和验证要点：

- rank 固定为 `8`，共享空间和 D2 edge 分支保持原实现。
- Adapter 参数量为 `5,704`，远小于 PTv3/VLM。
- 冻结 PTv3 和 VLM；正式 target boundary 显式调用 `self.VLM_3D.eval()`。
- correspondence 日志确认 `input=210070, PTv3=210070, VLM=210070, mapping=point_level_all_feats`。
- support prototype alignment：diagonal cosine `0.971292`，diagonal-vs-off-diagonal margin `0.168798`。
- D2 support holdout：affinity AUC `0.933478`，boundary F1 `0.605573`，benefit/harm `2.1818`；Novel accuracy 从 `0.454653` 到 `0.454951`，Base-to-Novel FP rate 从 `0.120868` 降到 `0.120731`。
- provenance audit 已改为直接复用原始 `GFS_VL_Trainer.pseudo_label_selection`，并对每个 branch 用原始 `target_calibrate_from_vlm_ret` 做 exact identity 断言，避免 audit mirror 与正式 target 再次分叉。

## 2. 全量 exact provenance audit

审计覆盖真实 Novel-Base-Mix train loader 的 400 batches、121,698,925 points：

| 来源 | 点数 |
|---|---:|
| known Base | 49,011,416 |
| known Novel | 3,219,269 |
| unknown `-1` | 69,468,240 |

以 baseline branch 和 candidate-transfer branch 对比：

| 阶段 | mismatch 点数 | 占全部点 | 主要含义 |
|---|---:|---:|---|
| raw/pre-PS | 1,328,088 | 1.0913% | Adapter 改变原始 VLM argmax；其中 unknown-source 为 1,156,798 |
| PS 后 | 1,329,644 | 1.0926% | PS 只额外改变很少的类级保留结果 |
| AI 后 | 1,936,835 | 1.5915% | AI prototype propagation 放大了约 607k 个差异 |
| final target | 1,765,172 | 1.4504% | known GT 最后被保留，实际 target 差异全部来自 unknown-source |

伪标签覆盖变化如下。这里的 unknown Novel rate 是“unknown 点最终被赋为 Novel target 的比例”，不是 unknown 区域的准确率：

| 阶段 | baseline | candidate-transfer | 变化 |
|---|---:|---:|---:|
| raw unknown Novel rate | 33.8305% | 33.8305% | 0 |
| PS unknown Novel rate | 33.5971% | 33.6260% | +0.0289 pp |
| AI unknown Novel rate | 47.7374% | 47.7978% | +0.0604 pp |
| AI unknown abstain rate | 52.2626% | 52.2022% | -0.0604 pp |

known Novel 的 raw exact rate从 `34.3818%` 提升到 `34.5280%`（约 `+0.146 pp`）。这说明几何信号确实改善了少量 Novel identity，但其作用规模较小，主要收益不是来自大范围重新分类。

### Membership 与 reroute 分解

1,765,172 个 final target changes 的分解为：

| 类型 | 点数 | 占 candidate target changes |
|---|---:|---:|
| Novel membership change | 222,588 | 12.61% |
| Novel-to-Novel class reroute | 1,542,584 | 87.39% |

这解释了为什么不能直接把所有 Adapter flips 送入学生。正式 run 的 `student_transition_lock_mode=reroute` 锁住 1,542,584 个 reroute，只把 222,588 个 membership changes 传给 student。全量审计中：

- `baseline -> reroute_locked target` 只变化 222,588 点；
- `candidate -> reroute_locked target` 被撤销 1,542,584 点；
- unknown Novel coverage 仍保留 candidate 的 `47.7978%`，因为 membership changes 被保留。

正式 20 epoch 训练审计覆盖 8,000 steps、2,434,187,863 points，记录了 candidate target changes `34,875,951`，其中被 lock 的 candidate-to-student changes 为 `30,338,924`，与 reroute lock 的语义一致。

作为对照，Base-safe branch 会把 unknown Novel rate 从 `47.7374%` 压到 `11.2876%`，并产生约 25.35M unknown Novel abstentions。这种策略过于激进，不应作为当前默认方法。

## 3. 结果归因

### 3.1 不是 custom trainer 或随机运行时差异

strict baseline replay 到 no-adapter custom control 的变化只有 `+0.03/+0.03/+0.03/+0.03 pp`。因此 custom trainer、DataLoader、checkpoint 流程不是 Novel 增益的主要来源。

### 3.2 不是 Adapter forward 的副作用

zero-residual control 使用相同冻结 PTv3、VLM、support prototype 和 Adapter forward，但丢弃 residual，结果为 `67.39/30.87/38.56/42.34`。该 control 使用 GPU 5/6/7，不能作为严格同 world-size 的主因果对照，但它排除了“只要运行 Adapter forward 就能获得 Novel 增益”的解释：真正改变结果的是 residual 进入原始 PS/AI 后形成的 target identity routing。

### 3.3 当前增益集中在少量 unknown membership changes

Adapter 在 pre-PS/PS/AI 阶段的变化看似可达到百万点，但多数是 Novel-to-Novel reroute；正式学生把这些变化锁掉后仍然获得 `+0.41 pp` Novel 和 `+0.44 pp` HM。更可信的解释是：少量 `unknown -> Novel` membership changes 集中发生在 PTv3 已经具备较好几何区分能力的位置，因而给学生提供了高价值的 Novel supervision。

### 3.4 主要风险仍是 AI propagation

candidate 与 baseline 的差异从 pre-PS 的 1.328M 增至 AI 后的 1.937M，说明 AI 会把局部 prototype 差异传播到更多点。当前 reroute lock 只在 final target 上约束 class identity，不能完全消除 AI 的中间传播风险。下一步应该控制 unknown membership 的置信度和传播范围，而不是增加 rank 或 flip budget。

## 4. 下一步实验

当前正式 run 已经完成了第一优先级的 membership-only student 验证。下一步只做一个小而可解释的 follow-up：

### Membership-only confidence-gated target

保持以下内容完全不变：

- 原始 VLM、PTv3、Adapter checkpoint、support seed、Novel-Base-Mix、optimizer 和 20 epoch schedule；
- 原始 PS/AI 及 VLM feature space；
- `-1` 不作为 Base negative；
- known Base/Novel label 不被 Adapter 改写。

只改变 unknown-source target policy：

1. 保留 `baseline=-1 -> candidate=Novel` 的 membership changes。
2. 继续撤销所有 Novel-to-Novel reroutes。
3. 在 membership changes 中只保留同时满足 frozen audit 的高可靠条件：geometry reliability、candidate semantic margin、top-1 uncertainty 和 Adapter residual sign 一致。
4. 对剩余 membership target 使用 hard/soft 两个固定分支中的一个进行 paired audit；不要做大规模超参数搜索。
5. 只有 frozen audit 显示 Novel coverage 增加且 Base-source unknown Novel FP 不明显上升时，才运行 20 epoch student。

建议的验收门槛：相对 strict baseline replay，Novel 至少 `+0.30 pp`、HM 至少 `+0.20 pp`，同时 Base 不低于 `-0.10 pp`。若 confidence-gated 版本不能超过当前 `31.31/42.73`，就把方法定性为有效但存在 Novel/HM trade-off 的 correction adapter，不再扩大模型。

## 5. 复现命令与 GPU 阻塞协议

正式 run 使用：

```text
CUDA_VISIBLE_DEVICES=4,5,6,7
--num-gpus 4
TAG=codex_student_reroute_locked_final_k5_regis1_gpu4567_20260730_run2
```

启动后必须先确认 start marker、tagged process 和四卡本任务显存/利用率均存在，然后在 Codex 前台只执行：

```powershell
python D:\AI\A800\wait_remote_experiment.py `
  --host a800 `
  --tag codex_student_reroute_locked_final_k5_regis1_gpu4567_20260730_run2 `
  --repo /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp `
  --log-dir /duqifei/duqifei/fewshot/logs/student_reroute_locked_final_20260730_run2 `
  --gpu-ids 4,5,6,7 `
  --interval 60 `
  --require-seen-gpu-active `
  --require-seen-all-gpu-active `
  --strict-completion
```

本次正式 run 的 waiter 证据为：四个 rank marker 全部出现，训练/测试 `train_rc=0 test_rc=0`，checkpoint 和 final test log 均存在。GPU 5 的已有上下文只记录 warning，没有终止任何他人进程；launcher 允许共享显卡，waiter 只将本任务 tag 的 process tree 和 marker 作为本实验负载证据。

## 6. 结果与日志路径

- Adapter checkpoint：`/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/codex_adapter_d2_fullfit_k5_regis1_gpu4_20260728_run3/novel_class_adapter_d2_last.pth`
- PTv3 final checkpoint：`/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/codex_student_reroute_locked_final_k5_regis1_gpu4567_20260730_run2/model/regis1_model_last.pth`
- Adapter final test：`/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/codex_student_reroute_locked_final_k5_regis1_gpu4567_20260730_run2/final_test/test.log`
- Student counterfactual audit：`/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/codex_student_reroute_locked_final_k5_regis1_gpu4567_20260730_run2/student_counterfactual_training_audit.json`
- Full exact provenance audit：`/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/codex_student_exact_provenance_audit_k5_regis1_gpu4567_20260730_run3/student_pseudo_label_provenance_audit.json`
- Formal summary：`/duqifei/duqifei/fewshot/logs/student_reroute_locked_final_20260730_run2/summary_codex_student_reroute_locked_final_k5_regis1_gpu4567_20260730_run2.txt`
- Exact audit summary：`/duqifei/duqifei/fewshot/logs/student_exact_provenance_audit_20260730_run3/summary_codex_student_exact_provenance_audit_k5_regis1_gpu4567_20260730_run3.txt`
- Main code: `D:/AI/A800/d2_patch/novel_adapter_candidate_transfer_trainer.py`
- Formal launcher: `D:/AI/A800/d2_patch/run_adapter_student_reroute_locked_final_20260730.sh`

## 最终科研判断

D2 Adapter 值得继续研究，但研究问题已经从“Adapter 是否有效”转为“如何让少量可靠 Novel membership evidence 以 provenance-aware、Base-safe 的方式传给 PTv3”。当前最有价值的事实不是 5,704 个参数本身，而是：prototype alignment 有效、no-adapter control 排除了 runtime 假增益、full audit 揭示了 87.39% 的变化是危险的 reroute、而锁掉 reroute 后仍保留了可重复的 Novel/HM 增益。后续优先做 confidence-gated membership target，不做更大的 Adapter 或大规模超参数搜索。
