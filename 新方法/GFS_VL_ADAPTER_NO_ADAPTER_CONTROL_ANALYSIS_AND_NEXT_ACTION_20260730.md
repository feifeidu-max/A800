# GFS-VL Novel-Class Adapter: No-Adapter Control Analysis

日期：2026-07-30

## 结论

no-adapter custom control 在同一 PTv3 student 路径、seed、regis1 split 和物理 GPU 4,5,6,7 上完成了 20 epoch 训练与测试。它不加载 Adapter checkpoint，不构造 Adapter，不调用 residual/candidate transfer，只使用原始 VLM logits 进入原始 PS/AI。

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| 历史 GFS-VL baseline | 67.49 | 31.26 | 38.89 | 42.73 |
| 严格四卡 baseline replay | 66.95 | 30.90 | 38.49 | 42.29 |
| no-adapter custom control | 66.98 | 30.93 | 38.52 | 42.32 |
| candidate-transfer final | 67.24 | 31.79 | 39.25 | 43.17 |
| locked-target counterfactual | 67.22 | 31.36 | 38.91 | 42.77 |

差值（B/N/A/HM）：

- no-adapter 相对严格 replay：+0.03/+0.03/+0.03/+0.03 pp。custom trainer/runtime 不是 candidate Novel 增益的主要解释。
- candidate 相对 no-adapter：+0.26/+0.86/+0.73/+0.85 pp。
- candidate 相对 locked-target：+0.02/+0.43/+0.34/+0.40 pp。
- 历史 baseline 相对 no-adapter：+0.51/+0.33/+0.37/+0.41 pp，说明历史 baseline 与当前四卡协议存在复现偏差。

科研结论：Adapter 已证明是有效的 Novel/HM 原型，但还不能称为无损 Base-preserving GFS-VL 改进。下一步核心是验证 candidate target 与 no-adapter target 是否逐 batch、逐点完全一致，而不是继续增大 rank 或 residual budget。

## 真实数据流

原始流程：

~~~text
Novel-Base Mix
 -> frozen 3D VLM
 -> original seg_scores / seg_preds / all_feats
 -> original PS using VLM point features + VLM support prototypes
 -> original AI on eligible unknown points
 -> PTv3 student target
~~~

Adapter 插入在 raw prediction 和 PS 之间：冻结 PTv3/VLM 点特征 -> rank-8 投影和 few-shot prototype alignment -> geometry-assisted candidate score -> original VLM logits 上的 bounded zero-sum residual -> 原始 VLM-space PS/AI -> PTv3 student。PS/AI 没有搬到 PTv3 空间。

## No-Adapter 实现

trainer：

~~~text
D:/AI/A800/d2_patch/novel_adapter_candidate_transfer_trainer.py
GFS_VL_NovelAdapterNoAdapterFinal_Trainer
~~~

实现约束：

1. _prepare_adapter 不创建 self.adapter，不读 Adapter checkpoint；只提取 VLM Novel support prototype 供原始 PS/AI 使用。
2. target_calibrate 只运行 VLM_3D，检查 seg_scores/all_feats，并对 seg_scores 的有效类别做 raw argmax。
3. 显式调用 GFS_VL_Trainer.target_calibrate_from_vlm_ret；不调用 _candidate_transfer。
4. adapter_delta_logits 记录为全零张量，不参与训练。
5. inherited frozen PTv3 copy 只保持 custom trainer 初始化边界，no-adapter target 流不调用 PTv3 feature 或 Adapter forward。

配置：

~~~text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/configs/scannet200/novel_class_adapter_no_adapter_final_k5_regis1.py
~~~

正式日志证据：

~~~text
train = GFS_VL_NovelAdapterNoAdapterFinal_Trainer
adapter_resume = False
adapter_checkpoint = ''
No-adapter control ready: ... adapter_parameters=0
~~~

## 结果解释

no-adapter 与严格 replay 的四个指标只差 0.03 pp，基本排除了 custom trainer、DataLoader 和 student path 是 candidate Novel 增益的主因。历史 baseline 与当前四卡协议的差异不能归因给 Adapter。

candidate 与 no-adapter 的 +0.86 pp Novel、+0.85 pp HM，以及 candidate 与 locked 的 +0.43 pp Novel、+0.40 pp HM，支持如下机制：VLM top-2 candidate、VLM Novel prototype 和 PTv3 geometry reliability 在 PS 前改变了部分 Novel identity routing。它不是普通分类头，也不是独立 Novel classifier。

locked-target 仍执行 PTv3/Adapter forward、candidate target 生成和 baseline/candidate 双 target 计算，因此不是完全等价的 no-adapter。locked 相对 no-adapter 仍高 +0.43/+0.39/+0.45 pp（N/A/HM），可能来自额外前向的执行顺序/非确定性、support cache 顺序，或 target 只有语义等价但没有逐点等价。candidate 相对 locked 的 paired 差值是当前最可信的因果证据，但仍需 target checksum 闭环。

Adapter 参数量为 5,704，rank 为 8；prototype diagonal cosine 为 0.971292，diagonal-vs-off-diagonal margin 为 0.168798。prototype 对齐在 support 上真实发生，但不能单独推出最终 mIoU 改善。

## Zero-Residual Control 结果

zero-residual control 使用与 candidate-transfer 相同的冻结 PTv3、VLM、D2 Adapter checkpoint、Novel support prototype 提取和 Adapter forward，但将 Adapter residual 丢弃，明确把原始 VLM logits 送入原始 PS/AI。其报告显示：

- Adapter 参数量 5,704，rank=8；
- 6,000 个 calibration steps，累计 2,433,661,043 个点；
- Adapter forward 的非零 delta 覆盖率为 0.9999995；
- `zero_residual=true`，student target 为 `original VLM logits -> original PS -> original AI`。

正式 zero-residual 在 GPU4 存在超过安全阈值的 `[Not Found]` 残留 CUDA context 时，使用物理 GPU5,6,7 三卡完成。因此不能直接把它与四卡 no-adapter 的绝对差值当作严格因果对照。为消除 world-size、batch 划分和训练顺序混杂，又补跑了完全匹配的三卡 no-adapter control：

| 方法 | GPU | batch_size_val/test | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---|---:|---:|---:|---:|---:|
| zero-residual | 5,6,7 | 3 | 67.39 | 30.87 | 38.56 | 42.34 |
| matched no-adapter | 5,6,7 | 3 | 67.77 | 30.71 | 38.51 | 42.27 |
| zero-residual - matched no-adapter | - | - | -0.38 | +0.16 | +0.05 | +0.07 |

这个结果的正确解释不是 Adapter forward 带来了 Novel 增益，而是：在 residual 被置零时，Adapter forward/runtime 本身没有造成明显的 Novel、overall 或 HM 损害；`+0.16 pp` Novel 和 `+0.07 pp` HM 小于当前单次训练的可归因增益，不应宣称为方法收益。相反，candidate-transfer 相对四卡 no-adapter 的 `+0.86 pp` Novel、`+0.85 pp` HM 只在 residual 真正改变进入 PS 前的 target 时出现，支持增益来自 pseudo-label identity routing，而不是加载 Adapter、PTv3 frozen forward 或 prototype cache 的副作用。

zero-residual 还排除了一个容易误判的现象：Adapter forward 产生了非零诊断 delta，但这些 delta 没有被 student target 使用；因此“Adapter 输出非零”不能作为最终性能增益证据，必须同时证明 delta 造成的逐点 target 变化、PS/AI 传播和最终学生收益。

## 产物与验证

formal tag：

~~~text
codex_no_adapter_custom_control_k5_regis1_gpu4567_20260730_run1
CUDA_VISIBLE_DEVICES=4,5,6,7
num_gpus=4, epoch=20, eval_epoch=20
train_rc=0, test_rc=0, monitor_rc=0, done=0
~~~

checkpoint：

~~~text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/codex_no_adapter_custom_control_k5_regis1_gpu4567_20260730_run1/model/regis1_model_last.pth
~~~

日志目录：

~~~text
/duqifei/duqifei/fewshot/logs/no_adapter_custom_control_20260730_formal/
~~~

summary：

~~~text
/duqifei/duqifei/fewshot/logs/no_adapter_custom_control_20260730_formal/summary_codex_no_adapter_custom_control_k5_regis1_gpu4567_20260730_run1.txt
~~~

zero-residual formal checkpoint：

~~~text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/codex_zero_residual_control_k5_regis1_gpu567_20260730_formal_run1/model/regis1_model_last.pth
~~~

zero-residual 日志和报告：

~~~text
/duqifei/duqifei/fewshot/logs/zero_residual_control_20260730_formal/
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/codex_zero_residual_control_k5_regis1_gpu567_20260730_formal_run1/zero_residual_control_report.json
~~~

matched 三卡 no-adapter checkpoint 和日志：

~~~text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/codex_no_adapter_custom_control_k5_regis1_gpu567_20260730_formal_match_run1/model/regis1_model_last.pth
/duqifei/duqifei/fewshot/logs/no_adapter_custom_control_20260730_formal_gpu567_match/
~~~

两次正式任务均为 `train_rc=0, test_rc=0, monitor_rc=0, done=0`；等待器均使用 `--interval 60 --require-seen-gpu-active --require-seen-all-gpu-active --strict-completion`，并在退出前持续确认本实验 tag 的 GPU activity marker。

no-adapter formal 的 rank0 到 rank3 marker 全部存在，对应物理 GPU4 到 GPU7；zero-residual 和 matched no-adapter 则因 GPU4 的残留 context 使用 GPU5,6,7。各任务训练期间所选卡显存和利用率均出现真实负载，结束后 GPU 释放是正常现象。launcher 会记录已有 [Not Found] context 基线，不杀其他用户进程；验证/测试 batch 必须被 world size 整除。

等待命令（参数为 60 秒）：

~~~powershell
python D:\AI\A800\wait_remote_experiment.py --host a800 --tag codex_no_adapter_custom_control_k5_regis1_gpu4567_20260730_run1 --repo /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp --log-dir /duqifei/duqifei/fewshot/logs/no_adapter_custom_control_20260730_formal --gpu-ids 4,5,6,7 --interval 60 --require-seen-gpu-active --require-seen-all-gpu-active --strict-completion
~~~

waiter 运行期间不执行其他命令、不手工轮询、不再次启动 launcher；只有 waiter 退出后才能接管。

## 下一步行动

### P0：target identity 完全等价验证

同一个 input batch 保存 no-adapter baseline_target、candidate raw baseline_target、candidate candidate_target、locked_target。逐点比较：

- no-adapter target == candidate branch baseline target；
- locked target == no-adapter target；
- PS 前、PS 后、AI 后分别比较；
- known Base、known Novel、unknown 分别统计变化。

若 locked 与 no-adapter 不完全一致，先修复控制定义，再解释最终 mIoU。

### P1：provenance-aware pseudo-label 传递

若 target 等价验证确认 Base 风险来自 unknown-region hard target，只试一个软 target 方向：unknown 不作为 Base 负样本；仅对 Adapter 实际改变且高 confidence 的 Novel points 赋低权重；保留原始 VLM Base protection；AI 只改变 Novel identity propagation；记录 Base-to-Novel、Novel-to-Base、unknown-to-Novel 和 coverage。

停止条件：frozen-teacher Novel 增益不足 +0.20 pp、最终 mIoU-N 不足 +0.30 pp，或 mIoU-B 低于 matched baseline 超过 0.10 pp，则将方法定位为 Novel/HM trade-off adapter，不再扩大模型容量。

## 最终科研判断

继续研究值得，但问题应从“Adapter 是否有效”转为“Novel correction 能否以 provenance-aware、Base-safe 的方式传递给 PTv3”。当前证据支持 Novel/HM 原型有效，尚未支持无损 generalized few-shot segmentation 改进。zero-residual 与 matched no-adapter 已基本排除 Adapter forward/runtime side effect；下一优先级是 target checksum 和 provenance audit，而不是更大的 rank、cross-attention 或大规模超参数搜索。只有当 checksum 闭环成立后，才值得继续优化 unknown-region 的软 target 和 Base-safe 传递策略。
