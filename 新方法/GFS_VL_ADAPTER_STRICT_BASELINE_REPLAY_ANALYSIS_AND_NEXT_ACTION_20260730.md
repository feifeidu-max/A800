# GFS-VL Novel-Class Adapter: Strict Baseline Replay Analysis

日期：2026-07-30

## 结论先行

本次严格 baseline replay 改变了对 Base 下降的判断：历史 GFS-VL baseline 的 `67.49/31.26/38.89/42.73` 在当前四卡协议下没有被原始 GFS-VL trainer 复现。使用相同 seed、相同 route32 原始 config、PTv3 base checkpoint，并固定物理 GPU 4、5、6、7 后，20 epoch replay 得到：

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| 历史 GFS-VL baseline（旧 route32 test） | 67.49 | 31.26 | 38.89 | 42.73 |
| 严格 baseline replay（当前四卡协议） | 66.95 | 30.90 | 38.49 | 42.29 |
| candidate-transfer final | 67.24 | 31.79 | 39.25 | 43.17 |
| selective AI protection final | 67.23 | 31.83 | 39.28 | 43.21 |
| locked-target counterfactual final | 67.22 | 31.36 | 38.91 | 42.77 |

历史 baseline 到严格 replay 的差异为：

```text
mIoU-B  -0.54 pp
mIoU-N  -0.36 pp
mIoU-A  -0.40 pp
HM      -0.44 pp
```

因此，不能再把 candidate-transfer 相对历史 baseline 的 `mIoU-B -0.25 pp` 或 selective 版本的 `-0.26 pp` 简单写成 Adapter 导致的 Base 损失。当前更可靠的结论是：

1. Adapter 的 Novel/HM 增益是真实的，但应先相对当前四卡 matched baseline 报告。
2. candidate-transfer 相对严格 replay 的差异为 `+0.29/+0.89/+0.76/+0.88 pp`（B/N/A/HM）。
3. 更严格的 paired control 是 locked-target counterfactual：它把 Adapter 的 candidate target changes 完全恢复为 baseline target。candidate-transfer 相对该 control 仍为 `+0.02/+0.43/+0.34/+0.40 pp`，说明 Novel/HM 增益主要来自 Adapter 改变的 Novel target routing，而不是历史 baseline 的随机数值。
4. candidate-transfer 与 locked-target control 的 Base 几乎相同（67.24 vs 67.22），说明当前证据不支持“Adapter target changes 是历史 Base 下降的主要原因”。
5. 当前方法值得继续研究 Novel/HM 方向，但尚未证明是 Base-preserving 的 generalized few-shot segmentation 改进。下一步必须先固定 matched baseline，再研究伪标签软化和 unknown-region 传播控制。

## 实验口径

### 历史 baseline

历史锁定结果来自原始 route32 GFS-VL：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
scannet200_k5_baseline_original_regis1_route32_k5_gfsvl_baseline_full5_gpu45_20260602_run1_bs12/test.log
```

其 `config.py` 记录：

```text
seed = 60926123
epoch = 20
eval_epoch = 20
batch_size = 12
batch_size_val = 1
batch_size_test = 1
num_worker = 15
regis_train_list = ['regis1']
```

该历史 test.log 的最终行是：

```text
Val result: mIoU/Base/Novel/HM = 0.3889/0.6749/0.3126/0.4273
```

同一目录的 train.log 还记录过 `0.3891/0.6760/0.3125/0.4274`，这是训练阶段 evaluator 输出，不应与最终 test.log 混用。

### 严格 replay

本次 replay 使用历史 route32 的原始 config，并只覆盖了与 Adapter final 一致的运行设置：

```text
seed = 60926123
CUDA_VISIBLE_DEVICES = 4,5,6,7
--num-gpus 4
batch_size = 12
batch_size_val = 4
batch_size_test = 4
num_worker = 4
epoch = 20
eval_epoch = 20
weight = ''
resume = False
```

该设置使 baseline replay 与 candidate-transfer final 的四卡训练/测试协议一致。正式 replay 的最终 test 输出为：

```text
Val result: mIoU/Base/Novel/HM/mAcc/allAcc
0.3849/0.6695/0.3090/0.4229/0.5360/0.8071
```

这不是一个失败任务：训练、测试和 monitor 均返回 0，4 张卡均有本次任务的新 marker，差异是可复现协议变化或训练方差的结果。

## 结果解释

### 1. 为什么四卡 replay 会整体下降

最先需要排除的是协议差异，而不是 Adapter。

历史 route32 记录使用旧的 GPU/进程配置，目录名包含 `gpu45`，并且 config 使用 `batch_size_val=1`、`batch_size_test=1`、`num_worker=15`。当前严格 replay 使用四卡、每卡 batch=12 的分布式训练，以及 batch=4 的评估和 worker=4。即使 seed 相同，下面因素也会改变优化轨迹：

- world size 从历史设置变为 4，数据 sampler 的切分和每步梯度聚合顺序改变；
- 每个 rank 的随机增强和 DataLoader worker 数量改变；
- 总有效 batch、梯度同步频率和未缩放的 Adam 学习率之间出现新的组合；
- eval batch 从 1 变为 4，虽然通常不是主要来源，但会改变推理执行路径和显存调度；
- 原始 GFS-VL trainer 与 Adapter custom trainer 的伪标签缓存、VLM forward、随机状态消耗不同。

四个指标同时下降，尤其是 Base、Novel、HM 同向下降，更符合“训练协议或 pipeline variance”而不是单独的 Novel target 误标。若是 Adapter 直接造成 Base-to-Novel 污染，通常不会自然解释 replay 本身在四项指标上的同步下降。

### 2. Adapter 的 Novel 增益是否仍然成立

成立，但应使用 paired control 解释。

student provenance audit 覆盖 `121,698,925` 个点：

```text
baseline -> candidate target changes       2,736,888
全部来自 unknown source 且涉及 Novel target
unknown Novel class reroutes               2,173,776
unknown Novel membership changes             563,112
unknown non-Novel changes kept                      0
```

`unknown_novel_locked` control 把所有 unknown-source 且涉及 Novel 的 candidate target changes 恢复为 baseline target。审计统计中：

```text
baseline -> unknown_novel_locked changes = 0
locked target 与 baseline target 完全相同
```

最终学生结果：

```text
candidate-transfer      67.24 / 31.79 / 39.25 / 43.17
locked-target control   67.22 / 31.36 / 38.91 / 42.77
差值                    +0.02 / +0.43 / +0.34 / +0.40
```

这给出一个比“candidate-transfer 高于历史 baseline”更强的因果证据：在 Adapter custom trainer、相同四卡、相同 seed 和相同学生流程内，去掉 candidate target changes 后，Novel/HM 的主要增益消失；保留 candidate routing 后，Novel/HM 恢复。也就是说，Adapter 的有效作用不是参数量本身，而是它在进入 PS/AI 前改变了部分 Novel identity routing。

### 3. Base 下降的真正边界

当前证据把 Base 下降拆成两部分：

```text
历史 baseline                 67.49 B
严格原始 trainer 四卡 replay   66.95 B
locked-target custom control   67.22 B
candidate-transfer             67.24 B
```

candidate-transfer 与 locked-target control 的 Base 只差 `+0.02 pp`，但二者都与历史 baseline 存在约 `-0.25 pp` 的差异；同时，纯原始 trainer replay 甚至比历史 baseline 低 `-0.54 pp`。因此目前不能把 `-0.25 pp` 归因于 Adapter target changes。更合理的层级判断是：

1. 历史 baseline 与当前四卡协议存在可见的复现偏差。
2. custom trainer 的 baseline-target control 与纯原始 trainer replay 仍有约 `+0.27 pp` Base 差异，说明 trainer/pseudo-label/cache/runtime 路径也影响学生结果。
3. Adapter target changes 对 Novel/HM 有贡献，但在现有 paired control 中没有造成额外可见的 Base 损失。
4. 若要宣称 Base-preserving，仍需一个“同一 custom trainer、关闭 Adapter、使用原始 VLM target、完全相同学生路径”的 no-adapter control；现有 locked-target control 已接近这个目的，但由于 Adapter/VLM 前处理仍被保留，不能把它描述成纯原始 baseline 的等价替代。

### 4. 为什么不能用 frozen-teacher 指标替代 final student 结论

Adapter 的 frozen-teacher 阶段曾有小幅 Novel 改善，prototype diagonal cosine 为 `0.971292`，Adapter 参数量为 `5,704`，rank 为 `8`。这些结果证明：

- PTv3 和 VLM 点特征确实建立了可用的共享空间联系；
- few-shot Novel prototype 对齐不是伪标签编号对齐；
- residual 分支没有替代 original VLM logits。

但 frozen-teacher 的点级变化只有很小比例，经过 PS、AI 和 PTv3 交叉熵训练后会被重新分布。最终 Base/Novel 的差异是“target identity + AI propagation + student optimization”的合成结果，不能由 diagonal cosine 或 pre-PS Novel IoU 单独推出。

## 方法实现状态

Adapter 的研究实现仍遵守原始目标：

```text
Base-pretrained PTv3
  -> Novel-Base Mix
  -> frozen VLM point feature + original logits
  -> rank-8 PTv3/VLM projection and prototype alignment
  -> bounded residual correction of Novel logits
  -> original PS
  -> original AI
  -> PTv3 student
```

具体边界如下：

- Adapter 插入在 original VLM prediction 进入 PS 之前；
- PS/AI 继续使用原始 VLM feature、support prototype 和原始逻辑；
- PTv3 只提供逐点几何特征和 reliability，不被当成独立 Novel 分类头；
- residual 保留 `original_vlm_logits + alpha * adapter_delta_logits` 形式，并使用低秩 rank=8 分支；
- few-shot Novel GT 分别池化为 PTv3 prototype 与 VLM prototype，再进入共享空间对齐；
- original VLM logits 仍保留，Adapter 不是 LoRA-only 微调，也不是普通分类头或传统伪标签蒸馏；
- Adapter 参数量为 `5,704`；
- prototype diagonal cosine 为 `0.9712923169`，off-diagonal margin 为 `0.1687984020`。

## 运行器和 GPU 证据链修复

本次 replay 还发现了一个不能忽略的服务器运行细节：`nvidia-smi` 返回的是宿主机 PID，而 SSH shell 位于不同 PID namespace，导致所有 compute app 都显示 `[Not Found]`。因此不能用 `nvidia-smi` PID 与 SSH 内 `ps` PID 直接匹配。

已增加：

```text
D:/AI/A800/d2_patch/codex_gpu_activity_monitor.py
D:/AI/A800/d2_patch/run_baseline_replay_20260730.sh
```

monitor 的证据逻辑是：

1. launcher 启动前记录 GPU 4、5、6、7 的显存基线；
2. 只在带唯一 tag 的 `tools/train.py` 或 `tools/test.py` 进程存在时认领任务负载；
3. 当前显存相对基线增加超过阈值，或利用率超过阈值时，为对应物理卡写新 marker；
4. GPU5 的旧 `[Not Found]` 约 5.5 GB 上下文被包含在基线，不会被误认为本实验活动；
5. 任务结束前必须出现四张新 marker，`wait_remote_experiment.py` 才允许严格完成。

正式 replay 期间实际观察到：

```text
GPU4: 约 7.9-14.6 GB，利用率多次高于 50%
GPU5: 约 13.7-20.7 GB，利用率多次高于 50%
GPU6: 约 8.0-14.6 GB，利用率多次高于 50%
GPU7: 约 7.2-13.5 GB，利用率多次高于 50%
```

因此“任务完成后 GPU 为空载”是正常资源释放；真正的运行证据是在任务期间由 waiter 看到的四卡负载和新 marker，而不是完成后的瞬时 `nvidia-smi`。

## 产物路径

### 严格 baseline replay

```text
checkpoint:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
codex_baseline_replay_k5_regis1_gpu4567_20260730_run1/model/regis1_model_last.pth

test log:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
codex_baseline_replay_k5_regis1_gpu4567_20260730_run1/final_test/test.log

summary:
/duqifei/duqifei/fewshot/logs/baseline_replay_20260730/
summary_codex_baseline_replay_k5_regis1_gpu4567_20260730_run1.txt

train output:
/duqifei/duqifei/fewshot/logs/baseline_replay_20260730/
codex_baseline_replay_k5_regis1_gpu4567_20260730_run1.train.out

test output:
/duqifei/duqifei/fewshot/logs/baseline_replay_20260730/
codex_baseline_replay_k5_regis1_gpu4567_20260730_run1.test.out
```

状态为 `train_rc=0`、`test_rc=0`、`monitor_rc=0`、`done=0`。四个正式 marker 为同一 tag 的 `rank0` 到 `rank3` 文件。

### Adapter final

```text
candidate-transfer checkpoint:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
codex_candidate_transfer_final_k5_regis1_gpu4567_20260729_run1/model/regis1_model_last.pth

candidate-transfer log directory:
/duqifei/duqifei/fewshot/logs/adapter_candidate_transfer_final_20260729/

selective final checkpoint:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
codex_selective_ai_changed_only_final_k5_regis1_gpu4567_20260729_run1/model/regis1_model_last.pth

selective log directory:
/duqifei/duqifei/fewshot/logs/adapter_selective_ai_protection_final_20260729/

locked-target counterfactual checkpoint:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
codex_student_counterfactual_final_k5_regis1_gpu4567_20260730_run1/model/regis1_model_last.pth

locked-target log directory:
/duqifei/duqifei/fewshot/logs/adapter_student_counterfactual_final_20260730/
```

## 下一步行动

### P0: 固定当前 matched baseline

后续 Adapter 结果同时报告两种参照：

- 历史论文/仓库 baseline：67.49/31.26/38.89/42.73；
- 当前四卡 matched baseline：66.95/30.90/38.49/42.29。

新方法的主比较必须使用第二行。否则会把 world size、DataLoader 和 eval batch 差异包装成方法增益或损失。

### P1: 完成同一 custom trainer 的 no-adapter control

现有 locked-target control 已经把 target 变化恢复为 baseline，但还保留 Adapter/VLM 前处理。下一次只增加一个控制分支：

```text
同一 custom trainer
同一四卡、seed、数据和学生路径
不加载 Adapter checkpoint
不执行 Adapter residual
直接使用 original VLM logits -> 原始 PS -> 原始 AI
```

这个 control 用于回答“custom trainer 与纯原始 trainer 的剩余差异”，而不是再做 rank、temperature 或 residual sweep。只有完成这一步，才可以把 Base 差异拆成 runtime/trainer effect 与 Adapter effect。

### P2: 优先修改监督传播，而不是扩大 Adapter

如果继续追求 Base-preserving，应保持 Adapter 的 candidate identity 信号，但降低硬 target 对学生的破坏：

1. 对 Adapter 实际改变且属于 unknown source 的点使用 confidence-weighted soft target，而不是直接替换成高权重 hard Novel label；
2. 对原始 VLM 高置信 Base anchor 保留 Base 保护，但不把所有 `-1` 视为 Base 负样本；
3. 对 AI 传播只限制类别 identity 的扩散，不删除全部 unknown Novel coverage；
4. 记录 coverage、unknown-to-Novel 比例和每类 Base/Novel confusion，避免用大量 abstention 换取表面 Base 恢复；
5. frozen-teacher 阶段先通过收益/伤害门槛，再运行 20 epoch student。

建议停止继续扩大 rank、beta、flip budget 或引入 cross-attention。当前瓶颈是 pseudo-label distribution transfer，不是 Adapter 容量。

## 最终科研判断

Adapter 作为 Novel-class vision-language adapter 是有效的研究原型：它使用真实 PTv3/VLM 特征和 few-shot prototype 对齐，rank=8、5,704 参数的残差分支能在固定 custom student pipeline 中带来约 `+0.43 pp` Novel 和 `+0.40 pp` HM，并且不依赖重新训练 VLM。

但现阶段不能声称它已经实现 Base-preserving GFS-VL 改进。历史 baseline 与当前四卡 replay 的复现偏差已经达到 `0.36-0.54 pp`，足以掩盖或夸大小幅 Base 变化。研究上最值得继续的方向不是扩大模型，而是把 Adapter 产生的少量 Novel correction 以软监督、局部一致性和 provenance-aware AI 传播的方式送入 PTv3，随后在 matched baseline 下重新判断 Base/NoveI trade-off。

