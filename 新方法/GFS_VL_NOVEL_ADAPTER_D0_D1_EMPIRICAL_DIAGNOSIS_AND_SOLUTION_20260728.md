# GFS-VL Novel-Class Adapter：D0/D1 实证诊断与下一步解决方案

日期：2026-07-28  
数据协议：ScanNet200 repository protocol，12 Base + 45 Novel，K=5，regis1，seed=60926123  
GPU 约束：全部新增实验仅使用物理 GPU 4，未使用 GPU 0-3  
关联预分析：`D:\AI\A800\GFS_VL_ADAPTER_V2_FAILURE_ANALYSIS_AND_RECOVERY_PLAN_20260728.md`

## 1. 结论先行

已有 Adapter v2 的最终 PTv3 下降是真实的：相对锁定 baseline，`mIoU-N` 从 `31.26` 降到 `27.85`，`HM` 从 `42.73` 降到 `39.28`。D0 证明其根因不是 PTv3/VLM 点索引错位，而是 Adapter 在没有 Base anchors、没有残差硬边界的条件下大范围重写 VLM 决策。它翻转了 25.02% 的验证点，造成约 390 万个 `right -> wrong`，仅纠正约 81 万点。

本轮实现的 D1/v2.1 成功解决了“灾难性过度干预”：

- 残差改为逐类 prototype-tied 的共享 rank-8 scorer，不再允许自由的 45 类到 45 类 remapping；
- 原始 Novel logits 不再作为 residual head 输入，切断 teacher-logit shortcut；
- effective residual 固定为 `0.35 * tanh(delta)`；
- 每场景翻转预算 7.5%，硬上限 10%；
- NB-Mix 中可靠 Base GT 和 pasted Novel GT 进入监督；
- `-1` 区域仅做 teacher KL，不作为 hard negative；
- 用 VLM uncertainty 和逐类 reliability 控制干预；
- 原 PS、AI 及其 VLM feature/prototype 空间完全不变。

D1 的 312-scene 独立审计不再退化，但增益极小：`mIoU-N +0.0103 pp`、`HM +0.0091 pp`，AI 后 Novel IoU 仅 `+0.0028 pp`。更重要的是，PTv3 shuffle 或 PTv3 scene-mean 替换没有消除增益，反而略好；VLM feature shuffle 才使输出回到 raw VLM。当前微增益主要来自 VLM support semantic branch，不是 PTv3 几何知识。

因此结论是：

> 当前“PTv3 Novel prototype -> Novel class residual logits”路线尚未建立有效的跨模型几何因果贡献，不应启动最终 20-epoch PTv3，也不应通过增大 epsilon、rank 或学习率放大微小表面增益。

最值得继续的方向是：**VLM 决定类别，PTv3 只约束空间 affinity、连通性和边界。**

## 2. 对真实 GFS-VL 数据流的确认

仓库中的生产数据流与论文动机一致：

```text
Base-pretrained PTv3
  -> Novel-Base Mix
  -> frozen 3D VLM: all_feats + original seg_scores
  -> raw mask
  -> PS (VLM feature + VLM support prototype)
  -> AI (VLM feature + scene/support prototype)
  -> calibrated discrete pseudo-label
  -> PTv3 student fine-tuning
```

Adapter 的合法插入点是 frozen VLM 产生 `all_feats/seg_scores` 之后、PS 之前。PS/AI 不能迁移到 PTv3 空间，因为它们原本校准的是 VLM 语言对齐特征中的 mask/prototype 一致性。

D0 对 312 个场景确认：

- input、PTv3 feature、VLM feature 的点数在 312/312 场景一致；
- 对输入做 permutation，再恢复逆 permutation 后，PTv3 cosine mean = `1.0`；
- VLM cosine mean = `1.0`，VLM argmax agreement = `1.0`；
- 因而“大规模索引错位”不是 v2 退化主因。

限制仍需如实保留：仓库当前没有显式 `v2p_map` 可供所有场景做坐标级 identity reconstruction；现有 permutation equivariance 已排除主导性错位，但不是形式化坐标映射证明。

## 3. 已有最终 PTv3 结果

这张表是最终 PTv3 测试结果，不与后文的 frozen-VLM pseudo-label 指标混用。

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| 锁定 GFS-VL baseline | 67.49 | 31.26 | 38.89 | 42.73 |
| route32 baseline 日志复核 | 67.60 | 31.25 | 38.91 | 42.74 |
| GFS-VL + Adapter v2 final PTv3 | 66.65 | 27.85 | 36.02 | 39.28 |

Adapter v2 checkpoint 与最终 PTv3：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
  codex_novel_adapter_v2_k5_regis1_gpu4_20260724/
    novel_class_adapter_v2_last.pth
    model/regis1_model_last.pth
    train.log
```

锁定 baseline 日志：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
  scannet200_k5_baseline_original_regis1_route32_k5_gfsvl_baseline_full5_gpu45_20260602_run1_bs12/train.log
```

## 4. D0：v2 为什么失败

完整 D0 在 27,639,086 个有 GT 点上得到：

| frozen-VLM 阶段 | mIoU-A | mIoU-B | mIoU-N | HM | Base->Novel FP |
|---|---:|---:|---:|---:|---:|
| Raw VLM | 28.852 | 47.479 | 23.885 | 31.782 | 11.182% |
| Adapter v2 | 25.289 | 32.891 | 23.262 | 27.251 | 33.375% |

转移统计：

```text
flip fraction               = 0.250213
wrong -> right              =   809,981
right -> wrong              = 3,903,377
wrong -> different wrong    = 2,202,293
net correct-point change    = -3,093,396
benefit / harm              = 0.207508
```

NB-Mix 10 batch 更直接地暴露部署域问题：

```text
all-point flip                              = 33.80%
Base->Novel FP: raw -> v2                    = 13.13% -> 41.65%
unknown region predicted Novel: raw -> v2   = 35.36% -> 62.46%
known anchors benefit / harm                = 0.0471
```

v2 的核心失败机制按证据强度排序：

1. support cache 只有 Novel GT，没有相反方向的 Base anchors；目标只能单向推高 Novel 自由度。
2. `rank=8` 限制矩阵秩，不限制输出范数。raw delta 从约 `0.004` 增长到 `10.5`，低秩不是 trust region。
3. residual head 直接读取原始 45 维 Novel logits，可学习 teacher confusion remapping，绕开跨模态对齐。
4. 原 gate 在 PTv3/VLM agreement 高时打开，更像共识强化器，不是条件纠错器。
5. `semantic_loss` 仅依赖 frozen raw VLM feature/prototype，对 Adapter 梯度为零。
6. support 训练内 Novel accuracy/coverage 漏掉 Base->Novel FP 和 class-volume expansion，导致错误 early stop。
7. PS 是 mask-level all-or-none selection，不能清除已通过 mask 内部的点级 FP；AI 还可能传播被污染 seed。

分支干预进一步证明 v2 的 class residual 没有真正绑定 VLM prototype：prototype label roll 只改变约 0.80% 输出，geometry-score branch 清零只改变约 1.17%，而 original decision state 清零改变 17.75%。

D0 报告：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
  codex_adapter_d0_full_k5_regis1_gpu4_20260728_run1/
    adapter_d0_causal_audit.json
```

## 5. D1/v2.1 的具体实现

### 5.1 跨模型低秩投影

对冻结特征做两条 rank-8 投影：

```text
z_p = normalize(U_p D_p f_ptv3)
z_v = normalize(U_v D_v f_vlm)
p_v,k = normalize(U_v D_v prototype_vlm,k)

geometry_score_k   = z_p dot p_v,k
vlm_shared_score_k = z_v dot p_v,k
semantic_score_k   = normalize(f_vlm) dot normalize(prototype_vlm,k)
```

support prototype 仍由同一份 Novel GT 分别池化 PTv3/VLM 点特征。NB-Mix pasted Novel anchors 可训练 scorer，但不进入 support prototype 统计。

### 5.2 Prototype-tied residual

每个 Novel 类只读取与自身 prototype 对应的五个标量证据：

```text
[geometry,
 vlm_shared,
 raw_semantic,
 geometry - vlm_shared,
 geometry - raw_semantic]
```

同一个共享 `5 -> 8 -> 1` factorized scorer 应用于所有 45 类。它不能把 class i 的分数自由映射到 class j，且不读取原始 45 维 logits 向量。

```text
raw_delta_k = W_up(1 x 8) W_down(8 x 5) evidence_k
centered_k  = raw_delta_k - mean_k(raw_delta)
bounded_k   = 0.35 * tanh(centered_k)
effective_k = vlm_uncertainty * class_reliability_k * bounded_k

adapted_novel_logits_k = original_novel_logits_k + effective_k
```

只有 candidate argmax 真正改变且进入每场景 top-priority 7.5% budget 的点保留 candidate logits；其余点逐元素恢复 original logits。硬上限为 10%。

### 5.3 监督与风险控制

support loader 的 Base 区域实际全部是 `-1`，不能提供 Base GT。D1 因而从真实 NB-Mix 流额外缓存：

- 110 个可靠 Base records；
- 169 个 pasted Novel records；
- 10 个 unknown teacher records。

加上原始 support 后共 578 records：Base 110、Novel 394、teacher 74。

loss 包括：

```text
balanced Base CE
+ balanced Novel CE
+ Base/Novel decision margin
+ PTv3-VLM prototype alignment
+ projected PTv3 geometry match
+ projected VLM support match
+ teacher KL on -1 and raw-correct anchors
+ do-no-harm margin preservation
+ effective-delta L2
```

`-1` 从未进入 hard CE。原 v2 的 frozen semantic CE 已删除，替换为有梯度的 projected VLM match。

### 5.4 参数量

真实维度下参数量为 5,680：

| 分支 | 参数量 |
|---|---:|
| PTv3 rank-8 projection (`64 -> 8 -> 64`) | 1,024 |
| VLM rank-8 projection (`512 -> 8 -> 64`) | 4,608 |
| shared prototype-tied scorer (`5 -> 8 -> 1`) | 48 |
| 合计 | 5,680 |

45 维 `class_reliability` 是非训练 buffer，不计入参数量。PTv3 和 3D VLM 全部冻结。

### 5.5 主要代码

```text
pointcept/models/novel_class_adapter_d1.py
pointcept/engines/novel_adapter_d1_trainer.py
pointcept/engines/novel_adapter_d1_audit_trainer.py
configs/scannet200/novel_class_adapter_d1_k5_regis1.py
configs/scannet200/novel_class_adapter_d1_audit_k5_regis1.py
scripts/run_adapter_d1_smoke_20260728.sh
scripts/run_adapter_d1_audit_20260728.sh
```

## 6. D1 独立验证结果

### 6.1 全点 frozen-VLM 指标

| 方法 | mIoU-A | mIoU-B | mIoU-N | HM | Base->Novel FP |
|---|---:|---:|---:|---:|---:|
| Raw VLM | 28.7996 | 47.4279 | 23.8320 | 31.7234 | 11.1983% |
| D1 | 28.8077 | 47.4274 | 23.8424 | 31.7325 | 11.2047% |
| 变化 | +0.0081 pp | -0.0005 pp | +0.0103 pp | +0.0091 pp | +0.0064 pp |

全验证转移：

```text
evaluated points             = 27,638,878
flip fraction                = 0.01126%
wrong -> right               = 1,149
right -> wrong               =   967
wrong -> different wrong     =   995
net correct-point change     =  +182
benefit / harm               = 1.188
```

只看 Novel GT 时净变化为 `+1,070`，但约 900 个 raw-correct 非 Novel 点被破坏。这正是为什么 Novel-only dashboard 不足以放行方法。

### 6.2 PS/AI 增益留存

以下 IoU 仅在 Novel GT 区域评估；AI 使用 oracle Base-protected eligibility，是上界诊断，不是完整部署指标。

| 阶段 | Raw chain Novel IoU | D1 chain Novel IoU | 变化 |
|---|---:|---:|---:|
| pre-PS | 31.6050 | 31.6198 | +0.0148 pp |
| PS 后 | 31.4668 | 31.4816 | +0.0148 pp |
| AI 后 | 38.8288 | 38.8316 | +0.0028 pp |

PS 保留了极小的 pre-PS 增益；AI 基本将它稀释。该数量级远低于 run-to-run variance，不足以支持 full-20 PTv3。

### 6.3 NB-Mix 独立 smoke

```text
flip fraction                  = 0.0159966%
wrong -> right                 = 87
right -> wrong                 = 235
net                            = -148  (训练后 smoke)

full audit 的另一次 10-batch：
net                            = -201
Base->Novel FP                 = 11.5792% -> 11.5867%
```

全验证净正而 NB-Mix 净负，说明 correction reliability 对域和点采样不稳定。

## 7. 因果分支：为什么不能声称 PTv3 已有效接入

| 干预 | mIoU-B | mIoU-N | HM | 解释 |
|---|---:|---:|---:|---|
| Raw VLM | 47.4279 | 23.8320 | 31.7234 | 原始教师 |
| 正常 D1 | 47.4274 | 23.8424 | 31.7325 | 极小增益 |
| PTv3 within-scene shuffle | 47.4265 | 23.8445 | 31.7342 | 未消除增益，反而略高 |
| PTv3 scene mean | 47.4266 | 23.8447 | 31.7343 | 点级几何身份不是必要条件 |
| VLM feature shuffle | 47.4289 | 23.8314 | 31.7231 | 几乎回到 raw VLM |
| prototype label roll | 47.4272 | 23.8334 | 31.7244 | 语义锚点影响存在 |
| reliability forced one | 47.4087 | 23.8752 | 31.7573 | 放开 gate 提高 N，但增加 Base 风险 |

prototype 对齐也没有形成可靠类间 margin：

```text
same-class diagonal cosine       = 0.431409
closest off-diagonal cosine      = 0.440533
diagonal - closest off-diagonal  = -0.009124
```

所以当前可支持的 claim 只有：

> 受控、prototype-tied 的小残差可以在几乎不破坏 raw VLM 的前提下产生微小净增益。

当前证据不能支持：

> 增益来自 Base-pretrained PTv3 的点级几何知识被成功对齐到 VLM Novel 语义空间。

## 8. 为什么没有启动最终 D1 PTv3

预注册 go/no-go 要求 pre-PS、PS/AI 和 NB-Mix 风险同时通过，并要求输出对 PTv3 点特征具有因果依赖。D1 未通过：

- AI 后增益只有 `0.0028 pp`；
- NB-Mix 两次均净负；
- PTv3 shuffle/scene-mean 不消除增益；
- prototype diagonal margin 为负；
- 当前 reliability calibration 与 early-stop 曾共用同一 held-out 点，存在选择乐观偏差。

在这种条件下运行 20-epoch PTv3 只会测量 pseudo-label 微小扰动与训练噪声的混合效应，不能验证方法机制。已有 v2 已经展示：下游学生可能放大伪标签分布偏差。停止不是实验未完成，而是按门槛得到的 no-go 结果。

因此：D1 没有最终 PTv3 `mIoU-B/N/A/HM`，不得把 frozen-VLM 指标冒充最终分割结果。

## 9. 下一步解决方案：PTv3 affinity/boundary adapter

### 9.1 改写科学假设

Base-pretrained PTv3 最稳定的知识不是 45 个 Novel 细粒度类名，而是局部形状、对象连通性和边界。下一版不再要求 PTv3 决定 `armchair`、`office chair` 或 `chair` 的语义类别。

新的假设是：

> VLM 负责类别 identity；PTv3 只判断一个邻域点是否应与 VLM seed 属于同一区域，并抑制跨 Base/Novel 几何边界的传播。

### 9.2 最小实现

```text
raw VLM logits + raw VLM class seed
  -> VLM uncertainty 选出候选点
  -> PTv3 intermediate feature 构建空间 kNN edge affinity
  -> class-agnostic rank-8 affinity adapter
  -> 只调整 raw top-1 class 的支持度/边界，不产生新的 class remapping
  -> reliable Base head veto
  -> bounded point update
  -> 原 PS
  -> 原 AI
```

edge 监督来自 few-shot Novel GT 和可靠 Base GT：同类且空间相邻为 positive edge，不同 GT/边界为 negative edge；`-1` 不产生 hard edge label。

可选的 logit 修正只能是 class-preserving：

```text
adapted_logit[top1_vlm] += epsilon * affinity_support
```

或者直接在 mask 上做 boundary veto/region grow。PTv3 不再输出 45 维 Novel class score。

### 9.3 必做验证

1. 对 PTv3 多层 feature 测量 Novel GT edge-affinity AUC、boundary F1，而不是只测 global prototype cosine。
2. PTv3 shuffle 后至少消除 50% 的增益，否则不能声称几何贡献。
3. VLM class identity 固定，报告新增、删除和边界移动点数。
4. reliability-calibration、epoch selection、最终 audit 使用互不重叠的 split；不能在同一 held-out 上估计 reliability 再报告零 harm。
5. 全点报告 Base/Novel IoU、precision、prediction volume、Base->Novel FP 和 transition。

### 9.4 下一轮 go/no-go

只有同时满足以下条件才运行 final PTv3：

```text
pre-PS mIoU-N gain            >= +0.30 pp
post-AI Novel IoU gain        >= +0.20 pp
mIoU-B change                 >= -0.10 pp
Base->Novel FP increase       <= +0.10 pp
benefit / harm                >= 1.20
NB-Mix known-anchor net       >= 0
PTv3 shuffle removes gain     >= 50%
prototype/edge metric         evaluated on independent split
```

若 affinity/boundary 版本仍不通过，应停止该方向；继续增大 rank、epsilon 或 Adapter epochs 不具备科学依据。

## 10. 实际运行命令

### D0 v2 因果审计

```bash
CUDA_VISIBLE_DEVICES=4 bash scripts/run_adapter_d0_full_20260728.sh
```

### D1 Adapter-only 训练与 NB-Mix smoke

```bash
cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp
CUDA_VISIBLE_DEVICES=4 \
TAG=codex_adapter_d1_fullfit_k5_regis1_gpu4_20260728_run1 \
ADAPTER_EPOCHS=15 NBMIX_BATCHES=10 \
bash scripts/run_adapter_d1_smoke_20260728.sh
```

### D1 312-scene 只读审计

```bash
cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp
CUDA_VISIBLE_DEVICES=4 \
TAG=codex_adapter_d1_audit_full_k5_regis1_gpu4_20260728_run2 \
ADAPTER_CHECKPOINT=exp/scannet200/codex_adapter_d1_fullfit_k5_regis1_gpu4_20260728_run1/novel_class_adapter_d1_last.pth \
bash scripts/run_adapter_d1_audit_20260728.sh
```

### Codex 前台阻塞等待

```powershell
python D:\AI\A800\wait_remote_experiment.py `
  --host a800 `
  --tag codex_adapter_d1_audit_full_k5_regis1_gpu4_20260728_run2 `
  --repo /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp `
  --log-dir /duqifei/duqifei/fewshot/logs/adapter_d1_20260728 `
  --gpu-ids 4
```

所有任务均在启动后检查 PID、命令行、日志增长和物理 GPU 4 的计算进程/显存/利用率，再进入等待脚本。等待脚本运行期间未执行其他命令。

## 11. 日志、checkpoint 与结果路径

### D1 Adapter 训练

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
  codex_adapter_d1_fullfit_k5_regis1_gpu4_20260728_run1/
    novel_class_adapter_d1_last.pth
    novel_class_adapter_d1_diagnostics.json
    adapter_d1_smoke_report.json
```

```text
/duqifei/duqifei/fewshot/logs/adapter_d1_20260728/
  codex_adapter_d1_fullfit_k5_regis1_gpu4_20260728_run1.train.out
  summary_codex_adapter_d1_fullfit_k5_regis1_gpu4_20260728_run1.txt
  done_codex_adapter_d1_fullfit_k5_regis1_gpu4_20260728_run1.status
```

### D1 全验证审计

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
  codex_adapter_d1_audit_full_k5_regis1_gpu4_20260728_run2/
    adapter_d0_causal_audit.json
```

```text
/duqifei/duqifei/fewshot/logs/adapter_d1_20260728/
  codex_adapter_d1_audit_full_k5_regis1_gpu4_20260728_run2.train.out
  summary_codex_adapter_d1_audit_full_k5_regis1_gpu4_20260728_run2.txt
  done_codex_adapter_d1_audit_full_k5_regis1_gpu4_20260728_run2.status
```

失败的 audit run1 保留在相邻路径，其错误是审计子类漏绑定 helper；run2 已修复并以状态码 0 完成，结果只采用 run2。

## 12. 最终科研判断

v2 的负结果不能简单解释为“PTv3 几何无用”，但 D1 已经把监督、幅度和风险控制修正后，仍没有观察到 PTv3 点特征的必要因果贡献。这将问题从“工程 bug”推进到了“表征角色不匹配”：Base-pretrained PTv3 的优势更像局部几何关系，而不是可直接映射到 45 个 Novel 类名的全局 prototype identity。

因此该研究问题仍值得继续一次，但研究对象应改变：不再优化“几何替 VLM 重新分类”，而是验证“几何能否在 VLM 已定类条件下修边界、连区域、抑制错误传播”。如果 class-agnostic affinity/boundary 版本通过独立因果门槛，它会比当前 prototype-logit adapter 更符合模型各自掌握的知识；若仍失败，就应诚实停止，而不是继续调大残差。
