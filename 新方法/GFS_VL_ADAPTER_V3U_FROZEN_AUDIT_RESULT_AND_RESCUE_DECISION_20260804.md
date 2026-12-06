# GFS-VL + Novel-Class Adapter：Frozen Audit 与 Rescue 决策

日期：2026-08-04  
数据：ScanNet200，5-shot，regis1  
Adapter：rank=8，5,704 parameters  
GPU：物理 GPU 4；GPU 5 的其他用户进程未被干扰

## 结论

当前 Adapter 的跨模态表示学习是有效的，但它还没有形成可靠的下游伪标签增益。正式 top-2 fusion 只产生极小的、统计上不足以证明的提升；frozen audit 进一步发现，Adapter residual 主要做 Novel-to-Novel 重排，经过原始 PS 后 Novel membership 的 harm 明显多于 benefit。安全 rescue 也被 v3u 的 `k_max=3` 容量保护完全挡住。

因此当前应冻结 top-2 checkpoint，关闭 rescue，不继续跑同构 full20。下一步应做 PS-aware Adapter 校准和带 hidden Novel GT 的 masked-Novel validation，而不是放宽 candidate 上限。

## Audit 数据流

每个 NB-Mix batch 同时保留：

```text
original VLM logits/features
        -> original raw -> original PS -> original AI -> original v3u candidate

PTv3 geometry + VLM feature + few-shot prototype
        -> Adapter residual logits -> adapted raw -> adapted PS -> adapted AI
        -> bounded fusion candidate
```

PS/AI 始终运行在原始 VLM feature/prototype 空间。审计没有把 PTv3 feature 替换进 PS/AI，也没有用离散伪标签冒充特征对齐。

`origin_segment` 在 NB-Mix 后复制，并通过 GridSample 和 audit-only SphereCrop 同步采样；100/100 batch 对齐成功。`origin_segment == -1` 只被当作 unknown coverage 区域，不作为背景负样本。

## Full audit

`audit_max_batches=400`，实际 loader 遍历 100 batches，共 121,893,595 points。

| stage | Novel membership precision | Novel membership recall | Novel exact recall | Base-to-Novel FP |
|---|---:|---:|---:|---:|
| original raw VLM | 0.197185 | 0.487245 | 0.363003 | 0.119334 |
| Adapter pre-PS | 0.197185 | 0.487245 | 0.362983 | 0.119334 |
| original PS | 0.198458 | 0.486796 | 0.363000 | 0.118271 |
| Adapter PS | 0.198472 | 0.485977 | 0.362936 | 0.118062 |
| original AI | 0.198458 | 0.486796 | 0.363000 | 0.118271 |
| Adapter AI | 0.198472 | 0.485977 | 0.362936 | 0.118062 |

raw pre-PS flip rate 为 1.2641%。known 点 benefit/harm 为 `23,148/23,207`；Novel membership benefit/harm 为 `0/0`，说明 residual 只在 Novel 类之间换身份，没有修复 Base→Novel。经过 PS 后，Novel membership benefit/harm 为 `98/2,525`，净变化 `-2,427`。AI 没有恢复该损失。

full audit invariants：

```text
PS/AI reconstruction mismatch       0
hard target changes                  0
hard checksum delta                  0
candidate added points               0
candidate removed points             0
Adapter target changes on ignore     140,768
unknown candidate coverage           0.124771
```

最终 target 在 known GT 上显示 100% 是因为 GFS-VL 原流程保护并复制 known label，不能用来表示教师或 Adapter 精度。

## Rescue 诊断

在现有 gate 和 `rcpl_k_max=3` 下打开 rescue 进行 smoke：

```text
adapter_evidence                  5
candidate_count=0                  0
candidate_count=1                  0
candidate_count=2                  0
candidate_count>2                  5
safe-capacity evidence             0
new safe evidence                  0
candidate added                    0
hard target changed                0
```

这不是显卡空载、checkpoint 未加载或 waiter 错误。rescue 分支确实运行，但唯一的 5 个完整证据点都需要第 4 个 candidate；扩大 `k_max` 或重开 singleton 会直接改变 Plan31 的候选拓扑，因此当前判定为不安全，不启用。

## 正式结果

```text
strict v3u       mIoU-B 67.68 | mIoU-N 33.09 | mIoU-A 40.37 | HM 44.45
top-2 fusion     mIoU-B 67.68 | mIoU-N 33.11 | mIoU-A 40.39 | HM 44.46
cosupport        mIoU-B 67.66 | mIoU-N 33.07 | mIoU-A 40.35 | HM 44.42
```

top-2 checkpoint：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/v3u_adapter_fusion_full20_20260803_run1/model/regis1_model_last.pth
```

## 下一步

1. 保留当前 top-2 fusion 作为可复现安全版本，rescue 关闭。
2. 新建 hidden-GT masked-Novel validation mix，使 baseline-ignore 区域有真实 Novel 正例。
3. 训练/选择 PS-aware residual，使 Adapter 直接优化 PS 后 Novel membership/class identity，同时保留 `k_max=3` 和 hard-target invariant。
4. 先做 2-3 个 regis1 seed，只有 benefit/harm、Base FP、HM 同时通过才扩展 full-5。

原始 JSON audit：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/v3u_fusion_frozen_audit_full_origin_20260804_run1/v3u_fusion_frozen_quality_audit.json
```
