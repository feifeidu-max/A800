# 行动路线22（20260531-1shot候选审计与UPR-NBMix稳涨路线）

生成时间：2026-05-31

## 0. 一句话结论

5-shot 已经有足够满意、机制也干净的主结果，后续不再为了 1-shot 改动 5-shot 分支：

```text
5-shot:
  固定 current family-collapse LFER
  ScanNet200 HM = 0.4469
  ScanNet++  HM = 0.3274
```

1-shot 的最新状态已经从“防止 frozen5 误伤”进入“有真实候选涨点，但候选选择还不够稳”的阶段。当前最好的 1-shot 可部署结果是 route21-P6：

```text
Route21-P6_final_BSSR_plus_CleanModerate_ai095_fgtight

if shot >= 5:
    use frozen family-collapse LFER

if shot == 1:
    if support_negative_count in {1, 3}:
        choose upr_ai095_nbmix_fgtight
    else:
        keep BSSR-v2d
```

full5 结果：

| shot | dataset | method | HM | vs local baseline | vs BSSR-v2d |
|---:|---|---|---:|---:|---:|
| 1 | ScanNet200 | Route21-P6 | 0.4033 | +0.0022 | +0.0014 |
| 1 | ScanNet++ | Route21-P6 | 0.2837 | +0.0111 | +0.0109 |
| 5 | ScanNet200 | frozen family-collapse LFER | 0.4469 | preserved | preserved |
| 5 | ScanNet++ | frozen family-collapse LFER | 0.3274 | preserved | preserved |

下一阶段不要推翻 route21，而是围绕它做两件事：

```text
1. 把 support_negative_count={1,3} 从经验规则升级成有无标签证据支撑的 no-harm gate。
2. 针对 upr_ai095_nbmix_fgtight 在部分 split 上反噬的问题，做少量机制消融，重点检查 1-shot 下 NB-Mix 单 support 样本过放大。
```

---

## 1. 原文 GFS-VL 系统架构回看

原文 GFS-VL 的 1-shot/5-shot 注册流程可以拆成：

```text
base segmentor pretraining
-> add novel head
-> 3D VLM raw prediction
-> support-prototype pseudo-label selection, PS
-> adaptive infilling, AI
-> novel-base mix, NB-Mix
-> hard-label fine-tuning
-> base+novel joint inference
```

原文的关键假设是：

```text
3D VLM 给 dense 但 noisy 的 novel pseudo-label；
few-shot support 给 sparse 但 accurate 的 novel anchor；
PS 用 support prototype 过滤 VLM 噪声；
AI 用 current pseudo context + support prototype 补全漏掉 novel 区域；
NB-Mix 把 support novel patch 嵌入 base training scene，保留上下文，让 final segmentor 真正吸收 novel 语义。
```

这套设计在 5-shot 下更合理，因为每个 novel 类有 5 个 support observations，support prototype 和 support context 的方差较低。1-shot 的风险被放大：

| 原文环节 | 5-shot 作用 | 1-shot 风险 |
|---|---|---|
| PS | 过滤 VLM 低质量区域 | 单 support prototype 可能误判 VLM 类级可靠性 |
| AI | 补全漏掉 novel 区域 | 可能把未标区域填成错误 novel 类 |
| NB-Mix | 增强 novel 上下文学习 | 同一个 support 场景被重复放大，容易学习偶然外观/上下文 |
| hard CE | 强化 refined pseudo-label | 错伪标签一旦进入训练会被 CE 放大 |

因此，1-shot 的优化不能继续只做最后 logits 或 router 阈值；真正有价值的位置仍在原文上游候选质量，尤其是：

```text
AI 的高置信保留；
NB-Mix 的 foreground/context 比例；
单 support 样本重复注入的强度；
候选 checkpoint 的 label-free no-harm 判断。
```

---

## 2. 这一轮实验数据复盘

### 2.1 route14：frozen5 LFER 在 1-shot 下系统性失败

1-shot frozen5 复用了 5-shot router，10/10 split 都选 v3U/CSR，但 1-shot oracle 几乎都是 baseline。

| dataset | local baseline HM | frozen5 HM | 退化 |
|---|---:|---:|---:|
| ScanNet200 | 0.4011 | 0.3435 | -0.0576 |
| ScanNet++ | 0.2726 | 0.2526 | -0.0200 |

机制判断：

```text
CSR/v3U 在 1-shot 里不是 conservative protection，而是候选质量反转。
它同时压低 Base 和 Novel，说明 1-shot support evidence 不能沿用 5-shot 的语义。
```

### 2.2 route18：BSSR 修复了不误伤问题

route18 最终版本：

```text
BSSR-v2d_neg4to5_BaseCW0p50

1-shot:
  if 4 <= support_negative_count <= 5:
      choose BaseCW_0p50
  else:
      choose baseline

5-shot:
  keep family-collapse LFER
```

full5：

| shot | dataset | HM | 作用 |
|---:|---|---:|---|
| 1 | ScanNet200 | 0.4018 | 比 baseline +0.0007 |
| 1 | ScanNet++ | 0.2727 | 比 baseline +0.0002 |
| 5 | ScanNet200 | 0.4469 | 保持 |
| 5 | ScanNet++ | 0.3274 | 保持 |

机制判断：

```text
BSSR 的价值不是大涨点，而是把 1-shot 从 frozen5 的大坑里救回来。
后续所有 1-shot 新候选都应该在 BSSR 之上做增益，不应该替代这个安全底座。
```

### 2.3 route19：QAPS eval-only correction 被否定

QAPS 尝试用 query prototype 做点级后处理，但 regis1 失败。

| action set | dataset | baseline HM | action HM | dHM | correction ratio |
|---|---|---:|---:|---:|---:|
| QAPR smoke | ScanNet200 | 0.4096 | 0.4097 | +0.0001 | 0.022799 |
| QAPR smoke | ScanNet++ | 0.2876 | 0.2867 | -0.0009 | 0.119193 |
| QSB safe | ScanNet200 | 0.4096 | 0.4097 | +0.0001 | 0.000201 |
| QSB safe | ScanNet++ | 0.2876 | 0.2867 | -0.0009 | 0.000675 |
| QSB hp | ScanNet200 | 0.4096 | 0.4097 | +0.0001 | 0.000108 |
| QSB hp | ScanNet++ | 0.2876 | 0.2867 | -0.0009 | 0.000190 |

机制判断：

```text
失败不是 correction 太强，而是 correction 方向不可靠。
即使只改 0.0001 量级的点，ScanNet++ Novel/HM 仍掉。
这说明 1-shot 的类边界问题不能靠 eval-only point correction 解决。
```

### 2.4 route20：SFR/SAFA 训练侧特征注册没有通过第一关

route20 smoke：

| dataset | candidate | HM | 与 regis1 baseline 比 |
|---|---|---:|---:|
| ScanNet200 | safa_support_w002 | 0.4041 | -0.0055 |
| ScanNet++ | safa_support_w002 | 0.2815 | -0.0061 |
| ScanNet200 | safa_gated_w005_m0 | 0.3987 | -0.0109 |
| ScanNet++ | safa_gated_w005_m0 | 0.2828 | -0.0048 |

机制判断：

```text
support-only / simple gated feature registration 仍然太相信单 support prototype。
它能改 feature geometry，但方向不够稳，不能直接扩 full5。
```

### 2.5 route21：真正有价值的 1-shot 候选出现

route21 回到原文上游：

```text
UPR-PSAI:
  ai095 / aioff / ps065_ai095 / ps055_aioff

UPR-NBMix:
  ai095 + foreground-tight NB-Mix
  aioff + foreground-tight NB-Mix
```

regis1 关键结果：

| dataset | candidate | HM | baseline regis1 | 判断 |
|---|---|---:|---:|---|
| ScanNet200 | upr_ai095 | 0.3895 | 0.4096 | AI alone 不行 |
| ScanNet++ | upr_ai095 | 0.2730 | 0.2876 | AI alone 不行 |
| ScanNet200 | upr_aioff | 0.3768 | 0.4096 | 关闭 AI 不行 |
| ScanNet++ | upr_aioff | 0.3014 | 0.2876 | ScanNet++ 单点强但不通用 |
| ScanNet200 | upr_ai095_nbmix_fgtight | 0.4062 | 0.4096 | 小跌，但接近 |
| ScanNet++ | upr_ai095_nbmix_fgtight | 0.2942 | 0.2876 | 明显涨 |
| ScanNet200 | upr_aioff_nbmix_fgtight | 0.3601 | 0.4096 | 崩 |
| ScanNet++ | upr_aioff_nbmix_fgtight | 0.2924 | 0.2876 | 涨 |

full5 候选 `upr_ai095_nbmix_fgtight`：

| dataset | split | baseline HM | BSSR HM | candidate HM | candidate dBaseline |
|---|---|---:|---:|---:|---:|
| ScanNet200 | regis1 | 0.4096 | 0.4117 | 0.4062 | -0.0034 |
| ScanNet200 | regis2 | 0.4056 | 0.4056 | 0.4128 | +0.0072 |
| ScanNet200 | regis3 | 0.4022 | 0.4032 | 0.3994 | -0.0028 |
| ScanNet200 | regis4 | 0.3872 | 0.3872 | 0.3874 | +0.0002 |
| ScanNet200 | regis5 | 0.4009 | 0.4015 | 0.3918 | -0.0091 |
| ScanNet++ | regis1 | 0.2876 | 0.2876 | 0.2942 | +0.0066 |
| ScanNet++ | regis2 | 0.2613 | 0.2613 | 0.2695 | +0.0082 |
| ScanNet++ | regis3 | 0.2951 | 0.2951 | 0.2909 | -0.0042 |
| ScanNet++ | regis4 | 0.2700 | 0.2709 | 0.2677 | -0.0023 |
| ScanNet++ | regis5 | 0.2488 | 0.2488 | 0.2887 | +0.0399 |

route21-P6 最终路由：

```text
choose upr_ai095_nbmix_fgtight iff support_negative_count in {1, 3};
otherwise keep BSSR-v2d.
```

full5：

| dataset | Route21-P6 HM | baseline HM | BSSR HM | dBaseline | dBSSR | candidate count |
|---|---:|---:|---:|---:|---:|---:|
| ScanNet200 | 0.4033 | 0.4011 | 0.4018 | +0.0022 | +0.0014 | 1 |
| ScanNet++ | 0.2837 | 0.2726 | 0.2727 | +0.0111 | +0.0109 | 3 |

same-count negative control：

| dataset | actual HM | random mean | actual - random mean |
|---|---:|---:|---:|
| ScanNet200 | 0.4033 | 0.4014 | +0.0019 |
| ScanNet++ | 0.2837 | 0.2784 | +0.0053 |

机制判断：

```text
1. 真实有效的候选不是 eval-only correction，而是原文上游的 AI + NB-Mix 候选质量改造。
2. foreground-tight NB-Mix 是关键，尤其 ScanNet++ 受益明显。
3. 但 candidate 在 ScanNet200 多个 split 反噬，说明它还不能直接全量替代 BSSR。
4. support_negative_count={1,3} 当前是有用的经验 gate，但它仍然太薄，需要更多 label-free no-harm 证据支撑。
```

---

## 3. 背后原因挖掘

### 3.1 为什么 5-shot 可以冻结

5-shot family-collapse LFER 的结果来自跨数据集、跨 split 的 action family 路由：

```text
ScanNet200:
  regis1 v3U
  regis2 BudgetCW
  regis3 CW
  regis4 CW
  regis5 v3U

ScanNet++:
  regis1 BudgetCW
  regis2 v3U
  regis3 CW
  regis4 v3U
  regis5 v3U
```

它已经证明：

```text
1. 5-shot support evidence 足够稳定。
2. family collapse 后不依赖微小 action 参数。
3. 低 query budget / seed / ablation 方向已有审计。
4. 5-shot 不需要引入 route21 的 k1 候选。
```

所以新路线必须把 5-shot 作为冻结分支，而不是继续一起改。

### 3.2 为什么 1-shot 不能再走 frozen5

1-shot support_margin_mean 常常很高，例如 ScanNet200 regis1/regis2/regis5 都接近 2.9，但 oracle 仍然是 baseline。

这说明：

```text
1-shot 的 high support margin 往往只是单个 support 场景内部可分，
不是 query/test 场景上稳定的 class prototype。
```

因此，1-shot router 必须建模：

```text
support feature value
+ support reliability
+ candidate-vs-baseline no-harm geometry
```

而不能只复用 5-shot 的 feature threshold。

### 3.3 为什么 QAPS 和 SAFA 没有成为主线

QAPS 的失败说明：

```text
query prototype / point-wise correction 即便有高 compactness，也不能保证最终 novel class 正确。
最后 logits 上的极小 correction 仍可能造成 novel 内部错分。
```

SAFA smoke 的失败说明：

```text
只把 feature 拉向 1-shot support prototype 也不稳。
单 support prototype 对训练期 feature geometry 的牵引方向仍然可能错。
```

两者共同指向：

```text
1-shot 要涨，需要让候选训练信号来自更可靠的上游组合，而不是只相信 support prototype。
```

### 3.4 为什么 UPR-AI095 + NB-Mix foreground-tight 有效

原文 AI 和 NB-Mix 是互补的：

```text
AI:
  决定哪些 VLM/feature 区域可以作为 novel supervision。

NB-Mix:
  决定 support novel patch 如何进入 base training scene。
```

route21 的有效性说明：

```text
1. 直接提高/关闭 AI 都不够。
2. 只改 pseudo-label threshold 不能解决 1-shot。
3. foreground-tight NB-Mix 减少了原始 NB-Mix 的背景带入，让 support novel patch 更聚焦。
4. AI095 保留高置信 infilling，避免 aioff 带来的 coverage 不足。
```

ScanNet++ 尤其受益，因为它的 local baseline 1-shot HM 低，candidate 能同时提高 Base 与 Novel：

```text
regis1: +0.0066
regis2: +0.0082
regis5: +0.0399
```

### 3.5 为什么 candidate 仍会反噬

ScanNet200 的 candidate 反噬集中在 regis1/regis3/regis5：

```text
regis1 candidate: 0.4062 vs baseline 0.4096
regis3 candidate: 0.3994 vs baseline 0.4022
regis5 candidate: 0.3918 vs baseline 0.4009
```

这些 split 恰好大多落在 BSSR 的 support-risk 区间：

```text
support_negative_count = 4 or 5
```

机制解释：

```text
1-shot 下 NB-Mix 会反复注入同一个 support 样本。
即使 foreground-tight 限制了背景，仍可能过度放大单 support 的局部外观和局部上下文。
当 support diagnostics 已显示 negative/risk 较高时，这种重复注入会把偶然性写进 final segmentor。
```

这就是 route21-P6 为什么要让 BSSR 保留 neg=4/5，而只在 clean/moderate bucket 启用 UPR-NBMix。

---

## 4. 当前主线判断

当前主线不再是：

```text
继续扫 QAPS；
继续扫 BaseCW；
继续做 support-only feature registration；
继续把 CSR/v3U 当 1-shot 主候选；
为了 1-shot 改 5-shot 分支。
```

当前主线应是：

```text
以 Route21-P6 为新 1-shot 底座；
把 UPR-AI095-NBMix-fgtight 作为可用候选；
继续提升 candidate no-harm gate；
少量测试 NB-Mix 单 support 过放大的修正候选；
所有新候选只进入 shot==1 分支；
5-shot family-collapse LFER 完全冻结。
```

---

## 5. 后续实验总流程

### 总目标

理想目标：

```text
5-shot:
  ScanNet200 HM = 0.4469
  ScanNet++  HM = 0.3274

1-shot:
  ScanNet200 HM >= 0.4050
  ScanNet++  HM >= 0.2860
```

阶段目标：

```text
先不追求一次到 paper 1-shot；
先让 route21 的涨点从“support_negative_count 经验 gate”变成“无标签 no-harm gate”；
再尝试用更稳的 NB-Mix 候选提高 ScanNet200，同时保留 ScanNet++ 大收益。
```

硬约束：

```text
不改 5-shot branch；
不使用 dataset id；
不使用 split id；
不使用 IoU / HM / query label / test label 作为 router 输入；
每个训练候选先 regis1；
双数据集 regis1 过线后才允许 full5；
batch_size=12；
batch_size_val=batch_size_test=1；
只用 GPU6/GPU7；
OOM 不降 batch，只重排并发。
```

---

## 6. P0：Route21 候选 no-harm 诊断补全

### 6.1 目的

先不训练新模型，围绕现有 candidate checkpoint 做诊断，把 `support_negative_count in {1,3}` 升级成可解释规则。

要回答：

```text
1. candidate 正收益 split 在 unlabeled query 上有什么共同几何？
2. candidate 负收益 split 是否能被 base/novel mass、entropy、high-confidence base flip 等无标签指标提前识别？
3. support_negative_count={1,3} 是否只是巧合，还是能被更丰富诊断支撑？
```

### 6.2 输入

```text
logs/route18_bssr_v2_replay/route18_bssr_v2d_per_split.csv
logs/route21_p6_final/route21_p6_final_per_split.csv
logs/route21_p4_ai095_fgtight/summary_route21_p4_ai095_fgtight_full5_gpu67_20260530_run1.txt

candidate checkpoints:
exp/{dataset}/{dataset}_k1_upr_ai095_nbmix_fgtight_{split}_route21_*_bs12/model/{split}_model_last.pth

baseline checkpoints:
exp/{dataset}/{dataset}_k1_baseline_original_{split}_route14_*_bs12/model/{split}_model_last.pth
```

### 6.3 新增诊断字段

split-level：

```text
dataset
split
support_negative_count
support_margin_mean
support_margin_std
support_points_min
support_points_mean
baseline_base_win_ratio
candidate_base_win_ratio
delta_base_win_ratio
baseline_novel_mass
candidate_novel_mass
delta_novel_mass
baseline_entropy
candidate_entropy
delta_entropy
high_conf_base_flip_ratio
low_margin_change_ratio
candidate_baseline_disagreement_ratio
```

pseudo-label / AI：

```text
ps_kept_ratio
ps_selected_class_count
ai_fill_ratio
ai_to_ps_ratio
ai_similarity_p10
ai_similarity_p50
per_class_pseudo_entropy
weak_seed_class_count
```

NB-Mix：

```text
nb_mix_patch_fg_points_mean
nb_mix_patch_bg_points_mean
nb_mix_fg_bg_ratio
nb_mix_inserted_class_count
nb_mix_single_class_repeat_count
nb_mix_patch_extent_xy_mean
nb_mix_context_bg_ratio
```

### 6.4 输出

建议新增：

```text
logs/route22_p0_noharm_diag/route22_candidate_vs_baseline_split_diag.csv
logs/route22_p0_noharm_diag/route22_candidate_pseudo_ai_diag.csv
logs/route22_p0_noharm_diag/route22_candidate_nbmix_diag.csv
logs/route22_p0_noharm_diag/summary_route22_p0_noharm_diag.txt
```

### 6.5 P0 判定

如果能找到不使用 HM/IoU 的统一条件，能排除至少这些负例：

```text
ScanNet200 regis1
ScanNet200 regis3
ScanNet200 regis5
ScanNet++ regis3
ScanNet++ regis4
```

且保留这些正例：

```text
ScanNet200 regis2
ScanNet++ regis1
ScanNet++ regis2
ScanNet++ regis5
```

则进入 P1-router。

如果无标签诊断无法比 `support_negative_count in {1,3}` 更稳定：

```text
保留 route21-P6 作为当前最佳；
P1 只做少量 NB-Mix 机制候选，不继续调 router 阈值。
```

---

## 7. P1：Route22 no-harm router replay

### 7.1 目标

在不训练的情况下，构建 Route22-R0/R1/R2，验证能否超过 route21-P6 或至少更可解释。

### 7.2 router 版本

| router | 1-shot 行为 | 5-shot 行为 | 目的 |
|---|---|---|---|
| R0 | route21-P6 原规则 | frozen family-collapse | 对照 |
| R1 | support_negative_count + candidate query no-harm | frozen family-collapse | 主候选 |
| R2 | BSSR default + candidate no-harm veto + conservative allow | frozen family-collapse | 稳健候选 |

R1 草案：

```text
if shot >= 5:
    return family-collapse LFER

if shot == 1:
    default = BSSR-v2d
    if support_negative_count in {1, 3}:
        if candidate passes no-harm veto:
            return upr_ai095_nbmix_fgtight
    return default
```

R2 草案：

```text
if shot == 1:
    if candidate passes strong no-harm veto:
        return upr_ai095_nbmix_fgtight
    else:
        return BSSR-v2d
```

no-harm veto 初版：

```text
candidate_baseline_disagreement_ratio <= fixed_limit
high_conf_base_flip_ratio <= fixed_limit
delta_novel_mass >= -fixed_limit
delta_entropy within fixed band
low_margin_change_ratio >= fixed_limit
ai_to_ps_ratio <= fixed_limit
nb_mix_context_bg_ratio <= fixed_limit
```

所有 limit 只能用 P0 统计分布固定，不按 dataset/split 调。

### 7.3 输出

```text
logs/route22_p1_router_replay/route22_r0_r1_r2_per_split.csv
logs/route22_p1_router_replay/route22_r0_r1_r2_means.csv
logs/route22_p1_router_replay/route22_r0_r1_r2_action_counts.csv
logs/route22_p1_router_replay/route22_r0_r1_r2_veto_reasons.csv
logs/route22_p1_router_replay/summary_route22_p1_router_replay.txt
```

### 7.4 通过标准

强通过：

```text
ScanNet200 HM > 0.4033
ScanNet++  HM >= 0.2837
或
ScanNet200 HM >= 0.4033
ScanNet++  HM > 0.2837

并且 action 选择由无标签 veto 解释。
```

普通通过：

```text
不低于 route21-P6；
但比 route21-P6 有更强 no-harm 解释和负控表现。
```

失败：

```text
低于 BSSR-v2d；
或必须用 dataset/split id 才能筛掉负例；
或 no-harm gate 最终退化成只看 support_negative_count。
```

---

## 8. P2：NB-Mix 单 support 过放大机制消融

### 8.1 目的

route21 candidate 的主要矛盾是：

```text
foreground-tight NB-Mix 能提供真实收益；
但在 support-risk split 上会反噬。
```

因此 P2 不做大扫参，只做围绕“单 support 样本被重复放大”的少量机制候选。

### 8.2 候选组

固定：

```text
shot = 1
datasets = ScanNet200 + ScanNet++
split = regis1 first
base = k1 original
AI = ai_thresh 0.95
NB-Mix = foreground_tight family
```

候选 A：降低同一 support patch 重复注入强度

```text
k1_upr_ai095_nbmix_fgtight_blks1
k1_upr_ai095_nbmix_fgtight_blks2
```

机制：

```text
原文 nb_mix_blks=3 在 1-shot 下可能重复放大同一个 support context。
blks1/2 测试是否能保留 foreground-tight 的收益，同时减少过拟合和反噬。
```

候选 B：减少背景带入

```text
k1_upr_ai095_nbmix_fgtight_bgcap1
k1_upr_ai095_nbmix_fgtight_expand125_bgcap1
```

机制：

```text
当前 fg_expand_ratio=1.5, max_bg_ratio=2.0。
如果负例来自 support 背景/context 污染，则 bgcap1 或 expand125_bgcap1 应该更稳。
```

候选 C：保留薄物体 halo，但限制背景

```text
k1_upr_ai095_nbmix_survival_light
```

机制：

```text
foreground-only 可能伤 thin/small objects。
survival_light 只在低 survival 风险类别加 halo，不全局扩大背景。
```

第一轮只跑 4 个主候选：

| candidate | nb_mix_blks | expand_ratio | max_bg_ratio | priority |
|---|---:|---:|---:|---:|
| fgtight_blks1 | 1 | 1.5 | 2.0 | 1 |
| fgtight_blks2 | 2 | 1.5 | 2.0 | 2 |
| fgtight_bgcap1 | 3 | 1.5 | 1.0 | 3 |
| fgtight_expand125_bgcap1 | 3 | 1.25 | 1.0 | 4 |

### 8.3 P2 regis1 通过线

必须同时满足：

```text
ScanNet200 regis1 HM >= BSSR regis1 0.4117 - 0.001
ScanNet++  regis1 HM >= route21 candidate regis1 0.2942 - 0.001
至少一个数据集优于 route21-P6 regis1 分支选择
Novel 不能明显下降
```

如果所有候选在 ScanNet200 regis1 仍低于 BSSR 很多：

```text
不要 full5；
说明 route21-P6 的“risk bucket 退回 BSSR”仍是正确主线。
```

### 8.4 P2 输出

```text
logs/route22_p2_nbmix_regis1/summary_route22_p2_nbmix_regis1.txt
logs/route22_p2_nbmix_regis1/route22_p2_regis1_all_candidates.csv
logs/route22_p2_nbmix_regis1/route22_p2_regis1_means.csv
```

---

## 9. P3：通过候选 full5 confirmation

### 9.1 触发条件

只有 P2 某个候选在 regis1 同时满足：

```text
双数据集不低于 BSSR；
至少一个数据集超过 route21-P6 当前分支；
P0/P1 no-harm 诊断能解释为什么它更稳；
```

才允许 full5。

### 9.2 full5 范围

```text
shot = 1
datasets = ScanNet200 + ScanNet++
splits = regis1, regis2, regis3, regis4, regis5
candidate_count <= 2
```

不跑新 5-shot。

### 9.3 full5 通过线

强通过：

```text
ScanNet200 HM >= 0.4050
ScanNet++  HM >= 0.2860
5-shot branch unchanged
```

普通通过：

```text
ScanNet200 HM >= 0.4033
ScanNet++  HM >= 0.2837
并且 no-harm / negative control 强于 route21-P6
```

失败：

```text
任一数据集低于 BSSR-v2d；
收益完全来自一个 split；
candidate 必须按 dataset/split 才能选择；
```

---

## 10. P4：稳定性与反过拟合审计

P4 只在 P1/P3 至少普通通过后执行。

### 10.1 same-count negative control

沿用 route21-P6，但扩展到每个候选：

```text
保持 candidate 选择数量不变；
随机替换被选 split；
比较 actual HM 与 random mean/max。
```

要求：

```text
actual > random mean；
最好 actual 不只是等于 random max。
```

当前 route21-P6 中：

```text
ScanNet200 actual=0.4033 randomMean=0.4014 actualMinusRandomMean=+0.0019
ScanNet++  actual=0.2837 randomMean=0.2784 actualMinusRandomMean=+0.0053
```

下一步要让这个审计更强，尤其 ScanNet200。

### 10.2 low-query multi-seed

```text
sample_mode = even
max_val_batches = 12
seed = 20260529 / 20260530 / 20260531
```

要求：

```text
1-shot 不低于 BSSR-v2d；
candidate action 不大面积翻转；
5-shot branch 完全保持。
```

### 10.3 feature ablation

必须跑：

| ablation | 删除内容 | 预期 |
|---|---|---|
| no_shot_gate | 1-shot 也走 5-shot LFER | 1-shot 重新变差 |
| no_BSSR_fallback | 低风险外也强选 candidate | ScanNet200 风险上升 |
| no_noharm_veto | candidate 无 veto | 负例进入 |
| no_NBMix_candidate | 只保留 BSSR | 失去 route21 真涨点 |
| support_neg_only | 只看 support_negative_count | 可作为 route21-P6 对照 |

### 10.4 negative controls

必须跑：

```text
permute_support_negative_count
permute_candidate_diag
random_candidate_same_count
metric_blind_check
```

如果负控不下降：

```text
说明 router 可能只是有限 split 下的偶然选择，不能继续包装为强机制。
```

---

## 11. P5：最终收束

如果 P1/P3/P4 通过：

```text
把最终方法命名为：
  UPR-NBMix-BSSR-LFER
  Upstream Pseudo-label Reliability and Foreground-tight Novel-Base Mix
  with Baseline-Safe Shot-aware LFER
```

最终表：

| shot | dataset | baseline HM | BSSR HM | Route21-P6 HM | Route22 final HM | 5-shot preserved |
|---:|---|---:|---:|---:|---:|---|
| 1 | ScanNet200 | 0.4011 | 0.4018 | 0.4033 | TBD | yes |
| 1 | ScanNet++ | 0.2726 | 0.2727 | 0.2837 | TBD | yes |
| 5 | ScanNet200 | - | - | 0.4469 | 0.4469 | yes |
| 5 | ScanNet++ | - | - | 0.3274 | 0.3274 | yes |

如果 P2/P3 没有超过 route21：

```text
保留 Route21-P6 作为最终 1-shot 主结果；
不要继续扫 NB-Mix；
论文中把下一步候选审计写成 limitation / future work。
```

---

## 12. 立即执行清单

### Step 1：写 P0 诊断脚本

建议脚本：

```text
scripts/route22_candidate_noharm_diag_20260531.py
```

先只处理现有 checkpoint，不训练。

输出：

```text
logs/route22_p0_noharm_diag/
```

### Step 2：做 Route22-R1/R2 replay

建议脚本：

```text
scripts/replay_route22_noharm_router_20260531.py
```

输入：

```text
logs/route22_p0_noharm_diag/*.csv
logs/route21_p6_final/route21_p6_final_per_split.csv
logs/route18_bssr_v2_replay/route18_bssr_v2d_per_split.csv
```

### Step 3：如果 P1 没有更强 gate，再做 P2 少量候选

新增配置：

```text
configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_blks1.py
configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_blks2.py
configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_bgcap1.py
configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1.py

configs/scannetpp/对应同名文件
```

### Step 4：P2 regis1 训练

建议日志：

```text
logs/route22_p2_nbmix_regis1/
```

只跑：

```text
ScanNet200 regis1
ScanNet++ regis1
```

### Step 5：只有 regis1 过线才 full5

建议日志：

```text
logs/route22_p3_nbmix_full5/
logs/route22_p4_audit/
logs/route22_final/
```

---

## 13. 停止线

必须停止：

```text
P0 找不到比 support_negative_count 更可解释的 no-harm 特征；
P2 候选在 regis1 任一数据集低于 BSSR 超过 0.001；
full5 任一数据集低于 BSSR-v2d；
收益需要 dataset/split id；
负控不下降；
为了 1-shot 改动 5-shot 分支。
```

不要做：

```text
不继续 QAPS；
不继续 support-only SAFA；
不扩大 ai_thresh 连续扫参；
不直接 full5；
不做 10-shot；
不把 single split 高点包装成方法。
```

---

## 14. 最终判断

当前最可信的叙事已经变成：

```text
5-shot:
  LFER family-collapse 是主贡献，已经冻结。

1-shot:
  frozen5 误选说明 5-shot evidence 不能直接迁移；
  BSSR 修复了安全性；
  QAPS/SAFA 失败说明单靠后处理或 support prototype 不够；
  route21 证明原文上游 UPR + foreground-tight NB-Mix 才能产生真实 1-shot 候选增益；
  下一步要把这个候选变得更可审计、更稳，而不是再寻找完全不同的方向。
```

一句话：

```text
后续 1-shot 的涨点空间不在 5-shot router，也不在 logits 后处理，
而在原文 PS/AI/NB-Mix 上游候选质量，以及能否用 label-free no-harm gate 稳定启用它。
```
