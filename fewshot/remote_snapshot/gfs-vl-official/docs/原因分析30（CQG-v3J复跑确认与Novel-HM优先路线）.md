# 原因分析30：CQG-v3J 复跑确认与 Novel/HM 优先路线

生成时间：2026-05-18

本文承接：

- `原因分析29（CQG-v3J-bs12-regis1总结与复跑确认计划）.md`
- `行动路线3（候选质量主线与下一阶段执行计划）.md`

本文只讨论已经完成的 `CQG-v3J base-singleton-guard rerun1` 双数据集 regis1 结果，并据此规划下一轮 `CQG-v3K base-singleton-boost`。从本文开始，本阶段判断口径明确调整为：

```text
不再把 Base 下降本身作为否决条件；
Novel 和 HM 是主目标；
只要 HM 上涨，允许适度牺牲 Base。
```

## 1. 实验口径

本轮复跑仍是正式官方口径：

| 数据集 | exp | 状态 | bs | chunk | regis | OOM / fallback | 结束时间 |
|---|---|---:|---:|---:|---:|---|---|
| ScanNet200 | `scannet200_k5_rcpl_cqg_v3_base_singleton_guard_regis1_bs12_chunk32768_20260518_v3j_rerun1` | success | 12 | 32768 | regis1 | 无 | 2026-05-18 07:58:38 |
| ScanNet++ | `scannetpp_k5_rcpl_cqg_v3_base_singleton_guard_regis1_bs12_chunk32768_20260518_v3j_rerun1` | success | 12 | 32768 | regis1 | 无 | 2026-05-18 07:58:38 |

固定条件：

```text
batch_size = 12
rcpl_similarity_chunk_size = 32768
regis_train_list = [regis1]
epoch = 20
eval_epoch = 20
num_worker = 8
不改 bs
不改 chunk
不做 rebatch
不做 auto speedup
```

官方 baseline 仍统一使用论文结果：

| 数据集 | mIoU | Base | Novel | HM | 来源 |
|---|---:|---:|---:|---:|---|
| ScanNet200 | 0.3923 | 0.6757 | 0.3167 | 0.4312 | `GFS_VL_PAPER_RESULTS.md` |
| ScanNet++ | 0.3702 | 0.6005 | 0.2166 | 0.3182 | `GFS_VL_PAPER_RESULTS.md` |

## 2. 结果汇总

### 2.1 ScanNet200

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| 官方 baseline paper | 0.3923 | 0.6757 | 0.3167 | 0.4312 | - | - | 论文主基线 |
| P0 logging-only regis1 | 0.3984 | 0.6750 | 0.3247 | 0.4384 | 0.5459 | 0.8167 | no-entropy 行为 + CQG 统计 |
| v3J 首跑 regis1 | 0.4002 | 0.6627 | 0.3303 | 0.4408 | 0.5445 | 0.8139 | `原因分析29` |
| v3J 复跑 regis1 | 0.3988 | 0.6733 | 0.3256 | 0.4389 | 0.5441 | 0.8138 | 本轮完成 |

v3J 复跑相对官方 baseline：

```text
mIoU  +0.65pp
Base  -0.24pp
Novel +0.89pp
HM    +0.77pp
```

v3J 复跑相对 v3J 首跑：

```text
mIoU  -0.14pp
Base  +1.06pp
Novel -0.47pp
HM    -0.19pp
```

ScanNet200 的结论是：v3J 的正向性复跑成立，但不是逐点稳定复制。首跑更偏 Novel，复跑更偏 Base；两次都高于官方 baseline 的 mIoU/Novel/HM。按现在的 Novel/HM 优先口径，ScanNet200 可以接受 Base 小幅低于官方 baseline，因为 HM 仍然上涨。

### 2.2 ScanNet++

| 方法 | mIoU | Base | Novel | HM | mAcc | allAcc | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| 官方 baseline paper | 0.3702 | 0.6005 | 0.2166 | 0.3182 | - | - | 论文主基线 |
| P0 logging-only regis1 | 0.3713 | 0.5939 | 0.2230 | 0.3242 | 0.5053 | 0.7960 | no-entropy 行为 + CQG 统计 |
| v3J 首跑 regis1 | 0.3766 | 0.6118 | 0.2198 | 0.3234 | 0.4849 | 0.8047 | `原因分析29` |
| v3J 复跑 regis1 | 0.3848 | 0.6200 | 0.2280 | 0.3334 | 0.5024 | 0.8158 | 本轮完成 |

v3J 复跑相对官方 baseline：

```text
mIoU  +1.46pp
Base  +1.95pp
Novel +1.14pp
HM    +1.52pp
```

v3J 复跑相对 v3J 首跑：

```text
mIoU  +0.82pp
Base  +0.82pp
Novel +0.82pp
HM    +1.00pp
```

ScanNet++ 的结论更强：复跑不但没有回落，反而四项主指标全部提高。它说明 v3J 对 ScanNet++ 不是一次偶然的单点波动，而是处在一个可继续推进的有效区间。

## 3. 系统性原因分析

### 3.1 v3J 不是精确可复现实验，但方向稳定

两次 v3J 使用同样配置、同样旧初始化、同样 bs/chunk，但结果不完全一致。这不异常。当前训练链路仍然包含数据顺序、CUDA kernel、稀疏卷积、pseudo label 动态生成等非完全确定因素，因此同一方法的 regis1 单次结果会有小幅摆动。

关键不是“复跑是否一模一样”，而是方向是否稳定：

```text
ScanNet200：两次都高于官方 baseline 的 mIoU / Novel / HM；
ScanNet++：两次都高于官方 baseline 的 mIoU / Base / Novel / HM，复跑更强。
```

因此 v3J 可以从“有希望的单点”升级为“正式正向候选”，但还不应直接被写成 full5 最终结论。

### 3.2 v3J 的有效点仍是：拦 hard singleton，不压 partial

v3J 相对 v3I 的核心区别没有改变：

```text
v3I：把 base-conflict 当作 partial downweight 信号；
v3J：只阻断 strong base-conflict singleton hard label，partial 保持 1.00。
```

复跑再次支持这个判断。ScanNet++ 的 candidate 更密，partial supervision 是 Novel/HM 的主要来源；如果压 partial，Novel/HM 很容易崩。v3J 保留 partial，只拦少量高风险 singleton hard label，所以能同时避免最尖锐的错误确认，又不掐掉 Novel 学习信号。

### 3.3 HM 对 Novel 更敏感，Base 不应成为唯一保护对象

当前 Base 明显高于 Novel，HM 的变化对 Novel 更敏感。以当前量级近似：

```text
ScanNet200：Base≈0.67，Novel≈0.32，Novel 对 HM 的边际影响约为 Base 的 4 倍；
ScanNet++：Base≈0.62，Novel≈0.23，Novel 对 HM 的边际影响约为 Base 的 7 倍。
```

这意味着：只要 Novel 有稳定提升，允许 Base 小幅下降通常仍能换来 HM 上升。此前过度关注 Base/allAcc，会把一些真正有 HM 潜力的路线过早否掉。

因此下一阶段判断标准改为：

```text
主判据：HM 是否高于官方 baseline，且最好高于 v3J 复跑；
次判据：Novel 是否高于官方 baseline，且最好高于 v3J 复跑；
容忍项：Base 可以低于 v3J 或官方 baseline，但不能把 HM 拖回 baseline 以下。
```

### 3.4 ScanNet200 和 ScanNet++ 的共同机制不是“保 Base”，而是“释放可信 Novel”

ScanNet200 的首跑和复跑在 Base/Novel 之间有摆动，说明它的 candidate 更稀疏，少量 hard/partial 点会影响 trade-off 方向。ScanNet++ 的复跑明显变强，说明 dense candidate 场景下，v3J 的“保留 partial + 拦 hard singleton”更符合数据结构。

这不是两个数据集要走两条路线，而是同一机制的两个表现：

```text
ScanNet200：候选稀疏，收益小，trade-off 摆动更明显；
ScanNet++：候选密集，partial 信号更充分，收益更容易放大。
```

因此下一步仍然保持双数据集同一方法，不做数据集专属优化。

## 4. 下一步路线：v3K Novel/HM-first partial boost

既然现在允许用适度 Base 风险换 Novel/HM，下一轮不应继续只做 Base 防守，而应该测试一个更直接的问题：

```text
strong base-conflict 区域里的 partial candidate，是否不仅“不该被压”，还应该被轻度增强？
```

v3K 的定义：

```text
_base_ = v3J base-singleton-guard
rcpl_cqg_base_reject_mode = "soft_weight"
rcpl_cqg_base_conflict_partial_weight = 1.25
```

含义：

```text
1. 继续阻断 strong base-conflict singleton hard label；
2. 不删除 candidate；
3. 不压 partial；
4. 对 base-conflict partial 点给 1.25 的相对权重；
5. 明确允许 Base 有小幅损失，只看 HM 是否因此上涨。
```

为什么不是更激进的 1.50 或 2.00：

```text
v3I 已经证明 base-conflict 区域很敏感；
如果直接大幅增强，很可能把 false novel partial 放大；
1.25 是一个最小方向验证，不是最终强度搜索。
```

## 5. 执行计划

下一轮挂起：

| 数据集 | config | exp | GPU | 口径 |
|---|---|---|---:|---|
| ScanNet200 | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_boost` | `scannet200_k5_rcpl_cqg_v3_base_singleton_boost_regis1_bs12_chunk32768_20260518_v3k_hmboost` | 0 | bs12/chunk32768/regis1 |
| ScanNet++ | `semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_boost` | `scannetpp_k5_rcpl_cqg_v3_base_singleton_boost_regis1_bs12_chunk32768_20260518_v3k_hmboost` | 5 | bs12/chunk32768/regis1 |

执行记录：

```text
已于 2026-05-18 08:10:53 重新以 detached session 挂起。
chain_state:
exp_chains/cqg_v3_base_singleton_boost_20260518_v3k_hmboost/chain_state.json

launcher PID: 3973730
ScanNet200 auto_resume PID: 3973732
ScanNet++ auto_resume PID: 3973733

第一次 nohup 挂起曾产生一个假 running 状态，未生成 supervisor；
随后已清理临时 debug 单跑，并用 setsid 正式重挂。
```

验收标准：

```text
强通过：
双数据集 HM 都高于 v3J 复跑，Novel 至少不低于 v3J 复跑。

弱通过：
双数据集 HM 都高于官方 baseline，且至少一个数据集高于 v3J 复跑。

失败：
Novel 上涨但 HM 没涨，或 HM 回到官方 baseline 以下。
这种情况说明 partial boost 放大了噪声，应回退到 v3J。
```

后续决策：

```text
若 v3K 强通过：再做一次 regis1 复跑确认，然后考虑 full5；
若 v3K 弱通过：先不 full5，调低 boost 到 1.10 或回到 v3J；
若 v3K 失败：保留 v3J 作为当前最稳 CQG 线上干预，转回 candidate-quality 离线分析。
```
