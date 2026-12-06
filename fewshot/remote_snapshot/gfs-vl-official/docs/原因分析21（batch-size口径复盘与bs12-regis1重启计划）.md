# 原因分析21：batch size 口径复盘与 bs12 regis1 重启计划

生成时间：2026-05-16

本文承接 `原因分析18`、`原因分析19`、`原因分析20`。这次专门复盘训练 batch size 口径：凡是训练 `batch_size != 12`、或完整链中混入非 12 的最终 attempt，本轮都不再作为强结论，只作为参考信号。原文 baseline 已经和论文原文对照过，仍作为可用基线。

## 1. 先说修正后的结论

第一，`原因分析18` 里最乐观的 `CQG-v3D base-soft-quota regis1` 结论需要降级。它的数据源不是 bs12：

```text
ScanNet200 v3D probe: ...attempt03_bs3_chunk32768/train.log
ScanNet++  v3D probe: ...attempt13_bs4_chunk32768/train.log
```

因此，`ScanNet++ regis1 第一次明显超过 baseline` 不能继续作为强结论，只能写成“小 batch/恢复轨迹下出现过的参考信号”。

第二，当前最干净、可以直接作为 bs12 口径主证据的是 `原因分析19` 的旧初始化复跑：

```text
CQG-v3D base-soft-quota full5 legacyinit bs12
ScanNet200: 0.4009 / 0.6829 / 0.3258 / 0.4410 / 0.5490 / 0.8177
ScanNet++ : 0.3721 / 0.5975 / 0.2219 / 0.3235 / 0.4866 / 0.8089
```

这组结果说明：v3D 在 ScanNet200 上超过 baseline，但在 ScanNet++ 上仍低于 baseline。它不能证明 quota 是跨数据集稳定突破。

第三，`原因分析20` 的 v3E teacher-agreement probe 是 bs12，负结论仍然有效：

```text
ScanNet200 regis1: 0.3962 / 0.6761 / 0.3215 / 0.4358 / 0.5527 / 0.8081
ScanNet++  regis1: 0.3543 / 0.5748 / 0.2072 / 0.3046 / 0.4495 / 0.8088
```

它说明 point-level teacher-agreement 继续过滤 candidate 并不是下一条主线。

第四，当前不应该继续 full5。下一步只做双数据集 `regis1` 的 bs12 probe，确认新机制在原文 batch 口径下是否真的有正信号。

## 2. batch size 证据复盘

| 实验/结论 | 结果用途 | batch size 复盘 | 当前证据等级 |
|---|---|---|---|
| 原文 baseline full5 | 主基线 | 已和论文原文对照；本轮继续使用 | 强结论 |
| 早期 clean baseline / clean RCPL | 历史排错 | 有 bs8 归档日志 | 参考 |
| Entropy-lite ScanNet200 full5 | 历史路线参考 | `原因分析10` 明确 regis2/regis3/regis5 最终含 bs4，regis3 还有 rebatch 轨迹 | 参考，不再作强排名 |
| Risk-Gated Entropy v2 full5 | 历史路线参考 | 脚本目标 bs12，但 configs 中存在 bs2/3/4/5/7/9 fallback 记录；当前服务器缺完整 final attempt state | 参考/待最终 attempt 复核 |
| CQG-v3 no-entropy full5 | 重要历史参考 | 目标口径是 bs12，且关键 configs 有 bs12；但当前服务器缺完整 supervisor_state，另有 bs2/3/5 fallback config 痕迹 | 高价值参考，写最终强结论前需补 manifest |
| v3B hard-reject regis1 | probe | 数据源为 bs12 | bs12 probe，可作机制参考 |
| v3C base-soft regis1 | probe | ScanNet200 为 bs12；ScanNet++ 经多次 OOM/rebatch 后最终 bs12/chunk1024，轨迹复杂 | 参考，不作强结论 |
| v3D regis1，原因18 | 关键乐观 probe | ScanNet200 bs3；ScanNet++ bs4 | 降级为参考 |
| v3D full5，原因19 | 当前最干净 v3D 结论 | legacy init，final_batch_size=12，无 OOM | 强结论 |
| v3E regis1，原因20 | 负向 probe | legacy init，bs12 | 强 probe 结论 |
| 当前 v3F full5 链 | 未完成 | 正在 bs12 训练，但 full5 决策基于旧证据等级，需要停止 | 无结论 |

这里的核心变化是：以前把 `原因分析18` 的 v3D probe 当作“强信号”，现在必须改成“参考信号”。真正同口径的结果是 `原因分析19` 的 bs12 full5。

## 3. 为什么 batch size 会让结果差这么多

这不是单纯的“显存参数”。在当前训练脚本里，epoch 数固定为 20，batch size 变小会带来三个系统性变化。

第一，优化步数会变多。`bs=4` 相比 `bs=12`，每个 epoch 的 iteration 大约增加 3 倍；`bs=3` 则约 4 倍。也就是说，小 batch 不是只改变梯度噪声，而是在同样 20 epoch 下给了模型更多 optimizer step。

第二，梯度噪声和 candidate 进入轨迹会变。RCPL/CQG 的 candidate 很稀薄，许多统计只在小比例点上起作用。小 batch 会改变每一步里 partial/hard 的比例、candidate 组合和 loss 波动，从而影响最终决策边界。

第三，OOM fallback/rebatch 会改变训练路径。中途降 bs、恢复 bs、改变 chunk size、从 checkpoint 恢复，都会让数据顺序、学习率时间点和 checkpoint 写入时机与纯 bs12 训练不同。

因此，`bs3/bs4` 跑出的高分不能简单理解成“方法更强”。更合理的解释是：

```text
它可能混入了更多优化步数、更强梯度噪声、以及恢复轨迹带来的偶然正则化。
```

这类结果有启发价值，但不能和原文 bs12 baseline 直接公平比较。

## 4. 对原因分析18-20的修正

### 4.1 原因分析18

需要修正的强表述：

```text
ScanNet++ v3D regis1 明显超过 baseline；
v3D 是目前最有希望的下一主线；
class quota 第一次证明 ScanNet++ 可以明显转正。
```

新的写法应该是：

```text
v3D 在 bs3/bs4 小 batch 轨迹下出现过很好的 regis1 信号；
该信号说明 quota/分布约束值得研究；
但它不能作为 bs12 原文口径下的强结论。
```

### 4.2 原因分析19

原因分析19 的 bs12 full5 结果仍是当前 v3D 的主要证据。它把原因分析18的乐观信号校正为：

```text
ScanNet200: v3D bs12 full5 可超过 baseline，但不是明显突破；
ScanNet++ : v3D bs12 full5 仍低于 baseline；
结论     : quota 有参考价值，但不应直接扩成最终主线。
```

### 4.3 原因分析20

v3E 的负结论不受本次 batch size 审计影响，因为它是 bs12。需要修正的是下一步动作：不再直接启动 v3F full5，而是先做 v3F regis1。

## 5. 修正后的当前路线

当前可以保留的强判断是：

```text
1. 原文 baseline 可以继续作为主要对照。
2. v3D bs12 full5 没有证明 ScanNet++ 转正。
3. v3E bs12 regis1 证明 point-level teacher-agreement 不是答案。
4. 非 bs12 的漂亮 probe 只能作为“可能存在小 batch 优化效应”的线索。
```

当前不能再写的强判断是：

```text
1. v3D 已经在 ScanNet++ 上突破 baseline。
2. class quota 已经被证明是下一主线。
3. Entropy-lite / Risk-Gated v2 / no-entropy 的历史排名可以不看 batch 口径直接排序。
```

更稳的判断是：

```text
下一步应先做小成本、同口径、双数据集 regis1 probe；
如果 regis1 在 bs12 下都不能过关，就不扩 full5；
只有 bs12 regis1 过关后，才补 full5。
```

## 6. 下一步实验计划

下一步只跑：

```text
CQG-v3F base-evidence-soft-keep regis1
ScanNet200 + ScanNet++
legacy init
默认训练 bs=12
OOM fallback/recovery 只作为救场；若最终不是 bs12，则自动降级为参考
```

为什么仍然选 v3F：

```text
v3F 不依赖原因分析18的“bs4高分”作为强证据；
它是一个隔离实验，用来回答 base-soft keep 本身是否有用；
它不加 quota、不加 teacher-agreement 硬过滤、不做数据集/类别 special case；
它能直接检验：保留 candidate 覆盖、只软降 base-conflict partial loss，在 bs12 下是否仍健康。
```

验收口径：

| 数据集 | 最低要求 | 更强要求 |
|---|---|---|
| ScanNet200 | 不明显低于 baseline / v3D bs12 regis1 | 接近或超过 no-entropy regis1 |
| ScanNet++ | 超过 v3D bs12 regis1 的 0.3569/0.2115/0.3092 | 接近 baseline regis1 或 no-entropy regis1 |

如果 v3F regis1 失败，下一步不继续 point-level gate，而是进入真正的 region/superpoint consistency 或离线 teacher cache。

## 7. 立即执行事项

1. 停止当前 `v3F full5` 双数据集训练链，避免 regis1 后自动继续跑 regis2-5。
2. 用新增的 `--regis-list regis1` 启动双数据集 regis1-only 链。
3. 新链只在 regis1 完成后停止，等待结果复盘。

## 8. 数据来源

非 bs12、高分 probe 来源：

```text
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_base_soft_quota_regis1_from_lossfix_gpu0bs4_resume_20260514_attempt03_bs3_chunk32768/train.log
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_base_soft_quota_regis1_from_baseline_gpu0bs4_resume_20260514_attempt13_bs4_chunk32768/train.log
```

bs12 v3D full5 来源：

```text
exp_chains/cqg_v3_base_soft_quota_full5_legacyinit_bs12_20260515_scannet200_gpu0/chain_state.json
exp_chains/cqg_v3_base_soft_quota_full5_legacyinit_bs12_20260515_scannetpp_gpu5/chain_state.json
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_base_soft_quota_regis*_full5_legacyinit_bs12_20260515_attempt01_bs12_chunk32768/train.log
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_base_soft_quota_regis*_full5_legacyinit_bs12_20260515_attempt01_bs12_chunk32768/train.log
```

bs12 v3E 来源：

```text
gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_cqg_v3_teacher_agreement_regis1_full5_legacyinit_bs12_20260515_v3e_attempt01_bs12_chunk32768/train.log
gfs-vl-rcpl-incremental-exp/exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_teacher_agreement_regis1_full5_legacyinit_bs12_20260515_v3e_attempt01_bs12_chunk32768/train.log
```

一句话总结：这次复盘后，最重要的变化不是换一个新方法，而是把证据边界重新画清楚。小 batch 高分可以给方向感，但不能替代 bs12 原文口径；下一步只跑 bs12 regis1，先确认信号，再决定是否 full5。
