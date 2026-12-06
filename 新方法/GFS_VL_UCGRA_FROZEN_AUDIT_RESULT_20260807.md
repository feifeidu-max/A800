# GFS-VL UCGRA Frozen Audit 实验结果

> 日期：2026-08-07  
> 数据：ScanNet200，5-shot，`regis1`，312 个 validation scenes  
> 设备：仅使用物理 GPU `4,5,6,7`  
> 状态：F0--F5 frozen audit 已完成；matched full20 未启动

## 1. 执行范围

本轮严格复用已有 Adapter checkpoint，不重训 baseline，不训练 student。所有 variant 均使用：

```text
evaluation_data_key = val
world_size = 4
points = 34,219,919
parameter_count = 5,704
Adapter rank/shared_dim/KNN = 8/64/8
```

固定资产：

```text
Adapter:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
ucgra_v1_support_full_k5_regis1_20260807_run1/novel_class_adapter_ucgra_v1_last.pth
SHA256: 6da65122012ef589f0ae26470be2f23c8b713497bda1f8ac709ba2d40a532926

held-out config SHA256:
3ba140c79e7635a091210680e45150cbf1b8622c8cf705747454e1002081a649

variant runner SHA256:
4275723d575c9be71c54648120908b7bfd3352da4b7344f836fd02a23497a64
```

## 2. F0--F5 结果

| Variant | 开关 | Raw membership recall | Pre-PS membership recall | Δ pp | Raw exact recall | Pre-PS exact recall | Δ pp |
|---|---|---:|---:|---:|---:|---:|---:|
| F0 | no-op control | 0.650642 | 0.650642 | 0.000 | 0.547849 | 0.547849 | 0.000 |
| F1 | identity residual | 0.650642 | 0.650642 | 0.000 | 0.547849 | 0.547849 | 0.000 |
| F2 | calibrated residual | 0.650642 | 0.650642 | 0.000 | 0.547849 | 0.548775 | +0.093 |
| F3 | + Base-to-Novel proposal | 0.650642 | 0.657725 | +0.708 | 0.547849 | 0.554566 | +0.672 |
| F4 | + PTv3 affinity/reweight | 0.650642 | 0.657725 | +0.708 | 0.547849 | 0.554566 | +0.672 |
| F5 | + capacity-preserving bridge | 0.650642 | 0.657725 | +0.708 | 0.547849 | 0.554566 | +0.672 |

F5 的 PS/AI 结果：

| Stage | Novel membership recall | Novel exact recall | Base→Novel FP rate |
|---|---:|---:|---:|
| Original raw VLM | 0.650642 | 0.547849 | 0.111479 |
| Adapter pre-PS | 0.657725 | 0.554566 | 0.114135 |
| Original PS | 0.649558 | 0.547594 | 0.111469 |
| Adapter PS | 0.656669 | 0.554321 | 0.114126 |
| Original AI | 0.912141 | 0.671002 | 0.111469 |
| Adapter AI | 0.916793 | 0.677240 | 0.114126 |

## 3. Gate 检查

| 检查项 | 结果 | 门槛 | 判定 |
|---|---:|---:|---|
| `origin_segment` 对齐 | 312/312，100% | 100% | 通过 |
| hard target changes | 0 | 0 | 通过 |
| final hard target changes | 0 | 0 | 通过 |
| candidate count=1 partial violation | 0 | 0 | 通过 |
| Raw Novel membership Δ | +0.708 pp | >0 | 通过 |
| Known-point benefit/harm | 48,181/55,227 = 0.872 | >=1.5 | **失败** |
| Post-AI benefit/harm | 55,078/16,805 = 3.277 | >=1.2 | 通过 |
| Base→Novel FP 增量 | +0.266 pp | <=0.30 pp | 通过 |
| Adapter-supported partial mass ratio | 0.132821 | >=0.05 | 通过 |
| Known-Novel bridge evidence | 3,987 | >0 | 通过 |
| Bridge merge points | 0 | 需形成可消费 candidate | **失败/瓶颈** |

审计报告没有单独序列化 `hard_checksum_delta` 字段，但 pointwise `hard_target_changes=0` 且 `final_hard_target_changes=0`，因此本轮可推导 checksum delta 为 0；后续如需独立审计字段，应在 audit report 中显式输出 before/after checksum。

## 4. GPU 与等待器证据

F2--F5 均在启动后使用 `wait_remote_experiment.py`，并通过初始负载门槛：

| Variant | 等待器观察到的 GPU4/5/6/7 利用率 | `done` | Marker |
|---|---|---:|---|
| F2 | 66% / 50% / 50% / 50% | 0 | 4/4 |
| F3 | 61% / 41% / 48% / 48% | 0 | 4/4 |
| F4 | 57% / 44% / 51% / 57% | 0 | 4/4 |
| F5 | 52% / 50% / 48% / 49% | 0 | 4/4 |

F1 审计本身在 SSH 启动会话超时前后快速完成；其四个 activity marker 均记录了物理 GPU4、5、6、7，随后使用等待器完成 `done=0` 收尾核对。F0--F5 结束后无本实验残留训练进程。GPU5 的 5.5 GiB 占用属于其他用户，未被修改。

## 5. 实验决定

本轮不启动 `regis1` matched full20。原因不是 OOM 或代码崩溃，而是 F5 未通过 full20 entry gate：

1. Adapter 确实改善了 pre-PS Novel membership 和 exact recall；
2. 改善主要来自 Base-to-Novel proposal；
3. known-point 误伤仍高于收益，benefit/harm 仅为 `0.872`；
4. bridge 虽产生 `3,987` 个 evidence points，但没有 merge candidate，`adapter_bridge_partial_loss_mass=0`；
5. 因而当前 evidence 尚未稳定转化为 student 可消费的新增监督。

本轮正式 baseline 仍为：

```text
mIoU-B = 0.6768
mIoU-N = 0.3309
mIoU-A = 0.4037
HM     = 0.4445
```

UCGRA 本轮没有 full20，因此没有可报告的最终 `mIoU-B/N/A/HM`，不能把 frozen pseudo-label 增益声称为最终分割增益。

## 6. 产物路径

每个 variant 的报告：

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
ucgra_v1_val_F{0..5}_k5_regis1_20260807_run*/v3u_fusion_frozen_quality_audit.json
```

日志目录：

```text
/duqifei/duqifei/fewshot/logs/ucgra_v1_val_F{0..5}_k5_regis1_20260807_run*/
```

本地报告副本：

```text
.ucgra_F0_report.json
.ucgra_F1_report.json
.ucgra_F2_report.json
.ucgra_F3_report.json
.ucgra_F4_report.json
.ucgra_F5_report.json
```

## 7. 后续允许的方向

不得直接启动 full20，也不得通过增大 rank、放宽 bridge 阈值或把单个 proposal 变成 singleton 来绕过门槛。下一版本若继续，应先实现 class-conditioned selective residual 或修复 candidate bridge 的合法 merge/消费路径，然后使用新的 source hash、checkpoint 和 tag，从 P0、P1、P2 重新审计。
