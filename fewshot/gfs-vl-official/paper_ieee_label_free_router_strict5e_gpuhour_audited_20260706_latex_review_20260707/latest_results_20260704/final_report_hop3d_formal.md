# HOP3D formal repair report

生成时间：2026-07-04

## 结论

本轮已经完成 HOP3D formal repair 的 ScanNet200 5-shot full5 正式修复实验。正式 Phase-1、gradient basis、Phase-2 regis1-regis5 均来自新训练，不再使用 smoke Phase-1 checkpoint。官方默认 `w_orth=0.1` 在本机四卡上 `bs16` OOM，因此正式精度采用 `bs8 fallback`；这一点会影响与论文官方数值的绝对可比性，必须在论文或报告中主动说明。

HOP3D official default full5 平均结果为：

- mIoU=0.4046 ± 0.0053
- Base=0.6704 ± 0.0070
- Novel=0.3337 ± 0.0053
- HM=0.4456 ± 0.0059

相对当前有效本地 GFS-VL Route32 baseline HM=0.4242，HOP3D full5 HM 提升 2.14pp。相对 GFS-VL paper reference HM=0.4312，提升 1.44pp。旧的 `baseline_original full5` 仍应标记为错误 batch size 下的 invalid 数据，不得用于对比。

## Full5 metrics

| split | mIoU | Base | Novel | HM | cost role |
|---|---:|---:|---:|---:|---|
| regis1 | 0.4013 | 0.6647 | 0.3311 | 0.4420 | official w_orth=0.1 |
| regis2 | 0.4079 | 0.6722 | 0.3375 | 0.4493 | official w_orth=0.1 |
| regis3 | 0.4019 | 0.6636 | 0.3321 | 0.4426 | official w_orth=0.1 |
| regis4 | 0.3996 | 0.6704 | 0.3274 | 0.4399 | official w_orth=0.1 |
| regis5 | 0.4123 | 0.6810 | 0.3406 | 0.4541 | official w_orth=0.1 |
| mean | 0.4046 | 0.6704 | 0.3337 | 0.4456 | full5 mean |
| std | 0.0053 | 0.0070 | 0.0053 | 0.0059 | sample std |

`w_orth=0` 只作为 regis1 时间探针：regis1 mIoU=0.4114, Base=0.6645, Novel=0.3439, HM=0.4532。它不能被写成 HOP3D exhaustive best，也不能作为主精度。

## Cost accounting

| item | GPU-hours | status |
|---|---:|---|
| Formal Phase-1 | 44.1744 | measured |
| Phase-2 regis1 official w_orth=0.1 | 31.8278 | measured bs8 fallback |
| Phase-2 regis1 probe w_orth=0 | 31.4600 | measured probe |
| Phase-2 regis1 estimated five-config sweep | 158.2194 | estimated |
| Phase-2 official default full5 | 157.1889 | measured |
| Phase-2 full5 estimated five-config sweep | 785.9444 | estimated |
| End-to-end official default full5 | 201.3633 | measured Phase-1 + measured default full5 |
| End-to-end estimated five-config full5 | 830.1189 | measured Phase-1 + estimated sweep |

regis1 的 `w_orth=0.1` 与 `w_orth=0` 两次完整 Phase-2 训练耗时差异为 1.16%，支持“只改变 `w_orth` 时训练成本近似固定”的估算假设。五配置成本仍是估算，不是实际完成 exhaustive search。

## Provenance

- Formal result dir: `/duqifei/duqifei/fewshot/results/hop3d_formal_repair_20260701`
- Metrics: `metrics_hop3d_per_split.csv`
- Costs: `gpu_hours_hop3d_formal.csv`
- Provenance: `result_provenance_hop3d.csv`
- Manifest: `candidate_manifest_hop3d_formal.json`
- Logs: `logs_formal/`

所有完成的正式任务均有 `.exit=0` 和 `.end` 标记；`bs16` 探针有 `.exit=1`，原因是 CUDA OOM，已单独保留为可审计失败记录。
