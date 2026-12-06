# strict active 200 数据扩展收尾报告（用户要求停止版）

生成时间：2026-06-22 03:26:31

## 1. 任务定位

本阶段的目标是为 LiBRA-3D learned meta-router 生成最严格的 same-run 5ep->20ep 监督数据，不是普通 segmentation benchmark，也不是 learned router 训练。每条新增样本必须来自同一 candidate chain：5epoch 短训、保存 5ep checkpoint/log、提取 5ep diagnostics、从同一 5ep checkpoint 继续到 20epoch、完成 full evaluation，并计算 20ep delta_HM/base_drop/utility/budget_tier_label。

用户已明确要求 到此为止，不要训练完 200 条，因此本报告按当前停止状态收尾。原验收标准中的 200 行目标不再继续推进；当前交付物作为 strict active v2 中间数据集使用。

## 2. 当前交付数据规模

- 原 strict active 保留：40 条。
- 新增 strict active 成功入表：98 条。
- 最终 main_train_active_v2.csv 行数：138 / 200。
- 干净 QC-pass 入口 main_train_active_v2_qc_pass.csv 行数：113。
- 新增 strict active QC-pass：96 / 98。
- 主队列 strict_active_200_queue.csv：200 条；reserve 队列：80 条。
- 用户停止时的运行中/待收尾现场已记录到 stopped_by_user_snapshot.csv。

## 3. 质量控制结果

质量审计文件：strict_active_200_quality_audit.csv 和 strict_active_200_invalid_audit.csv。

- raw 入表记录：138 条。
- QC-pass 记录：113 条。
- QC invalid 记录：25 条。
- 新增 raw 记录：98 条；其中新增 QC-pass：96 条。
- QC-pass 记录的 5ep diagnostics 缺失列：无；NaN 计数：无。
- QC-pass 记录的 20ep labels/metrics 缺失列：无；NaN 计数：无。
- strict_active_pair：True: 113。
- usable_for_5ep20ep：True: 113。
- 	rain_eligibility：main_train: 113。

QC 检查项包括：5ep diagnostics 完整、20ep HM/Base/Novel/mIoU 完整、reference metrics 可匹配、delta_HM/base_drop/utility/budget_tier 可计算、strict_active_pair=true、usable_for_5ep20ep=true、	rain_eligibility=main_train。20ep final metrics 只作为离线监督标签保留，不作为 route-time feature 使用。建议 learned-router v2 只使用 main_train_active_v2_qc_pass.csv。

## 4. 覆盖变化

- dataset：final={ scannetpp: 77, scannet200: 61 }；old={ scannet200: 24, scannetpp: 16 }；new={ scannetpp: 61, scannet200: 37 }。
- shot：final={ 1: 116, 5: 22 }；old={ 1: 40 }；new={ 1: 76, 5: 22 }。
- regis：final={ 3.0: 30, 1.0: 29, 4.0: 29, 5.0: 26, 2.0: 24 }；old={ 1.0: 10, 2.0: 9, 3.0: 8, 5.0: 8, 4.0: 5 }；new={ 4.0: 24, 3.0: 22, 1.0: 19, 5.0: 18, 2.0: 15 }。
- family：final={ expansion_cap: 37, classwise_calibration: 36, background_cap_only: 23, support_balanced_lowtail: 22, reference_form: 20 }；old={ expansion_cap: 9, reference_form: 9, background_cap_only: 8, classwise_calibration: 7, support_balanced_lowtail: 7 }；new={ classwise_calibration: 29, expansion_cap: 28, background_cap_only: 15, support_balanced_lowtail: 15, reference_form: 11 }。
- fixed gate decision：final={ REJECT: 61, ACTIVATE: 33, RESERVE: 22, NO_DIAGNOSTIC: 22 }；new={ REJECT: 51, NO_DIAGNOSTIC: 22, RESERVE: 16, ACTIVATE: 9 }。

覆盖摘要另存为 strict_active_200_coverage_summary.csv。

## 5. 候选补充来源

- 新增样本中 fixed gate 为 REJECT/RESERVE 的候选：67 条。
- 新增样本中 learned score/p_improve 相对较高或队列优先级高的候选：18 条。
- 新增样本中 queue reason 指向 missed-positive 周边或 same-pool/near-boundary 的候选：28 条。

这些样本是 learned soft boundary 最有价值的数据来源：它们不是 reconstructed/backfill/full20-only，而是 same-run 5ep->20ep strict continuation。

## 6. 执行状态、失败与停止原因

状态摘要：

- submitted: 225
- success: 97
- failed_diag_rc1: 86
- failed_short5_rc1: 12
- failed_missing_20ep_metric: 12
- externally_running_skip_submit: 2
- stopped_by_user_finalization_full20: 2
- stopped_by_user_finalization_short5: 2
- failed_short5_stopped_missing_artifact_rc241: 1
- failed_full20_stopped_missing_artifact_rc241: 1
- failed_short5_stopped_missing_artifact_rc1: 1
- harvested_existing_success: 1

失败摘要：

- failed_diag_rc1: 86
- failed_short5_rc1: 12
- failed_missing_20ep_metric: 12
- failed_short5_stopped_missing_artifact_rc241: 1
- failed_full20_stopped_missing_artifact_rc241: 1
- failed_short5_stopped_missing_artifact_rc1: 1

主要失败原因是 diagnostic 阶段的 ailed_diag_rc1。日志显示若干 k5 候选的 
eference_checkpoint 解析为 
an，导致 extract_active_5ep_pair_diag.py 尝试读取 /duqifei/duqifei/fewshot/nan。这些失败样本没有进入 QC-pass 训练入口，不会污染 strict active 主训练集。

本次按用户要求停止；正在运行或未完成的任务已停止/记录，不再继续补满 200 条。

## 7. GPU 与等待边界

- 训练期间只允许 GPU6/GPU7；每个训练命令显式使用 --gpu 6/7 和 CUDA_VISIBLE_DEVICES=6/7。
- 调度器支持每卡最多 2 个任务、全局最多 4 个 candidate chain。
- gpu_load_checks.csv 记录 254 次负载检查，其中确认负载 253 次。
- 曾在确认 PID、显存占用、日志推进后再进入 wait_remote_experiment.py 等待；后续脚本补丁增加了外部进程识别、同名实验去重、按真实进程计数 slot、以及 GPU idle 时禁止误阻塞。
- 本次最终收尾时已确认没有 strict_active_200 相关训练/等待进程，GPU6/7 已释放。
- 未观察到 OOM 作为主失败类型；主要异常是 reference checkpoint 为 
an 的 diagnostic 失败。

## 8. 是否可以进入 learned router v2

可以进入 learned router v2 的中间版本训练与审计，但必须保守表述：当前 strict active v2 是 raw 138 条、QC-pass 113 条，不是原计划 200 条。它已经比原始约 40 条 strict-only 数据大幅扩展，且新增成功入表样本均为 same-run 5ep->20ep strict continuation。若后续追求更稳健的 group-held-out learned router 结论，应优先修复 k5 reference checkpoint 映射，再补齐到 200 条。

建议当前使用方式：

1. 将 main_train_active_v2_qc_pass.csv 作为 learned-router v2 的干净训练入口。
2. 保留 main_train_active_v2.csv 和 main_train_active_v2_raw_138.csv 作为停止时完整现场记录。
3. 训练 learned router 时继续禁止 dataset id、split id、20ep final metrics、delta_HM、utility、budget_tier_label 进入 route-time feature。
4. 将 strict_active_200_invalid_audit.csv 作为排除证明。
5. 论文中可保守表述为：strict active pool was expanded from 40 to 138 paired 5ep-to-20ep candidate trajectories under the same-run continuation protocol; the QC-pass subset contains 113 fully validated trajectories.

## 9. 本地备份要求

远程关键交付物位于 outputs/meta_router/strict_active_200/。本地已同步到 Windows 工作区备份目录：D:\Ai\a800\backups\strict_active_200_backup。如需 Linux 风格 /mnt/data/strict_active_200_backup/，当前 Windows Codex 环境没有该挂载点，因此使用本地工作区备份目录作为等效交付位置。

核心文件：

- strict_active_200_queue.csv
- strict_active_200_reserve_queue.csv
- 
ew_strict_active_records.csv
- main_train_active_v2.csv
- main_train_active_v2_raw_138.csv
- main_train_active_v2_qc_pass.csv
- strict_active_200_status.csv
- strict_active_200_failures.csv
- gpu_load_checks.csv
- strict_active_200_quality_audit.csv
- strict_active_200_invalid_audit.csv
- strict_active_200_coverage_summary.csv
- strict_active_200_status_summary.csv
- strict_active_200_failure_summary.csv
- strict_active_200_gpu_summary.csv
- stopped_by_user_snapshot.csv
- strict_active_200_report_zh.md
