# active_5ep20ep 数据补全报告

## 1. 原始状态
- 原始 paired 账本共 96 行，run_status 分布：{'success': 40, 'not_executed_evidence_missing': 25, 'meta_backfill_full20_no5epckpt': 22, 'short5_only_missing_full20': 5, 'meta_backfill_full20': 4}。
- 5ep 路由输入完整行数：49/96。
- 20ep 标签完整行数：96/96。
- 当前可直接用于 5ep->20ep 监督训练的行数：49/96。

## 2. 无 GPU 修复结果
- 已对 96 行统一补齐 reference lookup、delta_HM_20ep、base_drop_20ep、utility_20ep、y_improve_20ep、budget_tier_label。
- 通过 reference merge / pool-level final metrics 修复 reference 的行数：96。
- 通过 historical/oracle 20ep 标签回填的 short5 行数：5。
- 可作为 strict active 主训练样本的行数：40。
- 可作为 extended reconstructed 样本的行数：9。
- 仍需补跑 5ep 的行数：22。
- 仍需完整补跑 5ep->20ep 的行数：25。

## 3. 行来源分层
- source_type 分布：{'active_success': 40, 'label_only_oracle_no5ep': 25, 'reconstructed_20ep_only_backfill': 22, 'reconstructed_20ep_from_oracle': 5, 'extended_backfill_full20_with_5ep': 4}。
- `active_success` 表示 active_5ep20ep 任务链真正跑通，5ep 输入与 20ep 标签都来自当前任务链。
- `extended_backfill_full20_with_5ep` 表示 5ep 特征与 20ep 标签都能从既有候选池证据恢复，但不是 strict active continuation。
- `reconstructed_20ep_from_oracle` 表示 5ep 特征存在，但 20ep active continuation 缺失，当前用 oracle/historical 20ep 标签回填。
- `reconstructed_20ep_only_backfill` 与 `label_only_oracle_no5ep` 仍缺 route-time 5ep 证据，因此不能进入 learned router 训练。

## 4. GPU 与调度证据
- queue 中推荐 GPU 仅出现 6/7：True。
- 每张 GPU 对应的数据集分布：{'6': ['scannet200', 'scannetpp'], '7': ['scannet200', 'scannetpp']}。
- 当前 artifacts/history 证明 40 条 active success 任务生成了真实 continuation 记录；但对缺 5ep 的剩余行，盘上没有新的 short5 exp 目录、checkpoint 或 active continuation 成功证据。
- 因此，本次收尾报告只能确认计划层面严格限制 GPU6/7；无法把不存在的 5ep 训练证据伪装成已完成。

## 5. 仍未补全的行
- `needs_completion_remaining.csv` 共 47 行，已逐行写明 `failure_reason`、`repair_action`、`execution_attempts` 和 `gpu_slot`。
- k5_scannet200_regis1_c01: meta_backfill_full20_no5epckpt / pending_5ep_rerun_same_config / 20ep label exists, but no 5ep diagnostic/checkpoint was found for route-time input reconstruction
- k5_scannet200_regis1_c02: meta_backfill_full20_no5epckpt / pending_5ep_rerun_same_config / 20ep label exists, but no 5ep diagnostic/checkpoint was found for route-time input reconstruction
- k5_scannet200_regis1_c04: meta_backfill_full20_no5epckpt / pending_5ep_rerun_same_config / 20ep label exists, but no 5ep diagnostic/checkpoint was found for route-time input reconstruction
- k5_scannet200_regis1_c05: meta_backfill_full20_no5epckpt / pending_5ep_rerun_same_config / 20ep label exists, but no 5ep diagnostic/checkpoint was found for route-time input reconstruction
- k5_scannet200_regis1_c06: meta_backfill_full20_no5epckpt / pending_5ep_rerun_same_config / 20ep label exists, but no 5ep diagnostic/checkpoint was found for route-time input reconstruction
- k5_scannet200_regis2_c01: meta_backfill_full20_no5epckpt / pending_5ep_rerun_same_config / 20ep label exists, but no 5ep diagnostic/checkpoint was found for route-time input reconstruction
- k5_scannet200_regis2_c02: not_executed_evidence_missing / pending_full_5ep20ep_chain / 20ep candidate label can be projected from oracle table, but no 5ep diagnostic/checkpoint exists in active artifacts or exp dirs
- k5_scannet200_regis2_c04: not_executed_evidence_missing / pending_full_5ep20ep_chain / 20ep candidate label can be projected from oracle table, but no 5ep diagnostic/checkpoint exists in active artifacts or exp dirs
- k5_scannet200_regis2_c05: not_executed_evidence_missing / pending_full_5ep20ep_chain / 20ep candidate label can be projected from oracle table, but no 5ep diagnostic/checkpoint exists in active artifacts or exp dirs
- k5_scannet200_regis2_c06: not_executed_evidence_missing / pending_full_5ep20ep_chain / 20ep candidate label can be projected from oracle table, but no 5ep diagnostic/checkpoint exists in active artifacts or exp dirs
- k5_scannet200_regis3_c01: meta_backfill_full20_no5epckpt / pending_5ep_rerun_same_config / 20ep label exists, but no 5ep diagnostic/checkpoint was found for route-time input reconstruction
- k5_scannet200_regis3_c02: not_executed_evidence_missing / pending_full_5ep20ep_chain / 20ep candidate label can be projected from oracle table, but no 5ep diagnostic/checkpoint exists in active artifacts or exp dirs
- k5_scannet200_regis3_c04: not_executed_evidence_missing / pending_full_5ep20ep_chain / 20ep candidate label can be projected from oracle table, but no 5ep diagnostic/checkpoint exists in active artifacts or exp dirs
- k5_scannet200_regis3_c05: meta_backfill_full20_no5epckpt / pending_5ep_rerun_same_config / 20ep label exists, but no 5ep diagnostic/checkpoint was found for route-time input reconstruction
- k5_scannet200_regis3_c06: not_executed_evidence_missing / pending_full_5ep20ep_chain / 20ep candidate label can be projected from oracle table, but no 5ep diagnostic/checkpoint exists in active artifacts or exp dirs

## 6. 是否可以训练 learned router
- 还不可以按目标口径启动 learned router 正式训练，因为仍有 47 行缺少 route-time 5ep 证据。
- 当前可以安全使用 `main_train_active.csv` 与 `extended_train_reconstructed.csv` 做分析或小规模预实验，但这不等同于完成了 96 行严格口径的数据补全。
