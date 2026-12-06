# active_5ep20ep 数据补全报告

## 1. 最终状态
- 原始 paired 账本共 96 行。
- 5ep 路由输入完整行数：96/96。
- 20ep 离线监督标签完整行数：96/96。
- 当前可直接用于 5ep->20ep learned meta-router 监督训练的行数：96/96。
- `needs_completion_remaining.csv` 当前为 0 行。

## 2. 输出文件
- `paired_5ep20ep_records_clean.csv`：96 行完整 clean 账本。
- `all_usable_96.csv`：96 行全部 usable 样本。
- `main_train_active.csv`：40 行 strict active pair 样本。
- `extended_train_reconstructed.csv`：56 行 reconstructed / extended 样本。
- `needs_completion_remaining.csv`：0 行，表示当前没有未补全样本。
- `data_completion_report_zh.md`：本报告。

## 3. 修复与补跑结果
- 已统一补齐 reference lookup、`delta_HM_20ep`、`base_drop_20ep`、`utility_20ep`、`y_improve_20ep` 和 `budget_tier_label`。
- strict active 主训练样本：40 行。
- extended reconstructed 样本：56 行。
- source_type 分布：`reconstructed_5ep_backfill20` 44 行，`active_success` 40 行，`reconstructed_20ep_from_oracle` 5 行，`extended_backfill_full20_with_5ep` 4 行，`unknown` 3 行。
- 最后一批缺 5ep route-time evidence 的样本已全部按相同训练配置补跑 5epoch，并提取 pair diagnostics 后 merge 回 clean 账本。

## 4. GPU 与调度记录
- 全部补跑仅使用 GPU6 和 GPU7。
- 训练命令显式使用 `CUDA_VISIBLE_DEVICES=6/7` 和 `--gpu 6/7`。
- batch 与数据加载相关参数保持原文配置：`batch_size=12`，`batch_size_val=1`，`batch_size_test=1`，`num_worker=0`，`rcpl_similarity_chunk_size=32768`。
- epoch 按本目标使用 short 5epoch 重建 5ep route-time diagnostics；20ep final metrics 只作为离线监督标签使用。
- 调度中先确认 GPU6/7 真实训练负载，再使用 `scripts/wait_remote_experiment.py` 阻塞等待；wait 返回后统一 harvest。
- 最终检查时 GPU6/7 均为空闲，未发现残留 `auto_resume_train.py` 训练进程。

## 5. 输入/标签边界
- 5ep diagnostics 是 route-time 输入，包括 `delta_novel_mass_5ep`、`delta_entropy_5ep`、`delta_abs_margin_5ep`、`base_to_novel_ratio_5ep`、`high_conf_base_flip_ratio_5ep`、`disagreement_ratio_5ep` 以及候选元信息/支持-查询统计。
- 20ep final metrics 仅作为离线监督标签，包括 `candidate_HM_20ep`、`candidate_Base_20ep`、`candidate_Novel_20ep`、`candidate_mIoU_20ep`、`delta_HM_20ep`、`base_drop_20ep`、`utility_20ep` 和 `budget_tier_label`。
- learned router 训练时不得把 dataset id、split id、query/test labels、20ep HM/Base/Novel/mIoU、delta_HM 或 utility 放入 route-time feature whitelist。

## 6. 是否可以进入下一步
- 可以。96 行均具备完整 5ep 输入和 20ep 离线监督标签，下一步可以开始 learned meta-router 训练。
