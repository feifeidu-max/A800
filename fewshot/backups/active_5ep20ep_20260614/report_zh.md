你现在是我的实验工程助手。请通过 `ssh 800` 连接远程服务器，进入 `fewshot` 项目目录，完成 LiBRA-3D learned meta-router 的 96 条 paired 5ep/20ep 数据补全任务。

当前不要训练 learned router。目标是先把 `outputs/meta_router/active_5ep20ep/paired_5ep20ep_records.csv` 中的 96 行全部补成可用于 5ep→20ep 训练的数据。每一行最终必须同时具备：

5ep 输入：

* delta_novel_mass_5ep
* delta_entropy_5ep
* delta_abs_margin_5ep
* base_to_novel_ratio_5ep
* high_conf_base_flip_ratio_5ep
* disagreement_ratio_5ep
* candidate metadata / support-query statistics if available

20ep 标签：

* candidate_HM_20ep
* candidate_Base_20ep
* candidate_Novel_20ep
* candidate_mIoU_20ep
* reference_HM / reference_Base / reference_Novel
* delta_HM_20ep
* base_drop_20ep
* utility_20ep
* budget_tier_label

核心原则：5epoch diagnostics 是 learned router 的 route-time 输入；20epoch final metrics 只能作为离线监督标签，不能作为 route-time feature。不要把 dataset id、split id、query/test labels、20ep HM/Base/Novel、delta_HM、utility 当作模型输入。

任务 1：完整性审计
读取：
`paired_5ep20ep_records.csv`
`meta_candidates_augmented.csv`
`active_5ep20ep_queue.csv`
以及旧的 `meta_candidates.csv`、`old_gate_replay.csv`、baseline/reference metric logs。
先为 96 行逐行判断：

* 是否有完整 5ep diagnostics；
* 是否有 5ep checkpoint/log；
* 是否有 20ep HM/Base/Novel/mIoU；
* 是否能找到 reference HM/Base/Novel；
* 是否能计算 delta_HM/base_drop/utility/budget_tier；
* 当前 run_status 属于 success、meta_backfill_full20、meta_backfill_full20_no5epckpt、short5_only_missing_full20、not_executed_evidence_missing 中哪一类。

任务 2：先做无 GPU 数据修复
优先修复已有 candidate_HM_20ep 但 delta_HM_20ep / utility_20ep / budget_tier_label 为 NaN 的行。
建立 reference lookup，优先按 `pool_id`，其次按 dataset+shot+regis 匹配 reference_HM/Base/Novel/mIoU。
重新计算：

* delta_HM_20ep = candidate_HM_20ep - reference_HM
* base_drop_20ep = max(0, reference_Base - candidate_Base_20ep)
* delta_Novel_20ep = candidate_Novel_20ep - reference_Novel
* utility_20ep = delta_HM_20ep - 0.001 * full_candidate_gpu_hours - 0.25 * base_drop_20ep
* y_improve_20ep = 1 if delta_HM_20ep > 0.002 else 0
* budget_tier_label：根据 delta_HM、utility、base_drop、pool 内 utility rank 构造，不能复制 fixed gate decision。

任务 3：补全缺失训练证据
目标是让全部 96 行都可用。按优先级处理：

A. `short5_only_missing_full20`：已有 5ep，缺 20ep。
从对应 5ep checkpoint 继续到 20epoch，跑 full evaluation，解析 HM/Base/Novel/mIoU，并计算 label。

B. `not_executed_evidence_missing`：缺完整执行证据。
完整执行 5ep→20ep：先训练到 5epoch，提取 5ep diagnostics；再从同一 checkpoint 继续到 20epoch，跑 full evaluation，计算 label。

C. `meta_backfill_full20_no5epckpt`：已有 20ep full metrics，但缺严格 5ep 输入。
优先补跑相同 config 的 5epoch，提取 5ep diagnostics，然后用已有 20ep metrics 作为标签。标记为 `reconstructed_5ep_backfill20`。如发现 20ep metric 不可信或无法匹配 reference，再重跑完整 5ep→20ep。

D. `meta_backfill_full20`：检查并补齐 label，作为 extended_train，不要混成 strict active 主样本。

任务 4：GPU 使用规则、四并发机制与数据集混合调度
只有在确实需要补 5ep 或 20ep 时才启动训练。GPU 只能使用 6 和 7。每个训练命令必须显式设置：
`CUDA_VISIBLE_DEVICES=6` 或 `CUDA_VISIBLE_DEVICES=7`。

服务器 GPU6/7 均为 80G 显存，实测每张卡可以同时跑 2 个任务。因此允许采用两卡四并发：

* GPU6 最多同时运行 2 个 candidate 任务；
* GPU7 最多同时运行 2 个 candidate 任务；
* 全局最多同时运行 4 个 candidate 任务；
* 不允许使用 GPU0–5 或其他 GPU；
* 不允许单卡超过 2 个训练任务；
* 如果显存、utilization 或日志显示过载、OOM、明显降速，则自动降级为每卡 1 个任务或暂停新任务提交。

数据集混合调度规则：

* 每张 GPU 的两个并发 slot 尽量混合 ScanNet200 和 ScanNet++；
* 理想状态是 GPU6 同时跑 1 个 ScanNet200 + 1 个 ScanNet++，GPU7 也同时跑 1 个 ScanNet200 + 1 个 ScanNet++；
* 全局四并发理想状态是 2 个 ScanNet200 + 2 个 ScanNet++；
* 不要让某一张 GPU 长时间只跑单一 dataset，除非待补队列中另一 dataset 已经没有 runnable candidate；
* 每次选择下一个 candidate 时，优先补齐当前 GPU 上缺失的数据集类型；
* 如果 GPU6 当前已有 ScanNet200，则 GPU6 的下一个 slot 优先选择 ScanNet++；
* 如果 GPU7 当前已有 ScanNet++，则 GPU7 的下一个 slot 优先选择 ScanNet200；
* 全局也要监控两个 dataset 的剩余量和完成量，尽量让 ScanNet200 与 ScanNet++ 的 completed count 接近；
* 如果某个 dataset 的 runnable candidates 已经耗尽，才允许剩余 GPU slot 跑另一个 dataset；
* 所有偏离混合调度的情况必须在最终报告中说明原因。

调度方式：

* 优先从 `needs_completion_remaining.csv` 或当前待补队列中取高优先级 candidate；
* 在 priority_score 相近时，优先选择能改善 GPU slot dataset balance 的 candidate；
* 按 GPU6 slot1、GPU6 slot2、GPU7 slot1、GPU7 slot2 轮转分配；
* 但轮转时必须考虑 dataset balance，不要机械地把同一 dataset 堆到同一张卡；
* 每启动一个任务后，必须用 `nvidia-smi` 或已有 monitor 确认对应 GPU 上出现训练进程、显存占用和 utilization；
* 只有确认该任务确实产生 GPU 负载后，才把它标记为 running；
* 四个 slot 都有任务后，再使用 `wait_remote_experiment.py` 阻塞等待任务完成或状态变化；
* 不要 busy-loop，不要一直刷新日志；
* 如果某个任务失败、GPU 没负载、路径错误或日志报错，先修复；无法修复则记录失败原因，释放该 slot，继续下一个 candidate。

等待规则：

* `wait_remote_experiment.py` 必须用于等待运行中的任务；
* 进入等待前必须确认 GPU6/7 上至少一个任务有真实负载；
* 若 `wait_remote_experiment.py` 返回 running，不视为完成；
* 若返回 stopped、failed 或 GPU 空闲，立即检查 supervisor_state、train.log 和 checkpoint；
* 成功任务写入 clean records，失败任务写入 failure reason。

最终报告中必须额外说明：

* GPU6/GPU7 各自运行了多少 ScanNet200 和 ScanNet++ 任务；
* 是否实现了每张 GPU 混合 dataset；
* 是否存在某张 GPU 长时间只跑单一 dataset；
* 如果发生不均衡，原因是候选耗尽、失败重跑、命令不可用，还是显存/任务冲突；
* 最终 ScanNet200 与 ScanNet++ 的 completed count 是否接近。

任务 5：输出干净数据集
最终只需要输出这些关键文件：
`outputs/meta_router/active_5ep20ep/paired_5ep20ep_records_clean.csv`
`outputs/meta_router/active_5ep20ep/all_usable_96.csv`
`outputs/meta_router/active_5ep20ep/main_train_active.csv`
`outputs/meta_router/active_5ep20ep/extended_train_reconstructed.csv`
`outputs/meta_router/active_5ep20ep/needs_completion_remaining.csv`
`outputs/meta_router/active_5ep20ep/data_completion_report_zh.md`

给每行增加：

* source_type：active_success_original / active_success_completed_from_short5 / active_success_new_execution / meta_backfill_full20 / reconstructed_5ep_backfill20
* train_eligibility：main_train / extended_train / ablation_only / invalid
* strict_active_pair：true / false
* usable_for_5ep20ep：true / false
* repair_action
* reference_metric_source
* gpu_slot：gpu6_slot1 / gpu6_slot2 / gpu7_slot1 / gpu7_slot2 / none
* execution_attempts
* failure_reason

任务 6：最终中文报告
只写一个中文报告 `data_completion_report_zh.md`，说明：

* 96 行原始状态分布；
* 修复后多少行 usable_for_5ep20ep=true；
* main_train_active 有多少行；
* extended_train_reconstructed 有多少行；
* 仍无法补全的行及原因；
* 哪些行通过 reference merge 修复了 delta_HM/utility；
* 哪些行新跑了 5ep、20ep 或完整 5ep→20ep；
* GPU6/7 是否按两卡四并发执行；
* 每张卡最大并发是否控制在 2 个任务以内；
* 是否确认负载后才进入 wait；
* 是否出现 OOM、过载或降级为低并发；
* 下一步是否已经可以开始训练 learned router。

验收标准：

1. `all_usable_96.csv` 必须包含 96 行。
2. 96 行都应有完整 5ep features 和 20ep labels。
3. 每行都必须有 source_type、train_eligibility、strict_active_pair、usable_for_5ep20ep。
4. 20ep final metrics 只能作为 label，不得进入 route-time feature whitelist。
5. 若仍有无法补全的行，必须在 `needs_completion_remaining.csv` 和中文报告中逐行说明原因。
6. GPU 只能使用 6/7。
7. 允许两卡四并发，但每张 GPU 最多 2 个任务，全局最多 4 个任务。
8. 进入等待前必须确认 GPU6/7 有真实训练负载。
9. 等待训练必须使用 `wait_remote_experiment.py`。
10. 不要开始训练 learned router；本次只做 96 行数据补全。
