# active96 learned meta-router 训练与验证报告

## 数据与特征审计
- clean 表行数：96；usable 行数：96/96。
- strict active：40 行；extended/reconstructed：56 行。
- unknown/running 完整样本已清洗为 manual/repaired 状态，并保留 `source_type_audit_original` 与 `run_status_audit_original`。
- F1/F2/F3/F4 特征数：{'F1': 6, 'F2': 21, 'F3': 24, 'F4': 27}。
- forbidden 特征进入 whitelist 的数量：0。
- `dataset`、`split`、query/test labels、20ep HM/Base/Novel/mIoU、delta_HM、utility、budget_tier_label 均未作为 route-time feature。
- `qcore` 未进入模型输入，只作为 deployment hard mask；本批 96 行 qcore 全为 1，因此 mask 未改变候选。

## 1. strict-only 40 条是否足以超过 fixed gate
- strict-only 最佳 held-out learned router 为 `shallow_tree_router F1`，utility 相对 fixed gate 均值变化 0.0162，top-k retention 变化 0.2917，base-risk 变化 -0.0047。
- 该模型 held-out AUROC=0.800，AUPRC=0.667，budget macro-F1=0.440，GPU cost proxy reduction=0.778。

## 2. all-usable 96 条是否提升泛化
- all-usable 最佳 held-out learned router 为 `budget_multinomial_router F3`，utility 相对 fixed gate 变化 0.0127，top-k retention 变化 -0.0102，base-risk 变化 -0.0040，cost reduction 变化 0.2001。
- 该模型 held-out AUROC=0.912，AUPRC=0.827，ECE=0.172。

## 3. fixed gate 错过的正收益候选
- learned router 在 held-out 预测中激活/保留 fixed gate 未通过但 20ep 正收益的候选记录数：1201。
- `k1_scannetpp_regis1_c06`：source=active_success，family=background_cap_only，delta_HM=0.0308，utility=0.0285，model=gbdt_utility_router F4。
- `k1_scannetpp_regis1_c06`：source=active_success，family=background_cap_only，delta_HM=0.0308，utility=0.0285，model=small_gbdt_router F4。
- `k1_scannetpp_regis1_c06`：source=active_success，family=background_cap_only，delta_HM=0.0308，utility=0.0285，model=gbdt_utility_router F1。
- `k1_scannetpp_regis1_c06`：source=active_success，family=background_cap_only，delta_HM=0.0308，utility=0.0285，model=small_gbdt_router F2。
- `k1_scannetpp_regis1_c06`：source=active_success，family=background_cap_only，delta_HM=0.0308，utility=0.0285，model=shallow_tree_router F2。
- `k1_scannetpp_regis1_c06`：source=active_success，family=background_cap_only，delta_HM=0.0308，utility=0.0285，model=small_gbdt_router F4。
- `k1_scannetpp_regis1_c06`：source=active_success，family=background_cap_only，delta_HM=0.0308，utility=0.0285，model=utility_ridge_router F2。
- `k1_scannetpp_regis1_c06`：source=active_success，family=background_cap_only，delta_HM=0.0308，utility=0.0285，model=shallow_tree_router F1。

## 4. learned soft boundary 的主要信号
- F1 是纯 5ep flow 诊断：novel mass、entropy、margin、base-to-novel flip 与 disagreement。
- F2/F3/F4 逐步加入候选动作参数、支持/查询统计和 short-run cost/checkpoint flags。若最佳模型集中在 F1/F2，说明边界主要来自 logit-flow 几何；若 F3/F4 更好，说明 candidate context 和成本信息有额外贡献。

## 5. 过拟合、source leakage 与 reconstructed 依赖
- 所有验证均为 group-held-out：leave-one-registration-out、leave-one-dataset-out、leave-one-family-out 和 source-held-out；没有随机 row split。
- dataset/split 未作为特征，只作为 group split 键使用。
- reconstructed 样本用于 all-usable 与 source ablation；strict-only 仍单独报告，用于隔离 reconstructed 依赖。
- 若某些 held-out split 的正例过少，AUROC/AUPRC 会记录为 NaN，不强行解释。

## 6. 训练执行边界
- 本轮 active96 learned-router 使用 sklearn 小模型，实际为 CPU-only；没有启动 segmentation 训练，也没有新的 5ep/20ep 补跑。
- 由于任务无 GPU 训练负载，本轮没有伪造 GPU6/7 负载，也没有在 GPU 空闲时调用 `wait_remote_experiment.py` 阻塞等待。
- 执行前后均检查 GPU6/7 为空闲；未使用 GPU0-5。

## 7. 论文叙述支持
- fixed gate 仍证明 evaluation-free routing 可行；learned router 进一步检验这个边界能否从历史 candidate-flow 中学习，而不必固定为手工矩形。
- 若 learned router 在至少一个 held-out 设置中提升 utility/top-k/base-risk/cost 或恢复 fixed gate missed positive，即可作为补充证据；若没有稳定超过 fixed gate，下一轮应扩充被 fixed gate reject/reserve 的 full-label 覆盖，而不是改阈值。
