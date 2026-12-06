# P0 selector baseline replay report

生成时间：2026-07-05

## Scope
- 输入：`D:\Ai\a800\outputs\selector_baseline_p0_replay_20260705\input_snapshot\paired_5ep20ep_records_clean_remote_20260705.csv`
- 候选行数：96
- candidate pool：20 个；覆盖 ScanNet200 / ScanNet++、1-shot / 5-shot、regis1-regis5。
- 本阶段只做离线 replay，不启动 GPU 训练；当前方法保持冻结，不修改阈值或候选池。

## Frozen LiBRA/LFER Summary
- 1-shot scannet200: deployed_top1 HM=0.4027, set_upper HM=0.4096, Route32=0.3965, deployed delta=+0.0062, saving=1.6%.
- 1-shot scannetpp: deployed_top1 HM=0.2794, set_upper HM=0.3048, Route32=0.2878, deployed delta=-0.0084, saving=21.5%.
- 5-shot scannet200: deployed_top1 HM=0.4472, set_upper HM=0.4472, Route32=0.4242, deployed delta=+0.0230, saving=67.3%.
- 5-shot scannetpp: deployed_top1 HM=0.3274, set_upper HM=0.3274, Route32=0.3063, deployed delta=+0.0211, saving=51.2%.

说明：这里的 `reference_HM` 是当前 frozen pipeline 在对应 pool 的 fallback/reference 结果，不等同于 Route32 local GFS-VL baseline。Route32 只作为本地原流程 baseline 对照列。

## Random Control
- 1-shot scannet200: LiBRA set_upper - RandomTopK mean = +0.0003.
- 1-shot scannetpp: LiBRA set_upper - RandomTopK mean = -0.0025.
- 5-shot scannet200: LiBRA set_upper - RandomTopK mean = -0.0000.
- 5-shot scannetpp: LiBRA set_upper - RandomTopK mean = -0.0045.

## Diagnostic Completeness
- `fixed_gate_decision` 全为 `NO_DIAGNOSTIC` 的 pool 数：10。
- 这些 pool 会触发 LiBRA/LFER reference fallback，或只能作为缺诊断审计：k5_scannet200_regis1; k5_scannet200_regis2; k5_scannet200_regis3; k5_scannet200_regis4; k5_scannet200_regis5; k5_scannetpp_regis1; k5_scannetpp_regis2; k5_scannetpp_regis3; k5_scannetpp_regis4; k5_scannetpp_regis5。
- LossCurve 从 short5 train log 解析；`loss_final` 缺失行数：1/96。
- ConfidenceOnly / InfoMax 由补充的 short5 unlabeled-query forward 统计得到；`mean_max_probability_5e` 缺失 0/96，`marginal_prediction_diversity_5e` 缺失 0/96。

## Interpretation
- `deployed_top1` 是真正不读取 final HM/IoU 的可部署 top1 选择。
- `selected_set_upper` 是训练被选集合后，事后用 final HM 取集合内最好候选的审计上界；它不能直接当作部署选择规则，也不能替代 frozen selector 主结果。
- Exhaustive-Full 是 oracle-like upper envelope，用 final HM 选最好候选，只作为成本/精度上界。
- 本轮 P0 的严格结论是：5-shot fallback/reference 很稳，但 1-shot ScanNet++ 的 frozen top1 选择弱于 Route32；RandomTopK 的 set-upper 在若干设置上接近或略高，说明后续 P1/P2 必须把 Random/ASHA/PASHA 作为强 baseline 保留，而不是只作为陪跑。

## Outputs
- `candidate_pool_registry.csv`
- `selector_feature_table.csv`
- `selector_replay_per_candidate.csv`
- `selector_replay_per_task.csv`
- `random_topk_1000x_summary.csv`
- `selector_cost_accuracy_summary.csv`
- `oracle_compliance_audit.csv`
- `missing_fields_report.csv`
