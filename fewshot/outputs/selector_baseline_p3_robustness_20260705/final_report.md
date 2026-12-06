# P3 robustness replay report

生成时间：2026-07-06T18:49:46+08:00

本阶段只做 replay，不改当前 frozen LiBRA/LFER 方法。

已输出：
- `same_cost_topk_summary.csv`
- `threshold_free_bec_ranking.csv`
- `leave_one_family_out.csv`
- `negative_control_summary.csv`
- `dehb_lite_replay.csv`
- `dyhpo_lite_leave_one_task.csv`

注意：DEHB-lite / DyHPO-lite 在当前 20 个小候选池上只做 conservative replay placeholder，不训练新的 HPO 模型；这避免把小样本拟合伪装成强泛化结论。
