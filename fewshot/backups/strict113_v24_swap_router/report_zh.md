# strict113 v2.4 dual-head global-swap router report

本实验只在既有 QC-pass strict113 表上做 CPU-only learned-router 评估；未启动 segmentation 训练，未使用 GPU，未调用 wait_remote_experiment.py。

## 设计变化
- fixed gate 仍作为主协议证据。
- learned router 改为 soft-boundary reserve escalation：utility/improve 头 + base-drop risk 头。
- 决策分数为 expected utility - lambda * expected base risk，并加入 family guard 与 uncertainty guard。
- pool/family uncertainty guard 使用训练折内 family support count 和 5ep-flow novelty，避免对训练中缺少邻域支撑的候选过度 rescue。
- 预算不再要求局部 no-pass rescue 自己满足 exact same-budget，而是采用 global swap：救一个 no-pass FULL，同时撤掉一个低 predicted-utility fixed-pass FULL。
- 报告同时保留 same full-count 与 GPU-hour proxy cost reduction。

## 数据边界
- rows: 113；pools: 19；folds: 31。
- route-time features 不包含 dataset/split/regis/pool/candidate identity、source_type、20ep metrics、delta_HM、base_drop、utility、budget label、qcore。
- qcore 只作为 deployment hard mask。

## 总体结果
- fixed gate: mean utility=-0.003632, base-risk=0.002933, top-k=0.6169, selected=2.58。
- best v2.4: swap_tree_f2_allow_reserve F2；mean utility=-0.001828 (diff=+0.001804), base-risk=0.002936 (diff=+0.000003), top-k=0.6701, same-full-count rate=1.0000, GPU-hour diff=-0.013589, unique recovered=0.1。

## recovered candidates
- unique recovered positive candidates: 2。
| base_candidate_id       | candidate_id            | pool_id             | dataset   |   shot |   regis | family              | fixed_gate_decision   |   delta_HM_20ep |   utility_20ep |   base_drop_20ep | best_config                |   num_times_recovered |
|:------------------------|:------------------------|:--------------------|:----------|-------:|--------:|:--------------------|:----------------------|----------------:|---------------:|-----------------:|:---------------------------|----------------------:|
| k1_scannetpp_regis1_c06 | k1_scannetpp_regis1_c06 | k1_scannetpp_regis1 | scannetpp |      1 |       1 | background_cap_only | REJECT                |          0.0308 |     0.0285351  |           0      | swap_tree_f2_allow_reserve |                     2 |
| k5_scannetpp_regis1_c06 | k5_scannetpp_regis1_c06 | k5_scannetpp_regis1 | scannetpp |      5 |       1 | reference_form      | NO_DIAGNOSTIC         |          0.0139 |     0.00998514 |           0.0066 | swap_tree_f2_allow_reserve |                     1 |

## 结论口径
- 如果 v2.4 仍未超过 fixed gate，应诚实写为：learned boundary 能发现 fixed rectangular gate 错过的正收益候选，但当前 strict113 监督仍不足以稳定替代 fixed gate。
- 后续最小有效优化是定向补充 no-pass/低 base-drop 正例周边，同时补同 pool hard negatives。

输出目录：`/duqifei/duqifei/fewshot/outputs/meta_router/strict113_v24_swap_router`。
