# strict113 v2.5 dominance router report

本实验只优化 learned-router 决策层，不启动 segmentation 训练，不使用 GPU。

## 目标
- 在 same full-count 下超过 fixed gate。
- GPU-hour proxy 不高于 fixed gate。
- mean utility 和 top-k retention 高于 fixed gate。
- base-risk 不高于 fixed gate。
- 不使用 dataset/split/regis/pool/candidate identity、20ep metrics、utility、base_drop、qcore 作为模型特征。

## 策略变化
- 只允许 background_cap_only / expansion_cap / reference_form 做 no-pass rescue。
- 禁止 classwise_calibration 进入 FULL rescue。
- no-pass rescue 必须满足低 p(base-risk)、低 predicted base-drop、足够 family support、低 5ep-flow novelty。
- 只从低预测收益或高风险 fixed-pass 中 global swap demote。

数据：rows=113，pools=19，folds=31。
- fixed gate: utility=-0.003632, base-risk=0.002933, top-k=0.6169, full-cost=5.844803。
- best v2.5: v25_gbdt_precise；utility diff=+0.001923, base-risk diff=+0.000000, top-k diff=+0.088887, full-count diff=+0.000000, GPU-hour diff=+0.000000, aggregate dominates fixed=True。

## recovered positive candidates
- unique recovered positives: 2。
| base_candidate_id       | candidate_id            | pool_id             | dataset   |   shot |   regis | family              | fixed_gate_decision   |   delta_HM_20ep |   utility_20ep |   base_drop_20ep | best_config      |   num_times_recovered |
|:------------------------|:------------------------|:--------------------|:----------|-------:|--------:|:--------------------|:----------------------|----------------:|---------------:|-----------------:|:-----------------|----------------------:|
| k1_scannetpp_regis1_c06 | k1_scannetpp_regis1_c06 | k1_scannetpp_regis1 | scannetpp |      1 |       1 | background_cap_only | REJECT                |          0.0308 |     0.0285351  |           0      | v25_tree_precise |                     2 |
| k5_scannetpp_regis1_c06 | k5_scannetpp_regis1_c06 | k5_scannetpp_regis1 | scannetpp |      5 |       1 | reference_form      | NO_DIAGNOSTIC         |          0.0139 |     0.00998514 |           0.0066 | v25_tree_precise |                     2 |

## 结论
若 aggregate dominates fixed=True，可作为 learned-router 全面超过 fixed gate 的当前证据；仍需注意这是 strict113 上的 learned-router 决策层证据，不等于无需后续扩充数据。
