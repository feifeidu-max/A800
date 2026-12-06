# strict113 v2.7 autonomous 20-round router optimization

本轮只做 CPU-only learned-router 决策层优化；未启动 segmentation 训练，未使用 GPU。

## 最优 aggregate round
- round: 2 `v27_r02_v26_foldsafe`
- aggregate dominates fixed: True
- utility diff: +0.000189
- base-risk diff: +0.000000
- top-k diff: +0.079032
- full-count diff: +0.000000
- GPU-hour diff: +0.000000
- fold utility win/tie/loss: 2/29/0

## 最稳 fold-safe round
- round: 1 `v27_r01_v25_gbdt_replay`
- aggregate dominates fixed: True
- fold utility no loss: True
- utility diff: +0.000189
- base-risk diff: +0.000000
- top-k diff: +0.072581
- top-k loss folds: 3

## 20-round history
|   round_id | name                             | mode   | aggregate_dominates_fixed   |   mean_utility_diff_vs_fixed |   base_risk_diff_vs_fixed |   topk_retention_diff_vs_fixed |   utility_loss_folds |   topk_loss_folds |
|-----------:|:---------------------------------|:-------|:----------------------------|-----------------------------:|--------------------------:|-------------------------------:|---------------------:|------------------:|
|          1 | v27_r01_v25_gbdt_replay          | swap   | True                        |                  0.000188508 |               0           |                     0.0725806  |                    0 |                 3 |
|          2 | v27_r02_v26_foldsafe             | rank   | True                        |                  0.000188508 |               0           |                     0.0790323  |                    0 |                 3 |
|          3 | v27_r03_rank_fam8                | rank   | True                        |                  0.000188508 |               0           |                     0.0725806  |                    0 |                 3 |
|          4 | v27_r04_rank_tight_base          | rank   | True                        |                  3.77016e-05 |               0           |                     0.04319    |                    0 |                 2 |
|          5 | v27_r05_rank_low_risk            | rank   | False                       |                  0           |               0           |                     0.0584229  |                    0 |                 1 |
|          6 | v27_r06_rank_low_novelty         | rank   | True                        |                  0.000188508 |               0           |                     0.0790323  |                    0 |                 3 |
|          7 | v27_r07_elastic_rank             | rank   | True                        |                  0.000182056 |               0           |                     0.0399642  |                    1 |                 3 |
|          8 | v27_r08_ridge_rank               | rank   | False                       |                 -0.00018246  |               0           |                     0.00573477 |                    2 |                 3 |
|          9 | v27_r09_gbdt_rank_margin         | rank   | False                       |                  0           |               0           |                     0.0383513  |                    0 |                 3 |
|         10 | v27_r10_gbdt_rank_margin4        | rank   | False                       |                  0           |               0           |                     0.0383513  |                    0 |                 3 |
|         11 | v27_r11_safe_rescue_tree         | swap   | False                       |                  0.000625406 |               4.67742e-05 |                     0.0483871  |                    0 |                 0 |
|         12 | v27_r12_safe_rescue_gbdt         | swap   | False                       |                  0           |               0           |                     0.0322581  |                    0 |                 0 |
|         13 | v27_r13_open_rescue_gbdt         | swap   | False                       |                 -0.000210693 |               1.16935e-05 |                     0.0480287  |                    1 |                 2 |
|         14 | v27_r14_rescue_no_regis3_proxy   | swap   | False                       |                  0           |               0           |                     0.0241935  |                    0 |                 1 |
|         15 | v27_r15_rank_plus_ultra_rescue   | hybrid | True                        |                  0.000188508 |               0           |                     0.0790323  |                    0 |                 3 |
|         16 | v27_r16_rank_plus_lowrisk_rescue | hybrid | True                        |                  0.000188508 |               0           |                     0.0790323  |                    0 |                 3 |
|         17 | v27_r17_f1_rank                  | rank   | False                       |                  0.00088254  |               0           |                    -0.0422939  |                    0 |                 6 |
|         18 | v27_r18_f1_gbdt_rank             | rank   | False                       |                  0.00159738  |               0           |                    -0.0324373  |                    1 |                 6 |
|         19 | v27_r19_rank_topk_safe           | rank   | False                       |                  0           |               0           |                     0.0822581  |                    0 |                 0 |
|         20 | v27_r20_final_balanced           | hybrid | False                       |                  0           |               0           |                     0.0383513  |                    0 |                 3 |

结论：v2.7 完成 20 轮持续优化。当前最强 aggregate 结果仍来自安全 re-ranking/保守 swap 家族；no-pass rescue 能提高局部案例，但会带来更高 fold 风险，适合放在补充案例而不是主结论。
