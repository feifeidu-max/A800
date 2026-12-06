# strict113 targeted supplement plan

本文件只做数据补充队列规划，不启动 segmentation 训练。

## 当前数据诊断
- QC-pass strict active rows: 113。
- fixed gate active rows: 16；non-active rows: 97。
- utility>0 rows: 48；其中 fixed gate non-active positive rows: 41。
- 目标补充池: k1_scannet200_regis1, k1_scannet200_regis3, k1_scannet200_regis4, k1_scannetpp_regis1, k1_scannetpp_regis4, k1_scannetpp_regis5, k5_scannetpp_regis1, k5_scannetpp_regis5。

## 补充原则
- 优先补 no-pass 但低 base-drop 的正收益候选周边。
- 同一批中必须加入 hard negatives，尤其同 pool 或同 family 的负收益/高 base-drop 候选。
- background_cap_only、expansion_cap、reference_form 作为 rescue allowlist 主力。
- classwise_calibration 默认作为 reserve-only 或 hard-negative/control，不作为普通 rescue 主力。

## 队列输出
- pending targeted candidates: 155。
- candidates from target pools: 64。
- 该队列只使用 route-time diagnostics、fixed-gate decision、learned score/uncertainty 与 metadata 排序；不使用未完成候选的 final metrics。

## 最高优先级 pool 摘要
| pool_id              | dataset    |   shot |   regis |   n |   fixed_active_n |   nonpass_n |   nonpass_positive_n |   nonpass_low_base_positive_n |   hard_negative_n |   mean_utility |   best_utility |   mean_base_drop | target_pool   |
|:---------------------|:-----------|-------:|--------:|----:|-----------------:|------------:|---------------------:|------------------------------:|------------------:|---------------:|---------------:|-----------------:|:--------------|
| k1_scannetpp_regis1  | scannetpp  |      1 |       1 |  14 |                0 |          14 |                   10 |                            10 |                 4 |    0.011478    |     0.0464351  |      0.00657143  | True          |
| k1_scannetpp_regis4  | scannetpp  |      1 |       4 |  12 |                0 |          12 |                    6 |                             6 |                 1 |    0.00318097  |     0.0218351  |      0.00035     | True          |
| k1_scannetpp_regis5  | scannetpp  |      1 |       5 |  11 |                0 |          11 |                    4 |                             4 |                 6 |   -0.00522622  |     0.0198351  |      0.00784545  | True          |
| k5_scannetpp_regis5  | scannetpp  |      5 |       5 |   4 |                0 |           4 |                    3 |                             3 |                 0 |    0.0113851   |     0.0243351  |      0           | True          |
| k1_scannet200_regis1 | scannet200 |      1 |       1 |   9 |                4 |           5 |                    3 |                             3 |                 2 |    9.62501e-05 |     0.0114351  |      0.000777778 | True          |
| k5_scannetpp_regis1  | scannetpp  |      5 |       1 |   4 |                0 |           4 |                    3 |                             2 |                 0 |    0.00752264  |     0.0167351  |      0.00165     | True          |
| k1_scannet200_regis3 | scannet200 |      1 |       3 |  10 |                4 |           6 |                    4 |                             0 |                 2 |   -0.000587361 |     0.00891014 |      0.00969     | True          |
| k1_scannet200_regis4 | scannet200 |      1 |       4 |  10 |                0 |          10 |                    4 |                             0 |                 2 |   -0.00600486  |     0.00166014 |      0.00536     | True          |
| k1_scannetpp_regis2  | scannetpp  |      1 |       2 |   7 |                1 |           6 |                    3 |                             2 |                 2 |   -0.006072    |     0.0249851  |      0.0199714   | False         |
| k5_scannetpp_regis4  | scannetpp  |      5 |       4 |   1 |                0 |           1 |                    1 |                             1 |                 0 |    0.0130351   |     0.0130351  |      0           | False         |
| k1_scannet200_regis5 | scannet200 |      1 |       5 |   4 |                4 |           0 |                    0 |                             0 |                 0 |   -0.0173399   |     0.00103514 |      0           | False         |
| k5_scannetpp_regis3  | scannetpp  |      5 |       3 |   2 |                0 |           2 |                    0 |                             0 |                 0 |   -0.0211649   |    -0.00476486 |      0           | False         |

## family 摘要
| family                   |   n |   positive_n |   nonpass_positive_n |   low_base_positive_n |   hard_negative_n |   mean_utility |   mean_base_drop |   best_utility | routing_role            |
|:-------------------------|----:|-------------:|---------------------:|----------------------:|------------------:|---------------:|-----------------:|---------------:|:------------------------|
| support_balanced_lowtail |  14 |            4 |                    3 |                     3 |                 5 |   -0.00632227  |       0.00743571 |      0.0464351 | coverage_only           |
| expansion_cap            |  30 |           18 |                   16 |                    14 |                 5 |   -0.000998194 |       0.00325333 |      0.0254351 | rescue_allowlist        |
| reference_form           |  20 |           12 |                   11 |                     9 |                 3 |   -0.00362486  |       0.00416    |      0.0218351 | rescue_allowlist        |
| background_cap_only      |  17 |           10 |                    9 |                     8 |                 2 |   -0.000126626 |       0.00168235 |      0.0285351 | rescue_allowlist        |
| classwise_calibration    |  32 |            4 |                    2 |                     2 |                18 |   -0.022278    |       0.013375   |      0.0104351 | reserve_only_by_default |
