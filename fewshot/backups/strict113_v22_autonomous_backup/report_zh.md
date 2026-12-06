# LiBRA-3D learned meta-router v2.2 autonomous report

最终状态：`FAILED_TO_BEAT_FIXED_GATE`。
自主迭代轮数：6。
最终主配置：`i3_quantile_tight`，model=quantile，feature_set=F2。

## 数据与特征修复
- 输入 QC-pass strict 样本：113。
- 已删除 `sampled_points`、`feat_complete`、`label_complete`；`short_candidate_gpu_hours` 因覆盖不完整已删除。
- 已从 `config` 重新解析 action metadata，并构造 `base_candidate_id` 去除 `__strictrepXX`。
- outer fold 按 `base_candidate_id` 绑定重复轨迹，避免同一 base candidate 同时进入 train/held-out。
- 禁止特征进入模型数为 0；qcore 只作 hard mask。

## 最终指标
- exact same-budget：True。
- utility diff learned-fixed：-0.000184。
- learned utility / fixed utility：-0.001571 / -0.001387。
- learned base-risk / fixed base-risk：0.002933 / 0.002933。
- learned top-k / fixed top-k：0.768843 / 0.663825。
- worst-group base-risk ratio：1.0000。
- protocols beating fixed gate：3。
- paired bootstrap utility diff 2.5% lower bound：-0.001083。
- unique positive base candidates recovered：0。

## 未满足条件
- mean_utility_gt_fixed, bootstrap_low_ge0, recovered_ge10

## 迭代摘要
- iter 1: clean-feature ridge baseline; remove incomplete short-run signals and bind strictrep folds；best=i1_elastic_clean_f2；utility_diff=-0.000339；base=0.002933/0.002933；topk=0.7624/0.6638；status=FAILED_TO_BEAT_FIXED_GATE。
- iter 2: utility model family; switch to small GBDT and quantile utility heads；best=i2_quantile_f2；utility_diff=-0.000261；base=0.003075/0.002933；topk=0.7688/0.6638；status=FAILED_TO_BEAT_FIXED_GATE。
- iter 3: risk upper bound; tighten base-risk quantile and risk factor；best=i3_quantile_tight；utility_diff=-0.000184；base=0.002933/0.002933；topk=0.7688/0.6638；status=FAILED_TO_BEAT_FIXED_GATE。
- iter 4: uncertainty abstention; stricter uncertainty threshold；best=i4_ridge_uncert；utility_diff=-0.000198；base=0.003054/0.002933；topk=0.7656/0.6638；status=FAILED_TO_BEAT_FIXED_GATE。
- iter 5: top-k rescue pressure; loosen utility lower bound while keeping risk bound；best=i5_elastic_topk；utility_diff=-0.000339；base=0.002933/0.002933；topk=0.7624/0.6638；status=FAILED_TO_BEAT_FIXED_GATE。
- iter 6: exact-budget finalization; choose closest exact-budget rescue frontier；best=i6_ridge_final；utility_diff=-0.000198；base=0.003054/0.002933；topk=0.7656/0.6638；status=FAILED_TO_BEAT_FIXED_GATE。

## 结论
6 轮内未同时满足全部停止条件，不能挑选局部结果冒充成功。最接近目标的模型见上方最终主配置。下一步需要补充的数据类型是：fixed gate 无 PASS 的 pool 中具有真实正 utility 且低 base_drop 的 strict same-run rescue 样本，尤其是 top-k retention 失败的 family/protocol。
