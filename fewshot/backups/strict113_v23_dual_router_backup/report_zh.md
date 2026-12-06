# LiBRA-3D learned meta-router v2.3 双分支路由报告

最终状态：`FAILED_TO_BEAT_FIXED_GATE`。
自主迭代轮数：6。
最终主配置：`i6_dual_quantile`，rescue_model=`quantile`，rank_model=`ridge`，feature_set=`F2`。

## 1. 数据与特征边界
- 主数据只使用 `outputs/meta_router/strict_active_200/main_train_active_v2_qc_pass.csv`。
- 未扩数据、未补跑 5ep/20ep、未启动 segmentation 训练。
- clean F1/F2 中不包含 sampled_points、完整性字段、来源代理、dataset/split/regis/pool/candidate identity、20ep metrics、delta_HM、base_drop、utility、budget label 或 query/test labels。
- 已构造去除 `__strictrepXX` 的 `base_candidate_id`，同一 base candidate 在 outer fold 中绑定。qcore 只作 hard mask。

## 2. 双分支贡献
- fixed-pass ranking/FULL 记录数：24。该分支只在 fixed PASS pool 内尝试改排序。
- no-pass rescue 激活记录数：5，其中 FULL 记录数：5。
- 去重正收益 rescued base candidates：2。
- rescued candidates 真实 utility>0 比例：0.4000。
- 是否仍然所有 FULL 都来自 fixed PASS：False。

## 3. 最终 held-out 指标
- exact same-budget：False。
- utility diff learned-fixed：-0.000863。
- learned/fixed utility：-0.001329 / -0.000466。
- learned/fixed base-risk：0.002752 / 0.002490。
- learned/fixed top-k retention：0.677778 / 0.663825。
- paired-bootstrap utility lower bound：-0.001964。
- worst-group base-risk ratio：14.5000。
- AUPRC：0.655872，cost reduction：0.951239。

## 4. 未满足条件
- rescue:recovered_ge5, rescue:rescued_positive_rate_ge60, final:exact_same_budget, final:utility_gt_fixed, final:base_risk_le_fixed, final:bootstrap_low_ge0, final:worst_group_base_ok

## 5. recovered candidates
- `k1_scannetpp_regis4_c04`：candidate=`k1_scannetpp_regis4_c04__strictrep01`，pool=k1_scannetpp_regis4，fixed=RESERVE，utility=0.002035，base_drop=0.000000。
- `k1_scannet200_regis4_c01`：candidate=`k1_scannet200_regis4_c01`，pool=k1_scannet200_regis4，fixed=REJECT，utility=0.001610，base_drop=0.004100。

## 6. 自主迭代历史
- iter 1：enable true no-pass rescue with policy-level risk budget；best=i1_quantile_open；recovered=2；positive_rate=0.286；utility_diff=-0.001030；base=0.002997/0.002490；status=FAILED_TO_BEAT_FIXED_GATE。
- iter 2：tighten rescue precision by utility lower-bound threshold；best=i2_elastic_u001；recovered=0；positive_rate=0.000；utility_diff=-0.000988；base=0.002741/0.002490；status=FAILED_TO_BEAT_FIXED_GATE。
- iter 3：risk probability alpha and base-drop delta calibration；best=i3_gbdt_risk003；recovered=2；positive_rate=0.286；utility_diff=-0.002665；base=0.003814/0.002490；status=FAILED_TO_BEAT_FIXED_GATE。
- iter 4：strategy budget; cap predicted rescued risk mass；best=i4_quantile_budget05；recovered=2；positive_rate=0.286；utility_diff=-0.001030；base=0.002997/0.002490；status=FAILED_TO_BEAT_FIXED_GATE。
- iter 5：fixed-pass ranking branch; allow safe re-ranking inside pass pools；best=i5_rank_elastic；recovered=4；positive_rate=0.190；utility_diff=-0.005091；base=0.004955/0.002490；status=FAILED_TO_BEAT_FIXED_GATE。
- iter 6：final conservative dual branch; combine rescue precision and policy budget；best=i6_dual_quantile；recovered=2；positive_rate=0.400；utility_diff=-0.000863；base=0.002752/0.002490；status=FAILED_TO_BEAT_FIXED_GATE。

## 7. 结论
v2.3 成功打开 no-pass rescue 分支，不再退化为所有 FULL 都来自 fixed PASS；但 6 轮内未同时满足真实 rescue 条件和最终成功条件，因此必须报告 `FAILED_TO_BEAT_FIXED_GATE`。不能挑选局部指标冒充成功。后续若继续推进，需要补充 no-pass pool 中低 base_drop 且正 utility 的 strict same-run 样本，或提高 no-pass rescue 分支监督覆盖。
