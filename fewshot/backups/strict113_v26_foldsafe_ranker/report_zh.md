# strict113 v2.6 fold-safe learned ranker report

本实验只优化 learned-router 的固定门内重排分支，不启动 segmentation 训练，不使用 GPU。

## 设计
- deployment FULL 集合完全继承 fixed gate，因此 full-count、GPU-hour proxy、base-risk 与 fixed gate 保持一致。
- 仅当 utility/risk 双头预测满足低风险和训练支撑条件时，用 learned score 替代 fixed route score 做 fixed-pass 候选排序。
- 若预测支撑不足，自动回退 fixed route score。

数据：rows=113，pools=19，folds=31。
- fixed gate: utility=-0.003632, base-risk=0.002933, top-k=0.6169。
- best v2.6: v26_gbdt_foldsafe；utility diff=+0.000189, base-risk diff=+0.000000, top-k diff=+0.079032, fold utility no loss=True。

输出目录：`/duqifei/duqifei/fewshot/outputs/meta_router/strict113_v26_foldsafe_ranker`。
