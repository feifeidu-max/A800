# v2.6 fold-safe ranker audit

- best config: `v26_gbdt_foldsafe`
- aggregate dominates fixed: True
- fold utility no loss: True
- fold top-k no loss: False
- utility diff: +0.000189
- base-risk diff: +0.000000
- top-k diff: +0.079032
- utility win/tie/loss: 2/29/0

结论：v2.6 是保守的 fold-safe learned ranker；它牺牲部分 v2.5 平均收益，换取 utility/base/cost/full-count 不出现 held-out fold 退化。
