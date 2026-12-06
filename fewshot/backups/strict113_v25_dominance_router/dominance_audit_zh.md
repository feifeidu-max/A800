# v2.5 dominance audit

- best config: `v25_gbdt_precise`
- aggregate dominates fixed: True
- fold-level dominates all folds: False
- utility diff: +0.001923
- base-risk diff: +0.000000
- top-k diff: +0.088887
- full-count diff: +0.000000
- GPU-hour diff: +0.000000
- fold utility win/tie/loss: 9/20/2

结论：可以把 v2.5 写成 aggregate-level dominance over fixed gate；不能写成 every held-out fold uniformly dominates。
