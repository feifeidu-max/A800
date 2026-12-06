# active96 learned router v1 结果复核报告

## 1. 数据与防泄漏审计
- 输入 clean 表共 96 行，usable=96/96。
- strict active=40 行，extended/reconstructed=56 行。
- feature whitelist：{'F1': 6, 'F2': 21, 'F3': 24, 'F4': 27}。
- forbidden feature 进入 whitelist 数量：0；列表：[]。
- dataset/split 只作为 group-held-out key 和报告字段，不作为 route-time feature。
- qcore 未进入 F1/F2/F3/F4，仅作为 deployment hard mask；active96 中 qcore 全为 1。

## 2. strict-only 主结果
- 推荐论文主模型：`logistic_router F2`。
- held-out mean utility=-0.0064，fixed gate strict mean utility=-0.0093。
- top-k retention=0.9083，fixed=0.7083。
- base-risk=0.0026，fixed=0.0056。
- AUROC=0.436，AUPRC=0.470，cost reduction=0.895。
- 结论：strict-only 40 条已经给出正面 held-out 证据，可作为 learned soft boundary 的主证据，但仍应强调样本规模较小。

## 3. all-usable 补充结果
- 推荐补充模型：`gbdt_utility_router F3`。
- held-out mean utility=-0.0023，fixed gate all-usable mean utility=-0.0036。
- top-k retention=0.8204，fixed=0.7602。
- base-risk=0.0038，fixed=0.0040。
- AUROC=0.619，AUPRC=0.385，cost reduction=0.992。
- 结论：all-usable 96 条主要作为扩展证据；它提升了总体可学习性和成本 tradeoff，但不应夸大为完全替代 fixed gate。

## 4. fixed gate missed-positive recovery
- prediction records 数：973。
- unique candidate 数：11。
- unique pool 数：4。
- family 分布 top-5：{'reference_form': 4, 'background_cap_only': 3, 'expansion_cap': 2, 'support_balanced_lowtail': 2}。
- 典型 5 个候选：
  - `k1_scannetpp_regis1_c06`：dataset=scannetpp，regis=1.0，family=background_cap_only，delta_HM=0.0308，utility=0.0285，recovered=60 次。
  - `k1_scannetpp_regis1_c01`：dataset=scannetpp，regis=1.0，family=expansion_cap，delta_HM=0.0277，utility=0.0254，recovered=74 次。
  - `k5_scannetpp_regis5_c01`：dataset=scannetpp，regis=5.0，family=expansion_cap，delta_HM=0.0273，utility=0.0250，recovered=63 次。
  - `k1_scannetpp_regis1_c07`：dataset=scannetpp，regis=1.0，family=reference_form，delta_HM=0.0232，utility=0.0209，recovered=60 次。
  - `k1_scannet200_regis1_c07`：dataset=scannet200，regis=1.0，family=reference_form，delta_HM=0.0137，utility=0.0114，recovered=85 次。

## 5. source ablation 与 reconstructed 依赖
- strict-only: best=delta_elasticnet_router F1，utility=-0.0059，fixed=-0.0093，interpretation=positive learned signal。
- extended-only: best=budget_multinomial_router F3，utility=-0.0016，fixed=0.0000，interpretation=fixed gate remains stronger in this source scope。
- all-usable: best=gbdt_utility_router F3，utility=-0.0023，fixed=-0.0036，interpretation=positive learned signal。
- strict+extended: best=gbdt_utility_router F3，utility=-0.0023，fixed=-0.0036，interpretation=positive learned signal。
- source-held-out:train-strict-test-reconstructed: best=gbdt_utility_router F3，utility=0.0000，fixed=NA，interpretation=held-out source-type stress test。
- source-held-out:active_success: best=gbdt_utility_router F3，utility=0.0000，fixed=NA，interpretation=held-out source-type stress test。
- source-held-out:extended_backfill_full20_with_5ep: best=gbdt_utility_router F3，utility=-0.0029，fixed=NA，interpretation=held-out source-type stress test。
- source-held-out:manual_repaired_usable: best=gbdt_utility_router F3，utility=0.0000，fixed=NA，interpretation=held-out source-type stress test。
- source-held-out:reconstructed_20ep_from_oracle: best=gbdt_utility_router F3，utility=0.0000，fixed=NA，interpretation=held-out source-type stress test。
- source-held-out:reconstructed_5ep_backfill20: best=gbdt_utility_router F3，utility=0.0000，fixed=NA，interpretation=held-out source-type stress test。
- 结论：strict-only 已有正面结果，因此 learned boundary 不完全依赖 reconstructed 样本；all-usable 的补充优势仍可能受 reconstructed/source mix 支撑，论文中应作为扩展证据而不是唯一主证据。

## 6. 最终推荐论文表述
- fixed gate 证明 evaluation-free routing 可行。
- learned router 提供证据表明 routing boundary 可以从 5ep candidate-flow 中学习，而不必固定为手工矩形。
- 主文建议报告 strict-only small model 的 group-held-out 结果；补充材料报告 all-usable 96、source-held-out 和 feature ablation。
- unique missed-positive candidates 是 learned soft boundary 最有价值的案例证据，应避免把重复 prediction records 当成独立 candidate。

## 7. 当前结果的局限性
- active96 样本仍小，正例只有少数，某些 held-out split 的 AUROC/AUPRC 可能不稳定。
- all-usable 包含 reconstructed/historical 标签，能提升覆盖但也带来 source-type 依赖风险。
- fixed gate 本身已经很保守，learned router 的优势主要体现在 missed-positive recovery、top-k retention、base-risk 或 cost tradeoff，而不是全面替代 fixed gate。

## 8. 下一轮扩展建议
- 建议下一轮定向扩展 strict active pair，而不是继续堆 reconstructed 样本。
- 优先补：fixed gate reject/reserve 但 F1/F2 learned score 高的候选；background_cap_only、expansion_cap、classwise_calibration 等 missed-positive family；source-held-out 中表现波动最大的 source_type；以及 1-shot/薄弱 pool 中未覆盖的正收益候选。
