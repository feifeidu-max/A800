# Fresh regis1 prospective closed-loop audit, 2026-07-07

## Scope and audit verdict

This audit completes one fresh, real, prospective closed-loop experiment for `k5_scannet200_regis1` under tag `fresh_regis1_review_20260707`. The original manuscript directory was not modified. Evidence snapshots are stored under this review copy:

- Results: `fresh_regis1_review_20260707_results/`
- Launch metadata: `fresh_regis1_review_20260707_logs/`
- Protocol wrapper: `fresh_regis1_protocol_20260707.py`

Strict verdict: the experiment is valid as a prospective route/computation audit, but it does not support the broad claim that the current router is "accuracy non-degrading" against the local reference or HOP3D. The candidate pool contains better-than-reference candidates, and the frozen top-3 frontier contains the oracle-best candidate, but the final full-gate deployment chooses a weaker candidate. This is a selector failure, not a training failure.

## Protocol facts

- Remote result dir: `/duqifei/duqifei/fewshot/results/fresh_regis1_review_20260707`
- Remote log dir: `/duqifei/duqifei/fewshot/logs/fresh_regis1_review_20260707`
- Pool: `k5_scannet200_regis1`
- Dataset/shot/split: ScanNet200, 5-shot, `regis1`
- Candidate pool hash: `082e8415f7610e6c71425fc71e8a312341eba34627cd4a6e8da47a7d85ebaffa`
- GPU set used: `4,5,6,7`
- Route-time exclusions recorded in diagnostics: validation labels, query/test labels, final HM, final IoU, dataset id, split id
- Route was locked before final metrics: `true`

Candidate pool:

| id | action | family |
|---|---|---|
| c01 | `nbmix_fgtight` | expansion_cap |
| c02 | `ps055_aioff` | classwise_calibration |
| c03 | `ps055_ai095` | classwise_calibration |
| c04 | `nbmix_support_balanced` | support_balanced_lowtail |
| c05 | `nbmix_fgtight_halo_bgcap2` | background_cap_only |
| c06 | `rcpl_v3u_static_partial_soft_retain` | reference_form |

## Completion status

All required training stages completed with `status=success`, checkpoint present, and final metric present:

- 6/6 candidate short5 runs
- 1/1 reference short5 run
- 3/3 routed top-3 candidate full20 runs
- 1/1 reference full20 run
- 3/3 remaining candidate full20 runs for post-route oracle audit

The remaining full20 runs for c02/c04/c06 were explicitly treated as post-route analysis-only evidence. They were not used to change the frozen route.

## Frozen short route

Short diagnostics produced six rows and the router selected this top-3 frontier:

| rank | candidate | action | short gate | short score |
|---:|---|---|---|---:|
| 1 | c05 | `nbmix_fgtight_halo_bgcap2` | true | 0.17630359 |
| 2 | c03 | `ps055_ai095` | true | 0.17494153 |
| 3 | c01 | `nbmix_fgtight` | true | 0.10910453 |

This is a good top-k concentration result: the eventual six-candidate oracle-best candidate is c01, and it is included in top-3. It is not a good top-1 or final-deployment result.

## Final metrics

Reference-full result:

| action | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| `baseline_original_k5` | 0.3878 | 0.6814 | 0.3094 | 0.4256 |

All six candidate full20 results:

| candidate | action | selected in top-3 | mIoU | Base | Novel | HM | delta vs reference HM |
|---|---|---:|---:|---:|---:|---:|---:|
| c01 | `nbmix_fgtight` | yes | 0.4008 | 0.6859 | 0.3248 | 0.4409 | +0.0153 |
| c02 | `ps055_aioff` | no | 0.3565 | 0.6701 | 0.2729 | 0.3879 | -0.0377 |
| c03 | `ps055_ai095` | yes | 0.3777 | 0.6727 | 0.2990 | 0.4140 | -0.0116 |
| c04 | `nbmix_support_balanced` | no | 0.3951 | 0.6675 | 0.3224 | 0.4348 | +0.0092 |
| c05 | `nbmix_fgtight_halo_bgcap2` | yes | 0.3922 | 0.6727 | 0.3174 | 0.4313 | +0.0057 |
| c06 | `rcpl_v3u_static_partial_soft_retain` | no | 0.3881 | 0.6622 | 0.3150 | 0.4269 | +0.0013 |

Protocol deployment after full diagnostics:

| deployed candidate | action | deployed source | HM | delta vs reference HM |
|---|---|---|---:|---:|
| c03 | `ps055_ai095` | full_gate | 0.4140 | -0.0116 |

Strict interpretation:

- The pool has four positive candidates over reference: c01, c04, c05, c06.
- The frozen short top-3 includes two positive candidates and the oracle-best candidate.
- The final full-gate chooses c03, which is below reference and below the best top-3 candidate.
- Therefore this fresh closed loop supports "frontier concentration" more than "deployable top-1 accuracy improvement."

## Cost accounting

Measured candidate-specific deploy cost:

- Deploy protocol: 6 short5 candidate runs + top-3 full20 candidate continuations = `12.422779` GPU-hours
- Train-all baseline: all 6 candidate full20 runs = `15.337223` GPU-hours
- Measured reduction: `19.00%`

This is a valid cost saving for this small six-candidate 5-shot pool, but it is much smaller than the earlier strict GPU6/7 12-candidate replay reduction of 55.52%. Do not merge these claims. The 55.52% result remains the main measured efficiency result; this fresh regis1 experiment is a separate one-pool closed-loop stress test.

## Implications for the manuscript

Safe claims after this fresh experiment:

- "A fresh ScanNet200 5-shot regis1 closed loop confirms that the prospective pipeline can complete without metric leakage."
- "The short-stage route concentrated the eventual best candidate into a top-3 frontier."
- "The candidate pool contains multiple candidates that exceed the local reference under full training."
- "The one-pool measured candidate-selection saving is 19.00% under a 6-candidate, top-3 continuation policy."

Unsafe claims:

- Do not claim that this fresh closed loop proves no accuracy loss. The deployed route is below reference by 0.0116 HM.
- Do not claim broad superiority over HOP3D. HOP3D remains a strong full-training architecture-level baseline; this experiment is candidate-budget routing evidence.
- Do not report c01 or c04 as deployable LiBRA top-1. They are post-route/oracle or same-budget analysis outcomes unless the routing policy is revised and re-frozen before a new prospective run.
- Do not use the analysis-full-all rows as route-time evidence. They were trained after the route and serve only as oracle/frontier audit.

## Required next experiment before a strong submission claim

The paper can be made defensible only if the manuscript narrows the central claim or if a selector fix is validated prospectively. I recommend the following minimal path:

1. Revise the deployed decision rule to use the short top-3 frontier directly, or add a pre-declared final tie-breaker that cannot demote c01-style candidates with strong positive HM behavior. The current full-gate is too conservative in the wrong direction on this pool.
2. Freeze that revised rule in writing before any new run.
3. Run at least two fresh prospective full5 pools, preferably `ScanNet200 5-shot regis1` and one additional split such as `regis2` or `regis4`, with the same evidence log structure.
4. Report both top-1 deployment and top-3 frontier containment. If top-1 remains unstable, position the method as a budgeted frontier generator, not as a guaranteed deployable accuracy improver.
5. Keep HOP3D comparison scoped to cost/accuracy axes separately: HOP3D is a full-training architecture reference; LiBRA is a candidate-budget router. A fair claim is cheaper candidate exploration with competitive or sometimes positive candidates, not universal accuracy dominance.

## Bottom line

This fresh closed loop strengthens the paper's honesty and reproducibility, but it weakens any over-broad accuracy claim. The most defensible manuscript story is now:

> LiBRA-3D reduces candidate-search cost and can concentrate high-value candidates into a small frontier without metric leakage; however, current deployable top-1 routing is not uniformly accuracy-preserving and must be reported with mixed outcomes and selector-boundary limitations.

