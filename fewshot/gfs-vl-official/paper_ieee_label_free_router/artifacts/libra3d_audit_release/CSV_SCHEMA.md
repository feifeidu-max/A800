# CSV Schema

This file documents the columns used by the LiBRA-3D audit artifacts. Field
names are intentionally kept close to the original logs.

## `diagnostics_redacted_*.csv`

Role: label-free candidate-reference diagnostic rows before audit metrics are
read.

Core columns:

- `blind_pool_id`: anonymized candidate pool id.
- `blind_candidate_id`: anonymized candidate id within a pool.
- `family`: public candidate action family.
- `candidate`: public candidate action name.
- `reference_name`: reference action name.
- `scene_count`: number of query scenes used by the diagnostic pass.
- `sampled_points`: total sampled query points.
- `max_val_batches`: maximum diagnostic batches.
- `diagnostic_source`: tag of the diagnostic run.
- `uses_dataset_identity`: recorded boolean audit flag.
- `uses_split_identity`: recorded boolean audit flag.
- `uses_metric_feedback_for_deployed_rule`: recorded boolean audit flag.
- `delta_novel_mass`: candidate-reference change in novel probability mass.
- `delta_entropy`: candidate-reference change in entropy.
- `delta_abs_margin`: candidate-reference change in top-1/top-2 margin.
- `base_to_novel_ratio`: fraction of reference-base top predictions flipped to
  candidate-novel predictions.
- `high_conf_base_flip_ratio`: base-to-novel flip ratio restricted to
  high-confidence reference-base predictions.
- `disagreement_ratio`: top-label disagreement between reference and candidate.
- `low_margin_change_total_ratio`: low-margin change ratio.

For the blind screening contract, dataset/split identity is not an allowed
screening input. If present in a redacted diagnostic file, it must be treated as
a schema violation unless the file is explicitly a post-screening training plan.

## `locked_screening_*.csv`

Role: pre-audit locked screening decision.

Allowed screening columns:

- `tag`
- `blind_pool_id`
- `blind_candidate_id`
- `family`
- `candidate`
- `reference_name`
- `rank_by_frozen_score`
- `pool_size`
- `pass_count`
- `bounded_cleanup_pass`
- `screen_score`
- `screen_decision`
- `gpu_id`
- `batch_size`
- `max_val_batches`
- `delta_novel_mass`
- `delta_entropy`
- `delta_abs_margin`
- `base_to_novel_ratio`
- `high_conf_base_flip_ratio`
- `disagreement_ratio`
- `low_margin_change_total_ratio`
- `decision_locked_before_training`
- `forbidden_inputs_excluded`

Forbidden screening columns:

- `dataset`
- `split`
- `HM`
- `IoU`
- `mIoU`
- `Base`
- `Novel`
- `reference_HM`
- `audit_HM`
- `audit_delta_HM`
- `candidate_HM`
- `delta_HM`

## `locked_training_plan_*.csv`

Role: post-screening mapping from locked blind candidate ids to train/eval
resources.

Expected additional columns:

- `candidate_id`
- `dataset`
- `split`
- `train_config_name`
- `init_checkpoint`
- `seed`

Dataset and split are allowed here because this file is written after the
screening decision has been locked.

## `route*_audit_*.csv`

Role: audit-only final metrics and derived labels.

Metric columns may include:

- `reference_HM`
- `audit_HM`
- `audit_delta_HM`
- `audit_class`
- `audit_status`
- `audit_only`

These columns must not appear in locked screening files.

## `route57_audit_*.csv`

Role: small fully prospective replay audit. Route57 separates newly generated
candidate manifests, locked screening, post-screening training plans, and
audit-only final metrics.

`route57_audit_merged.csv` contains one row per prospective candidate:

- `blind_pool_id`, `blind_candidate_id`: anonymized pool and candidate ids used
  by locked screening.
- `dataset`, `split`: post-screening audit identity fields; these do not appear
  in `locked_screening_*.csv`.
- `screen_decision`: locked decision (`train` or `reject`).
- `reference_HM`, `audit_HM`, `audit_delta_HM`: audit-only metrics computed
  after screening.
- `audit_class`: TP/FP/FN/TR relative to the split reference HM.
- `candidate_pool_best`: whether the row is the best candidate in its
  three-candidate prospective pool after audit metrics are read.
- `reference_included_best`: the best option after including reference fallback.
- `audit_only`: must be `True`.

`route57_audit_summary.csv`, `route57_audit_by_dataset.csv`, and
`route57_audit_by_family.csv` summarize pass precision, reject false-negative
rate, hard-route best-hit rate, and normalized candidate-training reduction.
These summaries are audit-only boundary analyses, not deployable router inputs.

## `route57_prospective_replay_gpu67_subset/*`

Role: strict GPU6/7 prospective screening subset. These files document candidate
generation and locked diagnostic screening for six newly generated ScanNet++
one-shot candidates after rule freeze.

Included files mirror the main Route57 screening artifacts:

- `manifest_route57_prospective_short_p1_20260605_gpu67_run1.json`
- `public_candidate_manifest_route57_prospective_short_p1_20260605_gpu67_run1.csv`
- `results_route57_prospective_short_p1_20260605_gpu67_run1.csv`
- `diag_manifest_route57_prospective_diag_p1_20260605_gpu67_run1_clean.json`
- `diagnostics_redacted_route57_prospective_diag_p1_20260605_gpu67_run1.csv`
- `locked_screening_route57_prospective_diag_p1_20260605_gpu67_run1.csv`
- `locked_training_plan_route57_prospective_diag_p1_20260605_gpu67_run1.csv`
- `summary_route57_prospective_*_p1_20260605_gpu67_run1.txt`

The subset has locked screening but no completed post-screening HM audit in this
release. It should be used as procedural replay evidence only. Some historical
CSV columns retain the name `forbidden_inputs_excluded`; in the manuscript this
is described as route-time metric/identity exclusion.

## `same_budget_router_baselines_top10.csv`

Role: same-budget label-free baseline summary over the development diagnostic
audit.

Columns:

- `baseline`
- `type`
- `selected_groups`
- `same_budget_units`
- `mean_delta_all`
- `mean_delta_selected`
- `negative_selected_cases`
- `best_hit_rate_selected`

Rows marked as oracle or forbidden upper bounds are not deployable baselines.

## `budget_end_to_end_cost_estimate.csv`

Role: normalized candidate-search cost estimates.

Columns:

- `scope`
- `candidate_count`
- `selected_count`
- `reference_included_exhaustive_units`
- `reference_included_diag_only_units`
- `reference_included_short_to_full_units`
- `diag_only_end_to_end_reduction`
- `short_to_full_end_to_end_reduction`

These are normalized training-run units, not complete cluster wall-clock
speedups.

## `main_hm_split_uncertainty*.csv`

Role: paired split-level uncertainty audit for the main HM table.

`main_hm_split_uncertainty.csv` contains one row per shot/dataset/split:

- `shot`
- `dataset`
- `split`
- `baseline_HM`: clean local GFS-VL split HM.
- `libra3d_HM`: routed split HM from the source-consistent deployed evaluation
  row.
- `delta_HM`: paired split-level HM delta.
- `libra3d_action_family`: public action family used by the routed split.
- `libra3d_metric_source`: source category for the reporting metric.

`main_hm_split_uncertainty_summary.csv` summarizes each shot/dataset setting:

- `mean_delta_HM`
- `split_sd`
- `positive_splits`
- `split_count`
- `bootstrap_95ci_low`
- `bootstrap_95ci_high`
- `bootstrap_unit`

The bootstrap samples the five registration splits with replacement and is a
descriptive split-sensitivity audit, not a per-scene confidence interval and
not a deployable router input.
