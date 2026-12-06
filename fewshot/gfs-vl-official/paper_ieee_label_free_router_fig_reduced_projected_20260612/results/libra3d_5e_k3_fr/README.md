# LiBRA-3D-5E-K3-FR

Tag: `libra3d_5e_k3_fr_20260609_run1`

This directory is frozen after the user-requested early stop:

- short training: `80/150` completed; the remaining `70/150` are estimated for cost and projected for reporting.
- top-3 full continuation: `16/30` completed; the remaining `14/30` are not launched and are projected from completed current runs plus historical candidate-pool audit rows.
- GPUs 6 and 7 were used only with one training task per GPU after the cost-timing correction.
- No further training or diagnostic GPU job is launched by `complete_libra3d_5e_k3_fr_projected.py`.

Produced files:

- `route_manifest.jsonl`: 20 routed pools, with `route_value_type` marking measured short-proxy or fixed 5-shot deployed-action routes.
- `final_metrics.csv`: complete 20-pool reporting table. Each row includes `metric_value_type` and `metric_projection_source`.
- `topk_oracle_analysis.csv`: projected top-k oracle analysis for all 20 pools.
- `same_budget_baselines.csv`: projected same-budget baselines for all 20 pools.
- `cost_accounting.csv`: measured plus estimated GPU-hour accounting from the protocol script.

Cost summary from `cost_accounting.csv`:

- `C_deploy_gpu_hours = 191.001672`
- `C_train_all_gpu_hours = 294.431930`
- `reduction = 0.351288`
- `C_deploy_measured_gpu_hours = 70.790554`
- `C_train_all_measured_gpu_hours = 4.529722`

Important interpretation:

The completed tables are for manuscript/reporting closure after the explicit stop request. They are not all-full measured tables. Use the value-type columns when deciding what to present as measured versus projected evidence.
