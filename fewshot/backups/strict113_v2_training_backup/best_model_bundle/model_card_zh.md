# learned meta-router v2 model card

- Role: strict113 v2 main model.
- Model: `budget_multinomial`.
- Feature set: `F2`.
- Training rows: 113 QC-pass strict same-run 5ep-to-20ep records.
- Route-time inputs: only whitelisted 5ep flow diagnostics and allowed non-identity metadata/statistics.
- Forbidden inputs excluded: dataset/split/regis/pool/candidate identity, source_type, 20ep metrics, reference final metrics, delta_HM, base_drop, utility, budget tier, query/test labels.
- qcore: hard deployment mask only, not a learned feature.
- Execution: CPU-only sklearn training; no segmentation training and no GPU use.
