# strict113 v2.1 risk-constrained rescue router

- Role: safety rescue router behind fixed gate.
- Main model: `budget_multinomial` with `F4` and `platt` calibration.
- Decision: qcore=0 fallback; fixed gate PASS remains on the original safe path; fixed gate REJECT/RESERVE/NO_DIAGNOSTIC can be upgraded only when predicted improvement and utility are high while predicted base risk and uncertainty are low.
- Training rows: 113 QC-pass same-run 5ep-to-20ep records.
- Execution: CPU-only sklearn; no segmentation training and no GPU use.
