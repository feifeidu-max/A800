#!/usr/bin/env python3
from pathlib import Path
base=Path('/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627')
report=base/'final_report_gw_vs_libra.md'
append='''

## LiBRA same-benchmark audit

Existing LiBRA files under `/duqifei/duqifei/fewshot/results/libra3d_5e_k3_fr` and route57 logs are based on the GFS-VL/PTv3 ScanNet200/ScanNet++ protocol. Some summary rows are explicitly marked as `projected_mixed`. They are therefore **not same-benchmark measurements** for the GW-compatible ScanNet20 migration smoke above.

Consequently, the current evidence supports the following conservative statement:

1. GW official code has been made runnable and a real five-H migration smoke search has completed.
2. The best migration-smoke candidate by HM is H=250 with HM=0.035234 in the timed five-candidate table.
3. The measured five-candidate migration-smoke cost is 0.2608 GPU-hours, but this is a tiny 5-epoch migration subset and does not represent full official GW training cost.
4. Existing LiBRA ScanNet200/ScanNet++ results must not be directly compared against these GW migration-smoke metrics.
5. A formal GW-vs-LiBRA claim still requires either moving GW onto the ScanNet200/ScanNet++/Pointcept protocol or moving LiBRA onto the same GW-compatible ScanNet20 migration protocol.

## Updated recommendation

For paper-facing claims, use this result as an implementation and feasibility audit, not as the main accuracy table. The main narrative should say that GW is an older DGCNN/block-format baseline whose official pipeline is not directly aligned with the current GFS-VL/PTv3 benchmark. LiBRA's configuration-selection efficiency should be compared against methods under a unified benchmark only.

For engineering exploration, the completed H-search is useful: H affects KMeans cost monotonically on this subset (`H=100` 121.37s, `H=150` 146.41s, `H=180` 68.20s in the rerun, `H=250` 202.06s, `H=400` 249.62s), while HM is unstable and low because the run uses only smoke-scale pretraining/training. This suggests that full GW exhaustive search would be cost-heavy mostly because each H requires a separate basis and model training, but the current smoke is not enough to infer final accuracy.
'''
with report.open('a', encoding='utf-8') as f:
    f.write(append)
# make reproduce report identical final copy for now
(base/'reproduce_gw_experiment.md').write_text(report.read_text(encoding='utf-8'), encoding='utf-8')
print(report)
PY=''
