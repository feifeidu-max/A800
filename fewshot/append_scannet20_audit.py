#!/usr/bin/env python3
from pathlib import Path
base=Path('/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627')
report=base/'final_report_gw_vs_libra.md'
section='''

## ScanNet20 LiBRA/GFS-VL feasibility audit

A same-benchmark comparison would require LiBRA/GFS-VL to run on a ScanNet20-compatible protocol rather than reusing ScanNet200/ScanNet++ results. The GFS-VL repository does contain ScanNet20 configuration files:

- `configs/scannet/semseg-pt-v3m1-0-gfsregistrain_k5.py`
- `configs/scannet/semseg-pt-v3m1-0-gfsregistrain_k1.py`
- `configs/scannet/semseg-pt-v3m1-0-gfspretrain.py`

The current data directory also contains ScanNet20 assets under the ScanNet200 processed tree:

- `segment20.npy` is available for train/val scenes.
- `sc_regis_1_*.txt`, `sc_regis_5_*.txt`, and `sc_class2trainscans.pkl` are present.

However, the required ScanNet20 PTv3 backbone checkpoint is missing:

- expected by config: `exp/scannet/ptv3_bk/model/model_best.pth`
- remote search found no native `exp/scannet/ptv3_bk/model_best.pth`
- local search also found no native ScanNet20 `model_best.pth`

The ScanNet20 pretraining config requires `epoch = 800`, so generating this backbone is a substantial upstream training task rather than a small smoke run. Substituting a ScanNet200 or ScanNet++ backbone would change the benchmark and would not satisfy the same-implementation fairness requirement.

Therefore, at this point, LiBRA cannot be fairly moved onto the GW-compatible ScanNet20/Pointcept protocol without first obtaining or training the missing ScanNet20 PTv3 backbone. Existing LiBRA results remain valid for the ScanNet200/ScanNet++ GFS-VL/PTv3 protocol, but they are not same-benchmark measurements for the GW official/migration runs.

## Current completion status against the goal

Completed:

1. Read and inspected the GW paper/code path and official repository.
2. Confirmed GFS-VL does not include a directly usable GW baseline for ScanNet200/ScanNet++.
3. Ran real GW official-code smoke and five-H migration H-search with logs, checkpoints, metrics, and GPU-hour accounting.
4. Audited existing LiBRA results and showed they are not same-benchmark with GW migration smoke.
5. Audited whether ScanNet20 LiBRA/GFS-VL is feasible and identified the missing PTv3 backbone as the current blocking artifact.

Not completed:

1. A formal same-benchmark LiBRA-vs-GW accuracy comparison.
2. A deployable LiBRA ScanNet20 run matched to GW's ScanNet20-compatible protocol.
3. A full official GW training run beyond smoke-scale 5-epoch migration experiments.

Next real requirement for completion is to obtain or train `exp/scannet/ptv3_bk/model/model_best.pth`, then run LiBRA/GFS-VL ScanNet20 regis1 smoke before any full comparison.
'''
with report.open('a', encoding='utf-8') as f:
    f.write(section)
(base/'reproduce_gw_experiment.md').write_text(report.read_text(encoding='utf-8'), encoding='utf-8')
print(report)
