# GW vs LiBRA Goal Blocked Audit

## Verdict

The original goal is not fully complete. The project now has substantial real experimental evidence, but a formal LiBRA-vs-GW same-benchmark comparison remains blocked by an implementation/benchmark mismatch.

## What Is Completed With Evidence

### GW official pipeline

Completed on the remote `fewshot` server using only GPUs 4/5/6/7:

- GW official repository cloned and made runnable.
- GW-compatible ScanNet20 migration dataset created.
- H=180 smoke path completed: pretrain -> basis/K-means -> train -> eval -> checkpoint.
- Full GW H-search completed for H = 100, 150, 180, 250, 400.
- Real GPU load was confirmed before waiting.
- Logs, status files, metrics, checkpoints, GPU-hours and summaries were saved.

Key canonical files:

- `candidate_manifest_gw.json`
- `run_manifest.csv`
- `gpu_hours.csv`
- `metrics_per_candidate_full100_canonical.csv`
- `metrics_per_split.csv`
- `comparison_summary.csv`
- `final_report_gw_vs_libra.md`

### GW-SFS short-training selector

A practical same-candidate-pool alternative was completed:

- Frozen rule: select H using only final short-training accuracy from 5-epoch logs.
- No short validation HM/mIoU, full100 HM/mIoU, or test labels are used by the selector.
- Three seeds were evaluated.

Three-seed result:

| seed | selector H | exhaustive best H | HM gap | saving |
|---:|---:|---:|---:|---:|
| 321 | 180 | 180 | 0.000000 | 25.6% |
| 777 | 250 | 250 | 0.000000 | 68.3% |
| 999 | 400 | 150 | -0.003748 | 67.1% |

Aggregate:

- Exact best selection: 2/3 seeds.
- Mean HM gap: -0.001249.
- Worst HM gap: -0.003748.
- Mean saving: 53.7%.

This supports a GW-side practical-parity acceleration result, but it is not full LiBRA/LFER.

## What Is Not Completed

The original goal required formal comparison of:

- LiBRA selected vs GW exhaustive best;
- LiBRA selected vs GW default H=180;
- LiBRA selected vs LiBRA upper envelope;
- LiBRA selected vs local GFS-VL reference;
- on the same benchmark, splits, support sets, and metrics.

This is not completed.

## Blocking Condition

Existing LiBRA results are GFS-VL/PTv3 on ScanNet200/ScanNet++.

The completed GW official runs are DGCNN/block-format on a GW-compatible ScanNet20 migration subset.

These are not the same benchmark, not the same backbone, not the same data representation, and not the same evaluation protocol. Mixing them would violate the goal instruction and academic comparison rules.

The reuse audit records this explicitly in:

- `libra_reuse_audit.csv`
- `candidate_manifest_libra.json`

## Why This Is A Real Blocker

To complete the original goal, one of the following engineering ports is required:

1. Port LiBRA/LFER routing and short-training candidates to the GW official block-format ScanNet20 migration benchmark.
2. Port GW H-search into the GFS-VL/Pointcept ScanNet200/ScanNet++ benchmark.

Neither implementation exists in the current project. Creating either port is a new engineering task beyond the completed official GW reproduction and GW-SFS audit.

## Recommended Next Goal

Start a new goal with one of these scopes:

1. `Port GW H-search into GFS-VL/Pointcept ScanNet20 or ScanNet200 so it can be directly compared with LiBRA.`
2. `Implement LiBRA-style short-training and routing on the GW official block-format benchmark.`
3. `Write the current result as GW-SFS: short-training selector for GW H-search acceleration, not as LiBRA/LFER.`

The third option is the safest for the current evidence.
