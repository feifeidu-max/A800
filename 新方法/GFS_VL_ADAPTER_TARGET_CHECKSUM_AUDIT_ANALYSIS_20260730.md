# GFS-VL Novel-Class Adapter: Target Checksum Audit and Next Action

Date: 2026-07-30

## Decision

The target identity audit is complete and passed. The candidate-transfer
Adapter changes the input to the original PS/AI chain before PS, and the
observed student effect is caused by a changed final pseudo-label target. It
is not caused by loading the Adapter, executing the frozen PTv3 branch, or a
runtime side effect.

The result is scientifically useful but is not yet a Base-preserving general
improvement. The final target changes are entirely on points whose train
loader label is `-1`. Most of the changed unknown points are Novel-to-Novel
class reroutes rather than new Novel coverage. The next experiment should
separate these two effects before changing rank, capacity, or the PS/AI
implementation.

## Audit Integrity

Formal run:

- Tag: `codex_student_target_checksum_audit_k5_regis1_gpu4567_20260730_run1`
- Physical GPUs: `4,5,6,7` only
- Distributed world size: 4; each rank processed 100 batches
- Total: 400 batches and 121,698,925 points
- Train loader: the real Novel-Base-Mix loader, no student optimization
- Frozen components: Base-pretrained PTv3, 3D VLM, and Adapter checkpoint
- Adapter: rank 8, 5,704 parameters
- PTv3/VLM diagonal prototype cosine: 0.971292
- Diagonal-vs-off-diagonal prototype margin: 0.168798

The audit recorded 400 unique input batch fingerprints. Every branch had 400
checksums for each of `pre_ps`, `ps`, `ai`, and `target`. Known Base and Novel
labels were retained by the final target merge; `-1` was never treated as a
Base negative.

The foreground waiter confirmed the intended lifecycle. At 62 seconds it saw
all four physical GPUs active and all four per-rank activity markers. The
launcher then finished with `done=0`, a non-empty report, and four retained
markers. GPU memory returned to the baseline afterward; GPU5 retained an
unrelated 5555 MB context. That post-completion idle state is expected and is
not evidence that the formal job failed.

## Exact Stage Differences

The following counts compare predictions on the same batch and the same point
indices. Source groups are determined by the train-loader label: Base, Novel,
and unknown (`-1`).

| comparison | pre-PS mismatch | PS mismatch | AI mismatch | final target mismatch |
|---|---:|---:|---:|---:|
| baseline -> candidate | 1,328,086 (1.0913%) | 1,329,642 (1.0926%) | 2,908,544 (2.3900%) | 2,736,882 (2.2489%) |
| baseline -> locked | 1,328,086 (1.0913%) | 1,329,642 (1.0926%) | 2,908,544 (2.3900%) | 0 (0.0000%) |
| candidate -> locked | 0 (0.0000%) | 0 (0.0000%) | 0 (0.0000%) | 2,736,882 (2.2489%) |

The baseline-to-candidate final target mismatch is decomposed as follows:

| source group | changed final targets |
|---|---:|
| known Base | 0 |
| known Novel | 0 |
| unknown | 2,736,882 |

Therefore the final student target intervention is not a direct Base-to-Novel
label overwrite. It changes only unknown-region supervision after the
original VLM PS/AI chain.

The target transition counts are:

- unknown -> Novel: 338,651;
- Novel -> unknown: 224,461;
- net unknown-to-Novel coverage increase: 114,190;
- unknown Novel-to-Novel class reroutes: 2,173,770;
- unknown Novel-membership changes: 563,112.

The sum of the two latter quantities equals all 2,736,882 changed targets.
Thus the small net coverage gain hides a much larger class-routing
perturbation.

The locked control confirms the localization. It reverts every unknown-source
candidate target change involving a Novel target to the baseline target. It
keeps the candidate pre-PS, PS, and AI tensors unchanged. The resulting
candidate-to-locked mismatch is exactly zero for pre-PS, PS, and AI, and
exactly 2,736,882 for the final target. The baseline-to-locked final target
is exactly identical.

## Target Distribution

| branch | known target exact | unknown -> Novel | unknown abstain |
|---|---:|---:|---:|
| baseline | 100.0000% | 75.8042% | 24.1958% |
| candidate-transfer | 100.0000% | 75.9686% | 24.0314% |
| unknown-Novel locked | 100.0000% | 75.8042% | 24.1958% |
| Base-safe anchor | 100.0000% | 14.9538% | 85.0462% |

The candidate changes 2.2489% of all final targets and increases unknown
Novel coverage by only 0.1644 percentage points. The locked branch returns
the target distribution exactly to baseline. In contrast, the Base-safe
anchor rule abstains on 42,310,078 unknown Novel targets and is therefore a
large supervision policy change, not a small Base-protection residual.

## Relation to Student Results

Previously completed student runs give the following context:

| method | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| historical GFS-VL baseline | 67.49 | 31.26 | 38.89 | 42.73 |
| no-adapter custom control | 66.98 | 30.93 | 38.52 | 42.32 |
| candidate-transfer final | 67.24 | 31.79 | 39.25 | 43.17 |
| locked-target counterfactual | 67.22 | 31.36 | 38.91 | 42.77 |

Relative to the no-adapter custom control, candidate transfer changes
`B/N/A/HM` by `+0.26/+0.86/+0.73/+0.85` percentage points. Relative to the
historical baseline it changes them by `-0.25/+0.53/+0.36/+0.44` points.

The checksum audit changes the interpretation of the Base decrease. The raw
Adapter does not inject known Base labels into the student target: known
Base and known Novel target points are identical across branches. The more
plausible mechanism is that the student learns from noisy unknown-region
Novel membership and class-routing changes. This is a causal localization of
the target mechanism, not proof that every changed unknown point is correct;
the unknown points do not have complete train-loader GT.

The locked-target final run is not a clean substitute for a new ablation
because it still has ordinary run-to-run and device-count variation. Its
value here is as a counterfactual indication that suppressing the candidate
target intervention removes most of the Adapter's student-stage Novel effect.

## Root-Cause Judgment

The method is correctly inserted before PS and the audit verifies the intended
feature/target data flow:

```text
frozen PTv3 point feature + frozen VLM point feature
  -> rank-8 Adapter residual
  -> original VLM argmax
  -> original VLM-feature PS
  -> original VLM-feature AI
  -> label_one_hot merge
  -> PTv3 student target
```

The dominant risk is not an ordinary classification-head failure. It is
unknown-region error propagation amplified by AI. The Adapter changes about
1.09% of raw point predictions, but AI expands the difference to 2.39% and
the final target keeps 2.25%. Nearly 80% of the final changes are
Novel-to-Novel class reroutes. These reroutes can improve Novel recall or
class balance while simultaneously teaching PTv3 the wrong Novel identity on
geometrically ambiguous points.

Increasing Adapter capacity or rank would likely increase this unverified
freedom. The current evidence supports a provenance-aware target intervention,
not a larger Adapter.

## Next Action

### P0: Run two target-only counterfactual audits

Use the same 400 batches, frozen models, support prototypes, input
fingerprints, and candidate logits. Keep the current original PS/AI code.
Create two mutually exclusive controls:

1. Membership-locked: revert only unknown points whose candidate target
   changes Novel membership (unknown <-> Novel). Keep unknown Novel-to-Novel
   class reroutes.
2. Reroute-locked: revert only unknown points whose baseline and candidate
   targets are both Novel but have different Novel class IDs. Keep membership
   changes.

Report the same stage checksums, source-group transitions, per-Novel-class
transitions, and target coverage. This directly answers whether the useful
signal is new Novel coverage or class identity correction.

### P1: Train only the better causal branch

If one branch preserves the candidate's target-quality evidence, train one
20-epoch PTv3 student with the exact existing optimizer, seed, split, and
GPU protocol. Do not run a rank or beta sweep. Keep all changes after the
original VLM logits localized to the target policy.

Use the existing release criteria:

```text
final mIoU-N >= baseline + 0.30 pp
final HM     >= baseline + 0.20 pp
final mIoU-B >= baseline - 0.10 pp
```

If neither branch meets these criteria, report the Adapter as a useful
Novel/HM trade-off rather than a generalized Base-preserving improvement.

## Artifacts

Formal report:

`/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/codex_student_target_checksum_audit_k5_regis1_gpu4567_20260730_run1/student_pseudo_label_provenance_audit.json`

Formal summary:

`/duqifei/duqifei/fewshot/logs/student_target_checksum_audit_20260730/summary_codex_student_target_checksum_audit_k5_regis1_gpu4567_20260730_run1.txt`

Local copy:

`D:/AI/A800/gfs_vl_adapter_work/codex_student_target_checksum_audit_k5_regis1_gpu4567_20260730_run1.json`

Code:

- `D:/AI/A800/d2_patch/novel_adapter_candidate_transfer_trainer.py`
- `D:/AI/A800/d2_patch/novel_class_adapter_student_provenance_audit_k5_regis1.py`
- `D:/AI/A800/d2_patch/run_adapter_student_provenance_audit_20260729.sh`
- `D:/AI/A800/wait_remote_experiment.py`

## Final Conclusion

The Adapter is a real pre-PS cross-modal residual intervention, and its
student-stage effect is reproducible at the target identity level. The main
scientific question is now narrower and more important: whether PTv3 benefits
from the Adapter's unknown-region Novel membership changes, its Novel class
reroutes, or both. Resolve that question before adding model capacity.
