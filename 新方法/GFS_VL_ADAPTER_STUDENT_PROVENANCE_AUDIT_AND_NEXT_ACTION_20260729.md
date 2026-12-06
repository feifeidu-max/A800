# GFS-VL Novel-Class Adapter: Student Provenance Audit and Next Action

Date: 2026-07-29

## Decision

Do not run the current Base-safe 20-epoch final student training. Its
abstention rule removes about 42.31M unknown-to-Novel targets and therefore
changes the student supervision distribution too aggressively.

Keep the ordinary candidate-transfer final result as the current verified
Adapter result. Novel and HM improve, but Base decreases. The next experiment
should test one selective, boundary-aware AI protection rule; increasing rank,
beta, or flip budget is not justified.

## Audited Student Data Flow

The audit iterates the real distributed Novel-Base-Mix train loader and does no
student optimization:

~~~text
Base-pretrained PTv3 + frozen 3D VLM
  -> raw or candidate-transfer VLM prediction
  -> original VLM-feature PS
  -> original VLM-feature AI, eligible only where segment == -1
  -> original label_one_hot merge
  -> PTv3 CE target
~~~

Known Base and Novel labels are retained by the final merge. Unknown -1 points
are not treated as Base or background negatives. The train loader has no
origin GT for every unknown point, so this audit measures propagation, not
unknown-point semantic accuracy.

Full audit: 121,698,925 points, 400 batches, world size 4, with 100 batches
per rank.

| source group | points |
|---|---:|
| known Base | 49,011,416 |
| known Novel | 3,219,269 |
| unknown (-1) | 69,468,240 |

## Student Target Results

| branch | known target exact | unknown -> Novel | unknown abstain |
|---|---:|---:|---:|
| baseline | 1.000000 | 75.804245% | 24.195755% |
| candidate-transfer | 1.000000 | 75.968624% | 24.031376% |
| Base-safe | 1.000000 | 14.953811% | 85.046189% |

Candidate-transfer changes 2,736,881 final target labels, all from the
unknown source group:

- unknown -> Novel: 338,651;
- Novel -> unknown: 224,460;
- net unknown-to-Novel coverage increase: 114,191;
- total target change fraction: 2.2489%.

The small net coverage change hides a larger Novel class-routing perturbation:
many points change Novel class identity while remaining Novel. Candidate
transfer is therefore not merely adding coverage.

PS shows about 20,073 more unknown-source Novel points for candidate-transfer.
AI amplifies this to about 114,190 more unknown-source Novel targets.

## Base Anchor Overlap

The frozen PTv3 Base anchor is geometry-only. It is not GT and never assigns
Base to an unknown point.

| branch | unknown target Novel | under Base anchor | outside anchor |
|---|---:|---:|---:|
| baseline | 52,659,875 | 42,286,937 | 10,372,938 |
| candidate-transfer | 52,774,066 | 42,379,480 | 10,394,586 |
| Base-safe before abstention | 52,698,220 | 42,310,071 | 10,388,149 |
| Base-safe after abstention | 10,388,149 | 0 | 10,388,149 |

Candidate-transfer adds 271,308 and removes 178,765 Novel targets inside the
anchor, a net increase of 92,543 points, about 0.13% of all unknown points.
This is too small to explain the whole final Base decrease by itself.

The current Base-safe policy removes 42,310,071 unknown Novel targets under the
anchor. It is a high-coverage abstention policy, not a small residual
correction.

## Verified Final Results

| method | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| GFS-VL baseline | 67.49 | 31.26 | 38.89 | 42.73 |
| candidate-transfer final | 67.24 | 31.79 | 39.25 | 43.17 |
| Adapter - baseline | -0.25 | +0.53 | +0.36 | +0.44 |

The Adapter has 5,704 parameters, rank 8, and diagonal PTv3/VLM prototype
cosine 0.971292. This verifies the intended feature-space alignment.

The frozen teacher audit had 13,584 raw-to-correct versus 14,548
correct-to-wrong selected transitions, net -964. The Novel/HM gain is useful
but noisy; it is not evidence that every point correction is reliable.

## Root-Cause Judgment

The dominant common failure channel is unknown-region AI propagation: the
baseline itself supplies more than 52M Novel targets from segment == -1.
Candidate-transfer changes Novel class routing on top of this stream, while its
net extra Novel coverage is small.

The most plausible explanation for final Base -0.25 pp is the interaction
between class-level pseudo-label noise and student optimization, not a large
new Base-to-Novel transfer created by the Adapter. This is a strong hypothesis,
not a fully causal proof, because no counterfactual student pair was retrained
with identical optimizer traces.

## Next Action

### P0: Freeze current result

Do not report Base-safe final metrics. Do not run that final job until a
selective rule passes a teacher-stage and student-target audit.

### P1: One selective AI protection audit

Keep the original logits, rank 8 residual, VLM top-2 candidate identity,
original PS, VLM prototypes, and the current candidate-transfer veto. Change
only unknown-region AI abstention:

- use a stronger Base-anchor confidence threshold, first setting 0.98;
- require local geometric boundary consistency before abstention;
- never assign Base to an unknown point;
- never use -1 as a negative training label.

This is one pre-registered diagnostic setting, not a threshold sweep. Report
unknown Novel coverage, anchor overlap, PS/AI transitions, class-level target
changes, and per-scene/per-class Base-to-Novel exposure. Run the 20-epoch
student only if coverage is largely preserved and anchor Novel exposure falls.

Release criteria:

~~~text
teacher transition benefit/harm >= 1.20
final mIoU-N >= baseline + 0.30 pp
final HM     >= baseline + 0.20 pp
final mIoU-B >= baseline - 0.10 pp
~~~

Otherwise report the method as a Novel/HM versus Base trade-off.

## GPU and Wait Protocol

After the completed audits, the waiter reported done=0, report/summary
present, four rank markers present, and GPU 4-7 idle. That is normal
post-completion state, not evidence of a failed run.

Future long runs must use physical GPU 4-7 and the foreground waiter:

~~~powershell
python D:\AI\A800\wait_remote_experiment.py --host a800 --tag <unique_tag> --repo /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp --log-dir /duqifei/duqifei/fewshot/logs/<log_group> --gpu-ids 4,5,6,7 --interval 60 --require-seen-gpu-active --require-seen-all-gpu-active --strict-completion --quiet
~~~

The launcher rejects stale done, summary, report, and
gpu_activity_<tag>_rank*.status files. The waiter runs in the Codex
foreground; no other command is executed until it exits. Completion requires
status/report evidence and all four physical GPU markers. GPU 0-3 are not
used, and other users' processes are not terminated.

## Artifacts

Student report:

D:/AI/A800/gfs_vl_adapter_work/codex_student_provenance_anchor_audit_k5_regis1_gpu4567_20260729_run2.json

Remote report:

/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/codex_student_provenance_anchor_audit_k5_regis1_gpu4567_20260729_run2/student_pseudo_label_provenance_audit.json

Logs:

/duqifei/duqifei/fewshot/logs/adapter_student_provenance_20260729/

Implementation:

- D:/AI/A800/d2_patch/novel_adapter_candidate_transfer_trainer.py
- D:/AI/A800/d2_patch/novel_class_adapter_student_provenance_audit_k5_regis1.py
- D:/AI/A800/d2_patch/run_adapter_student_provenance_audit_20260729.sh
- D:/AI/A800/wait_remote_experiment.py

## Conclusion

The Adapter is implemented as intended: few-shot PTv3/VLM point-feature
alignment, rank-8 bounded residual, preserved original VLM logits, and
insertion before the original PS/AI. The ordinary final run improves Novel and
HM, so one controlled iteration is worthwhile. Current evidence does not
support a Base-preserving improvement; the next value is in controlling
unknown-region AI propagation, not increasing Adapter capacity.
