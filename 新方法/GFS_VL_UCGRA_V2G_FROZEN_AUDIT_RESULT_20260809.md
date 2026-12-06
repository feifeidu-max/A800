# GFS-VL UCGRA v2g Frozen Audit Result and Next Experimental Decision

> Date: 2026-08-09  
> Dataset/protocol: ScanNet200, 5-shot, `regis1`, existing strict V3U baseline  
> Hardware: physical GPUs `4,5,6,7` only  
> Status: support fit and full frozen validation audit completed; `full20` was intentionally not launched because its entry gate failed.

## 1. Decision in One Sentence

The rank-8 UCGRA v2g Adapter aligned PTv3 and VLM Novel prototypes and made a small, safe Novel-to-Novel identity correction before PS, but it did not improve Novel membership or establish sufficiently reliable Base-to-Novel boundary evidence; therefore it is not justified to spend a full student-training run on this formulation.

## 2. Terminology and Fixed Scope

| Canonical term | Meaning in this report |
|---|---|
| GFS-VL | Original generalized few-shot 3D segmentation pipeline: frozen 3D VLM -> PS -> AI -> PTv3 student fine-tuning. |
| UCGRA v2g | `ucgra_v2g_pairwise_base_cache`: the current rank-8 Novel-Class Vision-Language Adapter variant. |
| original VLM logits | Frozen VLM logits before any Adapter residual. |
| pre-PS | Adapter logits/prediction before the unchanged original PS stage. |
| PS / AI | Original pseudo-label selection and adaptive infilling, still operating in the original VLM feature/prototype space. |
| hard target | The exact discrete target returned to the original student path. |
| Base cache | Non-trainable VLM Base prototypes pooled only from reliable NB-Mix Base GT; it can veto a boundary transfer but cannot provide a class logit. |

The existing strict baseline was reused and was not retrained:

| Method | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Strict V3U baseline | 0.6768 | 0.3309 | 0.4037 | 0.4445 |
| Current UCGRA v2g | N/A | N/A | N/A | N/A |

`N/A` is deliberate: no v2g `full20` student run was launched after the frozen entry gate failed. Frozen pseudo-label measurements must not be reported as final segmentation mIoU.

## 3. What Was Implemented

The current implementation preserves the intended GFS-VL data flow.

1. Frozen Base-pretrained PTv3 provides point geometry features; frozen 3D VLM provides point features and original logits. The verified D2 parent implementation performs the spatial correspondence checks, and the audit reads `origin_segment` rather than assuming transformed feature rows are naturally aligned.
2. Rank-8 PTv3 and VLM projection branches map few-shot Novel support features into a shared space. Same-class support prototypes are aligned; the Adapter has `5,704` trainable parameters, rank `8`, shared dimension `64`, and `225` regions.
3. Geometry evidence produces a bounded residual on the original VLM logits. The permitted residual is zero-sum inside the original VLM Novel top-2 identity pair; it is not an independent Novel classifier and cannot freely replace VLM predictions.
4. UCGRA v2g additionally collects a 64-batch NB-Mix Base cache and calibrates an independent Base-conflict veto. The cache is a buffer, not a trainable classification head.
5. The residual enters before PS. PS/AI retain their original VLM point features, original VLM support prototypes, and original logic. The student receives the original target interface.

Relevant installed remote sources:

| File | Role |
|---|---|
| `pointcept/models/novel_class_adapter_ucgra_v2.py` | v2g Base-cache buffers, calibrated pairwise residual, VLM top-2 restriction. |
| `pointcept/engines/novel_adapter_ucgra_v2_trainer.py` | support fit, Base-cache collection, independent Base-conflict calibration. |
| `pointcept/engines/novel_adapter_ucgra_v2_audit_trainer.py` | frozen audit and proposal diagnostics. |
| `pointcept/engines/novel_adapter_v3u_fusion_trainer.py` | runtime assertions, candidate reweight/bridge accounting, original student-path integration. |
| `configs/scannet200/novel_adapter_ucgra_v2_k5_regis1.py` | fixed v2g protocol and risk constraints. |

## 4. Support-Fit Evidence

The support fit completed with `train_rc=0` and produced a 748,520-byte checkpoint. Prototype alignment is strong in the shared feature space:

| Measurement | Value |
|---|---:|
| Same-class PTv3/VLM prototype cosine | 0.960333 |
| Same-class minus maximum off-diagonal cosine | 0.358713 |
| Maximum off-diagonal cosine mean | 0.601620 |
| Region forward accuracy | 0.848889 |
| Region reverse accuracy | 0.960000 |
| Region cycle accuracy | 0.817778 |

This validates feature/prototype alignment, but it does not by itself validate a Base-vs-Novel decision boundary.

The Base-cache calibration exposes the critical limitation:

| Calibration item | Observed value | Consequence |
|---|---:|---|
| NB-Mix cache collection | 64 batches | Separate from the 10-batch Adapter fit. |
| Base classes represented in cache | 12 | Coverage is too sparse for a broad Base boundary model. |
| Independent Base holdout points | 142,371 | Used only to calibrate the veto. |
| Candidate transfers examined on holdout | 527 | None met all risk constraints. |
| Accepted transfers on holdout | 0 | Boundary transfer must remain disabled. |
| Calibrated `base_conflict_cap` | `-1e-6` | Safely vetoes all Base-to-Novel transfers. |

The threshold selected from support records itself was not the issue: it achieved support benefit/harm `3,630/250 = 14.52` with Base FP rate `0.001492 <= 0.0015`. The failure occurs when that rule is tested as a Base-to-Novel boundary intervention on independent reliable Base GT.

## 5. Frozen Pseudo-Label Results

The frozen audit completed on 312 validation scenes / batches and 34,219,919 points. Values below are measured on known labels; `Base->Novel FP` is measured on known Base points.

| Stage | Novel membership recall | Novel exact recall | Delta exact vs matched original | Base->Novel FP rate |
|---|---:|---:|---:|---:|
| Original raw VLM | 0.650642 | 0.547849 | - | 0.111479 |
| Adapter pre-PS | 0.650642 | 0.548495 | +0.0646 pp | 0.111479 |
| Original PS | 0.649558 | 0.547594 | - | 0.111469 |
| Adapter PS | 0.649574 | 0.548240 | +0.0646 pp | 0.111470 |
| Original AI | 0.912141 | 0.671001 | - | 0.111469 |
| Adapter AI | 0.912234 | 0.671571 | +0.0569 pp | 0.111470 |

The Adapter therefore makes a small positive identity correction that survives PS and AI. It does not change raw Novel membership because the residual is intentionally confined to original VLM Novel top-2 pairs.

More specifically:

| Diagnostic | Value | Interpretation |
|---|---:|---|
| Raw original -> Adapter pre-PS flips | 45,311 / 34,219,919 (0.1324%) | The residual is active but highly selective. |
| Raw known-point benefit/harm | 12,648 / 8,684 = 1.4565 | Positive but below the required `1.5`. |
| Raw Novel membership delta | 0.0000 pp | Fails the required positive membership gain. |
| PS known-point benefit/harm | 12,643 / 8,678 = 1.4569 | Still below `1.5`. |
| AI known-point benefit/harm | 16,035 / 12,543 = 1.2784 | Passes the post-AI floor of `1.2`. |
| Adapter candidate reweight precision on known points | 0.795625 | High precision, but only 7,452 known candidates / 0.0966% known-Novel coverage. |
| Target-bridge evidence / capacity merge / candidate added | 161 / 12 / 11 | Evidence is far too sparse to establish a student-facing path. |
| Boundary proposal accepted | 0 | Correctly blocked by the independent Base-conflict veto. |

## 6. Frozen Entry Gate

| Gate | Requirement | Result | Decision |
|---|---|---:|---|
| PTv3/VLM same-class prototype separation | Positive diagonal margin | 0.358713 | Pass |
| Residual parameter budget | rank 8, small Adapter | 5,704 parameters | Pass |
| Candidate-count-1 partial violation | 0 | 0 | Pass |
| Hard target changes | 0 | 0 | Pass |
| Hard checksum delta | 0 | 0 | Pass |
| Adapter-supported partial-loss mass ratio | >= 0.05 | 0.085407 | Pass |
| Raw Novel membership gain | > 0 | 0.0000 pp | **Fail** |
| Raw known-point benefit/harm | >= 1.5 | 1.4565 | **Fail** |
| Post-AI benefit/harm | >= 1.2 | 1.2784 | Pass |
| Reliable Base-to-Novel proposal | non-empty accepted set | 0 accepted | **Fail** |
| Student-consumable new bridge mass | positive bridge partial mass | 0 | **Fail** |

Although the audit records 11,669 fusion-side changes on ignore regions, `hard_target_changes=0` and `hard_checksum_delta=0`. Thus the current positive pre-PS/AI identity signal does not become a new, auditable student supervision signal. This is why the full student run is blocked rather than merely deferred.

## 7. Why `full20` Was Not Started

The launcher itself requires `ALLOW_FULL20_AFTER_FROZEN_GATE=1`. This variable was intentionally left unset. Launching it would not be a valid fast verification because:

1. The only raw gain is Novel-to-Novel relabeling; raw Novel membership does not improve.
2. The raw benefit/harm ratio misses the predeclared threshold by `0.0435`.
3. The Base-cache holdout gives no reliable Base-to-Novel transfer under the fixed risk constraints.
4. The bridge has only 161 evidence points and zero bridge partial-loss mass, so no new student-consumable supervision is demonstrated.

This is a negative result about the current v2g intervention, not an OOM, infrastructure, or checkpoint failure.

## 8. Reproduction Record

Remote repository:

```text
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp
```

Artifacts:

```text
Support checkpoint:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
ucgra_v2g_cache64_support_full_k5_regis1_20260809_run1/
novel_class_adapter_ucgra_v2_last.pth
SHA256: 7c2ebc9728377d3f86c81b90ab3adac4014cf2a451947bbf98c1f44d3066d243

Support report:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
ucgra_v2g_cache64_support_full_k5_regis1_20260809_run1/
ucgra_v2_support_fit_report.json

Frozen audit:
/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/
ucgra_v2g_cache64_val_frozen_k5_regis1_20260809_run1/
v3u_fusion_frozen_quality_audit.json
SHA256: e241a2d580891ae39d2fd16305c6a478d3a363d4b6daa7b153b15036aa02ef05

Logs:
/duqifei/duqifei/fewshot/logs/
ucgra_v2g_cache64_support_full_k5_regis1_20260809_run1/
ucgra_v2g_cache64_val_frozen_k5_regis1_20260809_run1/
```

Executed support-fit command:

```bash
cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp
TAG=ucgra_v2g_cache64_support_full_k5_regis1_20260809_run1 \
CUDA_DEVICES=4,5,6,7 NUM_GPUS=4 \
bash tools/run_ucgra_v2_support_fit_20260809.sh
```

Executed frozen-audit command:

```bash
cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp
TAG=ucgra_v2g_cache64_val_frozen_k5_regis1_20260809_run1 \
ADAPTER_CHECKPOINT=/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/ucgra_v2g_cache64_support_full_k5_regis1_20260809_run1/novel_class_adapter_ucgra_v2_last.pth \
CUDA_DEVICES=4,5,6,7 NUM_GPUS=4 \
bash tools/run_ucgra_v2_frozen_audit_20260809.sh
```

The post-completion strict confirmation used:

```powershell
python .\wait_remote_experiment.py --host a800 `
  --tag ucgra_v2g_cache64_val_frozen_k5_regis1_20260809_run1 `
  --gpu-ids 4,5,6,7 --strict-completion --ssh-connect-timeout 120 `
  --no-require-seen-gpu-active --no-require-seen-all-gpu-active --quiet
```

It returned `state=completed`, `done=0`, zero matching processes, and all four experiment activity markers. The two `--no-require-seen-*` flags are appropriate only for this post-hoc check; a live wait must retain the default activity-observation requirements.

## 9. Next Experiment: Prerequisites, Not a Hyperparameter Search

Do not increase rank, relax `base_conflict_cap`, treat `-1` as background, or launch `full20` to compensate for the failed gate. The next iteration should first establish reliable boundary evidence while preserving the same frozen PTv3/VLM and original PS/AI interfaces.

| Phase | Single purpose | Required measurement before proceeding | Stop condition |
|---|---|---|---|
| P0: coverage audit | Determine whether NB-Mix can expose a usable Base cache. | Per-class Base-cache coverage, per-class holdout counts, coordinate-match rate. | If reliable cache coverage remains near 12 Base classes, do not fit a new boundary rule. |
| P1: class-conditioned holdout calibration | Build a boundary veto/acceptance curve only from reliable Base GT and independent holdout records. | Candidate coverage, precision, Base FP rate, benefit/harm per Base/Novel destination pair. | If no non-empty set passes `Base FP <= 0.0015`, `benefit/harm >= 2.5`, and support hits >= 8, retain the no-transfer policy. |
| P2: frozen adapter audit | Test one fixed rank-8 intervention that can add PS/AI candidates without changing hard targets. | Raw membership delta > 0, raw benefit/harm >= 1.5, AI benefit/harm >= 1.2, no count-1 violation, positive bridge partial mass. | Any failed gate blocks `full20`. |
| P3: one matched student run | Run the existing 20-epoch student protocol only after P2 passes. | mIoU-B, mIoU-N, mIoU-A, HM against the strict baseline. | Stop if mIoU-B drops materially or mIoU-N/HM do not exceed the baseline. |

The central technical change for P0-P2 should be evidence acquisition and calibration at the Base-vs-Novel boundary, not a larger adapter. The present pairwise residual already demonstrates that representation alignment is possible; what is missing is a reliable, student-consumable intervention surface.

## 10. Conclusion

UCGRA v2g is technically integrated as a constrained Vision-Language Adapter rather than a standalone classifier, LoRA fine-tune, or pseudo-label distillation head. It aligns cross-model Novel prototypes and yields a small pre-PS identity gain that persists after AI, while preserving Base-to-Novel FP safety. However, the gain is too sparse, does not improve Novel membership, and does not produce a valid Base-to-Novel or bridge supervision path. The current formulation is therefore not worth expensive student training; future work should first solve the lack of reliable Base-boundary evidence under the existing risk constraints.
