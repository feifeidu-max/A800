# LiBRA-3D Audit Artifact Release

This directory collects the locked CSV and JSON artifacts used to audit the
LiBRA-3D label-free candidate-budget routing protocol. The purpose is to make
the pre-metric and manifest-locked claims independently inspectable from files,
not only from manuscript prose.

## Scope

The release contains five artifact groups.

1. `route54_blind_lowtail/`
   - A post-freeze low-tail blind replay with four candidates.
   - The locked screening file was written before audit training.
   - All final HM/IoU values are audit-only and appear only in post-screening
     audit summaries.

2. `route56_checkpoint_archive/`
   - A 30-candidate frozen checkpoint-archive replay over 10 one-shot pools.
   - This is a protocol-transparency and false-negative audit, not a fully
     prospective newly trained candidate-generation study.
   - The manifest records this limitation explicitly in `prospective_limit`.

3. `route57_prospective_replay/`
   - A small fully prospective post-freeze replay with 12 newly generated
     candidates over four one-shot pools: ScanNet200 regis2/regis5 and
     ScanNet++ regis2/regis5.
   - Candidate generation, locked screening, and audit training are separated:
     the locked screening file excludes HM/IoU and dataset/split identity, and
     the audit metrics are written only after screening is locked.
   - The replay passes one candidate and rejects 11. Post-screening audit
     training gives 1 TP, 0 FP, 3 FN, and 8 TR relative to the split reference
     HM. This is a small prospective protocol validation and false-negative
     boundary audit, not a broad performance validation set.

4. `route57_prospective_replay_gpu67_subset/`
   - A strict GPU6/7 post-freeze prospective screening subset with six newly
     generated ScanNet++ one-shot short checkpoints.
   - Candidate generation and locked screening are retained, but post-screening
     full audit training is not included. Use this subset only as procedural
     locked-screening evidence, not as an additional HM audit.
   - The screen rejects all three regis2 candidates and accepts one of three
     regis5 candidates.

5. `reviewer_risk_tables/`
   - Metric-exclusion audit, same-budget router baselines, and normalized
     candidate-search cost estimates used by the manuscript.
   - Main-result paired split HM deltas and five-split bootstrap summaries.

## File Roles

Locked pre-routing files:

- `manifest_*.json`: rule, score, candidate list, GPU/batch metadata,
  route-time excluded inputs, and candidate-pool provenance.
- `diagnostics_redacted_*.csv`: label-free candidate-reference diagnostic
  values. These files omit final HM/IoU. For blind replays, they also omit
  dataset and split identity.
- `locked_screening_*.csv`: anonymized screening decisions written before audit
  training. These files contain the frozen gate decision and score but no
  final metric fields.

Post-screening files:

- `locked_training_plan_*.csv`: maps locked blind candidates back to dataset,
  split, config, checkpoint, seed, and GPU for audit training. This file is
  allowed to contain dataset/split identity because it is written only after
  screening is locked.
- `route*_audit_*.csv`: audit-only final metrics and derived TP/FP/FN/TR labels
  computed after screening. These values are never router inputs.
- `main_hm_split_uncertainty*.csv`: paired split-level HM deltas and descriptive
  five-split bootstrap summaries for the main table. These files are reporting
  audits over completed evaluation logs, not router inputs.

## Pre-Metric Boundary

Excluded route-time inputs for the deployable screening decision are:

- validation labels
- query/test labels
- final IoU/HM or other final metric feedback
- dataset identity
- split identity

The locked screening CSV is the file to inspect for this boundary. The training
plan and audit metric files are post-screening artifacts and should not be used
to infer what the router observed.

## Reproduction Commands

The original remote workspace is:

```bash
cd /duqifei/duqifei/fewshot
```

Route54 diagnostic screening:

```bash
python scripts/route54_blind_lowtail_diag.py \
  --manifest logs/route54_blind_lowtail_diag/manifest_route54_blind_lowtail_diag_p1_20260603_run1.json
```

Route54 audit training:

```bash
ROUTE54_DIAG_LOG_DIR=/duqifei/duqifei/fewshot/logs/route54_blind_lowtail_diag \
ROUTE54_DIAG_TAG=route54_blind_lowtail_diag_p1_20260603_run1 \
python scripts/route54_blind_lowtail_train.py --include reject
```

Route56 checkpoint-archive manifest and screening:

```bash
python scripts/build_route56_frozen_archive_manifest.py
python scripts/route54_blind_lowtail_diag.py \
  --manifest logs/route56_frozen_archive_replay/manifest_route56_frozen_archive_diag_p1_20260604_run3.json
```

Route56 audit training/continuation used the locked training plan written by
the diagnostic step. The exact supervisor output and status files are retained
in the remote log directories listed in the JSON manifests.

Route57 fully prospective replay:

```bash
python scripts/route57_prospective_short_candidates.py
python scripts/route54_blind_lowtail_diag.py \
  --manifest logs/route57_prospective_short_candidates/diag_manifest_route57_prospective_diag_p1_20260604_run2.json \
  --max-val-batches 12
ROUTE_ALLOWED_GPUS=4,5,6,7 \
ROUTE54_DIAG_LOG_DIR=/duqifei/duqifei/fewshot/logs/route57_prospective_diag \
ROUTE54_DIAG_TAG=route57_prospective_diag_p1_20260604_run2 \
ROUTE54_TRAIN_LOG_DIR=/duqifei/duqifei/fewshot/logs/route57_prospective_audit_train \
ROUTE54_TRAIN_TAG=route57_prospective_audit_train_p1_20260605_run1 \
python scripts/route54_blind_lowtail_train.py \
  --diag-tag route57_prospective_diag_p1_20260604_run2 \
  --include-decisions train,reject \
  --training-purpose route57_prospective_audit_after_locked_screening
```

When rerunning long jobs, use only the allowed GPU set for the current protocol
and wait with `D:\Ai\a800\scripts\wait_remote_experiment.py` after confirming
that the supervisor pid exists, the process is alive, and GPU load or log
progress has appeared.

## Known Limitations

This release proves that Route54, Route56, and Route57 are manifest-locked and
pre-metric at screening time. Route57 satisfies a small fully prospective replay:
new candidates are generated after rule freeze, locked screening is written
before audit metrics are read, and both accepted and rejected candidates are
trained only after screening. Its scope remains small, so the manuscript treats
it as protocol validation and false-negative boundary evidence rather than as a
large prospective performance benchmark.

The GPU6/7 subset further checks that newly generated candidates can be screened
under the current restricted GPU allocation. It does not include post-screening
HM audit training and should not be counted as an additional performance result.
