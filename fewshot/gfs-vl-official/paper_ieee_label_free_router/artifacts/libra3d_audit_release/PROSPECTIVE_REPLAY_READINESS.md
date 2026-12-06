# Fully Prospective Replay Completion Note

This note records the status of the post-freeze prospective replay used by the
LiBRA-3D manuscript. Route57 is now complete as a small fully prospective
protocol audit.

## Completed Evidence

Available locked artifacts:

- Route54 low-tail blind replay:
  - 4 candidates.
  - Candidate pool was generated after the development rule freeze.
  - Locked screening was written before audit training.
  - All candidates were rejected, and three later became audit-only false
    negatives.

- Route56 checkpoint-archive replay:
  - 30 candidates across 10 one-shot pools.
  - Locked screening and post-screening training plans are independently
    verifiable.
  - The manifest explicitly records that this is a checkpoint-archive replay,
    not a newly trained fully prospective candidate-generation experiment.

- Route57 fully prospective replay:
  - 12 newly generated candidates across four one-shot pools.
  - Dataset/split pools: ScanNet200 regis2/regis5 and ScanNet++ regis2/regis5.
  - Families per pool: novel expansion with background cap,
    support-balanced low-tail probe, and background-cap-only conservative probe.
  - Candidate generation, locked screening, and audit training are separated.
  - Locked screening excludes dataset, split, HM, IoU, Base, Novel, and
    audit-delta fields.
  - Post-screening audit training covers both accepted and rejected candidates.

The verifier in this artifact release confirms that locked screening files do
not contain dataset, split, HM, IoU, or audit-metric fields.

## Route57 Outcome

Route57 is a small protocol validation and false-negative boundary audit. It
should not be read as a large prospective performance benchmark.

- Pools: 4.
- Candidates: 12.
- Locked decisions: 1 train, 11 reject.
- Audit classes after post-screening training: 1 TP, 0 FP, 3 FN, 8 TR.
- Pass precision: 1.0000.
- Reject false-negative rate: 0.2727.
- Candidate-only best in frozen top-2: 0.7500.
- Candidate-only best in frozen top-3: 1.0000.
- Candidate-training reduction if only passed candidates are fully trained:
  91.67%.
- Reference-included reduction from 4 reference + 12 candidate full runs to
  4 reference + 1 passed candidate full run: 68.75%.

All final HM, Base, Novel, mIoU, delta-HM, TP/FP/FN/TR, and best-hit labels are
audit-only values written after the locked screening decision.

## Remaining Scope

The strongest next validation would be a larger prospective replay with more
splits, more candidate-generation batches, and possibly a separate backbone or
seed set. Route57 closes the minimal prospective-protocol gap, but its size is
too small to establish universal routing robustness or a general threshold law.

## GPU and Wait Constraints

The Route57 jobs used only GPU 4/5/6/7. Before entering the wait script, each
launched job was checked for:

- supervisor pid/status file;
- live process;
- absent or incomplete done marker;
- GPU 4/5/6/7 load or train/test log progress.

The blocking wait command used the local script
`D:\Ai\a800\scripts\wait_remote_experiment.py` with the Route57 tag, remote log
directory, GPU ids `4,5,6,7`, GPU-load blocking, idle exits, and OOM exits.
