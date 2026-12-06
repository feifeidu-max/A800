# Main Table Completion Plan

Date: 2026-07-14

## Goal

Complete the table cells from eligible published evidence or reproducible local evidence in the five-split quality table at:

`D:\AI\A800\_overleaf_extract\__Prospective_Candidate_Budget_Allocation_via_Evaluation_Free_Transductive_Routing_for_Generalized_Few_Shot_3D_Segmentation\manuscript\main_libra3d_aaai2027_rewrite.tex` (`tab:quality`).

This is a table-completion effort, not a new method search. No threshold, candidate pool, loss weight, checkpoint-selection rule, seed, or training schedule may be changed in response to test HM.

## Evidence Inventory Completed on 2026-07-14

| Table row / setting | Status | Evidence / action |
|---|---|---|
| GFS-VL (reported), all four cells | usable after source-table audit | The archived original-paper transcription at `/duqifei/duqifei/fewshot/gfs-vl-official/docs/GFS_VL_PAPER_RESULTS.md` records `0.4092`, `0.4312`, `0.2947`, and `0.3182` for S200-1, S200-5, S++-1, and S++-5; raw PDF: `/duqifei/duqifei/fewshot/fewshot/GFS-VL.pdf`. Verify the PDF table before paper editing. These are published values, not local runs. |
| Local-GFSVL (ours, bs12), all four cells | complete | Five-split Route32 runs exist on the server: `0.3965`, `0.4242`, `0.2878`, `0.3063` for S200-1, S200-5, S++-1, S++-5. Do not rerun. |
| Strong-Baseline and Exhaustive-Selection, all four cells | complete | Already present in the table. Do not rerun for this task. |
| HOP3D (local, bs8), ScanNet200 5-shot | usable after provenance check | Five completed bs8-fallback splits average to `0.4456`: `/duqifei/duqifei/fewshot/results/hop3d_formal_repair_20260701/metrics_hop3d_per_split.csv`. |
| HOP3D (local, bs8), ScanNet200 1-shot | missing | Requires five formal local splits. Existing `phase2_entropy_256_k1_5.py` is only a template; it has `batch_size=1`, no usable completed run, and must not be reported as bs8. |
| HOP3D (local, bs8), ScanNet++ 1-shot | missing | Requires five formal local splits. Templates exist, but `/duqifei/duqifei/fewshot/HOP3D/exp/scannetpp` has no completed experiment directories. |
| HOP3D (local, bs8), ScanNet++ 5-shot | missing | Requires five formal local splits. Templates exist, but no completed result is available. |

The three HOP3D gaps are therefore 15 Phase-2 split results, not three single runs. The GFS-VL dashes can be closed by a citation/PDF verification, not by new training.

Additional audited reuse boundary: the historical ScanNet200 HOP Phase-1 is base-only (no shot or registration setting), its required checkpoint exists, and its core code hashes match the historical formal bs8 snapshot. It may be reused for the new ScanNet200 1-shot cell only after its checkpoint/config/hash provenance is copied into the new manifest. There is no usable ScanNet++ HOP Phase-1 checkpoint, so ScanNet++ needs a new frozen Phase-1 run.

## Fixed Reporting Contract

1. Use the GFS-VL protocol already stated by the table: ScanNet200 has 12 base / 45 novel classes; ScanNet++ has 12 base / 18 novel classes; each cell is the mean over `regis1` through `regis5`.
2. For each split, calculate HM from that split's Base mIoU and Novel mIoU. Report the arithmetic mean of the five split HMs. Do not calculate HM from five-split averaged Base and Novel values.
3. Record `mIoU`, `Base mIoU`, `Novel mIoU`, `HM`, terminal checkpoint path, config hash, source hash, seed, training wall time, allocated GPU count, and evaluation log for every split.
4. HOP3D is a local reproduction, not a strict official-bs16 reproduction. The historical ScanNet200 5-shot and both ScanNet++ source settings use total bs8; the native ScanNet200 1-shot source uses total bs1. Do not falsely label all four cells `bs8`. Use a row footnote such as `HOP3D (local reproduction; total bs shown per setting; bs8 fallback where applicable)` and disclose `S200-1: bs1; S200-5/S++-1/S++-5: bs8`.
5. Use the terminal schedule checkpoint defined before training. Do not choose a checkpoint, seed, split subset, or HOP loss weight using test HM.
6. Keep `Exhaustive-Selection` labelled analysis-only. Never use it as a deployment result or as an HOP checkpoint selector.

## What Must Not Be Reused Blindly

- The existing `equal_compute_work` protocol covers only ScanNet200 5-shot and is not a launcher for these three cells.
- The existing ScanNet200 1-shot HOP template uses `batch_size=1`. Pointcept requires total batch size to be divisible by world size, so it cannot run unchanged as four-GPU DDP. Preserve the source-native bs1 rather than silently changing the method to bs8.
- The ScanNet++ phase-2 templates list only a subset of registration splits. A formal five-split result needs a separately frozen one-split config for each `regis1` to `regis5`.
- The old GW experiments are single-split migration/audit evidence, not a four-cell main-table baseline.

## Phase 0: Freeze the Reproduction Manifest

Create a new timestamped experiment root, without modifying historical experiments:

`/duqifei/duqifei/fewshot/results/main_table_hop3d_completion_20260714_v1`

The server currently has about 575 GiB free. Keep only terminal/budget-valid checkpoints for this completion run; the planned Phase-1 artifacts and 15 terminal Phase-2 checkpoints should remain well below 20 GiB.

Before any long training, write a `manifest.json` and copy the exact immutable configuration files into that root. The manifest must include:

- HOP3D SHA256 source/config inventory and the launcher command. The source tree has no usable committed history, so train only from a timestamped immutable snapshot/symlinked data root rather than in place.
- Dataset root, preprocessing metadata/version, class-list hashes, and test-loader configuration.
- Reuse the audited base-only ScanNet200 Phase-1 checkpoint for ScanNet200 1-shot only after the manifest records its path and hashes. Freeze and run a new ScanNet++ Phase-1 because no usable ScanNet++ Phase-1 checkpoint exists. Do not train inside the uncommitted HOP3D source tree; snapshot/copy and hash the source/configs first.
- One Phase-2 config per `(dataset, shot, regisN)` with `regis_train_list=["regisN"]`, fixed registration seeds `10, 20, 30, 40, 50`, a fixed framework seed, and a fixed 80-epoch terminal schedule.
- Preserve source-native training shapes: ScanNet200 1-shot is total bs1 on one GPU; ScanNet++ 1-shot and 5-shot are total bs8 across four GPUs. The historical ScanNet200 5-shot bs8 fallback remains a separate completed cell. No batch-size conversion is allowed merely to make the row visually uniform.
- The HOP paper/source-default `w_orth`, OGD, entropy, pseudo-label, optimizer, scheduler, and VLM settings. Freeze source `w_orth=0.1` for ScanNet200 1-shot and source `w_orth=1.0` for ScanNet++ 1/5-shot; do not select either from new HM.
- A unique tag convention such as `main_table_hop3d_{s200|spp}_k{1|5}_regisN_20260714_v1`.

Stop at this phase if the source cannot establish a non-tuned setting for any required HOP parameter. The correct response is an explicit unsupported-cell note, not an unlogged parameter search.

## Phase 1: Compatibility Preflight (No Result Selection)

Run one frozen launch-compatibility check for each target family before formal training:

1. ScanNet200 1-shot on one GPU with source-native total bs1.
2. ScanNet++ 1-shot on four GPUs with source-native total bs8.
3. ScanNet++ 5-shot on four GPUs with source-native total bs8.

The preflight is limited to data loading, model construction, one forward/backward step, OGD basis loading/creation, and one test-loader/evaluator pass. It exists only to detect data-format, class-count, distributed-launch, checkpoint-loading, and memory failures. Its metrics are discarded and may not change any configuration.

Preflight acceptance requires all of the following:

- The declared training shape starts successfully with no CUDA OOM: one worker / bs1 for ScanNet200 1-shot, and four workers / total bs8 for ScanNet++.
- The declared class count and base/novel class lists match the table contract.
- The intended one-split registration set is actually loaded.
- The evaluator emits Base, Novel, and HM fields using the intended ScanNet200 or ScanNet++ test data.
- The Phase-1 checkpoint and OGD gradient basis are consumed by Phase-2 as specified in the manifest.

If a frozen source-native training shape OOMs, do not silently reduce batch size, change crop size, change precision, or use gradient accumulation. Record the failure and amend the protocol/table label before proceeding.

## Phase 2: Formal Training Schedule

HOP3D's ScanNet++ source configuration uses four-GPU DDP, while ScanNet200 1-shot uses source-native one-GPU bs1. With six available cards, use this layout:

| GPU allocation | Work |
|---|---|
| `2,3,4,5` | One ScanNet++ HOP3D Phase-1 or Phase-2 four-GPU DDP job (total bs8). |
| `6,7` | Up to two non-overlapping ScanNet200 1-shot source-native bs1 split jobs; after each job, use the same GPU for its terminal evaluation unless a separately validated evaluator is available. |

Do not launch ScanNet++ HOP jobs on fewer than four GPUs merely to fill all six cards. That would change the distributed training shape and invalidate comparability. The expected formal order is:

1. ScanNet++: run the new frozen Phase-1 on GPUs `2,3,4,5`, then serially run its five 1-shot and five 5-shot Phase-2 splits on that same four-GPU group.
2. In parallel, ScanNet200 1-shot: reuse the audited base-only Phase-1 only after its provenance gate, then drain `regis1` to `regis5` as one-GPU bs1 jobs across GPUs `6,7`.

The already audited ScanNet200 5-shot `0.4456` is retained as historical completed evidence and is not rerun unless its provenance audit fails.

Historical ScanNet200 5-shot Phase-2 runs took about 7.8-8.0 wall-hours each on four A800s, plus about 11.0 hours for its Phase-1. The ScanNet++ branch therefore has a roughly 90-hour lower bound for one new Phase-1 plus ten Phase-2 jobs if throughput is similar; reserve 4-7 days until its own preflight establishes actual throughput. ScanNet200 1-shot has no formal timing evidence, so use its predeclared one-epoch feasibility run only to estimate its independent GPU6/7 drain time.

## Mandatory Remote-Job Discipline

Before the first formal job, create and preflight a new completion-compatible HOP wrapper inside the new experiment root. Do not modify historical HOP runs. For each tag, the wrapper must run this immutable chain:

1. Train on the tag's frozen GPU allocation: four GPUs `2,3,4,5` for ScanNet++, or one GPU `6`/`7` for ScanNet200 1-shot.
2. On successful training exit, run terminal-checkpoint evaluation on an available GPU from that tag's allocation. The evaluator must not overlap another DDP launch.
3. Write the evaluator output to `HOP3D/exp/<dataset>/<tag>/test.log`, including the final evaluation line expected by the waiting tool.
4. Write a nonempty `summary_<tag>.txt`, `done_<tag>.status` containing exit status `0`, `.end`, and `.exit` only after the terminal evaluator and metric parser succeed. Write a failure status on every non-zero branch.

This wrapper is mandatory because raw HOP training normally writes only `train.log`; `wait_remote_experiment.py --strict-completion` intentionally rejects that as incomplete. First validate the wrapper's markers during the compatibility preflight, without using or comparing its metric values.

For the two concurrent ScanNet200 1-shot workers, add a group supervisor tag. It writes its group `summary`/`done` sentinel only after both child chains have completed and been validated, so one blocker can wait on GPUs `6,7` without a manual polling loop.

For every long job, follow this exact order:

1. Submit the remote training/evaluation process in the background and persist its command, tag, PID, `.start`, `.end`, and `.exit` files in the new result root.
2. Perform a one-time verification that the PID is alive and that the assigned GPUs show the expected process/load. This verification must happen before waiting.
3. Only after the job is confirmed running, block locally with the existing script (the actual filename uses an underscore):

```powershell
python D:\AI\A800\routelock_work\wait_remote_experiment.py `
  --host 800 `
  --tag <frozen-tag> `
  --root /duqifei/duqifei/fewshot `
  --repo /duqifei/duqifei/fewshot/HOP3D `
  --log-dir <remote-log-directory> `
  --gpu-ids <the-tag's-active-GPUs> `
  --interval 60 `
  --timeout 0 `
  --idle-confirmations 2 `
  --no-gpu-idle-exits `
  --strict-completion `
  --no-oom-scan-all-log-dir
```

4. Do not replace this block with sleep loops or manual repeated polling.
5. When the blocker returns, independently check the exit code, completion marker, terminal checkpoint, absence of CUDA/OOM tracebacks, evaluator output, and parsed metric row. GPU-idle alone is not success.

## Phase 3: Per-Cell Acceptance Gate

Mark one HOP3D table cell complete only when all five rows pass:

- `regis1` through `regis5` are present exactly once.
- Each row has a zero exit code, terminal checkpoint, test output, and full metric tuple.
- Config/source/class-list/checkpoint hashes match the frozen manifest.
- No row is a resumed unknown checkpoint, an OOM retry with changed settings, or an early/best-HM checkpoint.
- The aggregation script recomputes the reported four-decimal mean HM from the five raw split rows.

Produce these artifacts per cell:

- `metrics_per_split.csv`
- `aggregate.json` and `aggregate.csv`
- `provenance.json`
- `gpu_hours.csv`
- `integrity_report.md`

## Phase 4: Table Update Only After All Gates Pass

1. Insert only the three newly verified HOP3D means in `tab:quality`.
2. After the original-PDF/table audit, fill the GFS-VL reported row with `0.4092`, `0.4312`, `0.2947`, and `0.3182`. Preserve its `reported` label and add a source-table citation/footnote; do not treat those values as locally reproduced evidence.
3. Change the caption and surrounding prose to distinguish three evidence types: `published result`, `local reproduction`, and `analysis-only upper bound`.
4. State explicitly that HOP3D uses source-native bs1 for ScanNet200 1-shot and bs8 for the other settings, while Local-GFSVL uses bs12. Do not make a global boldface/SOTA claim across these mismatched training systems.
5. Compile the LaTeX document and verify table width, caption accuracy, four-decimal rounding, citations, and that every displayed value has a raw result path.

## Final Deliverable Checklist

- [ ] Original GFS-VL PDF/table checked; published row filled as `0.4092 / 0.4312 / 0.2947 / 0.3182` with a source note.
- [ ] New immutable HOP3D manifest and copied configs created.
- [ ] All three preflights passed without parameter tuning.
- [ ] ScanNet200 1-shot HOP3D: five accepted split rows.
- [ ] ScanNet++ 1-shot HOP3D: five accepted split rows.
- [ ] ScanNet++ 5-shot HOP3D: five accepted split rows.
- [ ] Existing ScanNet200 5-shot `0.4456` provenance rechecked.
- [ ] Aggregation, hashes, GPU-time records, and integrity reports generated.
- [ ] Main table, caption, and claims updated only from accepted evidence.
