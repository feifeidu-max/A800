# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

GFS-VL / RCPL research workspace for generalized few-shot 3D point cloud semantic segmentation (CVPR 2025). Two code repositories live here:

- **`gfs-vl-official/`** — Official GFS-VL codebase; baseline reproduction, docs, shared backbone. Do NOT merge experimental RCPL changes back here.
- **`gfs-vl-rcpl-incremental-exp/`** — Isolated copy for incremental RCPL experiments. New RCPL logic goes here only. Shares `data/` and `pretrain_weights/` via symlinks, and `exp/scannet200/ptv3_bk` → official's clean backbone.

Datasets: ScanNet200 (`data/ScanNet200/`), ScanNet++ (`data/ScanNetpp/`).

## Environment

```bash
source /mnt/sda1/feifei/miniconda3/envs/pointcept/bin/activate
cd /mnt/sda1/feifei/FewShot/gfs-vl-official  # or gfs-vl-rcpl-incremental-exp
python -m py_compile pointcept/engines/train.py  # syntax check
```

Conda env: `pointcept`. CUDA 11.8+, PyTorch 1.13+. Tested on RTX 3090 and A100.

## Key Commands

### Training (single regis example)

```bash
cd gfs-vl-official
sh scripts/train.sh -p python -d scannet200 \
  -c semseg-pt-v3m1-0-gfsregistrain_k5 \
  -n <exp_name> -g 1 \
  -o batch_size=2 -o num_worker=8 \
  -o regis_train_list='["regis1"]' \
  -o vlm_3d_weight=./pretrain_weights/sparseunet32_636.pth \
  -o backbone_weight=./exp/scannet200/ptv3_bk/model/model_best.pth
```

### RCPL experiments (in `gfs-vl-rcpl-incremental-exp/`)

```bash
sh scripts/train.sh -p python -d scannet200 \
  -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1 \
  -n <exp_name> -g 1
```

### Auto-resume supervisor

```bash
setsid python scripts/auto_resume_train.py <args> >> <launcher.out> 2>&1 < /dev/null &
```

### Chain status monitor

```bash
python scripts/chain_status.py --watch          # terminal watch mode
python scripts/chain_status.py --html /tmp/chain_status.html --port 8080 -i 5  # HTTP server
```

### Syntax check (no GPU needed)

```bash
python -m py_compile pointcept/engines/train.py pointcept/engines/hooks/evaluator.py
```

## Architecture

**Framework**: Pointcept-style registry pattern. Models, datasets, trainers, testers registered by string name and built from config dicts.

**Training flow**: `tools/train.py` → `engines/launch.py` (DDP) → `DefaultTrainer` in `pointcept/engines/train.py` → hook-based lifecycle (`before/after_train/epoch/step`).

**PLA model architecture**: Dual-branch design — a 3D VLM (SparseUNet, loaded from `sparseunet32_636.pth`) generates text-aligned visual features for open-vocabulary segmentation, while a PTv3 backbone (from `model_best.pth`) provides the point cloud representation. The two branches are fused via cross-attention in `pointcept/models/PLA/`.

**Key files**:
- `pointcept/engines/train.py` — Core training logic with RCPL implementation
- `pointcept/engines/hooks/` — Checkpoint, evaluation, logging hooks
- `pointcept/datasets/` — ScanNet200/ScanNet++ dataset + transforms
- `pointcept/models/` — PTv3 backbone, SparseUNet (3D VLM), losses
- `pointcept/models/PLA/` — PLA model: pcseg config, text/vision networks, external libs
- `pointcept/utils/registry.py` — OpenMMLab-style registry
- `pointcept/utils/config.py` — Config parsing from Python files
- `configs/` — Python config files organized by dataset (`scannet200/`, `scannetpp/`)
- `scripts/auto_resume_train.py` — OOM recovery, batch size scheduling, checkpoint resumption
- `scripts/chain_status.py` — Multi-chain status monitoring (CLI + HTML)

**Config system**: Python files (not YAML). Base configs in `configs/_base_/`, dataset-specific overrides in subdirectories. Override via `-o key=value` on command line.

**Config naming convention**: `semseg-pt-v3m1-0-gfsregistrain_k{1,5}_rcpl_{variant}.py` where variant is one of: `regis1` (single regis), `lossfix`, `cqg_v3_base_soft_quota`, `cqg_v3_no_entropy`, `entropy_lite`, `entropy_risk_gated_v2_full`, `hop_lite_smoke`, `bar`, `bar_lite_full`, etc.

## Experiment Orchestration

### Chain scripts (root `scripts/`)

The primary experiment orchestration mechanism. Each chain script runs a sequence of training stages (regis1→regis5) across datasets, with automatic checkpoint handoff between stages. Key chain scripts:

- `run_cqg_v3_base_soft_quota_full5_chain.py` — CQG-v3D soft-quota, full 5-regis chain (current mainline)
- `run_cqg_v3_base_reject_balanced_chain.py` — CQG-v3B hard-reject, dual-GPU balanced chain
- `run_cqg_v3_noentropy_full_chain.py` — CQG-v3 no-entropy variant
- `run_entropy_lite_regis3_5_chain.py` — Entropy-lite from regis3 onward
- `run_risk_gated_entropy_v2_full_chain.py` — Risk-Gated Entropy v2
- `run_lossfix_rcpl_regis2to5_then_baseline.py` — Lossfix RCPL then baseline

Chain scripts write state to `exp_chains/{chain_name}/` and coordinate via `supervisor_state.json` files.

### Auto-resume supervisor (`scripts/auto_resume_train.py`)

State machine that wraps training with automatic recovery:
- **State file**: `supervisor_state.json` in the experiment directory
- **Attempt management**: Each run creates an attempt directory (`{exp_name}_attempt{N}_bs{B}_chunk{C}`)
- **OOM recovery**: Detects OOM → retries with bs=2 → gradual recovery through bs ladder
- **GPU monitoring**: Checks `nvidia-smi` for other users' processes; drops to conservative bs if detected
- **Checkpoint handoff**: For chain scripts, waits for upstream stage's `supervisor_state.json` to show `success`

### Experiment directory layout

```
exp/{dataset}/{exp_name}/
  config.py                    # frozen config copy
  model/                       # checkpoints
    model_last.pth             # latest full model
    regis1_model_last.pth      # per-regis checkpoint
  train.log                    # training output
  supervisor.log               # supervisor output
  supervisor_state.json        # supervisor state machine

exp_chains/{chain_name}/
  chain_state.json             # chain-level state
  {dataset}_{regis}/           # per-stage state
```

## RCPL Method Variants

The project explores multiple RCPL (Risk-Controlled Partial-Label learning) approaches for improving few-shot segmentation by better handling unknown/background regions:

- **CQG-v3 (Candidate Quality Gate v3)** — Current mainline. Quality-gated candidate selection with multiple sub-variants: `base_reject` (hard reject), `base_soft` (soft weighting), `base_soft_quota` (soft + quota limit, current focus), `no_entropy` (without entropy weighting), `point` (point-level gating).
- **Entropy-lite** — Lightweight entropy-based candidate filtering.
- **Risk-Gated Entropy v2** — Risk-gated entropy weighting for candidate selection.
- **HoP-lite** — Lightweight histogram of proposals variant.
- **BAR** — Baseline-adjusted RCPL.
- **Lossfix** — Loss function fix applied to earlier RCPL experiments.

Training logs include RCPL-specific metrics: `loss_hard`, `loss_partial`, `loss_bar`, `rcpl_candidate_size`, `rcpl_singleton_ratio`, `rcpl_partial_ratio`, `rcpl_ignore_ratio`, `candidate_size_histogram_*`.

## Critical Rules

### batch_size_val / batch_size_test MUST be 1
`GFSSemSegTester.one_regis_test()` requires test batch size = 1. Never let these follow train batch size. Train bs can go up to 12, but eval/test stays at 1.

### Resume, don't restart
When re-launching training, default to resuming from the latest checkpoint. Only train from scratch if no checkpoint exists, it's corrupted, or the user explicitly requests it.

### Check GPU before launching
Before starting training, check if the target GPU is idle. If idle, start with aggressive batch size (bs=12). If occupied, use conservative bs=4.

### Supervisor auto-recovery rules
- OOM → auto-retry with bs=2, then gradually recover to bs=4, then bs=12 if GPU stays free
- Human kill (SIGTERM/SIGINT) → write `failed_killed`/`stopped_by_user` and exit. Do NOT auto-resume.
- Other unexpected exits → attempt auto-restart

### Two-phase launch verification
"Launched" ≠ "running". Verify both:
1. `ps -eo pid,ppid,pgid,sid,stat,etime,cmd | rg 'auto_resume_train.py|tools/train.py'`
2. `nvidia-smi --query-compute-apps=pid,process_name,gpu_uuid,used_memory --format=csv,noheader,nounits`

Only say "training is running" when the training PID is alive AND has GPU memory allocated.

### Kill doesn't kill everything
Killing the supervisor doesn't guarantee the training process dies. Always check for remaining `tools/train.py` processes and kill their process group if needed.

### No auto-archiving of exp/ directories
Do not auto-move experiment directories on launch. Keep them in place — auto-archiving breaks resume paths and chain checkpoint handoffs.

### Backbone integrity
ScanNet200 experiments MUST use the clean base-only backbone at `exp/scannet200/ptv3_bk/model/model_best.pth`. Verify `module.seg_head.weight` shape is `(12, 64)`. Shape `(200, 64)` means contaminated (full 200-class supervised), not paper-comparable.

### Log directory must exist before nohup
When launching background tasks with `nohup ... > path/to/log.out`, ensure the directory exists first with `mkdir -p`, otherwise the shell redirect fails silently and the process never starts.

## Searching Code

```bash
rg "class .*Trainer|def train|TRAINERS" gfs-vl-official/pointcept gfs-vl-official/tools
rg "rcpl_|partial|candidate" gfs-vl-official/pointcept gfs-vl-official/configs
rg "ScanNet|ScanNetPP|DATASETS" gfs-vl-official/pointcept/datasets gfs-vl-official/configs
```

Avoid scanning `data/`, `pretrain_weights/`, `.git/` — they're huge.

## Large Directories (do not traverse unnecessarily)

`data/`, `pretrain_weights/`, `.git/`, `downloads/`, `migration_bundle_gfs_vl_rcpl/`, `exp/`

## Other Directories

- `scripts/` (root) — Chain supervisor scripts and `chain_status.py` monitor
- `scripts/` (in each repo) — `auto_resume_train.py`, `train.sh`, `test.sh`, migration scripts
- `exp_chains/` — Chain experiment output directories with per-stage state
- `docs/` — Chinese documentation: supervisor experience notes, RCPL method analysis (原因分析N.md), experiment roadmaps (行动路线N.md), paper writing materials
- `fewshot/` — Papers and notes (separate git repo)
- `clash-for-linux-install/` — Unrelated, do not touch