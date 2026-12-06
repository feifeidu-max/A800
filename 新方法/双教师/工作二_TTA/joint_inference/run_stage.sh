#!/usr/bin/env bash
set -euo pipefail

ROOT=/duqifei/duqifei/fewshot/HOP3D
WORK=$ROOT/dual_teacher_v4/work2_joint_20261106
PY=/duqifei/duqifei/.conda/envs/pointcept/bin/python
CFG=$ROOT/dual_teacher_v4/work2/cfg_regis1.py
WEIGHT=$ROOT/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth

export CUDA_VISIBLE_DEVICES=7
export PYTHONPATH="$ROOT:$WORK/code"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

mkdir -p "$WORK/runs"
exec 9>"$WORK/runs/gpu7.lock"
if ! flock -n 9; then
  printf '%s\n' 'Another new-plan job holds the GPU7 lock; refusing duplicate launch.' >&2
  exit 73
fi
cd "$ROOT"
case "${1:-}" in
  tests)
    "$PY" "$WORK/code/environment_probe.py" > "$WORK/runs/environment.json"
    "$PY" "$WORK/code/test_suite.py" --out "$WORK/runs/unit_tests.json"
    ;;
  bank)
    "$PY" "$WORK/code/build_memory.py" --config-file "$CFG" --weight "$WEIGHT" \
      --out-dir "$WORK/runs/bank_k5r1" --regis 1 --shot 5 --seed 20261106
    ;;
  smoke)
    "$PY" "$WORK/code/verify_bank.py" --bank-dir "$WORK/runs/bank_k5r1" --out "$WORK/runs/p0_bank.json"
    "$PY" "$WORK/code/run_eval.py" --config-file "$CFG" --weight "$WEIGHT" \
      --bank-dir "$WORK/runs/bank_k5r1" --settings "$WORK/code/dev_candidates.json" \
      --out-dir "$WORK/runs/smoke" --stage smoke --seeds 20261106
    ;;
  dev)
    "$PY" "$WORK/code/run_eval.py" --config-file "$CFG" --weight "$WEIGHT" \
      --bank-dir "$WORK/runs/bank_k5r1" --settings "$WORK/code/dev_candidates.json" \
      --out-dir "$WORK/runs/dev" --stage dev --seeds 20261106
    "$PY" "$WORK/code/calibrate_and_gate.py" freeze --dev-dir "$WORK/runs/dev" \
      --out "$WORK/runs/frozen_settings.json"
    ;;
  test)
    "$PY" "$WORK/code/run_eval.py" --config-file "$CFG" --weight "$WEIGHT" \
      --bank-dir "$WORK/runs/bank_k5r1" --settings "$WORK/runs/frozen_settings.json" \
      --out-dir "$WORK/runs/test" --stage test --seeds 20261106,20261107
    "$PY" "$WORK/code/calibrate_and_gate.py" gates --test-dir "$WORK/runs/test" \
      --out "$WORK/runs/gates.json"
    ;;
  timing_smoke)
    "$PY" "$WORK/code/benchmark_official_source.py" --config-file "$CFG" --weight "$WEIGHT" \
      --runs-root "$WORK/runs" --out-dir "$WORK/runs/timing_smoke" --seed 20261106 --limit 1 --device cuda:0 --measure-joint
    ;;
  timing)
    "$PY" "$WORK/code/benchmark_official_source.py" --config-file "$CFG" --weight "$WEIGHT" \
      --runs-root "$WORK/runs" --out-dir "$WORK/runs/timing" --seed 20261106 --device cuda:0 --measure-joint
    ;;
  *)
    printf '%s\n' 'Usage: run_stage.sh tests|bank|smoke|dev|test|timing_smoke|timing' >&2
    exit 2
    ;;
esac
