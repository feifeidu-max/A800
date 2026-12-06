#!/bin/bash
# Launch one GPU stage (support|dump) detached on the remote host.
# Usage: launch_stage.sh <stage> <key> <scope> <seed> <attempt>
set -euo pipefail

R=/chencen005/users/duqifei/work2_anchor_readout_20261111_v1
PY=/duqifei/duqifei/.conda/envs/pointcept/bin/python
MAN=$R/plans_v1/manifest.json

stage="$1"; key="$2"; scope="$3"; seed="$4"; attempt="${5:-a1}"
[ "$stage" = "support" ] || [ "$stage" = "dump" ] || { echo "gpu stages only" >&2; exit 3; }

mansha=$(sha256sum "$MAN" | cut -d' ' -f1)
if [ "$scope" = "d12" ]; then
  out="$R/runs/${key}_${stage}_s${seed}_${attempt}"
else
  out="$R/runs/${key}_${scope}_${stage}_s${seed}_${attempt}"
fi
job="$R/jobs/$(basename "$out")"
if [ -e "$out" ]; then echo "REFUSE existing output: $out" >&2; exit 2; fi
mkdir -p "$job"

nohup setsid env \
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 \
  "$PY" -I -B "$R/code_v1/dump.py" \
  --manifest "$MAN" --manifest-sha256 "$mansha" \
  --key "$key" --scope "$scope" --stage "$stage" \
  --out-dir "$out" --seed "$seed" --gpu 7 --verify-geometry \
  > "$job/driver.log" 2>&1 &

echo "PID=$! OUT=$out JOB=$job"
