#!/bin/bash
# Run ONE CPU stage of the decision-repair stage-1 experiment.
# Never advances to the next stage; the operator submits each stage explicitly.
set -euo pipefail

NEW=/chencen005/users/duqifei/work2_decision_repair_20261111_v2
OLD=/chencen005/users/duqifei/work2_anchor_readout_20261111_v1
UP=/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109
UP_ROOT=$UP
UP=$UP/runs
PY=/duqifei/duqifei/.conda/envs/pointcept/bin/python

stage="$1"; key="$2"; seed="$3"
scope="${4:-d12}"
base_stage="${stage%2}"
man="$NEW/plans_v2/manifest.json"
[ -f "$man" ] || { echo "manifest missing" >&2; exit 3; }
mansha=$(sha256sum "$man" | cut -d' ' -f1)

sealed_dir() {
  local d
  for d in $(ls -d "$@" 2>/dev/null | sort -r); do
    if [ -f "$d/seal.json" ]; then echo "$d"; return 0; fi
  done
  return 1
}

support_dir=""
for base in "$NEW" "$OLD" "$UP_ROOT"; do
  support_dir=$(sealed_dir "$base/runs/${key}_support_s"*) && break
  support_dir=""
done
[ -n "${support_dir:-}" ] || { echo "no sealed support bank for $key" >&2; exit 3; }
suppsha=$(sha256sum "$support_dir/seal.json" | cut -d' ' -f1)

run() {
  local out="$1"; shift
  if [ -e "$out" ]; then echo "REFUSE existing $out" >&2; exit 2; fi
  echo "== $stage $key seed=$seed scope=$scope -> $(basename "$out")"
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    "$PY" -I -B "$NEW/code_v2/$stage.py" \
      --manifest "$man" --manifest-sha256 "$mansha" \
      --key "$key" --scope "$scope" --stage "$base_stage" \
      --out-dir "$out" --seed "$seed" "$@"
  echo "== seal $(sha256sum "$out/seal.json" | cut -d' ' -f1)"
}

case "$stage" in
  fit2)
    run "$NEW/runs/${key}_${scope}_fit2_s${seed}_a1" \
      --support-dir "$support_dir" --support-seal "$suppsha"
    ;;
  predict2)
    fitdir=$(sealed_dir "$NEW/runs/${key}_${scope}_fit2_s${seed}_a1") || { echo "no sealed fit2" >&2; exit 3; }
    if [ "$scope" = "d12" ]; then
      dumpdir=$(sealed_dir "$OLD/runs/${key}_dump_s${seed}_a"*) || { echo "no sealed dump" >&2; exit 3; }
    else
      dumpdir=$(sealed_dir "$OLD/runs/${key}_${scope}_dump_s${seed}_a"*) || { echo "no sealed dump" >&2; exit 3; }
    fi
    fitsha=$(sha256sum "$fitdir/seal.json" | cut -d' ' -f1)
    dumpsha=$(sha256sum "$dumpdir/seal.json" | cut -d' ' -f1)
    run "$NEW/runs/${key}_${scope}_predict2_s${seed}_a1" \
      --fit-dir "$fitdir" --fit-seal "$fitsha" --dump-dir "$dumpdir" --dump-seal "$dumpsha"
    ;;
  evaluate2)
    preddir=$(sealed_dir "$NEW/runs/${key}_${scope}_predict2_s${seed}_a1") || { echo "no sealed predict2" >&2; exit 3; }
    predsha=$(sha256sum "$preddir/seal.json" | cut -d' ' -f1)
    run "$NEW/runs/${key}_${scope}_evaluate2_s${seed}_a1" \
      --pred-dir "$preddir" --pred-seal "$predsha"
    ;;
  *) echo "unsupported stage $stage" >&2; exit 4 ;;
esac
