#!/bin/bash
# Run ONE CPU stage for one (key, seed, scope) under the shared-disk root.
# Stages are submitted one kind at a time; this script never advances to the next stage.
set -euo pipefail

NEW=/chencen005/users/duqifei/work2_anchor_readout_20261111_v1
PY=/duqifei/duqifei/.conda/envs/pointcept/bin/python
UP=/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109/runs

stage="$1"; key="$2"; seed="$3"; scope="$4"
spec="${5:-variants_stage1.json}"
tag="${6:-}"
anchor_dir="${7:-}"
anchor_seal="${8:-}"
man="$NEW/plans_v1/manifest.json"
mansha=$(sha256sum "$man" | cut -d' ' -f1)

sealed_dir() {
  local d
  for d in $(ls -d "$@" 2>/dev/null | sort -r); do
    if [ -f "$d/seal.json" ]; then echo "$d"; return 0; fi
  done
  return 1
}

support_dir=$(sealed_dir "$NEW/runs/${key}_support_s"*) || support_dir=$(sealed_dir "$UP/${key}_support_s"*)
[ -n "${support_dir:-}" ] || { echo "no sealed support bank for $key" >&2; exit 3; }
suppsha=$(sha256sum "$support_dir/seal.json" | cut -d' ' -f1)

run() {
  local out="$1"; shift
  if [ -e "$out" ]; then echo "REFUSE existing $out" >&2; exit 2; fi
  echo "== $stage $key seed=$seed scope=$scope -> $(basename "$out")"
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    "$PY" -I -B "$NEW/code_v1/$stage.py" \
      --manifest "$man" --manifest-sha256 "$mansha" \
      --key "$key" --scope "$scope" --stage "$stage" \
      --out-dir "$out" --seed "$seed" "$@"
  echo "== seal $(sha256sum "$out/seal.json" | cut -d' ' -f1)"
}

case "$stage" in
  fit)
    out="$NEW/runs/${key}_${scope}_fit${tag}_s${seed}_a1"
    if [ -n "$anchor_dir" ]; then
      run "$out" --support-dir "$support_dir" --support-seal "$suppsha" --spec "$spec" \
        --anchor-dir "$anchor_dir" --anchor-seal "$anchor_seal"
    else
      run "$out" --support-dir "$support_dir" --support-seal "$suppsha" --spec "$spec"
    fi
    ;;
  predict)
    fitdir=$(sealed_dir "$NEW/runs/${key}_${scope}_fit${tag}_s${seed}_a1") || { echo "no sealed fit" >&2; exit 3; }
    if [ "$scope" = "d12" ]; then
      dumpdir=$(sealed_dir "$NEW/runs/${key}_dump_s${seed}_a"*) || { echo "no sealed dump" >&2; exit 3; }
    else
      dumpdir=$(sealed_dir "$NEW/runs/${key}_${scope}_dump_s${seed}_a"*) || { echo "no sealed dump" >&2; exit 3; }
    fi
    fitsha=$(sha256sum "$fitdir/seal.json" | cut -d' ' -f1)
    dumpsha=$(sha256sum "$dumpdir/seal.json" | cut -d' ' -f1)
    run "$NEW/runs/${key}_${scope}_predict${tag}_s${seed}_a1" \
      --fit-dir "$fitdir" --fit-seal "$fitsha" --dump-dir "$dumpdir" --dump-seal "$dumpsha"
    ;;
  evaluate)
    preddir=$(sealed_dir "$NEW/runs/${key}_${scope}_predict${tag}_s${seed}_a1") || { echo "no sealed predict" >&2; exit 3; }
    predsha=$(sha256sum "$preddir/seal.json" | cut -d' ' -f1)
    run "$NEW/runs/${key}_${scope}_evaluate${tag}_s${seed}_a1" \
      --pred-dir "$preddir" --pred-seal "$predsha"
    ;;
  *) echo "unsupported stage $stage" >&2; exit 4 ;;
esac
