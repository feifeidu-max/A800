#!/usr/bin/env bash
set -euo pipefail

ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
OUT_DIR="${ROOT}/logs/nbmix_diagnostics"
SAMPLES="${1:-32}"

mkdir -p "${OUT_DIR}"
cd "${REPO}"
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"

for dataset in scannet200 scannetpp; do
  for split in regis1 regis3; do
    for method in base support_balanced hardclass recoverable_hardclass contextaware; do
      case "${method}" in
        base)
          cfg="configs/${dataset}/semseg-pt-v3m1-0-gfsregistrain_k5.py"
          ;;
        support_balanced)
          cfg="configs/${dataset}/semseg-pt-v3m1-0-gfsregistrain_k5_nbmix_support_balanced.py"
          ;;
        hardclass)
          cfg="configs/${dataset}/semseg-pt-v3m1-0-gfsregistrain_k5_nbmix_hardclass.py"
          ;;
        recoverable_hardclass)
          cfg="configs/${dataset}/semseg-pt-v3m1-0-gfsregistrain_k5_nbmix_recoverable_hardclass.py"
          ;;
        contextaware)
          cfg="configs/${dataset}/semseg-pt-v3m1-0-gfsregistrain_k5_nbmix_contextaware.py"
          ;;
      esac

      out="${OUT_DIR}/diag_${dataset}_${split}_${method}_s${SAMPLES}_20260527.json"
      echo "==== ${dataset} ${split} ${method}"
      "${PY}" scripts/diagnose_nbmix_insertions.py \
        --dataset "${dataset}" \
        --config-file "${cfg}" \
        --split "${split}" \
        --samples "${SAMPLES}" \
        --output "${out}"
    done
  done
done
