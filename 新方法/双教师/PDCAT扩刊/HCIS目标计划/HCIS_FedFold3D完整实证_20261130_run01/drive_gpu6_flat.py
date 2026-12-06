#!/usr/bin/env python3
"""Flat GPU6 queue: dual-teacher SCPP five alignments first, then HOP3D ten scopes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


S = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
PY = '/usr/bin/python3'
EVAL_SHA = 'a4f9d13ae976951887303e49d7ed947606e6c44e2a0054eb373238e881582023'
OUT = S / 'gpu6_flat_queue'


def emit(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.write('\n')


def main():
    OUT.mkdir(mode=0o700)
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='')
    record = {'schema': 'hcis_fedfold_gpu6_flat_queue_v1', 'steps': []}
    emit(OUT / 'started.json', {'schema': record['schema'], 'started': time.strftime('%F %T'),
                                'order': ['scpp_aligned_five_flat', 'hop3d_ten']})
    first = subprocess.run([PY, '-I', '-B', str(S / 'run_scpp_aligned_gpu6_flat.py'),
                            '--stage', str(S), '--evaluator-sha256', EVAL_SHA], env=env).returncode
    record['steps'].append({'step': 'scpp_aligned_five_flat', 'rc': first})
    emit(OUT / 'scpp_finished.json', record['steps'][-1])
    print(json.dumps(record['steps'][-1]), flush=True)
    second = subprocess.run([PY, '-I', '-B', str(S / 'run_query_batch_pool.py'),
                             '--stage', str(S), '--reservation-id', '57'], env=env).returncode
    record['steps'].append({'step': 'hop3d_ten', 'rc': second})
    emit(OUT / 'hop3d_finished.json', record['steps'][-1])
    print(json.dumps(record['steps'][-1]), flush=True)
    ok = first == 0 and second == 0
    record.update(status='complete' if ok else 'needs_review', closed=time.strftime('%F %T'))
    emit(OUT / 'completed.json', record)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
