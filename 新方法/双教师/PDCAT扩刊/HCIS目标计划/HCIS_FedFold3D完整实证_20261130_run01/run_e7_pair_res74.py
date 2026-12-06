#!/usr/bin/env python3
"""Run the two short E7 arms under GPU5 reservation #74 and compare without query GT."""
from datetime import datetime
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

STAGE = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
LAUNCHER = 'launch_pool_res74.py'
LAUNCHER_SHA = '694838e2f5a78a9a0f172ed23bb96da0be345f9bbee5436db312bedc448c2d4d'
ENTRY = 'fold_bundle_pair_res74.py'
OUT = STAGE / 'e7_pair_res74_20261201_run01'
PYTHON = '/usr/bin/python3'
LIMIT = 240
START, END = '2026-12-01 19:00', '2026-12-02 03:00'


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def emit(path, document):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(document, stream, ensure_ascii=True, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--entry-sha256', required=True)
    args = parser.parse_args()
    need(sha(STAGE / LAUNCHER) == LAUNCHER_SHA and sha(STAGE / ENTRY) == args.entry_sha256,
         'launcher or paired replay implementation changed')
    book = str(Path.home() / '.local/bin/gpu-book')
    clock = json.loads(subprocess.run([book, 'gpus'], check=True, capture_output=True, text=True, timeout=20).stdout)
    need(clock['ok'] is True and clock['stale'] is False, 'reservation clock not verified')
    now = datetime.strptime(clock['sampled_at'], '%Y-%m-%d %H:%M')
    start, end = (datetime.strptime(t, '%Y-%m-%d %H:%M') for t in (START, END))
    need(start <= now, 'GPU5 reservation #74 has not started')
    need((end - now).total_seconds() >= 2 * LIMIT + 240, 'entire two-arm bound does not fit before handoff')
    OUT.mkdir(mode=0o700)
    rows = []
    paths = []
    for arm in ('original', 'cold'):
        job = 'e7_pair_' + arm + '_res74'
        command = [PYTHON, '-I', '-B', str(STAGE / LAUNCHER), '--stage', str(STAGE), '--job', job,
                   '--entry', ENTRY, '--entry-sha256', args.entry_sha256, '--reservation-id', '74',
                   '--limit-seconds', str(LIMIT), '--wait-seconds', '0', '--', '--arm', arm]
        rc = subprocess.run(command, check=False).returncode
        row = {'arm': arm, 'job': job, 'returncode': rc}
        receipt = STAGE / job / 'result/pair_arm.json'
        if receipt.is_file():
            row['receipt_sha256'] = sha(receipt)
        rows.append(row)
        emit(OUT / (arm + '.json'), row)
        print(json.dumps(row), flush=True)
        if rc != 0 or not receipt.is_file():
            emit(OUT / 'completed.json', {'status': 'needs_review', 'records': rows, 'query_gt_read': False})
            return 1
        paths.append(receipt)
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
    cp = subprocess.run([PYTHON, '-I', '-B', str(STAGE / ENTRY), '--compare', *map(str, paths)],
                        env=env, capture_output=True, timeout=120)
    with (OUT / 'comparison.json').open('xb') as stream:
        stream.write(cp.stdout)
    if cp.stderr:
        with (OUT / 'comparison.stderr.log').open('xb') as stream:
            stream.write(cp.stderr)
    comparison = {'returncode': cp.returncode, 'receipt_sha256': sha(OUT / 'comparison.json')}
    emit(OUT / 'completed.json', {'status': 'complete' if cp.returncode == 0 else 'needs_review',
                                  'records': rows, 'comparison': comparison, 'query_gt_read': False})
    print(json.dumps({'comparison_rc': cp.returncode}), flush=True)
    return 0 if cp.returncode == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
