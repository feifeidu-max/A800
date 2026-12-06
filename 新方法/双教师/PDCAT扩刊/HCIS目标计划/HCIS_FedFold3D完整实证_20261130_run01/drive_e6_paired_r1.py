#!/usr/bin/env python3
"""Run the strictly paired E6 ScanNet200 r1 heads in an available approved tail window."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


S = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
WORKER = 'query_e6_paired_pure.py'
WORKER_SHA = 'd78c7f6545a1e7cf0cd0edccd9f8eafe6262dc6962ae75fa350a256c314ba5ef'
EVALUATOR = 'evaluate_e6_paired_pure.py'
EVALUATOR_SHA = 'be7bf69736936006474d1d253500ff8ade758b2292989100bb43a32550c570d7'
PY = '/usr/bin/python3'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=True, allow_nan=False)
        f.write('\n')


def main():
    if sha(S / WORKER) != WORKER_SHA or sha(S / EVALUATOR) != EVALUATOR_SHA:
        raise RuntimeError('changed source or evaluator')
    diag = S / 'e6_sc200_r1_query_dispatch'
    diag.mkdir(mode=0o700)
    markers = {35: S / 'sc200_nested10_r1_support/finished.json',
               57: S / 'blueprint_supplement_res57/completed.json'}
    expiry = time.monotonic() + 95500
    tried = set()
    results = []
    while time.monotonic() < expiry and len(tried) < len(markers):
        avail = next((rid for rid, marker in markers.items() if rid not in tried and marker.is_file()), None)
        if avail is None:
            time.sleep(45)
            continue
        tried.add(avail)
        arms = []
        for encoder in ('dual', 'hop3d'):
            job = f'e6_sc200_r1_{encoder}_res{avail}'
            command = [PY, '-I', '-B', str(S / 'launch_pool.py'), '--stage', str(S), '--job', job, '--entry',
                       WORKER, '--entry-sha256', WORKER_SHA, '--reservation-id', str(avail), '--limit-seconds', '3900',
                       '--wait-seconds', '240', '--', '--stage', str(S), '--dataset', 'sc200', '--registration', '1',
                       '--encoder', encoder, '--personalization']
            rc = subprocess.run(command, check=False).returncode
            row = dict(encoder=encoder, reservation_id=avail, returncode=rc, job=job)
            record(diag / (job + '.json'), row)
            print(json.dumps(row), flush=True)
            results.append(row)
            path = S / job / 'result'
            if rc != 0 or not (path / 'prediction_seal.json').is_file():
                break
            arms.append((str(path), sha(path / 'prediction_seal.json')))
        if len(arms) != 2:
            continue
        cmd = [PY, '-I', '-B', str(S / EVALUATOR), '--stage', str(S), '--personalization',
               '--pred', *arms[0], '--pred', *arms[1], '--out', str(diag / f'evaluation_res{avail}')]
        env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
        env['CUDA_VISIBLE_DEVICES'] = ''
        rc = subprocess.run(cmd, check=False, env=env).returncode
        record(diag / 'completed.json', dict(status='complete' if rc == 0 else 'needs_review', evaluation_rc=rc, records=results))
        return rc
    record(diag / 'completed.json', dict(status='needs_review', records=results,
                                         reason='No pair of queries could be independently scored within the approved windows'))
    return 1


if __name__ == '__main__':
    sys.exit(main())
