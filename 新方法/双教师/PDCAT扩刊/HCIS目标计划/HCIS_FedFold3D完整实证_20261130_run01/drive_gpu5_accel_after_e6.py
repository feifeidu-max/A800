#!/usr/bin/env python3
"""GPU5 tail: the SC200 dual-teacher r1 101-head CUDA readout after the E6 SC++ queue."""
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys
import time


S = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
ENTRY = 'query_sc200_r1_accel_gpu5.py'
ENTRY_SHA = 'e71b3a065bf01149879907e77aa80d4649def689ffc15661c1880e342ede3181'
LAUNCH_SHA = '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559'
GATE = S / 'e6_scpp_tail_gpu5/completed.json'
JOB = 'r1_accel_gpu5'
CUTOFF = '2026-12-01 10:20'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def emit(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.write('\n')


def now_utc8():
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')


def main():
    for path, expected in ((S / ENTRY, ENTRY_SHA), (S / 'launch_pool.py', LAUNCH_SHA)):
        if sha(path) != expected:
            raise RuntimeError('changed staged worker: ' + path.name)
    out = S / 'gpu5_accel_tail'
    out.mkdir(mode=0o700)
    deadline = time.monotonic() + 29000
    while time.monotonic() < deadline:
        try:
            doc = json.loads(GATE.read_bytes())
            if doc['status'] in ('complete', 'needs_review'):
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        time.sleep(45)
    else:
        raise TimeoutError('E6 SC++ tail never reached a terminal state')
    if now_utc8() > CUTOFF:
        row = dict(job=JOB, skipped='cutoff', at=now_utc8())
        emit(out / 'completed.json', dict(status='needs_review', records=[row]))
        print(json.dumps(row), flush=True)
        return 1
    command = ['/usr/bin/python3', '-I', '-B', str(S / 'launch_pool.py'), '--stage', str(S), '--job', JOB,
               '--entry', ENTRY, '--entry-sha256', ENTRY_SHA, '--reservation-id', '35',
               '--limit-seconds', '5400', '--wait-seconds', '600', '--', '--stage', str(S)]
    rc = subprocess.run(command, check=False).returncode
    row = dict(job=JOB, returncode=rc, started=now_utc8(), evaluation_rc=None)
    result = S / JOB / 'result'
    seal = result / 'prediction_seal.json'
    if rc == 0 and seal.is_file():
        seal_doc = json.loads(seal.read_bytes())
        profile = out / 'r1_101_profile.json'
        emit(profile, {'schema': 'hcis_fedfold_multihead_matrix_profile_v1', 'scopes': {
            seal_doc['scope']: {'checkpoint_sha256': seal_doc['checkpoint_sha256'], 'branches': seal_doc['branches']}}})
        env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
        env.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
        with (out / 'evaluation.log').open('xb') as log:
            row['evaluation_rc'] = subprocess.run(
                ['/usr/bin/python3', '-I', '-B', str(S / 'evaluate_multihead_matrix.py'), '--pred', str(result),
                 sha(seal), '--matrix-profile', str(profile), sha(profile), '--scratch-dir', str(out),
                 '--out', str(out / 'r1_101_evaluation')], check=False, env=env,
                stdout=log, stderr=subprocess.STDOUT).returncode
    ok = rc == 0 and row['evaluation_rc'] == 0
    emit(out / 'completed.json', dict(status='complete' if ok else 'needs_review', records=[row]))
    print(json.dumps(row), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
