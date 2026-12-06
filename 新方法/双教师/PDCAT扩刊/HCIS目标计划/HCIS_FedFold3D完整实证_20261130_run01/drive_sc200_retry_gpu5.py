#!/usr/bin/env python3
"""GPU5 tail: re-run SC200 folds that hit the 7200 s bound, score them, then the r1 101-head accel."""
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys
import time


S = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
EXTRA = Path('/chencen005/users/duqifei/hcis_fedfold_full_elastic_readouts_20261130_KPjcaYYg')
EXTRA_SHA = '906e9e7e6946c29c40d6cac5921d633eb827ecba95f337a9e92274a60603b981'
WORKER = 'query_multihead_sc200_matrix.py'
WORKER_SHA = 'ce878fcaa905d2ccccf467b198f7dbfacf71e6c05b658d7a2cbc04f89e3f1048'
EVALUATOR = 'evaluate_multihead_matrix.py'
EVALUATOR_SHA = '6d7e05d213819395c835bbcde90008a23ddf0381a28c94bfe044483bd9546096'
LAUNCHER = 'launch_pool_ext.py'
ACCEL = 'query_sc200_r1_accel_gpu5.py'
ACCEL_SHA = 'e71b3a065bf01149879907e77aa80d4649def689ffc15661c1880e342ede3181'
GATE = S / 'full_query_batch_res35/completed.json'
OUT = S / 'gpu5_retry_tail'
RETRY_LIMIT = 8400
ACCEL_LIMIT = 5400
ACCEL_CUTOFF = '2026-12-01 11:10'
PY = '/usr/bin/python3'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def emit(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.write('\n')


def now_utc8():
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')


def cpu_env():
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
    return env


def main():
    for path, expected in ((S / WORKER, WORKER_SHA), (S / EVALUATOR, EVALUATOR_SHA),
                           (S / ACCEL, ACCEL_SHA), (EXTRA / 'batch_seal.json', EXTRA_SHA)):
        if sha(path) != expected:
            raise RuntimeError('changed frozen input: ' + path.name)
    if not (S / LAUNCHER).is_file():
        raise RuntimeError('missing extended launcher')
    index = {rec['scope']: rec for rec in json.loads((EXTRA / 'batch_seal.json').read_bytes())['records']}
    OUT.mkdir(mode=0o700)
    deadline = time.monotonic() + 14400
    while time.monotonic() < deadline:
        try:
            doc = json.loads(GATE.read_bytes())
            if doc['status'] in ('complete', 'needs_review'):
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        time.sleep(45)
    else:
        raise TimeoutError('GPU5 main queue never reached a terminal state')
    records = []
    for r in (3, 5):
        scope = f'dualteacher_sc200_k5_r{r}'
        done = S / 'full_query_batch_res35' / (scope + '_finished.json')
        if done.is_file() and json.loads(done.read_bytes()).get('predict_rc') == 0:
            records.append(dict(scope=scope, action='already_complete'))
            print(json.dumps(records[-1]), flush=True)
            continue
        item = index[scope]
        loc = EXTRA / scope / 'readouts.npz'
        if item['path'] != str(loc) or sha(loc) != item['npz_sha256']:
            raise RuntimeError('extra reader digest mismatch: ' + scope)
        job = f'full_{scope}_retry'
        cli = ['--stage', str(S), '--scope', scope, '--extra-heads', str(loc),
               '--extra-heads-sha256', item['npz_sha256']]
        command = [PY, '-I', '-B', str(S / LAUNCHER), '--stage', str(S), '--job', job,
                   '--entry', WORKER, '--entry-sha256', WORKER_SHA, '--reservation-id', '35',
                   '--limit-seconds', str(RETRY_LIMIT), '--wait-seconds', '300', '--', *cli]
        rc = subprocess.run(command, check=False).returncode
        row = dict(scope=scope, action='rerun', predict_rc=rc, evaluation_rc=None)
        seal = S / job / 'result/prediction_seal.json'
        if rc == 0 and seal.is_file():
            profile = S / 'full_query_batch_res35' / (scope + '_profile.json')
            scratch = OUT / (scope + '_scratch')
            scratch.mkdir(mode=0o700)
            with (OUT / (scope + '_eval.log')).open('xb') as log:
                row['evaluation_rc'] = subprocess.run(
                    [PY, '-I', '-B', str(S / EVALUATOR), '--pred', str(S / job / 'result'), sha(seal),
                     '--matrix-profile', str(profile), sha(profile), '--scratch-dir', str(scratch),
                     '--out', str(OUT / (scope + '_evaluation'))], check=False, env=cpu_env(),
                    stdout=log, stderr=subprocess.STDOUT).returncode
        records.append(row)
        emit(OUT / (scope + '_retry.json'), row)
        print(json.dumps(row), flush=True)
    if now_utc8() <= ACCEL_CUTOFF:
        job = 'r1_accel_gpu5'
        command = [PY, '-I', '-B', str(S / LAUNCHER), '--stage', str(S), '--job', job,
                   '--entry', ACCEL, '--entry-sha256', ACCEL_SHA, '--reservation-id', '35',
                   '--limit-seconds', str(ACCEL_LIMIT), '--wait-seconds', '300', '--', '--stage', str(S)]
        rc = subprocess.run(command, check=False).returncode
        row = dict(scope='dualteacher_sc200_k5_r1', action='accel101', predict_rc=rc, evaluation_rc=None)
        flame = S / job / 'result/prediction_seal.json'
        if rc == 0 and flame.is_file():
            seal_doc = json.loads(flame.read_bytes())
            profile = OUT / 'r1_101_profile.json'
            emit(profile, {'schema': 'hcis_fedfold_multihead_matrix_profile_v1', 'scopes': {
                seal_doc['scope']: {'checkpoint_sha256': seal_doc['checkpoint_sha256'],
                                    'branches': seal_doc['branches']}}})
            with (OUT / 'r1_accel_eval.log').open('xb') as log:
                row['evaluation_rc'] = subprocess.run(
                    [PY, '-I', '-B', str(S / EVALUATOR), '--pred', str(S / job / 'result'), sha(flame),
                     '--matrix-profile', str(profile), sha(profile), '--scratch-dir', str(OUT),
                     '--out', str(OUT / 'r1_101_evaluation')], check=False, env=cpu_env(),
                    stdout=log, stderr=subprocess.STDOUT).returncode
        records.append(row)
        emit(OUT / 'r1_accel.json', row)
        print(json.dumps(row), flush=True)
    ok = all(rec.get('action') == 'already_complete' or rec.get('evaluation_rc') == 0 for rec in records)
    emit(OUT / 'completed.json', dict(status='complete' if ok else 'needs_review', records=records))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
