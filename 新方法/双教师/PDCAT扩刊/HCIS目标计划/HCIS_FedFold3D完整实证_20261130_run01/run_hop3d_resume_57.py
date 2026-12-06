#!/usr/bin/env python3
"""GPU6 resume: HOP3D ten scopes, skipping already finished ones, with a hard start cutoff."""
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys
import time


USER = Path('/chencen005/users/duqifei')
S = USER / 'hcis_fedfold_full_20261130_run01.k27jyP'
EXTRA = USER / 'hcis_fedfold_full_elastic_readouts_20261130_KPjcaYYg'
EXTRA_SHA = '906e9e7e6946c29c40d6cac5921d633eb827ecba95f337a9e92274a60603b981'
WORKER = 'query_multihead_sc200_matrix.py'
WORKER_SHA = 'ce878fcaa905d2ccccf467b198f7dbfacf71e6c05b658d7a2cbc04f89e3f1048'
EVAL = 'evaluate_multihead_matrix.py'
EVAL_SHA = '6d7e05d213819395c835bbcde90008a23ddf0381a28c94bfe044483bd9546096'
LAUNCH_SHA = '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559'
SCOPES = [f'hop3d_{ds}_k5_r{r}' for ds in ('sc200', 'scpp') for r in range(1, 6)]
CUTOFF = '2026-12-01 18:20'
OUT = S / 'hop3d_resume_res57'
PY = '/usr/bin/python3'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def emit(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.write('\n')


def cpu_env():
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
    return env


def now_utc8():
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')


def main():
    for path, expected in ((S / WORKER, WORKER_SHA), (S / EVAL, EVAL_SHA),
                           (S / 'launch_pool.py', LAUNCH_SHA), (EXTRA / 'batch_seal.json', EXTRA_SHA)):
        need(sha(path) == expected, 'changed frozen input: ' + path.name)
    index = {rec['scope']: rec for rec in json.loads((EXTRA / 'batch_seal.json').read_bytes())['records']}
    OUT.mkdir(mode=0o700)
    records = []
    for scope in SCOPES:
        job = 'full_' + scope
        done = S / job / 'finished.json'
        if done.is_file() and json.loads(done.read_bytes()).get('predict_rc') == 0:
            records.append(dict(scope=scope, action='already_done'))
            emit(OUT / (scope + '_resume.json'), records[-1])
            print(json.dumps(records[-1]), flush=True)
            continue
        if now_utc8() > CUTOFF:
            records.append(dict(scope=scope, action='cutoff', at=now_utc8()))
            emit(OUT / (scope + '_resume.json'), records[-1])
            print(json.dumps(records[-1]), flush=True)
            break
        item = index[scope]
        loc = EXTRA / scope / 'readouts.npz'
        need(item['path'] == str(loc) and sha(loc) == item['npz_sha256'], 'extra reader digest mismatch: ' + scope)
        cli = ('--stage', str(S), '--scope', scope, '--extra-heads', str(loc),
               '--extra-heads-sha256', item['npz_sha256'])
        check = subprocess.run([PY, '-I', '-B', str(S / WORKER), *cli, '--check-inputs-only'],
                               capture_output=True, text=True, env=cpu_env(), timeout=300)
        need(check.returncode == 0, 'preflight failed: ' + scope)
        info = json.loads(check.stdout.splitlines()[-1])
        need(info['scope'] == scope, 'preflight scope differs')
        profile = OUT / (scope + '_profile.json')
        emit(profile, {'schema': 'hcis_fedfold_multihead_matrix_profile_v1', 'scopes': {scope: {
            'checkpoint_sha256': info['checkpoint_sha256'], 'branches': info['branches']}}})
        command = [PY, '-I', '-B', str(S / 'launch_pool.py'), '--stage', str(S), '--job', job,
                   '--entry', WORKER, '--entry-sha256', WORKER_SHA, '--reservation-id', '57',
                   '--limit-seconds', '7100', '--wait-seconds', '600', '--', *cli]
        rc = subprocess.run(command, check=False).returncode
        row = dict(scope=scope, action='run', predict_rc=rc, evaluation_rc=None)
        seal = S / job / 'result/prediction_seal.json'
        if rc == 0 and seal.is_file():
            scratch = OUT / (scope + '_scratch')
            scratch.mkdir(mode=0o700)
            with (OUT / (scope + '_eval.log')).open('xb') as log:
                row['evaluation_rc'] = subprocess.run(
                    [PY, '-I', '-B', str(S / EVAL), '--pred', str(S / job / 'result'), sha(seal),
                     '--matrix-profile', str(profile), sha(profile), '--scratch-dir', str(scratch),
                     '--out', str(OUT / (scope + '_evaluation'))], check=False, env=cpu_env(),
                    stdout=log, stderr=subprocess.STDOUT).returncode
        records.append(row)
        emit(OUT / (scope + '_resume.json'), row)
        print(json.dumps(row), flush=True)
        if rc == 3:
            break
    ok = all(r.get('action') in ('already_done', 'cutoff') or r.get('evaluation_rc') == 0 for r in records)
    emit(OUT / 'completed.json', dict(status='complete' if ok else 'needs_review', records=records, closed=now_utc8()))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
