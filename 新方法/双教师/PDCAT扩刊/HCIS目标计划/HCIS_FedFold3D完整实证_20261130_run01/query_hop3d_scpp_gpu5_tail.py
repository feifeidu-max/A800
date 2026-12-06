#!/usr/bin/env python3
"""GPU5 tail: HOP3D ScanNet++ five scopes after the SC200 main queue, then stop by cutoff."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path('/chencen005/users/duqifei')
EXTRA_ROOT = ROOT / 'hcis_fedfold_full_elastic_readouts_20261130_KPjcaYYg'
EXTRA_SHA = '906e9e7e6946c29c40d6cac5921d633eb827ecba95f337a9e92274a60603b981'
WORKER = 'query_multihead_sc200_matrix.py'
WORKER_SHA = 'ce878fcaa905d2ccccf467b198f7dbfacf71e6c05b658d7a2cbc04f89e3f1048'
EVALUATOR = 'evaluate_multihead_matrix.py'
EVALUATOR_SHA = '6d7e05d213819395c835bbcde90008a23ddf0381a28c94bfe044483bd9546096'
LAUNCH_SHA = '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559'
SCOPES = [f'hop3d_scpp_k5_r{r}' for r in range(1, 6)]
CUTOFF = '2026-12-01 09:40'
GATE = 'full_query_batch_res35/completed.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def emit(path, payload):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.write('\n')


def cpu_env():
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
    return env


def now_utc8():
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')


def wait_for_gate(stage, deadline):
    path = stage / GATE
    while time.monotonic() < deadline:
        try:
            doc = json.loads(path.read_bytes())
            if doc['status'] in ('complete', 'needs_review'):
                return doc
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        time.sleep(45)
    raise TimeoutError('GPU5 main queue never reached a terminal state')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True, type=Path)
    p.add_argument('--reservation-id', type=int, choices=(35,), required=True)
    p.add_argument('--preflight-only', action='store_true')
    a = p.parse_args()
    stage = a.stage.resolve(strict=True)
    rid = a.reservation_id
    if stage.parent != ROOT or not stage.name.startswith('hcis_fedfold_full_'):
        raise RuntimeError('invalid stage directory')
    for path, expected in ((stage / WORKER, WORKER_SHA), (stage / EVALUATOR, EVALUATOR_SHA),
                           (stage / 'launch_pool.py', LAUNCH_SHA), (EXTRA_ROOT / 'batch_seal.json', EXTRA_SHA)):
        if sha(path) != expected:
            raise RuntimeError('frozen program or pack manifest changed: ' + path.name)
    extra = json.loads((EXTRA_ROOT / 'batch_seal.json').read_bytes())
    if len(extra['records']) != 15 or extra['query_accessed'] is not False or extra['support_only'] is not True:
        raise RuntimeError('extra bundle inventory or training split mismatch')
    index = {record['scope']: record for record in extra['records']}
    base = stage / ('hop3d_scpp_tail_gpu5_preflight' if a.preflight_only else 'hop3d_scpp_tail_gpu5')
    base.mkdir(mode=0o700, exist_ok=a.preflight_only)
    ready = []
    python = '/usr/bin/python3'
    for scope in SCOPES:
        item = index[scope]
        loc = EXTRA_ROOT / scope / 'readouts.npz'
        if item['path'] != str(loc) or sha(loc) != item['npz_sha256']:
            raise RuntimeError('extra reader digest mismatch: ' + scope)
        cli = ('--stage', str(stage), '--scope', scope, '--extra-heads', str(loc),
               '--extra-heads-sha256', item['npz_sha256'])
        check = subprocess.run([python, '-I', '-B', str(stage / WORKER), *cli, '--check-inputs-only'],
                               capture_output=True, text=True, env=cpu_env(), timeout=300)
        if check.returncode:
            (base / (scope + '_preflight_error.log')).write_text(check.stderr, encoding='utf-8')
            raise RuntimeError('preflight failed before any GPU run: ' + scope)
        info = json.loads(check.stdout.splitlines()[-1])
        if info['scope'] != scope:
            raise RuntimeError('unexpected fixed branch axis: ' + scope)
        profile = base / (scope + '_profile.json')
        if not profile.exists():
            emit(profile, {'schema': 'hcis_fedfold_multihead_matrix_profile_v1', 'scopes': {scope: {
                'checkpoint_sha256': info['checkpoint_sha256'], 'branches': info['branches']}}})
        ready.append((scope, cli, profile, sha(profile)))
    print(f'#35 HOP3D SCPP preflight passed for {len(ready)} scopes; waiting for the SC200 queue', flush=True)
    if a.preflight_only:
        print(json.dumps({'status': 'preflight_only', 'scopes': [s for s, *_ in ready],
                          'branches': {s: len(json.loads(open(p).read())['scopes'][s]['branches']) for s, _, p, _ in ready}}), flush=True)
        return 0
    wait_for_gate(stage, time.monotonic() + 40000)
    completed = []
    for scope, cli, profile, profile_sha in ready:
        if now_utc8() > CUTOFF:
            print(json.dumps({'scope': scope, 'skipped': 'cutoff', 'at': now_utc8()}), flush=True)
            break
        job = 'full_' + scope
        command = [python, '-I', '-B', str(stage / 'launch_pool.py'), '--stage', str(stage), '--job', job,
                   '--entry', WORKER, '--entry-sha256', WORKER_SHA, '--reservation-id', str(rid),
                   '--limit-seconds', '7100', '--wait-seconds', '600', '--', *cli]
        rc = subprocess.run(command, check=False).returncode
        row = {'scope': scope, 'predict_rc': rc, 'evaluation_rc': None, 'reservation_id': rid}
        res = stage / job / 'result'
        seal = res / 'prediction_seal.json'
        if rc == 0 and seal.is_file():
            seal_hash = sha(seal)
            scratch = base / (scope + '_scratch')
            scratch.mkdir(mode=0o700)
            with (base / (scope + '_evaluation.log')).open('xb') as log:
                cp = subprocess.run([python, '-I', '-B', str(stage / EVALUATOR), '--pred', str(res), seal_hash,
                                     '--matrix-profile', str(profile), profile_sha, '--scratch-dir', str(scratch),
                                     '--out', str(base / (scope + '_evaluation'))], check=False, env=cpu_env(),
                                    stdout=log, stderr=subprocess.STDOUT)
            row.update(evaluation_rc=cp.returncode, prediction_seal_sha256=seal_hash)
        completed.append(row)
        emit(base / (scope + '_finished.json'), row)
        print(json.dumps(row), flush=True)
        if rc == 3:
            break
    ok = len(completed) == len(ready) and all(r['predict_rc'] == r['evaluation_rc'] == 0 for r in completed)
    emit(base / 'completed.json', {'status': 'complete' if ok else 'needs_review', 'records': completed})
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
