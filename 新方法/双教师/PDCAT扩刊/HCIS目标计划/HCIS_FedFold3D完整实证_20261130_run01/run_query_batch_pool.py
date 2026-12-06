#!/usr/bin/env python3
"""Run and independently score the fifteen already sealed CPU-readout scopes."""
import argparse
from datetime import datetime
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
GROUP = {35: [f'dualteacher_sc200_k5_r{r}' for r in range(1, 6)],
         57: [f'hop3d_{ds}_k5_r{r}' for ds in ('sc200', 'scpp') for r in range(1, 6)]}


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


def wait_for_authorized_start(rid, stage):
    deadline = time.monotonic() + (57000 if rid == 35 else 40000)
    terminal = stage / 'scpp_dual_support_batch/completed.json'
    book = str(Path.home() / '.local/bin/gpu-book')
    if rid == 57:
        start = datetime.strptime('2026-12-01 00:00', '%Y-%m-%d %H:%M')
    while time.monotonic() < deadline:
        if rid == 35 and terminal.is_file():
            if json.loads(terminal.read_bytes())['status'] not in ('complete', 'needs_review'):
                raise RuntimeError('GPU5 predecessor did not end')
            return
        if rid == 57:
            snapshot = json.loads(subprocess.run([book, 'gpus'], check=True, capture_output=True,
                                                text=True, timeout=20).stdout)
            if snapshot['ok'] is True and snapshot['stale'] is False and \
               datetime.strptime(snapshot['sampled_at'], '%Y-%m-%d %H:%M') >= start:
                return
        time.sleep(45)
    raise TimeoutError('reservation or predecessor was never ready; no query was started')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True, type=Path)
    p.add_argument('--reservation-id', choices=tuple(GROUP), type=int, required=True)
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
    base = stage / f'full_query_batch_res{rid}'
    base.mkdir(mode=0o700)
    ready = []
    python = '/usr/bin/python3'
    for scope in GROUP[rid]:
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
        if info['scope'] != scope or len(info['branches']) != (88 if scope == 'dualteacher_sc200_k5_r1' else 87):
            raise RuntimeError('unexpected independently fixed branch axis')
        profile = base / (scope + '_profile.json')
        emit(profile, {'schema': 'hcis_fedfold_multihead_matrix_profile_v1', 'scopes': {scope: {
            'checkpoint_sha256': info['checkpoint_sha256'], 'branches': info['branches']}}})
        ready.append((scope, cli, profile, sha(profile)))
    print(f'#{rid} preflight passed for {len(ready)} scopes; waiting for its own start/dependencies', flush=True)
    wait_for_authorized_start(rid, stage)
    completed = []
    for scope, cli, profile, profile_sha in ready:
        job = 'full_' + scope
        command = [python, '-I', '-B', str(stage / 'launch_pool.py'), '--stage', str(stage), '--job', job,
                   '--entry', WORKER, '--entry-sha256', WORKER_SHA, '--reservation-id', str(rid),
                   '--limit-seconds', '7100', '--wait-seconds', '240', '--', *cli]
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
