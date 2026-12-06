#!/usr/bin/env python3
"""Manually run one formal HOP3D scope on GPU6 #75 with a pre-query scoring profile."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

STAGE = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
PREFLIGHT = 'query_multihead_aligned_accel.py'
PREFLIGHT_SHA = 'cddd9a3ae089a78912934d7ac3a8df7bf2835b6797aae7648c84c488a8e620f8'
WORKER = 'query_p1_hop3d_aligned_res75.py'
WORKER_SHA = '1cf68439e15bc60aef62ba3f1fe28f6456e9908cbf10ce61e0840af49186fbaa'
LAUNCHER = 'launch_pool_res75.py'
LAUNCHER_SHA = 'ba72bc66cb55c899fe0f3a52aa7460aa90bc3766c35ed3e47e1eebd7f1237312'
RID = 75
EVALUATOR = 'evaluate_multihead_matrix.py'
EVALUATOR_SHA = '6d7e05d213819395c835bbcde90008a23ddf0381a28c94bfe044483bd9546096'
SCOPES = tuple('hop3d_%s_k5_r%d' % (ds, reg) for ds in ('sc200', 'scpp') for reg in range(1, 6))
PYTHON = '/usr/bin/python3'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def emit(path, doc):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(doc, stream, indent=2, ensure_ascii=True, allow_nan=False)
        stream.write('\n')


def cpu_env():
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', choices=SCOPES, required=True)
    parser.add_argument('--limit-seconds', type=int, default=4200)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    for name, expected in ((PREFLIGHT, PREFLIGHT_SHA), (WORKER, WORKER_SHA),
                           (LAUNCHER, LAUNCHER_SHA), (EVALUATOR, EVALUATOR_SHA)):
        need(sha(STAGE / name) == expected, 'changed frozen implementation: ' + name)
    need(60 <= args.limit_seconds <= 5400, 'unexpected single-scope runtime bound')
    mode = 'preflights' if args.preflight_only else 'runs'
    batch_name = f'formal_hop3d_{mode}_res{RID}_20261201'
    batch = STAGE / batch_name
    batch.mkdir(mode=0o700, exist_ok=True)
    out = batch / args.scope
    out.mkdir(mode=0o700)
    cli = ['--stage', str(STAGE), '--candidate-dir', str(STAGE), '--scope', args.scope]
    cp = subprocess.run([PYTHON, '-I', '-B', str(STAGE / PREFLIGHT), *cli,
                         '--readout-backend', 'cuda-fp64', '--check-inputs-only', '--profile-only'],
                        env=cpu_env(), capture_output=True, timeout=400)
    if cp.returncode:
        with (out / 'preflight.stderr.log').open('xb') as stream:
            stream.write(cp.stderr + cp.stdout)
        raise RuntimeError('fixed support-only preflight failed')
    profile = out / 'profile.json'
    document = json.loads(cp.stdout)
    scope = document['scopes'][args.scope]
    branches = scope['branches']
    need(document['schema'] == 'hcis_fedfold_multihead_matrix_profile_v1'
         and set(document['scopes']) == {args.scope} and isinstance(branches, list)
         and len(branches) == len(set(branches)) == 100 and branches[0] == 'source_p0'
         and 'e2__loso__scalar_calibrated' in branches
         and all('e4__dp_fedavg_v2__eps' + tag in branches for tag in ('0p5', '1', '2', '5', '10', 'inf')),
         'formal branch axis is incomplete')
    with profile.open('xb') as stream:
        stream.write(cp.stdout)
    profile_sha = sha(profile)
    if args.preflight_only:
        emit(out / 'preflight.json', {'status': 'checked', 'scope': args.scope, 'branches': 100,
                                     'profile_sha256': profile_sha, 'query_accessed': False})
        print(json.dumps({'scope': args.scope, 'status': 'checked', 'branches': 100}), flush=True)
        return 0
    job = f'formal100_{args.scope}_res{RID}'
    emit(out / 'started.json', {'scope': args.scope, 'job': job, 'reservation_id': RID,
                               'profile_sha256': profile_sha, 'p0_dependency': False, 'started_at': time.time()})
    command = [PYTHON, '-I', '-B', str(STAGE / LAUNCHER), '--stage', str(STAGE), '--job', job,
               '--entry', WORKER, '--entry-sha256', WORKER_SHA, '--reservation-id', str(RID),
               '--limit-seconds', str(args.limit_seconds), '--wait-seconds', '0', '--', *cli, '--launcher-sha256', LAUNCHER_SHA]
    rc = subprocess.run(command, check=False).returncode
    record = {'scope': args.scope, 'job': job, 'predict_rc': rc, 'evaluation_rc': None}
    result = STAGE / job / 'result'
    seal_path = result / 'prediction_seal.json'
    if rc == 0 and seal_path.is_file():
        seal = json.loads(seal_path.read_bytes())
        need(seal['scope'] == args.scope and seal['branches'] == branches
             and seal['checkpoint_sha256'] == scope['checkpoint_sha256']
             and seal['status'] == 'sealed' and seal['query_labels_read'] is False,
             'prediction no longer matches the fixed pre-query profile')
        scratch = out / 'scratch'
        scratch.mkdir(mode=0o700)
        score = [PYTHON, '-I', '-B', str(STAGE / EVALUATOR), '--pred', str(result), sha(seal_path),
                 '--matrix-profile', str(profile), profile_sha, '--scratch-dir', str(scratch),
                 '--out', str(out / 'evaluation')]
        with (out / 'evaluation.log').open('xb') as log:
            record['evaluation_rc'] = subprocess.run(score, env=cpu_env(), check=False,
                                                     stdout=log, stderr=subprocess.STDOUT).returncode
        record['prediction_seal_sha256'] = sha(seal_path)
    ok = record['predict_rc'] == record['evaluation_rc'] == 0
    emit(out / 'completed.json', {'status': 'complete' if ok else 'needs_review', 'records': [record]})
    print(json.dumps(record), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
