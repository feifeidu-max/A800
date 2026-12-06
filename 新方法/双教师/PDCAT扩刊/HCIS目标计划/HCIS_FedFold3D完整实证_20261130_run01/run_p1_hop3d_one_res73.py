#!/usr/bin/env python3
"""Run and independently score one P1 scope on GPU5 #73, without any P0 dependency."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

STAGE = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
BATCH = STAGE / 'p1_hop3d_res73_20261201_run01'
ENTRY = 'query_p1_hop3d_aligned_res73.py'
LAUNCHER = 'launch_pool_res73.py'
LAUNCHER_SHA = '34cb08418ecf8978fc5872d4f6ddbfc775731e76671bded8d8524092a74a0ded'
EVALUATOR = 'evaluate_multihead_matrix.py'
EVALUATOR_SHA = '6d7e05d213819395c835bbcde90008a23ddf0381a28c94bfe044483bd9546096'
PYTHON = '/usr/bin/python3'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def emit(path, record):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, ensure_ascii=True, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', choices=('hop3d_scpp_k5_r1', 'hop3d_scpp_k5_r2'), required=True)
    parser.add_argument('--entry-sha256', required=True)
    parser.add_argument('--profile-sha256', required=True)
    parser.add_argument('--limit-seconds', type=int, default=4500)
    args = parser.parse_args()
    need(sha(STAGE / ENTRY) == args.entry_sha256 and sha(STAGE / LAUNCHER) == LAUNCHER_SHA
         and sha(STAGE / EVALUATOR) == EVALUATOR_SHA, 'worker, launcher or evaluator identity changed')
    profile = BATCH / (args.scope + '_profile.json')
    need(sha(profile) == args.profile_sha256, 'prediction must bind the preregistered scoring profile')
    document = json.loads(profile.read_bytes())
    need(document['schema'] == 'hcis_fedfold_multihead_matrix_profile_v1'
         and set(document['scopes']) == {args.scope}
         and len(document['scopes'][args.scope]['branches']) == 100, 'unexpected fixed P1 scope or branch axis')
    need(60 <= args.limit_seconds <= 5400, 'invalid bounded P1 runtime')
    out = BATCH / args.scope
    out.mkdir(mode=0o700)
    job = 'p1_' + args.scope + '_res73'
    emit(out / 'started.json', {'scope': args.scope, 'job': job, 'reservation_id': 73,
                               'worker_sha256': args.entry_sha256, 'profile_sha256': args.profile_sha256,
                               'launcher_sha256': LAUNCHER_SHA, 'p0_dependency': False, 'started_at': time.time()})
    command = [PYTHON, '-I', '-B', str(STAGE / LAUNCHER), '--stage', str(STAGE), '--job', job,
               '--entry', ENTRY, '--entry-sha256', args.entry_sha256, '--reservation-id', '73',
               '--limit-seconds', str(args.limit_seconds), '--wait-seconds', '60', '--', '--stage', str(STAGE),
               '--scope', args.scope, '--launcher-sha256', LAUNCHER_SHA]
    prediction_rc = subprocess.run(command, check=False).returncode
    record = {'scope': args.scope, 'job': job, 'predict_rc': prediction_rc, 'evaluation_rc': None}
    result = STAGE / job / 'result'
    seal_path = result / 'prediction_seal.json'
    if prediction_rc == 0 and seal_path.is_file():
        seal = json.loads(seal_path.read_bytes())
        need(seal['status'] == 'sealed' and seal['scope'] == args.scope and seal['query_labels_read'] is False
             and seal['branches'] == document['scopes'][args.scope]['branches'], 'prediction seal or branch axis differs')
        env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
        env.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
        scratch = out / 'scratch'
        scratch.mkdir(mode=0o700)
        score = [PYTHON, '-I', '-B', str(STAGE / EVALUATOR), '--pred', str(result), sha(seal_path),
                 '--matrix-profile', str(profile), args.profile_sha256, '--scratch-dir', str(scratch),
                 '--out', str(out / 'evaluation')]
        with (out / 'evaluation.log').open('xb') as log:
            record['evaluation_rc'] = subprocess.run(score, env=env, check=False, stdout=log,
                                                     stderr=subprocess.STDOUT).returncode
        record['prediction_seal_sha256'] = sha(seal_path)
    ok = record['predict_rc'] == record['evaluation_rc'] == 0
    emit(out / 'completed.json', {'status': 'complete' if ok else 'needs_review', 'records': [record]})
    print(json.dumps(record), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
