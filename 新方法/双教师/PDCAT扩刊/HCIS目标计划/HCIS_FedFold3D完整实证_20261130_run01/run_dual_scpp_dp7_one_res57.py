#!/usr/bin/env python3
"""Run one seven-head dual-teacher SC++ supplement and independently score it."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

STAGE = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
WORKER = 'query_dual_scpp_fedavg_v2_supplement_py38.py'
EVALUATOR = 'evaluate_dual_scpp_fedavg_v2_supplement_py38.py'
LAUNCHER = 'launch_pool.py'
LAUNCHER_SHA = '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559'
PYTHON = '/usr/bin/python3'
POINTCEPT = '/chencen005/users/duqifei/work2_recovery_20261118_v1/envs/pointcept/bin/python'
SCOPES = tuple('dualteacher_scpp_k5_r%d' % r for r in range(1, 6))
HEADS = tuple('e4__dp_fedavg_v2__eps' + tag for tag in ('0p5', '1', '2', '5', '10', 'inf'))


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def emit(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=True, allow_nan=False)
        stream.write('\n')


def cpu_env():
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', choices=SCOPES, required=True)
    parser.add_argument('--entry-sha256', required=True)
    parser.add_argument('--evaluator-sha256', required=True)
    parser.add_argument('--limit-seconds', type=int, default=3600)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    need(sha(STAGE / WORKER) == args.entry_sha256 and sha(STAGE / EVALUATOR) == args.evaluator_sha256
         and sha(STAGE / LAUNCHER) == LAUNCHER_SHA, 'supplement worker, scorer or launcher changed')
    need(60 <= args.limit_seconds <= 7100, 'invalid bounded supplement runtime')
    batch = STAGE / ('scpp_dp7_preflight_20261201_run01' if args.preflight_only else 'scpp_dp7_runs_res57_20261201_run01')
    batch.mkdir(mode=0o700, exist_ok=True)
    out = batch / args.scope
    out.mkdir(mode=0o700)
    cp = subprocess.run([POINTCEPT, '-I', '-B', str(STAGE / WORKER), '--stage', str(STAGE),
                         '--scope', args.scope, '--check-inputs-only', '--profile-only'],
                        env=cpu_env(), capture_output=True, timeout=400)
    if cp.returncode:
        with (out / 'preflight.stderr.log').open('xb') as stream:
            stream.write(cp.stderr + cp.stdout)
        raise RuntimeError('target-environment CPU preflight failed')
    doc = json.loads(cp.stdout)
    branches = ('source_p0', *HEADS)
    need(doc['schema'] == 'hcis_fedfold_dual_scpp_dp_fedavg_v2_supplement_profile_v1'
         and doc['branches'] == list(branches) and set(doc['scopes']) == {args.scope},
         'independent supplement profile scope or branches differ')
    profile = out / 'profile.json'
    with profile.open('xb') as stream:
        stream.write(cp.stdout)
    profile_sha = sha(profile)
    if args.preflight_only:
        emit(out / 'preflight.json', {'status': 'checked', 'scope': args.scope, 'branches': 7,
                                     'profile_sha256': profile_sha, 'query_accessed': False})
        print(json.dumps({'scope': args.scope, 'profile_sha256': profile_sha, 'status': 'checked'}), flush=True)
        return 0
    job = 'p0_dp7_' + args.scope + '_res57'
    emit(out / 'started.json', {'scope': args.scope, 'job': job, 'reservation_id': 57, 'started_at': time.time(),
                               'profile_sha256': profile_sha, 'worker_sha256': args.entry_sha256,
                               'evaluator_sha256': args.evaluator_sha256})
    command = [PYTHON, '-I', '-B', str(STAGE / LAUNCHER), '--stage', str(STAGE), '--job', job,
               '--entry', WORKER, '--entry-sha256', args.entry_sha256, '--reservation-id', '57',
               '--limit-seconds', str(args.limit_seconds), '--wait-seconds', '0', '--', '--stage', str(STAGE),
               '--scope', args.scope, '--matrix-profile', str(profile), profile_sha]
    rc = subprocess.run(command, check=False).returncode
    record = {'scope': args.scope, 'job': job, 'predict_rc': rc, 'evaluation_rc': None}
    result = STAGE / job / 'result'
    seal_path = result / 'prediction_seal.json'
    if rc == 0 and seal_path.is_file():
        seal = json.loads(seal_path.read_bytes())
        need(seal['scope'] == args.scope and seal['branches'] == list(branches)
             and seal['status'] == 'sealed' and seal['query_labels_read'] is False
             and seal['matrix_profile_sha256'] == profile_sha, 'supplement prediction does not bind its preflight')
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
