#!/usr/bin/env python3
"""GPU6: run the aligned 101/100-head CUDA readout for SC200 r2-r5, score, and validate on r2."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


USER = Path('/chencen005/users/duqifei')
S = USER / 'hcis_fedfold_full_20261130_run01.k27jyP'
PENV = USER / 'work2_recovery_20261118_v1/envs/pointcept/bin/python'
ENTRY = 'query_sc200_accel_aligned_gpu6.py'
LAUNCH_SHA = '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559'
EVAL = 'evaluate_multihead_matrix.py'
EVAL_SHA = '6d7e05d213819395c835bbcde90008a23ddf0381a28c94bfe044483bd9546096'
OUT = S / 'gpu6_accel_supplement'
SCOPES = ['dualteacher_sc200_k5_r%d' % r for r in range(2, 6)]
PY = '/usr/bin/python3'


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def emit(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.write('\n')


def cpu_env():
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
    return env


def preflight(scope):
    cmd = [PENV, '-I', '-B', str(S / ENTRY), '--stage', str(S), '--candidate-dir', str(S),
           '--scope', scope, '--check-inputs-only']
    out = subprocess.run(cmd, check=True, capture_output=True, text=True, env=cpu_env(), timeout=600)
    doc = json.loads(out.stdout.splitlines()[-1])
    item = doc['scopes'][0]
    need(item['scope'] == scope and item['dataset_key'] == 'sc200', 'preflight scope differs')
    return item['branches_count'], item['branch_order_sha256']


def compare_shared(cpu_dir, accel_dir):
    import numpy as np
    cpu = json.loads((cpu_dir / 'prediction_seal.json').read_bytes())
    acc = json.loads((accel_dir / 'prediction_seal.json').read_bytes())
    cpu_names, acc_names = list(cpu['branches']), list(acc['branches'])
    shared = [n for n in cpu_names if n in acc_names]
    ci = [cpu_names.index(n) for n in shared]
    ai = [acc_names.index(n) for n in shared]
    scenes = [row['scene'] for row in cpu['rows']]
    mismatched_scenes, mismatched_bytes, total = 0, 0, 0
    for scene in scenes:
        cpath = cpu_dir / 'predictions' / (scene + '.bin')
        apath = accel_dir / 'predictions' / (scene + '.bin')
        c = np.fromfile(cpath, dtype=np.uint8)
        a = np.fromfile(apath, dtype=np.uint8)
        n = c.size // len(cpu_names)
        need(a.size == n * len(acc_names), 'accel scene size differs: ' + scene)
        c = c.reshape(len(cpu_names), n)[ci]
        a = a.reshape(len(acc_names), n)[ai]
        bad = int(np.count_nonzero(c != a))
        mismatched_bytes += bad
        total += c.size
        mismatched_scenes += int(bad > 0)
    return dict(shared_branches=len(shared), shared_points=total, mismatched_bytes=mismatched_bytes,
                mismatched_scenes=mismatched_scenes, scene_count=len(scenes))


def main():
    need(sha(S / EVAL) == EVAL_SHA and sha(S / 'launch_pool.py') == LAUNCH_SHA, 'changed frozen scorer or launcher')
    entry_sha = sha(S / ENTRY)
    OUT.mkdir(mode=0o700)
    records = []
    for scope in SCOPES:
        branches, axis = preflight(scope)
        job = 'aligned101_' + scope
        cmd = [PY, '-I', '-B', str(S / 'launch_pool.py'), '--stage', str(S), '--job', job,
               '--entry', ENTRY, '--entry-sha256', entry_sha, '--reservation-id', '57',
               '--limit-seconds', '4200', '--wait-seconds', '600', '--',
               '--stage', str(S), '--candidate-dir', str(S), '--scope', scope,
               '--expected-branches', str(branches), '--expected-branch-sha', axis]
        rc = subprocess.run(cmd, check=False).returncode
        row = dict(scope=scope, branches=branches, predict_rc=rc, evaluation_rc=None)
        result = S / job / 'result'
        seal = result / 'prediction_seal.json'
        if rc == 0 and seal.is_file():
            seal_doc = json.loads(seal.read_bytes())
            profile = OUT / (scope + '_profile.json')
            emit(profile, {'schema': 'hcis_fedfold_multihead_matrix_profile_v1', 'scopes': {
                scope: {'checkpoint_sha256': seal_doc['checkpoint_sha256'], 'branches': seal_doc['branches']}}})
            scratch = OUT / (scope + '_scratch')
            scratch.mkdir(mode=0o700)
            with (OUT / (scope + '_eval.log')).open('xb') as log:
                row['evaluation_rc'] = subprocess.run(
                    [PY, '-I', '-B', str(S / EVAL), '--pred', str(result), sha(seal),
                     '--matrix-profile', str(profile), sha(profile), '--scratch-dir', str(scratch),
                     '--out', str(OUT / (scope + '_evaluation'))], check=False, env=cpu_env(),
                    stdout=log, stderr=subprocess.STDOUT).returncode
            if scope == 'dualteacher_sc200_k5_r2' and row['evaluation_rc'] == 0:
                row['cpu_parity'] = compare_shared(S / 'full_dualteacher_sc200_k5_r2/result', result)
        records.append(row)
        emit(OUT / (scope + '_finished.json'), row)
        print(json.dumps(row), flush=True)
        if rc == 3:
            break
    ok = len(records) == len(SCOPES) and all(r['predict_rc'] == r['evaluation_rc'] == 0 for r in records)
    emit(OUT / 'completed.json', dict(status='complete' if ok else 'needs_review', records=records))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
