#!/usr/bin/env python3
"""Run the blueprint-aligned supplemental matrix without changing the older queues."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


S = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
ENTRY = 'query_multihead_aligned_fedavg.py'
ENTRY_SHA = 'c14d0871de91efaa516d785a77f5b0012d2e881351f3df61f8d4f2562a48ad08'
PROFILE_SHA = '0f8d4a35813646bcffea6f4a2f8a6885dfeec49f9f17964e487926907007dedb'
SCORER = 'evaluate_multihead_matrix.py'
SCORER_SHA = '6d7e05d213819395c835bbcde90008a23ddf0381a28c94bfe044483bd9546096'
PY = '/usr/bin/python3'


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def publish(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reservation-id', type=int, choices=(35, 57), required=True)
    a = parser.parse_args()
    rid = a.reservation_id
    if sha((S / ENTRY).read_bytes()) != ENTRY_SHA or sha((S / SCORER).read_bytes()) != SCORER_SHA:
        raise RuntimeError('changed worker or scorer')
    out = S / f'blueprint_supplement_res{rid}'
    out.mkdir(mode=0o700)
    cpu = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
    cpu.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
    shared = ['--stage', str(S), '--candidate-dir', str(S)]
    cp = subprocess.run([PY, '-I', '-B', str(S / ENTRY), *shared, '--check-inputs-only', '--profile-only'],
                        capture_output=True, check=True, env=cpu, timeout=400)
    if sha(cp.stdout) != PROFILE_SHA:
        raise RuntimeError('frozen full input profile no longer matches')
    profile_path = out / 'input_scoring_profile.json'
    with profile_path.open('xb') as f:
        f.write(cp.stdout)
    if rid == 35:
        scopes = [f'dualteacher_sc200_k5_r{i}' for i in range(1, 6)]
        prior = [S / 'phase1_sc200_query_five_gpu5/finished.json', S / 'phase1_scpp_query_five_gpu5/finished.json']
    else:
        scopes = [f'hop3d_{ds}_k5_r{i}' for ds in ('sc200', 'scpp') for i in range(1, 6)]
        prior = [S / 'scpp_dual_query_aligned_gpu6/completed.json']
    t0 = time.monotonic()
    while not all(path.is_file() for path in prior):
        if time.monotonic() - t0 > 92500:
            raise TimeoutError('bounded wait of the prior GPU work expired')
        time.sleep(45)
    records = []
    for scope in scopes:
        job = 'supplement_' + scope
        command = [PY, '-I', '-B', str(S / 'launch_pool.py'), '--stage', str(S), '--job', job, '--entry', ENTRY,
                   '--entry-sha256', ENTRY_SHA, '--reservation-id', str(rid), '--limit-seconds', '7150',
                   '--wait-seconds', '240', '--', *shared, '--scope', scope]
        rc = subprocess.run(command, check=False).returncode
        prediction = S / job / 'result'
        seal_path = prediction / 'prediction_seal.json'
        row = dict(scope=scope, prediction_rc=rc, evaluation_rc=None, reservation_id=rid)
        if rc == 0 and seal_path.is_file():
            seal_sha = sha(seal_path.read_bytes())
            e = [PY, '-I', '-B', str(S / SCORER), '--pred', str(prediction), seal_sha, '--matrix-profile',
                 str(profile_path), PROFILE_SHA, '--out', str(out / (scope + '_eval')), '--scratch-dir', str(out)]
            with (out / (scope + '_eval.log')).open('xb') as log:
                evalresult = subprocess.run(e, check=False, stdout=log, stderr=subprocess.STDOUT, env=cpu)
            row.update(evaluation_rc=evalresult.returncode, prediction_seal_sha256=seal_sha)
        records.append(row)
        publish(out / (scope + '_finished.json'), row)
        print(json.dumps(row), flush=True)
        if rc == 3:
            break
    ok = len(records) == len(scopes) and all(r['prediction_rc'] == r['evaluation_rc'] == 0 for r in records)
    publish(out / 'completed.json', dict(status='complete' if ok else 'needs_review', records=records))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
