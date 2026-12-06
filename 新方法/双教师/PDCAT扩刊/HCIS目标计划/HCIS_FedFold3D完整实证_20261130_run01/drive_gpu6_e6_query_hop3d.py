#!/usr/bin/env python3
"""GPU6 tail: E6 SC++ exact pairing, five-head query, scoring, then the HOP3D ten-scope pool."""
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time


USER = Path('/chencen005/users/duqifei')
S = USER / 'hcis_fedfold_full_20261130_run01.k27jyP'
CPU = USER / 'hcis_e6_20261130_gemini_classwise.zPkN7luF'
E6DIR = USER / 'hcis_e6_scpp_phase1_20261201_run01'
PAIRING = 'foundation_personalization_scpp.py'
PAIRING_SHA = '5a69eb2d7b2961b039943113f094db5d8c3215c40b6d1e08e75ce253d7c2234a'
CORE_SHA = '2df9d101357588b2367b5be860b4ea4cffb0cc5975da703232e8908fb3f8b7bd'
QUERY_ENTRY = 'phase1_scpp_query_all.py'
QUERY_SHA = 'efd3b13228ac5e87b63b63f307de664e1be68773fd51a30cd4f68825b0717a3a'
SCORER = 'evaluate_phase1_matrix.py'
SCORER_SHA = '56a5181852dce8851f41f5d3b0519701bb8839a5742b692e3f12b4f4c2a4d2d9'
LAUNCH_SHA = '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559'
POOL = 'run_query_batch_pool.py'
SUPPORT = S / 'phase1_scpp_support_five/result'
OUT = S / 'gpu6_e6_query_hop3d_tail'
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


def main():
    need(sha(S / PAIRING) == PAIRING_SHA and sha(CPU / 'foundation_personalization.py') == CORE_SHA
         and sha(S / QUERY_ENTRY) == QUERY_SHA and sha(S / SCORER) == SCORER_SHA
         and sha(S / 'launch_pool.py') == LAUNCH_SHA, 'changed frozen input')
    need(all((SUPPORT / ('scpp_k5_r%d/seal.json' % r)).is_file() for r in range(1, 6)),
         'Phase1 support seals are incomplete')
    OUT.mkdir(mode=0o700)
    records = []

    E6DIR.mkdir(mode=0o700, exist_ok=True)
    os.chmod(E6DIR, 0o700)
    target = E6DIR / PAIRING
    if not target.is_file():
        shutil.copy2(S / PAIRING, target)
        os.chmod(target, 0o700)
    need(sha(target) == PAIRING_SHA, 'staged pairing script changed')
    match = E6DIR / 'scpp_k5_all_classwise_v1'
    if not (match / 'e6_scpp_summary.json').is_file():
        with (OUT / 'pairing.log').open('xb') as log:
            rc = subprocess.run([PY, '-I', '-B', str(target), 'real', '--core',
                                 str(CPU / 'foundation_personalization.py'), '--phase1-root', str(SUPPORT),
                                 '--out', str(match)], check=False, env=cpu_env(), cwd=str(E6DIR),
                                stdout=log, stderr=subprocess.STDOUT).returncode
        records.append(dict(job='e6_scpp_pairing', returncode=rc))
        emit(OUT / 'pairing.json', records[-1])
        print(json.dumps(records[-1]), flush=True)
        need(rc == 0, 'three-source pairing failed')
    summary = json.loads((match / 'e6_scpp_summary.json').read_bytes())
    need(summary['status'] == 'complete' and summary['completed_registrations'] == [1, 2, 3, 4, 5]
         and all(rec['status'] == 'complete' and rec['pairing']['identical_selected_key_sets'] is True
                 for rec in summary['registration_results'].values()), 'pairing is not exact for all five registrations')

    job = 'phase1_scpp_query_five_gpu6'
    command = [PY, '-I', '-B', str(S / 'launch_pool.py'), '--stage', str(S), '--job', job,
               '--entry', QUERY_ENTRY, '--entry-sha256', QUERY_SHA, '--reservation-id', '57',
               '--limit-seconds', '7100', '--wait-seconds', '600', '--', '--phase', 'query', '--regis', 'all',
               '--support', str(SUPPORT)]
    rc = subprocess.run(command, check=False).returncode
    records.append(dict(job=job, returncode=rc))
    emit(OUT / 'query.json', records[-1])
    print(json.dumps(records[-1]), flush=True)
    need(rc == 0, 'Phase1 query failed')
    predictions = S / job / 'result'
    args = [PY, '-I', '-B', str(S / SCORER), '--out', str(S / 'phase1_scpp_query_five_gpu6_independent_eval')]
    for r in range(1, 6):
        name = 'scpp_k5_r%d' % r
        run = predictions / name
        args += ['--pred', str(run), sha(run / 'seal.json'), sha(SUPPORT / name / 'seal.json')]
    with (OUT / 'scoring.log').open('xb') as log:
        rc = subprocess.run(args, check=False, env=cpu_env(), stdout=log, stderr=subprocess.STDOUT).returncode
    records.append(dict(job='phase1_scpp_query_scoring', returncode=rc))
    emit(OUT / 'scoring.json', records[-1])
    print(json.dumps(records[-1]), flush=True)
    need(rc == 0, 'Phase1 query scoring failed')

    stale = S / 'full_query_batch_res57'
    if stale.is_dir() and not (stale / 'completed.json').is_file():
        os.rename(stale, S / 'full_query_batch_res57_prearm_attempt1')
    rc = subprocess.run([PY, '-I', '-B', str(S / POOL), '--stage', str(S), '--reservation-id', '57'],
                        check=False).returncode
    records.append(dict(job='hop3d_pool_57', returncode=rc))
    emit(OUT / 'hop3d.json', records[-1])
    print(json.dumps(records[-1]), flush=True)
    emit(OUT / 'completed.json', dict(status='complete' if rc == 0 else 'needs_review', records=records))
    return 0 if rc == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
