#!/usr/bin/env python3
"""Run and score the all-registration Phase1 SCPP query after exact E6 support matching."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


USER = Path('/chencen005/users/duqifei')
STAGE = USER / 'hcis_fedfold_full_20261130_run01.k27jyP'
E6_STAGE = USER / 'hcis_fedfold_full_e6_sc200_gemini.t5pNi17o'
MATCH = USER / 'hcis_e6_scpp_20261130_gemini.ghLZz2Fh/scpp_k5_all_classwise_v1/e6_scpp_summary.json'
PYTHON = '/usr/bin/python3'
ENTRY = 'phase1_scpp_query_all.py'
ENTRY_SHA = 'efd3b13228ac5e87b63b63f307de664e1be68773fd51a30cd4f68825b0717a3a'
SCORER = 'evaluate_phase1_matrix.py'
SCORER_SHA = '56a5181852dce8851f41f5d3b0519701bb8839a5742b692e3f12b4f4c2a4d2d9'


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    need(sha(STAGE / ENTRY) == ENTRY_SHA and sha(STAGE / SCORER) == SCORER_SHA, 'worker fingerprint changed')
    cutoff = time.monotonic() + 73000
    previous = E6_STAGE / 'sc200_e6_dual_r5/finished.json'
    while not (MATCH.is_file() and previous.is_file()):
        if time.monotonic() >= cutoff:
            raise TimeoutError('either exact support comparison or prior GPU lifecycle never reached a terminal state')
        time.sleep(45)
    doc = json.loads(MATCH.read_bytes())
    results = doc['registration_results']
    need(doc['status'] == 'complete' and doc['completed_registrations'] == [1, 2, 3, 4, 5] and len(results) == 5 and
         all(rec['status'] == 'complete' and rec['pairing']['identical_selected_key_sets'] is True for rec in results.values()),
         'the unrestricted Phase1 heads must not substitute for a strict common-support control')
    support = STAGE / 'phase1_scpp_support_five/result'
    job = 'phase1_scpp_query_five_gpu5'
    command = [PYTHON, '-I', '-B', str(STAGE / 'launch_pool.py'), '--stage', str(STAGE), '--job', job,
               '--entry', ENTRY, '--entry-sha256', ENTRY_SHA, '--reservation-id', '35', '--limit-seconds', '7100',
               '--wait-seconds', '240', '--', '--phase', 'query', '--regis', 'all', '--support', str(support)]
    rc = subprocess.run(command, check=False).returncode
    if rc:
        return rc
    predictions = STAGE / job / 'result'
    args = [PYTHON, '-I', '-B', str(STAGE / SCORER), '--out', str(STAGE / 'phase1_scpp_query_five_independent_eval')]
    for r in range(1, 6):
        name = f'scpp_k5_r{r}'
        run = predictions / name
        args += ['--pred', str(run), sha(run / 'seal.json'), sha(support / name / 'seal.json')]
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
    return subprocess.run(args, check=False, env=env).returncode


if __name__ == '__main__':
    sys.exit(main())
