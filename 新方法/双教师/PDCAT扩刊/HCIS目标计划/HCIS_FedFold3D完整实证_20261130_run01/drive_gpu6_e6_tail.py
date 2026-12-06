#!/usr/bin/env python3
"""GPU6 tail: exact SC++ Phase1 support, three-source attribution and the five-head query."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


USER = Path('/chencen005/users/duqifei')
STAGE = USER / 'hcis_fedfold_full_20261130_run01.k27jyP'
E6_SCPP = USER / 'hcis_e6_scpp_20261130_gemini.ghLZz2Fh'
CPU = USER / 'hcis_e6_20261130_gemini_classwise.zPkN7luF'
CORE_SHA = '2df9d101357588b2367b5be860b4ea4cffb0cc5975da703232e8908fb3f8b7bd'
PAIRING = 'foundation_personalization_scpp.py'
PAIRING_SHA = '5a69eb2d7b2961b039943113f094db5d8c3215c40b6d1e08e75ce253d7c2234a'
SUPPORT_ENTRY = 'phase1_scpp.py'
SUPPORT_SHA = '2c7355ff03ba570e30412638e2dc4ada8ed99df97e16f95928f5d95517654340'
QUERY_ENTRY = 'phase1_scpp_query_all.py'
QUERY_SHA = 'efd3b13228ac5e87b63b63f307de664e1be68773fd51a30cd4f68825b0717a3a'
SCORER = 'evaluate_phase1_matrix.py'
SCORER_SHA = '56a5181852dce8851f41f5d3b0519701bb8839a5742b692e3f12b4f4c2a4d2d9'
LAUNCH_SHA = '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559'
MATCH_DIR = E6_SCPP / 'scpp_k5_all_classwise_v1'
GATE = STAGE / 'scpp_dual_query_aligned_gpu6_flat/completed.json'
PY = '/usr/bin/python3'


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def emit(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.write('\n')


def cpu_env():
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
    return env


def wait_gate(deadline):
    while time.monotonic() < deadline:
        try:
            doc = json.loads(GATE.read_bytes())
            if doc['status'] in ('complete', 'needs_review'):
                return doc
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        time.sleep(45)
    raise TimeoutError('GPU6 SCPP queue never reached a terminal state')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--support-only', action='store_true')
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()
    for path in (STAGE / 'launch_pool.py', STAGE / SUPPORT_ENTRY, STAGE / QUERY_ENTRY,
                 STAGE / SCORER, STAGE / PAIRING, CPU / 'foundation_personalization.py'):
        need(path.is_file(), 'missing frozen input: ' + str(path))
    need(sha(STAGE / 'launch_pool.py') == LAUNCH_SHA and sha(STAGE / SUPPORT_ENTRY) == SUPPORT_SHA
         and sha(STAGE / QUERY_ENTRY) == QUERY_SHA and sha(STAGE / SCORER) == SCORER_SHA
         and sha(STAGE / PAIRING) == PAIRING_SHA and sha(CPU / 'foundation_personalization.py') == CORE_SHA,
         'staged code identity changed')
    if a.check_only:
        print(json.dumps({'status': 'check_only', 'gate': str(GATE), 'support': str(STAGE / 'phase1_scpp_support_five/result')}))
        return 0
    out = STAGE / 'e6_scpp_tail_gpu6'
    out.mkdir(mode=0o700)
    records = []

    def launch(job, entry, entry_sha, seconds, params):
        command = [PY, '-I', '-B', str(STAGE / 'launch_pool.py'), '--stage', str(STAGE), '--job', job,
                   '--entry', entry, '--entry-sha256', entry_sha, '--reservation-id', '57',
                   '--limit-seconds', str(seconds), '--wait-seconds', '600', '--', *params]
        rc = subprocess.run(command, check=False).returncode
        row = dict(job=job, returncode=rc)
        records.append(row)
        emit(out / (job + '.json'), row)
        print(json.dumps(row), flush=True)
        return rc

    wait_gate(time.monotonic() + 40000)
    support = STAGE / 'phase1_scpp_support_five/result'
    support_seals = [support / f'scpp_k5_r{r}' / 'seal.json' for r in range(1, 6)]
    if not all(path.is_file() for path in support_seals):
        if launch('phase1_scpp_support_five', SUPPORT_ENTRY, SUPPORT_SHA, 7050,
                  ('--phase', 'support', '--regis', 'all')):
            emit(out / 'completed.json', dict(status='needs_review', records=records, stage='support'))
            return 1
    need(all(path.is_file() for path in support_seals), 'Phase1 SC++ support did not produce five seals')
    for path in support_seals:
        need(json.loads(path.read_bytes()).get('status') == 'complete', 'Phase1 SC++ support seal is not complete')
    pairing_out = MATCH_DIR
    if not (pairing_out / 'e6_scpp_summary.json').is_file():
        pairing_out.parent.mkdir(mode=0o700, exist_ok=True)
        cmd = [PY, '-I', '-B', str(STAGE / PAIRING), 'real', '--core', str(CPU / 'foundation_personalization.py'),
               '--phase1-root', str(support), '--out', str(pairing_out)]
        with (out / 'pairing.log').open('xb') as log:
            rc = subprocess.run(cmd, check=False, env=cpu_env(), cwd=str(STAGE),
                                stdout=log, stderr=subprocess.STDOUT).returncode
        records.append(dict(job='e6_scpp_pairing', returncode=rc))
        emit(out / 'e6_scpp_pairing.json', records[-1])
        print(json.dumps(records[-1]), flush=True)
        if rc:
            emit(out / 'completed.json', dict(status='needs_review', records=records, stage='pairing'))
            return 1
    summary = json.loads((pairing_out / 'e6_scpp_summary.json').read_bytes())
    need(summary.get('status') == 'complete' and summary.get('completed_registrations') == [1, 2, 3, 4, 5]
         and all(rec['status'] == 'complete' and rec['pairing']['identical_selected_key_sets'] is True
                 for rec in summary['registration_results'].values()),
         'the three-source support pairing is not exact across all registrations')
    if a.support_only:
        emit(out / 'completed.json', dict(status='complete', records=records, stage='support_only'))
        return 0
    job = 'phase1_scpp_query_five_gpu5'
    if launch(job, QUERY_ENTRY, QUERY_SHA, 7100, ('--phase', 'query', '--regis', 'all', '--support', str(support))):
        emit(out / 'completed.json', dict(status='needs_review', records=records, stage='query'))
        return 1
    predictions = STAGE / job / 'result'
    args = [PY, '-I', '-B', str(STAGE / SCORER), '--out', str(STAGE / 'phase1_scpp_query_five_independent_eval')]
    for r in range(1, 6):
        name = f'scpp_k5_r{r}'
        run = predictions / name
        args += ['--pred', str(run), sha(run / 'seal.json'), sha(support / name / 'seal.json')]
    with (out / 'scoring.log').open('xb') as log:
        rc = subprocess.run(args, check=False, env=cpu_env(), stdout=log, stderr=subprocess.STDOUT).returncode
    records.append(dict(job='phase1_scpp_query_scoring', returncode=rc))
    emit(out / 'completed.json', dict(status='complete' if rc == 0 else 'needs_review', records=records))
    return 0 if rc == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
