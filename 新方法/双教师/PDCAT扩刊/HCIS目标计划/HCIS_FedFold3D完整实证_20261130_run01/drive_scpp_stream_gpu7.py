#!/usr/bin/env python3
"""Run the independent SCPP streaming runtime comparisons on booking #36."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


STAGE = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
ENTRY = 'fold_scpp_stream_regis1.py'
EXPECTED = '122aa6811efba4a35e6a7973078fa76f0c7cb3c8c9cbb7adaa110a8f346ba35c'
LAUNCH = '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559'
PYTHON = '/usr/bin/python3'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=True, allow_nan=False)
        f.write('\n')


def main():
    if sha(STAGE / ENTRY) != EXPECTED or sha(STAGE / 'launch_pool.py') != LAUNCH:
        raise RuntimeError('changed frozen worker identity')
    progress = STAGE / 'scpp_stream_benchmark_chain_res36'
    progress.mkdir(mode=0o700)
    deadline = time.monotonic() + 5800
    wait_for = STAGE / 'scpp_active_full_gpu7_a2/finished.json'
    while not wait_for.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError('GPU7 predecessor remained pending')
        time.sleep(30)
    records = []

    def run(job, budget, *args):
        cmd = [PYTHON, '-I', '-B', str(STAGE / 'launch_pool.py'), '--stage', str(STAGE), '--job', job,
               '--entry', ENTRY, '--entry-sha256', EXPECTED, '--reservation-id', '36', '--limit-seconds', str(budget),
               '--wait-seconds', '240', '--', *args]
        rc = subprocess.run(cmd, check=False).returncode
        row = dict(job=job, result=str(STAGE / job / 'result'), returncode=rc)
        records.append(row)
        publish(progress / (job + '.json'), row)
        print(json.dumps(row), flush=True)
        return rc, Path(row['result'])

    rc, out = run('scpp_stream_gate_gpu7', 840, '--phase', 'gate')
    gate = out / 'stream_gate.json'
    if rc or not gate.is_file():
        publish(progress / 'completed.json', dict(status='needs_review', records=records))
        return 1
    gate_args = ('--gate', str(gate), '--gate-sha256', sha(gate))
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
    env['CUDA_VISIBLE_DEVICES'] = ''
    for phase, budget in (('bench', 1900), ('full', 4800)):
        pair = []
        rc = 0
        for arm in ('native_sgca', 'folded_stream'):
            rc, result = run(f'scpp_stream_{phase}_{arm}_gpu7', budget, '--phase', phase, '--arm', arm, *gate_args)
            if rc == 0 and (result / 'stream_run_seal.json').is_file():
                pair.append((str(result), sha(result / 'stream_run_seal.json')))
            if rc == 3:
                break
        if len(pair) == 2:
            cmd = [PYTHON, '-I', '-B', str(STAGE / ENTRY), 'compare', '--native', *pair[0], '--stream', *pair[1],
                   '--out', str(progress / (phase + '_independent_comparison'))]
            with (progress / (phase + '_compare.log')).open('xb') as log:
                compared = subprocess.run(cmd, check=False, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            records.append(dict(job=phase + '_compare', returncode=compared))
        if rc == 3:
            break
    complete = len(records) == 7 and all(r['returncode'] == 0 for r in records)
    publish(progress / 'completed.json', dict(status='complete' if complete else 'needs_review', records=records))
    return 0 if complete else 1


if __name__ == '__main__':
    sys.exit(main())
