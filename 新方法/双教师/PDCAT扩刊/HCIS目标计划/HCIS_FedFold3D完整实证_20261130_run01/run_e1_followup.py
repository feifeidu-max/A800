#!/usr/bin/env python3
"""Execute E1 follow-up stages after the running SC200 worker releases GPU5."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path('/chencen005/users/duqifei')
APPROVED_WORKERS = {
    'fold_sc200_pool.py': '655715041edb07e6bc01ddd5f32c03199b16969a645d60e6c8248e3c70cd6904',
    'fold_scpp_pool.py': '557b5fbf1f313d5c9618dc6a56f71ab1ee1bd69f08d0de6278c11c88d154ba58',
    'launch_pool.py': '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559',
    'evaluate_fold_sc200.py': 'cd717860f744e367d3fc11d374ecf0a1740da32784fcbb3564f3e30b7de17311',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_load(path):
    return json.loads(path.read_bytes())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stage', required=True, type=Path)
    a = cli.parse_args()
    d = a.stage.resolve(strict=True)
    if d.parent != ROOT or not d.name.startswith('hcis_fedfold_full_'):
        raise RuntimeError('unexpected stage root')
    for k, v in APPROVED_WORKERS.items():
        if sha(d / k) != v:
            raise RuntimeError('changed worker file: ' + k)
    d_result = d / 'e1_followup'
    d_result.mkdir(mode=0o700)
    prior = d / 'sc200_validation_gpu5'
    end = time.monotonic() + 4350
    while not (prior / 'finished.json').is_file():
        left = end - time.monotonic()
        if left <= 0:
            raise TimeoutError('SC200 worker did not record a terminal state within the bounded wait')
        time.sleep(min(10, left))
    state = json_load(prior / 'finished.json')
    prior_ok = state['armed'] is True and state['exit_code'] == 0 and (prior / 'result/prediction_seal.json').is_file()
    events = []
    python = '/usr/bin/python3'

    def event(name, rc):
        x = dict(name=name, returncode=rc)
        events.append(x)
        with (d_result / (name + '.json')).open('x', encoding='utf-8') as f:
            json.dump(x, f)
        print(json.dumps(x), flush=True)
        return rc == 0

    def gpu(job, entry, budget, *args):
        cmd = [python, '-I', '-B', str(d / 'launch_pool.py'), '--stage', str(d), '--job', job,
               '--entry', entry, '--entry-sha256', APPROVED_WORKERS[entry], '--reservation-id', '35',
               '--limit-seconds', str(budget), '--wait-seconds', '240', '--', *args]
        return event(job, subprocess.run(cmd, check=False).returncode)

    event('sc200_validation_gpu5', 0 if prior_ok else 1)
    if prior_ok:
        with (d_result / 'sc200_independent_eval.log').open('xb') as log:
            evaluator = [python, '-I', '-B', str(d / 'evaluate_fold_sc200.py'), '--manifest',
                         str(d / 'experiment_inputs.json'), '--pred', str(prior / 'result'), '--out',
                         str(d / 'sc200_independent_eval_gpu5')]
            cpu_env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
            cpu_env['CUDA_VISIBLE_DEVICES'] = ''
            rc = subprocess.run(evaluator, check=False, env=cpu_env, stdout=log, stderr=subprocess.STDOUT).returncode
        event('sc200_independent_eval_gpu5', rc)
    gpu('sc200_head_sizes_gpu5', 'fold_sc200_pool.py', 600, '--profile', 'scale', '--stage', str(d))
    gate_ok = gpu('scpp_gate_gpu5', 'fold_scpp_pool.py', 720, '--phase', 'gate')
    gate = d / 'scpp_gate_gpu5/result/gate.json'
    full_ok = False
    if gate_ok and gate.is_file():
        full_ok = gpu('scpp_validation_gpu5', 'fold_scpp_pool.py', 4320, '--phase', 'full', '--gate', str(gate),
                      '--gate-sha256', sha(gate))
    complete = prior_ok and full_ok and all(e['returncode'] == 0 for e in events)
    with (d_result / 'completed.json').open('x', encoding='utf-8') as f:
        json.dump(dict(status='complete' if complete else 'needs_review', stages=events), f, indent=2)
    return 0 if complete else 1


if __name__ == '__main__':
    sys.exit(main())
