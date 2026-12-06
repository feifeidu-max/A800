#!/usr/bin/env python3
"""Run the paired SCPP control and, on #35, the Phase1 support jobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path('/chencen005/users/duqifei')
APPROVED = {
    'launch_pool.py': '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559',
    'fold_scpp_active_pair.py': '696235588a8ad71dfa85aff920b8ea7066cd61506092a39f45afa71223ba9c07',
    'phase1_scpp.py': '2c7355ff03ba570e30412638e2dc4ada8ed99df97e16f95928f5d95517654340',
    'phase1_sc200_five.py': '21583db58f43969c225b1a4b25f7c8570f846a8f65db7b518319be016eb8f74d',
}
PY = '/usr/bin/python3'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=True, indent=2, allow_nan=False)
        handle.write('\n')


def wait_for(path, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            if json.loads(path.read_bytes())['status'] in {'complete', 'needs_review'}:
                return
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        time.sleep(30)
    raise TimeoutError('predecessor did not reach terminal state: ' + str(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', type=Path, required=True)
    a = ap.parse_args()
    d = a.stage.resolve(strict=True)
    if d.parent != ROOT or not d.name.startswith('hcis_fedfold_full_') or \
       any(sha(d / name) != expected for name, expected in APPROVED.items()):
        raise RuntimeError('unexpected stage or changed frozen worker')
    out = d / 'scpp_active_and_phase1_followup'
    out.mkdir(mode=0o700)
    records = []

    def run(rid, label, entry, seconds, params, wait=240):
        command = [PY, '-I', '-B', str(d / 'launch_pool.py'), '--stage', str(d), '--job', label,
                   '--entry', entry, '--entry-sha256', APPROVED[entry], '--reservation-id', str(rid),
                   '--limit-seconds', str(seconds), '--wait-seconds', str(wait), '--', *params]
        rc = subprocess.run(command, check=False).returncode
        result = dict(job=label, reservation_id=rid, returncode=rc)
        records.append(result)
        write(out / (label + '.json'), result)
        print(json.dumps(result), flush=True)
        return rc, d / label / 'result'

    def pair(rid):
        entry = 'fold_scpp_active_pair.py'
        rc, stage = run(rid, f'scpp_active_gate_res{rid}', entry, 720, ('--phase', 'active-gate'), wait=0 if rid == 36 else 240)
        gate = stage / 'active_pair_gate.json'
        if rc != 0 or not gate.is_file():
            return False
        rc, scene_output = run(rid, f'scpp_active_full_res{rid}', entry, 4800,
                               ('--phase', 'active-full', '--gate', str(gate), '--gate-sha256', sha(gate)))
        seal = scene_output / 'active_pair_prediction_seal.json'
        if rc not in (0, 4) or not seal.is_file():
            return False
        env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
        env['CUDA_VISIBLE_DEVICES'] = ''
        cmd = [PY, '-I', '-B', str(d / entry), 'score', '--pred', str(scene_output), sha(seal),
               '--out', str(out / ('scpp_independent_evaluation_res' + str(rid)))]
        with (out / ('score_res' + str(rid) + '.log')).open('xb') as log:
            scored = subprocess.run(cmd, check=False, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        row = {'job': 'independent_scpp_score', 'reservation_id': rid, 'returncode': scored}
        records.append(row)
        print(json.dumps(row), flush=True)
        return rc == scored == 0

    paired = pair(36)
    wait_for(d / 'full_query_batch_res35/completed.json', 64500)
    if not paired:
        paired = pair(35)
    r0, _ = run(35, 'phase1_scpp_support_five', 'phase1_scpp.py', 7050, ('--phase', 'support', '--regis', 'all'))
    r1, _ = run(35, 'phase1_sc200_support_r2r5', 'phase1_sc200_five.py', 7050,
                ('--phase', 'support', '--regis', '2,3,4,5'))
    # The larger Phase1 query jobs wait for the independently aligned support intersections.
    ok = paired and r0 == r1 == 0
    write(out / 'completed.json', dict(status='complete' if ok else 'needs_review', records=records))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
