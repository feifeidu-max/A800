#!/usr/bin/env python3
"""Run Phase1 support and SC200 resource controls after the E1 geometry pair."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path('/chencen005/users/duqifei')
WORKERS = {
    'launch_pool.py': '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559',
    'phase1_sc200.py': '1edf397acec7fc9800be3951dfa31f808fcff41140cbb2c63b11422d50ef87f7',
    'fold_sc200_pool.py': '655715041edb07e6bc01ddd5f32c03199b16969a645d60e6c8248e3c70cd6904',
    'fold_timing_sc200_pool.py': '2c1adef8bbb175d243a1a37e271013a34c061dfad9f1d0fb4cf19be08be1a212',
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', type=Path, required=True)
    args = ap.parse_args()
    stage = args.stage.resolve(strict=True)
    if stage.parent != ROOT or not stage.name.startswith('hcis_fedfold_full_'):
        raise RuntimeError('unexpected stage root')
    for script, expected in WORKERS.items():
        if hashlib.sha256((stage / script).read_bytes()).hexdigest() != expected:
            raise RuntimeError('changed worker: ' + script)
    work = stage / 'e1_resource_batch'
    work.mkdir(mode=0o700)
    prerequisite = stage / 'e1_followup/completed.json'
    deadline = time.monotonic() + 11000
    while not prerequisite.is_file():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError('prior GPU task chain did not reach a terminal status')
        time.sleep(min(10, left))
    if json.loads(prerequisite.read_bytes())['status'] not in {'complete', 'needs_review'}:
        raise RuntimeError('unexpected predecessor status')
    tasks = [('phase1_sc200_support_gpu5', 'phase1_sc200.py', 4200, ('--phase', 'support'))]
    for cap in (4, 8, 12):
        for arm in ('folded_stream', 'native'):
            tasks.append((f'sc200_cap{cap}_{arm}_gpu5', 'fold_sc200_pool.py', 4300,
                          ('--stage', str(stage), '--profile', 'cap', '--cap-gib', str(cap), '--arm', arm)))
    for arm in ('native', 'native_sgca', 'folded', 'folded_stream'):
        tasks.append((f'sc200_timing10_{arm}_gpu5', 'fold_timing_sc200_pool.py', 900,
                      ('--stage', str(stage), '--arm', arm)))
    records = []
    with (work / 'stages.jsonl').open('x', encoding='utf-8') as log:
        for name, entry, limit, params in tasks:
            cmd = ['/usr/bin/python3', '-I', '-B', str(stage / 'launch_pool.py'), '--stage', str(stage),
                   '--job', name, '--entry', entry, '--entry-sha256', WORKERS[entry], '--reservation-id', '35',
                   '--limit-seconds', str(limit), '--wait-seconds', '240', '--', *params]
            t0 = time.monotonic()
            rc = subprocess.run(cmd, check=False).returncode
            row = dict(name=name, returncode=rc, wall_seconds=time.monotonic() - t0)
            records.append(row)
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + '\n')
            log.flush()
            # Do not hammer a busy or unavailable shared device with subsequent queued arms.
            if rc == 3:
                break
    complete = len(records) == len(tasks) and all(r['returncode'] == 0 for r in records)
    with (work / 'completed.json').open('x', encoding='utf-8') as f:
        json.dump(dict(status='complete' if complete else 'needs_review', requested=len(tasks), records=records), f)
    return 0 if complete else 1


if __name__ == '__main__':
    sys.exit(main())
