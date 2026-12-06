#!/usr/bin/env python3
"""Build the five missing dual-teacher ScanNet++ support banks on booking #35."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path('/chencen005/users/duqifei')
LAUNCH = '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559'
WORKER = 'b3c7b0de871a8a3cc9080b718bc119adb2e413060363f5c98308c027093b3e4b'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, type=Path)
    a = parser.parse_args()
    stage = a.stage.resolve(strict=True)
    if stage.parent != ROOT or not stage.name.startswith('hcis_fedfold_full_') or \
       sha(stage / 'launch_pool.py') != LAUNCH or sha(stage / 'support_dual_scpp.py') != WORKER:
        raise RuntimeError('unexpected prepared support workers')
    dest = stage / 'scpp_dual_support_batch'
    dest.mkdir(mode=0o700)
    before = stage / 'e1_resource_batch/completed.json'
    end = time.monotonic() + 36000
    while not before.is_file():
        left = end - time.monotonic()
        if left <= 0:
            raise TimeoutError('earlier guarded GPU5 tests did not reach a terminal status')
        time.sleep(min(15, left))
    terminal = json.loads(before.read_bytes())
    if terminal['status'] not in ('complete', 'needs_review'):
        raise RuntimeError('prior resource phase did not quit')
    records = []
    with (dest / 'stages.jsonl').open('x', encoding='utf-8') as log:
        for r in range(1, 6):
            key = f'scpp_k5_r{r}'
            job = key + '_dual_support'
            cmd = ['/usr/bin/python3', '-I', '-B', str(stage / 'launch_pool.py'), '--stage', str(stage),
                   '--job', job, '--entry', 'support_dual_scpp.py', '--entry-sha256', WORKER,
                   '--reservation-id', '35', '--limit-seconds', '5400', '--wait-seconds', '240', '--', '--key', key]
            rc = subprocess.run(cmd, check=False).returncode
            result_dir = stage / job / 'result'
            seal = result_dir / 'seal.json'
            completed = rc == 0 and seal.is_file()
            if completed:
                value = json.loads(seal.read_bytes())
                if value['stage'] != 'support' or value['key'] != key or value['seed'] != 20261106 or value['status'] != 'complete':
                    raise RuntimeError('invalid completed support artifact')
            row = dict(key=key, result_dir=str(result_dir), returncode=rc, support_complete=completed,
                       seal_sha256=sha(seal) if completed else None)
            print(json.dumps(row), flush=True)
            records.append(row)
            log.write(json.dumps(row) + '\n')
            log.flush()
            if rc == 3:
                break
    ok = len(records) == 5 and all(row['support_complete'] for row in records)
    with (dest / 'completed.json').open('x', encoding='utf-8') as handle:
        json.dump(dict(status='complete' if ok else 'needs_review', rows=records), handle, indent=2)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
