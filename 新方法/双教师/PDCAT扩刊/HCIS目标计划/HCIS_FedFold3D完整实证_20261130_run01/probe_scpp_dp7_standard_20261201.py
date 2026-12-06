#!/usr/bin/env python3
"""Observe a manually started SC++ DP supplement and its already-scored predecessors."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

STAGE = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
BASE = STAGE / 'supervision_standard_20261201.M8BQ0vaz/probe_supervision_standard_20261201.py'
BASE_SHA = '95ca7cc11bfb326d92ef379d8a35c3accfcfa8513d7088e4ec668547c66a5c96'
EXPECTED = 'run_dual_scpp_dp7_one_res57.py'


def load_base():
    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA:
        raise SystemExit('standard supervision implementation changed')
    spec = importlib.util.spec_from_file_location('hcis_dp7_registered_probe', BASE)
    base = importlib.util.module_from_spec(spec)
    exec(compile(raw, str(BASE), 'exec'), base.__dict__)
    return base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=('gpu6',), default='gpu6')
    parser.add_argument('--registration', type=int, choices=range(1, 6))
    parser.add_argument('--bind-current', action='store_true')
    args = parser.parse_args()
    base = load_base()
    path = Path(__file__).resolve().with_name('bindings.json')
    if args.bind_current:
        if args.registration is None:
            parser.error('binding needs --registration')
        reg = args.registration
        pidfile = STAGE / ('scpp_dp7_r%d_res57_driver.pid' % reg)
        pid = int(pidfile.read_text().strip())
        identity = base.process_identity(pid)
        expected_scope = '--scope dualteacher_scpp_k5_r%d' % reg
        if (not identity['alive'] or identity['uid'] != os.getuid() or EXPECTED not in identity['command']
                or expected_scope not in identity['command']):
            raise SystemExit('supplement driver identity not verified')
        boot = time.time() - float(Path('/proc/uptime').read_text().split()[0])
        binding = {'pidfile': str(pidfile), 'uid': os.getuid(), 'start_ticks': identity['start_ticks'],
                   'expected_command': EXPECTED,
                   'started_at': boot + int(identity['start_ticks']) / os.sysconf('SC_CLK_TCK')}
        with path.open('x') as stream:
            json.dump({'registration': reg, 'driver': binding}, stream)
        print(json.dumps({'probe': str(Path(__file__).resolve()), 'pid': pid, 'registration': reg}))
        return
    record = base.load(path)
    reg = record['registration']
    rows = []
    for r in range(1, reg + 1):
        scope = 'dualteacher_scpp_k5_r%d' % r
        relative = 'scpp_dp7_runs_res57_20261201_run01/' + scope
        rows.append({'label': 'r%d 固定7分支' % r, 'scope': scope, 'job': 'p0_dp7_' + scope + '_res57',
                     'scenes': 50, 'evaluations': [relative + '/evaluation']})
    scope = 'dualteacher_scpp_k5_r%d' % reg
    definition = {'label': 'SC++ DP补充（r1–r%d，共5注册）' % reg, 'gpu': 6, 'stages': rows,
                  'terminal': 'scpp_dp7_runs_res57_20261201_run01/' + scope + '/completed.json'}
    now = time.time()
    track = base.track_status('aligned', definition, record['driver'], now)
    print(json.dumps({'schema': 'hcis_readonly_supervision_standard_v1', 'time': now,
                      'tracks': [track], 'gpu': base.gpu_status()}, ensure_ascii=True, allow_nan=False))


if __name__ == '__main__':
    main()
