#!/usr/bin/env python3
"""Read-only standard supervision for the first SC++ seven-head supplement."""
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
PIDFILE = STAGE / 'scpp_dp7_r1_res57_driver.pid'
EXPECTED = 'run_dual_scpp_dp7_one_res57.py'


def load_base():
    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA:
        raise SystemExit('standard supervision implementation changed')
    spec = importlib.util.spec_from_file_location('hcis_dp7_standard_probe', BASE)
    base = importlib.util.module_from_spec(spec)
    exec(compile(raw, str(BASE), 'exec'), base.__dict__)
    return base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=('gpu6',), default='gpu6')
    parser.add_argument('--bind-current', action='store_true')
    args = parser.parse_args()
    base = load_base()
    binding_path = Path(__file__).resolve().with_name('bindings.json')
    if args.bind_current:
        pid = int(PIDFILE.read_text().strip())
        current = base.process_identity(pid)
        if not current['alive'] or current['uid'] != os.getuid() or EXPECTED not in current['command']:
            raise SystemExit('supplement driver identity not verified')
        boot = time.time() - float(Path('/proc/uptime').read_text().split()[0])
        binding = {'pidfile': str(PIDFILE), 'uid': os.getuid(), 'start_ticks': current['start_ticks'],
                   'expected_command': EXPECTED,
                   'started_at': boot + int(current['start_ticks']) / os.sysconf('SC_CLK_TCK')}
        with binding_path.open('x') as stream:
            json.dump(binding, stream)
        print(json.dumps({'probe': str(Path(__file__).resolve()), 'pid': pid}))
        return
    scope = 'dualteacher_scpp_k5_r1'
    out = 'scpp_dp7_runs_res57_20261201_run01/' + scope
    definition = {'label': 'SC++ DP补充（r1/5）', 'gpu': 6, 'terminal': out + '/completed.json',
                  'stages': [{'label': 'r1 固定7分支', 'scope': scope, 'job': 'p0_dp7_' + scope + '_res57',
                              'scenes': 50, 'evaluations': [out + '/evaluation']}]}
    now = time.time()
    track = base.track_status('aligned', definition, base.load(binding_path), now)
    print(json.dumps({'schema': 'hcis_readonly_supervision_standard_v1', 'time': now,
                      'tracks': [track], 'gpu': base.gpu_status()}, ensure_ascii=True, allow_nan=False))


if __name__ == '__main__':
    main()
