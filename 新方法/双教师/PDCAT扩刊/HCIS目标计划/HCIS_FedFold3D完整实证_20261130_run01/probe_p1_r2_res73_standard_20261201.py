#!/usr/bin/env python3
"""Read-only standard supervision for the two independent GPU5 #73 P1 registrations."""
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
PIDFILE = STAGE / 'p1_hop3d_res73_20261201_run01/r2_driver.pid'
EXPECTED = 'run_p1_hop3d_one_res73.py'


def load_base():
    data = BASE.read_bytes()
    if hashlib.sha256(data).hexdigest() != BASE_SHA:
        raise SystemExit('standard supervision implementation changed')
    spec = importlib.util.spec_from_file_location('hcis_p1_r2_standard_probe', BASE)
    module = importlib.util.module_from_spec(spec)
    exec(compile(data, str(BASE), 'exec'), module.__dict__)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=('gpu5',), default='gpu5')
    parser.add_argument('--bind-current', action='store_true')
    args = parser.parse_args()
    base = load_base()
    binding_path = Path(__file__).resolve().with_name('bindings.json')
    if args.bind_current:
        pid = int(PIDFILE.read_text().strip())
        identity = base.process_identity(pid)
        if not identity['alive'] or identity['uid'] != os.getuid() or EXPECTED not in identity['command']:
            raise SystemExit('P1 r2 driver identity not verified')
        boot = time.time() - float(Path('/proc/uptime').read_text().split()[0])
        binding = {'pidfile': str(PIDFILE), 'uid': os.getuid(), 'start_ticks': identity['start_ticks'],
                   'expected_command': EXPECTED,
                   'started_at': boot + int(identity['start_ticks']) / os.sysconf('SC_CLK_TCK')}
        with binding_path.open('x') as stream:
            json.dump(binding, stream)
        print(json.dumps({'probe': str(Path(__file__).resolve()), 'pid': pid}))
        return
    rows = []
    for reg in (1, 2):
        scope = 'hop3d_scpp_k5_r%d' % reg
        relative = 'p1_hop3d_res73_20261201_run01/' + scope
        rows.append({'label': 'r%d 正式100分支' % reg, 'scope': scope, 'job': 'p1_' + scope + '_res73',
                     'scenes': 50, 'evaluations': [relative + '/evaluation']})
    spec = {'label': 'P1 HOP3D SC++', 'gpu': 5, 'stages': rows,
            'terminal': 'p1_hop3d_res73_20261201_run01/hop3d_scpp_k5_r2/completed.json'}
    stamp = time.time()
    track = base.track_status('gpu5', spec, base.load(binding_path), stamp)
    print(json.dumps({'schema': 'hcis_readonly_supervision_standard_v1', 'time': stamp,
                      'tracks': [track], 'gpu': base.gpu_status()}, ensure_ascii=True, allow_nan=False))


if __name__ == '__main__':
    main()
