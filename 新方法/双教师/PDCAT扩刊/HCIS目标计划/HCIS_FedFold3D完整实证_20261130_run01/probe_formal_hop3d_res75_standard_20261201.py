#!/usr/bin/env python3
"""Read-only standard probe for one manual formal HOP3D scope on GPU6 #57."""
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
RUNNER = 'run_hop3d_formal_one_res75.py'
SCOPES = tuple('hop3d_%s_k5_r%d' % (ds, r) for ds in ('sc200', 'scpp') for r in range(1, 6))


def load_base():
    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA:
        raise SystemExit('standard supervision implementation changed')
    spec = importlib.util.spec_from_file_location('hcis_formal_hop3d_res75_probe', BASE)
    base = importlib.util.module_from_spec(spec)
    exec(compile(raw, str(BASE), 'exec'), base.__dict__)
    return base


def paths(scope):
    return dict(pidfile=STAGE / ('formal_hop3d_%s_driver.pid' % scope),
                out='formal_hop3d_runs_res75_20261201/' + scope,
                job='formal100_' + scope + '_res75')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=('gpu6',), default='gpu6')
    parser.add_argument('--scope', choices=SCOPES)
    parser.add_argument('--bind-current', action='store_true')
    args = parser.parse_args()
    base = load_base()
    path = Path(__file__).resolve().with_name('bindings.json')
    if args.bind_current:
        if args.scope is None:
            parser.error('binding needs --scope')
        item = paths(args.scope)
        pid = int(item['pidfile'].read_text().strip())
        identity = base.process_identity(pid)
        expected = '--scope ' + args.scope
        if (not identity['alive'] or identity['uid'] != os.getuid() or RUNNER not in identity['command']
                or expected not in identity['command']):
            raise SystemExit('formal HOP3D driver identity not verified')
        boot = time.time() - float(Path('/proc/uptime').read_text().split()[0])
        binding = {'pidfile': str(item['pidfile']), 'uid': os.getuid(), 'start_ticks': identity['start_ticks'],
                   'expected_command': RUNNER,
                   'started_at': boot + int(identity['start_ticks']) / os.sysconf('SC_CLK_TCK')}
        stored = base.load(path) or {}
        stored[args.scope] = {'driver': binding, 'out': item['out'], 'job': item['job']}
        stored['current'] = args.scope
        with path.open('w') as stream:
            json.dump(stored, stream)
        print(json.dumps({'probe': str(Path(__file__).resolve()), 'pid': pid, 'scope': args.scope}))
        return
    stored = base.load(path) or {}
    scope = args.scope
    if scope is None:
        scope = stored.get('current')
        if scope is None:
            names = [k for k in stored if k != 'current']
            if len(names) != 1:
                parser.error('read mode needs --scope or a current binding')
            scope = names[0]
    record = stored[scope]
    definition = {'label': 'HOP3D 正式（%s）' % scope.replace('hop3d_', ''), 'gpu': 6,
                  'terminal': record['out'] + '/completed.json',
                  'stages': [{'label': scope.replace('hop3d_', ''), 'scope': scope,
                              'job': record['job'], 'scenes': 312 if '_sc200_' in scope else 50,
                              'evaluations': [record['out'] + '/evaluation']}]}
    now = time.time()
    track = base.track_status('aligned', definition, record['driver'], now)
    print(json.dumps({'schema': 'hcis_readonly_supervision_standard_v1', 'time': now,
                      'tracks': [track], 'gpu': base.gpu_status()}, ensure_ascii=True, allow_nan=False))


if __name__ == '__main__':
    main()
