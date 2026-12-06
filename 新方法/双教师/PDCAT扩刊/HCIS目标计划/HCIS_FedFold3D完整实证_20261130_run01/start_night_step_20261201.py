#!/usr/bin/env python3
"""Start exactly one verified E6 night step after its declared prerequisites exist."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

STAGE = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
ENTRY = 'e6_sc200_night.py'
ENTRY_SHA = '9f07d365d83b453b70e009bf756e12155329d01938ce665d094e071ebbe05124'
TAG = 'e6sc200n01'
SUP = STAGE / 'e6_night_supervision_20261201'
PY = '/usr/bin/python3'
STEPS = {
    'phase1-support': dict(rid=74, limit=2400, args=['--step', 'phase1-support'],
                           job=TAG + '_p1support', progress='support', scenes=621, artifact='summary.json',
                           label='E6 联合支持（r2–r5，621 场）', stage_label='Phase1 联合支持',
                           requires=['e6_sc200_night_preflight_20261201_run01/preflight.json']),
    'dual-support-2': dict(rid=74, limit=3600, args=['--step', 'dual-support', '--regis', '2'],
                           job=TAG + '_dual_r2', progress='dual', scenes=237, artifact='seal.json',
                           label='E6 双教师支持 r2', stage_label='r2 严格白名单支持',
                           requires=['e6_sc200_night_preflight_20261201_run01/preflight.json']),
    'dual-support-3': dict(rid=74, limit=3600, args=['--step', 'dual-support', '--regis', '3'],
                           job=TAG + '_dual_r3', progress='dual', scenes=235, artifact='seal.json',
                           label='E6 双教师支持 r3', stage_label='r3 严格白名单支持',
                           requires=['e6_sc200_night_preflight_20261201_run01/preflight.json']),
    'dual-support-4': dict(rid=75, limit=3600, args=['--step', 'dual-support', '--regis', '4'],
                           job=TAG + '_dual_r4', progress='dual', scenes=237, artifact='seal.json',
                           label='E6 双教师支持 r4', stage_label='r4 严格白名单支持',
                           requires=['e6_sc200_night_preflight_20261201_run01/preflight.json']),
    'dual-support-5': dict(rid=75, limit=3600, args=['--step', 'dual-support', '--regis', '5'],
                           job=TAG + '_dual_r5', progress='dual', scenes=237, artifact='seal.json',
                           label='E6 双教师支持 r5', stage_label='r5 严格白名单支持',
                           requires=['e6_sc200_night_preflight_20261201_run01/preflight.json']),
    'r1-query-dual': dict(rid=74, limit=5400, args=['--step', 'r1-query', '--encoder', 'dual'],
                          job=TAG + '_r1_dual', progress='query', scenes=312, artifact='prediction_seal.json',
                          label='E6 r1 双教师查询', stage_label='r1 dual 纯读出查询',
                          requires=['e6_sc200_night_preflight_20261201_run01/preflight.json']),
    'r1-query-hop3d': dict(rid=75, limit=5400, args=['--step', 'r1-query', '--encoder', 'hop3d'],
                           job=TAG + '_r1_hop3d', progress='query', scenes=312, artifact='prediction_seal.json',
                           label='E6 r1 HOP3D 查询', stage_label='r1 HOP3D 纯读出查询',
                           requires=['e6_sc200_night_preflight_20261201_run01/preflight.json']),
    'r1-query-hop3d-74': dict(rid=74, limit=5400, args=['--step', 'r1-query', '--encoder', 'hop3d'],
                              job=TAG + '_r1_hop3d', progress='rooms', scenes=312, artifact='prediction_seal.json',
                              label='E6 r1 HOP3D 查询（并行于 #74）', stage_label='r1 HOP3D 纯读出查询',
                              requires=['e6_sc200_night_preflight_20261201_run01/preflight.json']),
    'phase1-query': dict(rid=75, limit=5400, args=['--step', 'phase1-query'],
                         job=TAG + '_p1query', progress='query', scenes=312, artifact='summary.json',
                         label='E6 Phase1 五头共享查询', stage_label='Phase1 五头查询',
                         requires=['e6sc200n01_fits/summary.json']),
}


def need(ok, why):
    if not ok:
        raise SystemExit('night step rejected: ' + why)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step', choices=tuple(STEPS), required=True)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    spec = dict(STEPS[args.step])
    need(hashlib.sha256((STAGE / ENTRY).read_bytes()).hexdigest() == ENTRY_SHA, 'deployed entry SHA differs')
    for name, pin in (('launch_pool_res74.py', '694838e2f5a78a9a0f172ed23bb96da0be345f9bbee5436db312bedc448c2d4d'),
                      ('launch_pool_res75.py', 'ba72bc66cb55c899fe0f3a52aa7460aa90bc3766c35ed3e47e1eebd7f1237312')):
        need(hashlib.sha256((STAGE / name).read_bytes()).hexdigest() == pin, 'launcher SHA differs: ' + name)
    for relative in spec['requires']:
        need((STAGE / relative).is_file(), 'missing prerequisite: ' + relative)
    job = STAGE / spec['job']
    need(not os.path.lexists(job), 'job directory already exists; preserve failures and use a new tag')
    SUP.mkdir(mode=0o700, parents=True, exist_ok=True)
    outdir = SUP / args.step
    need(not os.path.lexists(outdir), 'supervision slot already used: ' + args.step)
    command = [PY, '-I', '-B', str(STAGE / ('launch_pool_res%d.py' % spec['rid'])), '--stage', str(STAGE),
               '--job', spec['job'], '--entry', ENTRY, '--entry-sha256', ENTRY_SHA,
               '--reservation-id', str(spec['rid']), '--limit-seconds', str(spec['limit']),
               '--wait-seconds', '0', '--', *spec['args'], '--tag', TAG]
    if args.plan_only:
        print(json.dumps({'step': args.step, 'reservation_id': spec['rid'], 'command': command}, ensure_ascii=False))
        return
    outdir.mkdir(mode=0o700)
    log = (outdir / 'dispatch.log').open('xb')
    proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    (outdir / 'driver.pid').write_text(str(proc.pid) + '\n')
    record = dict(spec, step=args.step, gpu=5 if spec['rid'] == 74 else 6, out=str(job / 'result'),
                  marker='--step ' + spec['args'][1])
    with (outdir / 'spec.json').open('x') as stream:
        json.dump(record, stream, ensure_ascii=False)
    print(json.dumps({'step': args.step, 'pid': proc.pid, 'job': spec['job'],
                      'supervision': str(outdir / 'spec.json')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
