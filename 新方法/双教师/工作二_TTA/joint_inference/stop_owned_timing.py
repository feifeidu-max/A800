#!/usr/bin/env python
"""Inspect, then gracefully stop only this session's unnecessary timing benchmark."""
import argparse
import json
import os
from pathlib import Path
import signal
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106')
EXPECTED_DRIVER = 1015169


def inspect_process(pid):
    proc = Path('/proc') / str(pid)
    if not proc.exists():
        return None
    assert proc.stat().st_uid == os.getuid(), 'Unexpected process owner'
    argv = [v.decode() for v in (proc / 'cmdline').read_bytes().split(b'\0') if v]
    stat = (proc / 'stat').read_text()
    state = stat[stat.rfind(')') + 2:].split()[0]
    env = dict(v.split(b'=', 1) for v in (proc / 'environ').read_bytes().split(b'\0') if b'=' in v)
    children = (proc / 'task' / str(pid) / 'children').read_text().split()
    return dict(pid=pid, argv=argv, state=state,
                cuda_visible_devices=env.get(b'CUDA_VISIBLE_DEVICES', b'').decode(),
                children=[int(v) for v in children])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stop', action='store_true')
    args = ap.parse_args()
    job = json.loads((ROOT / 'runs/jobs/timing.json').read_text())
    assert job['stage'] == 'timing' and job['pid'] == EXPECTED_DRIVER
    if job['status'] != 'running':
        print(json.dumps(dict(action='already_terminal', job=job), indent=2))
        return
    driver = inspect_process(EXPECTED_DRIVER)
    assert driver and str(ROOT / 'code/dispatch_stage.py') in driver['argv']
    assert 'timing' in driver['argv'] and '--worker' in driver['argv']
    todo, tree = [driver], []
    while todo:
        current = todo.pop()
        tree.append(current)
        for pid in current['children']:
            child = inspect_process(pid)
            if child:
                todo.append(child)
    targets = []
    for item in tree:
        argv = item['argv']
        if item['pid'] == EXPECTED_DRIVER:
            item['role'] = 'owned timing dispatcher'
        elif str(ROOT / 'code/benchmark_official_source.py') in argv:
            assert item['cuda_visible_devices'] == '7'
            assert '--out-dir' in argv and argv[argv.index('--out-dir') + 1] == str(ROOT / 'runs/timing')
            item['role'] = 'owned GPU7 timing benchmark'
            targets.append(item)
        else:
            assert argv == ['bash', '-s', '--', 'timing'], 'Unexpected child; refusing to stop'
            item['role'] = 'owned timing shell'
    assert len(targets) == 1, 'Expected exactly one benchmark child'
    public = [{k: v for k, v in item.items() if k != 'argv'} for item in tree]
    print(json.dumps(dict(stage='timing', verified_tree=public, action='SIGTERM' if args.stop else 'inspect_only'), indent=2), flush=True)
    if args.stop:
        evidence = ROOT / 'runs/timing_stop_request.json'
        with evidence.open('x') as stream:
            json.dump(dict(requested_unix=time.time(), reason='Assistant stops unnecessary cost extension after failed P2; user questioned continued GPU work',
                           driver_pid=EXPECTED_DRIVER, target_pids=[p['pid'] for p in targets],
                           verified_tree=public, signal='SIGTERM', preserve_outputs=True), stream, indent=2)
        for item in targets:
            fresh = inspect_process(item['pid'])
            assert fresh and fresh['argv'] == item['argv'] and fresh['cuda_visible_devices'] == '7'
            os.kill(item['pid'], signal.SIGTERM)
        time.sleep(3)
        print(json.dumps(dict(job=json.loads((ROOT / 'runs/jobs/timing.json').read_text()),
                              benchmark_alive=bool(inspect_process(targets[0]['pid']))), indent=2))


if __name__ == '__main__':
    main()
