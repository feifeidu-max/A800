#!/usr/bin/env python
"""Read-only monitor or idle wrapper for one manually dispatched selective stage."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106')
PY = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
STAGES = ('tests', 'bank', 'dev', 'selection', 'locked')


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def process_alive(pid):
    try:
        proc = Path('/proc') / str(int(pid))
        fields = (proc / 'cmdline').read_bytes().split(b'\0')
        state = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        return (proc.stat().st_uid == os.getuid() and
                str(ROOT / 'code/stage_jobs.py').encode() in fields and state not in ('Z', 'X'))
    except (OSError, ValueError):
        return False


def probe(stage):
    jobs, runs = ROOT / 'runs/jobs', ROOT / 'runs'
    job = read(jobs / (stage + '.json'))
    progress = read(runs / stage / 'progress.json')
    status = job.get('status', 'missing')
    done = status == 'completed'
    if done and stage != 'tests':
        result = read(runs / stage / 'run.json')
        done = result.get('status') == 'completed'
    if done and stage == 'tests':
        done = read(runs / 'unit_tests.json').get('success') is True
    activity = runs / stage / 'progress.json'
    if not activity.exists():
        activity = jobs / (stage + '.log')
    age = max(0, int(time.time() - activity.stat().st_mtime)) if activity.exists() else 0
    active = process_alive(job.get('pid', 0))
    return dict(alive=int(active), done=int(done),
                err_tail=int(status in ('failed', 'budget_exhausted') or (status == 'completed' and not done)),
                stalled=int(active and age >= 2700), age=age,
                progress='{}:{} {}/{} {}'.format(stage, status, progress.get('index', 0),
                                                progress.get('total', '?'), progress.get('scene', '')))


def remote(stage):
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                                 '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3',
                                 'a800', PY + ' /duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/code/supervise.py probe ' + stage],
                                text=True, capture_output=True, timeout=55)
        if result.returncode:
            return None
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None


def supervise(stage):
    # Only manual stage execution is supported; never launches another job.
    round_number = 0
    while True:
        round_number += 1
        start = time.monotonic()
        print('[WRAPPER] supervision round {}'.format(round_number), flush=True)
        while time.monotonic() - start < 3600:
            state = remote(stage)
            if state is None:
                print('[SUPV] SSH unavailable; re-entering', flush=True)
                break
            print('[SUPV] gpu=7 alive={alive} err_tail={err_tail} done={done} age={age}s {progress}'.format(**state), flush=True)
            if state['done']:
                print('[WRAPPER] FINAL exit rc=0', flush=True)
                return 0
            if state['err_tail'] or state['stalled']:
                code = 2 if state['stalled'] else 1
                print('[WRAPPER] FINAL exit rc={}'.format(code), flush=True)
                return code
            if not state['alive']:
                time.sleep(10)
                check = remote(stage)
                if check is not None and check['done']:
                    return 0
                if check is not None and not check['alive']:
                    print('[WRAPPER] FINAL driver exited without valid terminal artifact', flush=True)
                    return 1
            time.sleep(60)
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('probe', 'watch'))
    parser.add_argument('stage', choices=STAGES)
    args = parser.parse_args()
    if args.mode == 'probe':
        print(json.dumps(probe(args.stage)))
        return 0
    return supervise(args.stage)


if __name__ == '__main__':
    raise SystemExit(main())
