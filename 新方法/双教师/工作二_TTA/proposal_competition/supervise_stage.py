#!/usr/bin/env python3
"""Read-only supervisor for a single manually launched proposal stage."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_proposal_20261106'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def probe(stage):
    root = Path(ROOT)
    job = read(root / 'jobs' / (stage + '.json'))
    folder = root / 'runs' / ('prepared' if stage == 'prepare' else 'probe')
    run, progress = read(folder / 'run.json'), read(folder / 'progress.json')
    active = False
    try:
        proc = Path('/proc') / str(int(job.get('pid', 0)))
        args = (proc / 'cmdline').read_bytes().split(b'\0')
        state = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        active = proc.stat().st_uid == os.getuid() and (ROOT + '/code/dispatch_stage.py').encode() in args and state not in ('Z', 'X')
    except (OSError, ValueError):
        pass
    done = job.get('status') == 'completed' and run.get('status') == 'completed'
    error = job.get('status') in ('failed', 'budget_exhausted') or (job.get('status') == 'completed' and not done)
    return dict(alive=active, done=done, error=error, stage=stage, phase=progress.get('phase', 'initializing'),
                index=progress.get('index', 0), total=progress.get('total', 0), scene=progress.get('scene'),
                elapsed=max(0, time.time() - job.get('started_unix', time.time())),
                reason=run.get('error', job.get('error', '')))


def fetch(stage):
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                                 '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3', 'a800',
                                 PYTHON + ' -I -B ' + ROOT + '/code/supervise_stage.py probe ' + stage],
                                capture_output=True, text=True, timeout=55)
        return json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def duration(seconds):
    return '{}分{:02d}秒'.format(int(seconds) // 60, int(seconds) % 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('probe', 'watch'))
    parser.add_argument('stage', choices=('prepare', 'probe'))
    args = parser.parse_args()
    if args.mode == 'probe':
        print(json.dumps(probe(args.stage)))
        return 0
    previous = None
    while True:
        state = fetch(args.stage)
        if state is None:
            print('[监督] SSH暂不可用，稍后重试', flush=True)
            time.sleep(10)
            continue
        index, total, now = state['index'], state['total'], time.monotonic()
        key, eta = state['phase'], '估算中'
        if previous and previous[0] == key and index > previous[1] and total > index:
            eta = '约' + duration((now - previous[2]) * (total - index) / (index - previous[1]))
        pct = '{:.1f}%'.format(index * 100 / total) if total else '估算中'
        label = '完成' if state['done'] else ('异常：' + str(state['reason'])[:160] if state['error'] else '运行中')
        print('[{}] N2三维 {} {}/{}（{}）{} | 已用{} | 当前阶段剩余{} | CPU 4线程；GPU不使用，显存不适用 | {}'.format(
            time.strftime('%H:%M:%S'), '冻结输入' if args.stage == 'prepare' else '提案竞争', index, total, pct,
            ' ' + state['scene'] if state.get('scene') else '', duration(state['elapsed']), eta, label), flush=True)
        previous = (key, index, now)
        if state['done']:
            print('[SUPV] FINAL rc=0', flush=True)
            return 0
        if state['error']:
            print('[SUPV] FINAL rc=1', flush=True)
            return 1
        if not state['alive']:
            time.sleep(10)
            again = fetch(args.stage)
            if again is not None and again['done']:
                return 0
            if again is not None and not again['alive']:
                print('[SUPV] FINAL driver未运行', flush=True)
                return 1
        time.sleep(60)


if __name__ == '__main__':
    raise SystemExit(main())
