#!/usr/bin/env python3
"""Read-only terminal supervisor for the CPU-only N7 room-held-out probe."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_native_semantics_20261107'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def probe(attempt):
    name = 'fit_attempt' + str(attempt)
    root = Path(ROOT)
    job = read(root / 'jobs' / (name + '.json'))
    run = read(root / 'runs' / name / 'run.json')
    progress = read(root / 'runs' / name / 'progress.json')
    alive = False
    try:
        process = Path('/proc') / str(int(job.get('pid', 0)))
        cmd = (process / 'cmdline').read_bytes().split(b'\0')
        state = (process / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        alive = (process.stat().st_uid == os.getuid()
                 and (ROOT + '/code/dispatch_fit.py').encode() in cmd and state not in ('Z', 'X'))
    except (OSError, ValueError):
        pass
    done = job.get('status') == 'completed' and run.get('status') == 'completed' and run.get('completed') is True
    error = job.get('status') in ('failed', 'budget_exhausted') or (job.get('status') == 'completed' and not done)
    stage = progress.get('stage', 'start_CPU')
    index = int(progress.get('fold', -1)) + 1 if stage == 'support_room_oof' else (191 if done else 0)
    return dict(alive=alive, done=done, error=error, stage=stage, index=index, total=191,
                held_room=progress.get('held_room'), decision=run.get('decision'),
                elapsed=(job.get('elapsed_seconds', 0) if done or error
                         else max(0, time.time() - job.get('started_unix', time.time()))),
                reason=run.get('error', job.get('error', '')))


def fetch(attempt):
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
            '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3', 'a800',
            PYTHON + ' -I -B ' + ROOT + '/code/supervise_fit.py probe --attempt ' + str(attempt)],
            capture_output=True, text=True, timeout=55)
        return json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('probe', 'watch'))
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.mode == 'probe':
        print(json.dumps(probe(args.attempt)))
        return 0
    previous = None
    stages = {'start_CPU': '核验输入', 'support_room_oof': '整房间留出拟合', 'finished_support_oof': '完成'}
    while True:
        state = fetch(args.attempt)
        if state is None:
            print('[监督] SSH暂不可用，稍后重试', flush=True)
            time.sleep(10)
            continue
        now, index, total = time.monotonic(), state['index'], state['total']
        eta = '估算中'
        if previous and previous[0] == state['stage'] and index > previous[1] and total > index:
            eta = '约{:.0f}秒'.format((now - previous[2]) * (total - index) / (index - previous[1]))
        status = '计算完成，效果待核验' if state['done'] else ('异常：' + str(state['reason'])[:180] if state['error'] else '运行中')
        print('[{}] N7支持检验 {} {}/{}（{:.1f}%） {} | 已用{:.0f}秒 | 当前阶段剩余{} | CPU4，GPU不使用，显存不适用 | {}'.format(
            time.strftime('%H:%M:%S'), stages.get(state['stage'], state['stage']), index, total, index * 100 / total,
            state.get('held_room') or '', state['elapsed'], eta, status), flush=True)
        previous = (state['stage'], index, now)
        if state['done']:
            print('[SUPV] FINAL rc=0', flush=True)
            return 0
        if state['error']:
            print('[SUPV] FINAL rc=1', flush=True)
            return 1
        if not state['alive']:
            time.sleep(10)
            again = fetch(args.attempt)
            if again is not None and again['done']:
                print('[SUPV] FINAL rc=0', flush=True)
                return 0
            if again is not None and not again['alive']:
                print('[SUPV] FINAL driver未运行', flush=True)
                return 1
        time.sleep(60)


if __name__ == '__main__':
    raise SystemExit(main())
