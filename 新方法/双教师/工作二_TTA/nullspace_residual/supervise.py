#!/usr/bin/env python3
"""Read-only blocking supervisor for N16-A; never dispatch another stage."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_nullspace_residual_20261107'
PYTHON = '/usr/bin/python3.10'


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def probe(attempt):
    name, root = 'smoke_attempt' + str(attempt), Path(ROOT)
    job = read(root / 'jobs' / (name + '.json'))
    out = root / 'runs' / name
    summary, progress = read(out / 'summary.json'), read(out / 'progress.json')
    index = progress.get('index', 0)
    total = progress.get('total', 8)
    done = (job.get('status') == 'completed' and job.get('returncode') == 0
            and summary.get('completed') is True)
    error = (job.get('status') in ('failed', 'budget_exhausted')
             or summary.get('status') in ('failed', 'timeout'))
    alive = False
    try:
        proc = Path('/proc') / str(int(job.get('pid', 0)))
        cmd = (proc / 'cmdline').read_bytes().split(b'\0')
        life = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        alive = (proc.stat().st_uid == os.getuid() and life not in ('Z', 'X')
                 and (ROOT + '/code_v1/dispatch.py').encode() in cmd)
    except (OSError, ValueError):
        pass
    gpu = None
    try:
        reply = subprocess.run(['nvidia-smi', '-i', '7',
                                '--query-gpu=utilization.gpu,memory.used,memory.total,memory.free',
                                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
        if reply.returncode == 0:
            gpu = [float(value.strip()) for value in reply.stdout.strip().split(',')]
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    reason = summary.get('error', summary.get('primary_error') or job.get('error', '未知'))
    return dict(done=done, error=error, alive=alive, phase=progress.get('phase', '初始化'),
                gpu=gpu, index=total if done else index, total=total,
                elapsed=job.get('elapsed_seconds', max(0, time.time() - job.get('started_unix', time.time()))),
                phase_elapsed=progress.get('phase_elapsed_seconds'), reason=reason)


def fetch(attempt):
    command = PYTHON + ' -I -B ' + ROOT + '/supervision_v1/supervise.py probe --attempt ' + str(attempt)
    try:
        reply = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                                'a800', command], capture_output=True, text=True, encoding='utf-8', timeout=45)
        return json.loads(reply.stdout) if reply.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('probe', 'watch'))
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('Positive attempt required')
    if args.mode == 'probe':
        print(json.dumps(probe(args.attempt)))
        return 0
    previous = None
    while True:
        state = fetch(args.attempt)
        if not state:
            print('[监督] SSH暂不可用，稍后重试', flush=True)
            time.sleep(10)
            continue
        resource = 'GPU7利用率/显存未取得'
        if state['gpu'] is not None:
            util, used, total, free = state['gpu']
            resource = 'GPU7 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(
                util, used / 1024, total / 1024, 100 * used / total, free / 1024)
        eta = '估算中'
        if state['done']:
            eta = '0秒'
        elif previous and previous['phase'] == state['phase'] and state['index'] > previous['index']:
            rate = (state['elapsed'] - previous['elapsed']) / (state['index'] - previous['index'])
            eta = '约{:.0f}秒'.format(max(0, rate * (state['total'] - state['index'])))
        phase = {'prepare':'核对支持身份', 'fit':'零空间残差拟合', 'parity':'原头与保护核验',
                 'complete':'完成', 'identity_before_train_labels':'封存整房间切分'}.get(state['phase'], state['phase'])
        label = '完成' if state['done'] else ('异常：' + str(state['reason'])[:160] if state['error'] else '运行中')
        print('[{}] N16 {} {}/{}（{:.0f}%） | 已用{:.0f}秒 | 当前阶段剩余{} | {} | {}'.format(
            time.strftime('%H:%M:%S'), phase, state['index'], state['total'],
            100 * state['index'] / state['total'] if state['total'] else 0,
            state['elapsed'], eta, resource, label), flush=True)
        if state['done'] or state['error']:
            rc = 0 if state['done'] else 1
            print('[SUPV] FINAL rc=' + str(rc), flush=True)
            return rc
        if not state['alive']:
            time.sleep(10)
            again = fetch(args.attempt)
            if again and again['done']:
                print('[SUPV] FINAL rc=0', flush=True)
                return 0
            if again and not again['alive']:
                print('[SUPV] FINAL driver未运行', flush=True)
                return 1
        previous = state
        time.sleep(60)


if __name__ == '__main__':
    raise SystemExit(main())
