#!/usr/bin/env python3
"""Read-only progress supervisor for the fixed N5-B masks probe."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_conditioned_mask_20261107'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def probe():
    root = Path(ROOT)
    job = read(root/'jobs/probe.json')
    run = read(root/'runs/probe/run.json')
    progress = read(root/'runs/probe/progress.json')
    alive = False
    try:
        process = Path('/proc')/str(int(job.get('pid', 0)))
        cmd = (process/'cmdline').read_bytes().split(b'\0')
        state = (process/'stat').read_text().rsplit(')', 1)[1].split()[0]
        alive = process.stat().st_uid == os.getuid() and (ROOT+'/code/dispatch_probe.py').encode() in cmd and state not in ('Z', 'X')
    except (OSError, ValueError):
        pass
    gpu = None
    try:
        output = subprocess.run(['nvidia-smi', '-i', '7',
            '--query-gpu=utilization.gpu,memory.used,memory.total,memory.free',
            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=8, check=True).stdout
        gpu = [float(value.strip()) for value in output.strip().split(',')]
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    done = job.get('status') == 'completed' and run.get('status') == 'completed'
    error = job.get('status') in ('failed', 'budget_exhausted') or (job.get('status') == 'completed' and not done)
    return dict(alive=alive, done=done, error=error, phase=progress.get('phase', 'initializing'),
                index=progress.get('index', 0), total=progress.get('total', 0),
                mask_index=progress.get('mask_index'), mask_total=progress.get('mask_total'),
                branch=progress.get('branch'), scene=progress.get('scene'),
                elapsed=max(0, time.time()-job.get('started_unix', time.time())), gpu=gpu,
                reason=run.get('error', job.get('error', '')))


def fetch():
    try:
        command = PYTHON+' -I -B '+ROOT+'/code/supervise_probe.py probe'
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
            '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3', 'a800', command],
            capture_output=True, text=True, timeout=55)
        return json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('probe', 'watch'))
    args = parser.parse_args()
    if args.mode == 'probe':
        print(json.dumps(probe()))
        return 0
    previous = None
    while True:
        state = fetch()
        if state is None:
            print('[监督] SSH暂不可用，稍后重试', flush=True)
            time.sleep(10)
            continue
        now = time.monotonic()
        index, total = state['index'], state['total']
        amount = state['mask_index'] if state['mask_index'] is not None else index
        maximum = state['mask_total'] if state['mask_total'] is not None else total
        eta = '估算中'
        if previous and amount > previous[0] and maximum > amount:
            eta = '约{:.0f}秒'.format((now-previous[1])*(maximum-amount)/(amount-previous[0]))
        resource = 'GPU7利用率/显存：未取得'
        if state['gpu'] is not None:
            util, used, cap, free = state['gpu']
            resource = 'GPU7 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(
                util, used/1024, cap/1024, 100*used/cap, free/1024)
        status = '完成' if state['done'] else ('异常：'+str(state['reason'])[:160] if state['error'] else '运行中')
        pct = '{:.1f}%'.format(amount*100/maximum) if maximum else '估算中'
        print('[{}] N5效果探针 {}/{}场景，{}/{}掩码（{}） | 已用{:.0f}秒 | 当前阶段剩余{} | {} | {}'.format(
            time.strftime('%H:%M:%S'), index, total, amount, maximum, pct, state['elapsed'], eta, resource, status), flush=True)
        previous = (amount, now)
        if state['done']:
            print('[SUPV] FINAL rc=0', flush=True)
            return 0
        if state['error']:
            print('[SUPV] FINAL rc=1', flush=True)
            return 1
        if not state['alive']:
            time.sleep(10)
            again = fetch()
            if again is not None and again['done']:
                return 0
            if again is not None and not again['alive']:
                print('[SUPV] FINAL driver未运行', flush=True)
                return 1
        time.sleep(60)


if __name__ == '__main__':
    raise SystemExit(main())
