#!/usr/bin/env python3
"""Read-only Chinese CPU supervisor for the fixed single-view renderer."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_render_semantics_20261107'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def probe():
    root = Path(ROOT)
    job = read(root/'jobs/render.json')
    run = read(root/'runs/render/run.json')
    p = read(root/'runs/render/progress.json')
    alive = False
    try:
        process = Path('/proc')/str(int(job.get('pid', 0)))
        cmd = (process/'cmdline').read_bytes().split(b'\0')
        state = (process/'stat').read_text().rsplit(')', 1)[1].split()[0]
        alive = process.stat().st_uid == os.getuid() and (ROOT+'/code/dispatch_render.py').encode() in cmd and state not in ('Z', 'X')
    except (OSError, ValueError):
        pass
    done = job.get('status') == 'completed' and run.get('status') == 'completed'
    error = job.get('status') in ('failed', 'budget_exhausted') or (job.get('status') == 'completed' and not done)
    return dict(alive=alive, done=done, error=error, index=p.get('index', 0), total=p.get('total', 0),
                elapsed=max(0, time.time()-job.get('started_unix', time.time())),
                reason=run.get('error', job.get('error', '')))


def fetch():
    try:
        r = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
            '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3', 'a800',
            PYTHON+' -I -B '+ROOT+'/code/supervise_render.py probe'], capture_output=True, text=True, timeout=55)
        return json.loads(r.stdout) if r.returncode == 0 else None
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
        s = fetch()
        if s is None:
            print('[监督] SSH暂不可用，稍后重试', flush=True)
            time.sleep(10)
            continue
        now, index, total = time.monotonic(), s['index'], s['total']
        eta = '估算中'
        if previous and index > previous[0] and total > index:
            eta = '约{:.0f}秒'.format((now-previous[1])*(total-index)/(index-previous[0]))
        pct = '{:.1f}%'.format(100*index/total) if total else '估算中'
        status = '完成' if s['done'] else ('异常：'+str(s['reason'])[:180] if s['error'] else '运行中')
        print('[{}] N6固定视图渲染 {}/{}（{}） | 已用{:.0f}秒 | 当前阶段剩余{} | CPU4 | GPU不使用，显存不适用 | {}'.format(
            time.strftime('%H:%M:%S'), index, total, pct, s['elapsed'], eta, status), flush=True)
        previous = (index, now)
        if s['done']:
            print('[SUPV] FINAL rc=0', flush=True)
            return 0
        if s['error']:
            print('[SUPV] FINAL rc=1', flush=True)
            return 1
        if not s['alive']:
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
