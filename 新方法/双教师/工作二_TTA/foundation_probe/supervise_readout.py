#!/usr/bin/env python3
"""Read-only supervisor for one fixed N3-B2 CPU probe."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_foundation_20261107'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def probe():
    root = Path(ROOT)
    job = read(root / 'jobs/readout.json')
    run, progress = read(root / 'runs/readout/run.json'), read(root / 'runs/readout/progress.json')
    alive = False
    try:
        proc = Path('/proc') / str(int(job.get('pid', 0)))
        cmd = (proc / 'cmdline').read_bytes().split(b'\0')
        state = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        alive = proc.stat().st_uid == os.getuid() and (ROOT + '/code/dispatch_readout.py').encode() in cmd and state not in ('Z', 'X')
    except (OSError, ValueError):
        pass
    done = job.get('status') == 'completed' and run.get('status') == 'completed'
    error = job.get('status') in ('failed', 'budget_exhausted') or (job.get('status') == 'completed' and not done)
    return dict(alive=alive, done=done, error=error, phase=progress.get('phase', 'initializing'),
                index=progress.get('index', 0), total=progress.get('total', 0), scene=progress.get('scene'),
                elapsed=max(0, time.time()-job.get('started_unix', time.time())),
                reason=run.get('error', job.get('error', '')))


def fetch():
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15',
                                 '-o', 'ServerAliveCountMax=3', 'a800', PYTHON+' -I -B '+ROOT+'/code/supervise_readout.py probe'],
                                capture_output=True, text=True, timeout=55)
        return json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('probe', 'watch'))
    args = p.parse_args()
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
        now, index, total = time.monotonic(), state['index'], state['total']
        eta = '估算中'
        if previous and state['phase'] == previous[0] and index > previous[1] and total > index:
            eta = '约{:.0f}秒'.format((now-previous[2])*(total-index)/(index-previous[1]))
        pct = '{:.1f}%'.format(100*index/total) if total else '估算中'
        status = '完成' if state['done'] else ('异常：'+str(state['reason'])[:160] if state['error'] else '运行中')
        names = {'start_CPU': '初始化', 'verify_B1_scene_commits_CPU': '核验特征场景',
                 'fixed_projection_and_support_transform_CPU': '固定投影与支持变换',
                 'support_physical_room_OOF_CPU': '支持留物理场景读出',
                 'load_and_validate_query_CPU': '核验开发输入',
                 'query_grid_readout_and_raw_fusion_CPU': '网格读出与原点融合',
                 'evaluate_saved_base_only_CPU': '评价已封存预测', 'finished_CPU': '完成'}
        print('[{}] N3 {} {}/{}（{}）{} | 已用{:.0f}秒 | 当前阶段剩余{} | CPU4线程；GPU不使用，显存不适用 | {}'.format(
              time.strftime('%H:%M:%S'), names.get(state['phase'], '信息探针'), index, total, pct,
              ' '+str(state['scene']) if state.get('scene') else '', state['elapsed'], eta, status), flush=True)
        previous = (state['phase'], index, now)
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
