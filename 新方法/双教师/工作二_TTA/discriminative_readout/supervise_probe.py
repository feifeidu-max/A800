#!/usr/bin/env python
"""Read-only blocking supervisor for the manually started N1 CPU probe."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

REMOTE = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_readout_20261106'
PY = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def probe():
    root = Path(REMOTE)
    job = read(root / 'jobs/probe.json')
    run = read(root / 'runs/N1/run.json')
    progress = read(root / 'runs/N1/progress.json')
    active = False
    try:
        proc = Path('/proc') / str(int(job.get('pid', 0)))
        args = (proc / 'cmdline').read_bytes().split(b'\0')
        stat = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        active = proc.stat().st_uid == os.getuid() and (REMOTE + '/code/dispatch_probe.py').encode() in args and stat not in ('Z', 'X')
    except (OSError, ValueError):
        pass
    done = job.get('status') == 'completed' and run.get('status') == 'completed'
    error = job.get('status') in ('failed', 'budget_exhausted') or (job.get('status') == 'completed' and not done)
    return dict(alive=int(active), done=int(done), error=int(error),
                status=job.get('status', 'missing'), phase=progress.get('phase', ''),
                index=progress.get('index', 0), total=progress.get('total', 0),
                scene=progress.get('scene'), elapsed=max(0, time.time() - job.get('started_unix', time.time())),
                reason=run.get('error', job.get('error', '')))


def duration(seconds):
    return '{}分{:02d}秒'.format(int(seconds) // 60, int(seconds) % 60)


def status_line(state, previous):
    names = {'start_CPU': '初始化', 'validate_inputs_CPU': '核对输入',
             'verify_committed_scene_CPU': '核对缓存', 'support_leave_room_out_CPU': '支持留场景拟合',
             'load_query_CPU': '读取场景', 'query_scores_and_predictions_CPU': '读出与保存预测',
             'evaluate_saved_predictions_CPU': '评估已封存预测', 'finished_CPU': '完成'}
    phase, index, total = state['phase'], state['index'], state['total']
    key = (phase, state.get('scene') if phase == 'query_scores_and_predictions_CPU' else None)
    now, eta = time.monotonic(), '估算中'
    if previous and previous[0] == key and index > previous[1] and total > index:
        eta = '约' + duration((now - previous[2]) * (total - index) / (index - previous[1]))
    pct = '{:.1f}%'.format(100 * index / total) if total else '估算中'
    label = '完成' if state['done'] else ('异常：' + str(state['reason'])[:160] if state['error'] else '运行中')
    print('[{}] N1 {} {}/{}（{}）{} | 已用{} | 当前阶段剩余{} | CPU 4线程；GPU不使用，显存不适用 | {}'.format(
        time.strftime('%H:%M:%S'), names.get(phase, phase), index, total, pct,
        ' ' + state['scene'] if state.get('scene') else '', duration(state['elapsed']), eta, label), flush=True)
    return (key, index, now)


def fetch():
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                                 '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3',
                                 'a800', PY + ' ' + REMOTE + '/code/supervise_probe.py probe'],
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
            print('[SUPV] SSH unavailable; retry', flush=True)
            time.sleep(10)
            continue
        previous = status_line(state, previous)
        if state['done']:
            print('[SUPV] FINAL rc=0', flush=True)
            return 0
        if state['error']:
            print('[SUPV] FINAL rc=1', flush=True)
            return 1
        if not state['alive']:
            time.sleep(10)
            second = fetch()
            if second is not None and second['done']:
                return 0
            if second is not None and not second['alive']:
                print('[SUPV] FINAL missing driver', flush=True)
                return 1
        time.sleep(60)


if __name__ == '__main__':
    raise SystemExit(main())
