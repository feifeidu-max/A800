#!/usr/bin/env python3
"""Read-only terminal for view extraction, voting and sealed evaluation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_standard_voting_20261107'


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def probe(stage, attempt):
    root, name = Path(ROOT), stage + '_attempt' + str(attempt)
    job = read(root / 'jobs' / (name + '.json'))
    out = root / 'runs' / name
    summary, progress = read(out / 'summary.json'), read(out / 'progress.json')
    done = job.get('status') == 'completed' and job.get('returncode') == 0 and summary.get('completed') is True
    error = job.get('status') in ('failed', 'budget_exhausted') or summary.get('status') in ('failed', 'timeout', 'budget_exhausted')
    alive = False
    try:
        proc = Path('/proc') / str(int(job.get('pid', 0)))
        command = (proc / 'cmdline').read_bytes().split(b'\0')
        life = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        dispatchers = ((ROOT + '/code_dispatch_v1/dispatch.py').encode(),
                       (ROOT + '/code_dispatch_v2/dispatch.py').encode())
        alive = proc.stat().st_uid == os.getuid() and life not in ('Z', 'X') and any(path in command for path in dispatchers)
    except (OSError, ValueError):
        pass
    gpu = None
    if stage == 'cache':
        try:
            result = subprocess.run(['nvidia-smi', '-i', '7', '--query-gpu=utilization.gpu,memory.used,memory.total,memory.free',
                                     '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                gpu = [float(x.strip()) for x in result.stdout.strip().split(',')]
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    total = progress.get('total', 24 if stage == 'cache' else 12)
    return dict(done=done, error=error, alive=alive, gpu=gpu, index=total if done else progress.get('index', 0), total=total,
                phase=progress.get('phase', '初始化'), scene=progress.get('scene'), view=progress.get('view'),
                elapsed=job.get('elapsed_seconds', max(0, time.time() - job.get('started_unix', time.time()))),
                reason=summary.get('primary_error') or summary.get('error') or job.get('error', '未知'))


def fetch(stage, attempt):
    command = '/usr/bin/python3.10 -I -B ' + ROOT + '/supervision_v1/supervise.py probe --stage ' + stage + ' --attempt ' + str(attempt)
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', command],
                                capture_output=True, text=True, encoding='utf-8', timeout=45)
        return json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('probe', 'watch'))
    parser.add_argument('--stage', choices=('cache', 'vote', 'evaluate'), required=True)
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.mode == 'probe':
        print(json.dumps(probe(args.stage, args.attempt)))
        return 0
    previous = None
    while True:
        state = fetch(args.stage, args.attempt)
        if state is None:
            print('[监督] SSH暂不可用，稍后重试', flush=True)
            time.sleep(10)
            continue
        eta = '0秒' if state['done'] else '估算中'
        if not state['done'] and previous and state['index'] > previous['index']:
            rate = (state['elapsed'] - previous['elapsed']) / (state['index'] - previous['index'])
            eta = '约{:.1f}分钟'.format(max(0, rate * (state['total'] - state['index'])) / 60)
        resource = 'GPU7利用率/显存未取得' if args.stage == 'cache' else 'CPU4，不使用GPU'
        if state['gpu'] is not None:
            util, used, total, free = state['gpu']
            resource = 'GPU7 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(util, used/1024, total/1024, 100*used/total, free/1024)
        phase = {'load_source': '加载源模型', 'extract_view': '单视图源预测', 'view_complete': '视图预测完成',
                 'view_extracted': '视图预测完成', 'scene_committed': '视图缓存封存', 'vote': '等权概率投票', 'scene_predictions': '投票预测封存',
                 'finished': '完成', 'start': '初始化'}.get(state['phase'], state['phase'])
        label = '完成' if state['done'] else '异常：' + str(state['reason'])[:140] if state['error'] else '运行中'
        print('[{}] {} {}/{}（{:.1f}%） | 已用{:.0f}秒 | 当前阶段剩余{} | {} | {}'.format(
            time.strftime('%H:%M:%S'), phase, state['index'], state['total'], 100*state['index']/state['total'] if state['total'] else 0,
            state['elapsed'], eta, resource, label), flush=True)
        if state['done'] or state['error']:
            rc = 0 if state['done'] else 1
            print('[SUPV] FINAL rc=' + str(rc), flush=True)
            return rc
        if not state['alive']:
            time.sleep(10)
            again = fetch(args.stage, args.attempt)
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
