#!/usr/bin/env python3
"""Read-only Chinese watcher for one single-arm cost experiment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_score_cost_20261108'
ARMS = ('source_probability', 'source_with_features', 'linear', 'random_linear', 'random_relu')
LABELS = dict(source_probability='纯源概率', source_with_features='含特征源控制', linear='单线性分支',
              random_linear='单随机线性分支', random_relu='单ReLU分支')


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def probe(arm, round_index):
    root = Path(ROOT)
    name = 'cost_round{}_{}_attempt1'.format(round_index, arm)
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
        alive = proc.stat().st_uid == os.getuid() and life not in ('Z', 'X') and (ROOT + '/code_dispatch_v1/dispatch.py').encode() in command
    except (OSError, ValueError):
        pass
    gpu = None
    try:
        result = subprocess.run(['nvidia-smi', '-i', '7', '--query-gpu=utilization.gpu,memory.used,memory.total,memory.free',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            gpu = [float(x.strip()) for x in result.stdout.strip().split(',')]
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return dict(done=done, error=error, alive=alive, gpu=gpu, index=3 if done else progress.get('index', 0), total=3,
                phase=progress.get('phase', 'load'), scene=progress.get('scene'), fragment_index=progress.get('fragment_index'),
                elapsed=job.get('elapsed_seconds', max(0., time.time()-job.get('started_unix', time.time()))),
                reason=summary.get('primary_error') or summary.get('error') or job.get('error', '未知'))


def fetch(arm, round_index):
    command = '/usr/bin/python3.10 -I -B ' + ROOT + '/supervision_v1/supervise.py probe --arm ' + arm + ' --round ' + str(round_index)
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', command],
                                capture_output=True, text=True, encoding='utf-8', timeout=45)
        return json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('probe', 'watch'))
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--round', type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    if args.action == 'probe':
        print(json.dumps(probe(args.arm, args.round)))
        return 0
    phases = dict(load='加载固定模型', scene='原几何到单臂输出', fragment='源模型片段前向',
                  verification='核对封存输出一致性', seal='封存单臂费用', completed='完成')
    previous = None
    while True:
        state = fetch(args.arm, args.round)
        if state is None:
            print('[监督] SSH暂不可用，60秒后重试', flush=True)
            time.sleep(60)
            continue
        eta = '0秒' if state['done'] else '估算中'
        if not state['done'] and previous and state['index'] > previous['index']:
            rate = (state['elapsed']-previous['elapsed'])/(state['index']-previous['index'])
            eta = '约{:.1f}分钟'.format(max(0., rate*(3-state['index']))/60)
        resource = 'GPU7利用率/显存未取得'
        if state['gpu'] is not None:
            util, used, total, free = state['gpu']
            resource = 'GPU7 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(util, used/1024, total/1024, 100*used/total, free/1024)
        detail = (' | ' + state['scene']) if state['scene'] else ''
        if state['fragment_index'] is not None:
            detail += ' | 当前片段{}'.format(state['fragment_index'])
        reason = state['reason']
        if isinstance(reason, dict):
            reason = reason.get('message', reason.get('type', '未知'))
        label = '完成' if state['done'] else '异常：' + str(reason)[:140] if state['error'] else '运行中'
        print('[{}] 重复{} {} {} {}/3（{:.1f}%）{} | 已用{:.0f}秒 | 当前阶段剩余{} | {} | {}'.format(
            time.strftime('%H:%M:%S'), args.round, LABELS[args.arm], phases.get(state['phase'], state['phase']),
            state['index'], 100*state['index']/3, detail, state['elapsed'], eta, resource, label), flush=True)
        if state['done'] or state['error']:
            rc = 0 if state['done'] else 1
            print('[SUPV] FINAL rc=' + str(rc), flush=True)
            return rc
        if not state['alive']:
            time.sleep(10)
            again = fetch(args.arm, args.round)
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
