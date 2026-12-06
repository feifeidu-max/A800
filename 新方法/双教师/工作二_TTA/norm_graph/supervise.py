#!/usr/bin/env python3
"""Read-only supervision for same-run normalization and graph experiments."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_norm_graph_20261107'


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def probe(mode, attempt):
    root, name = Path(ROOT), mode + '_attempt' + str(attempt)
    job = read(root / 'jobs' / (name + '.json'))
    out = root / 'runs' / name
    summary, progress = read(out / 'summary.json'), read(out / 'progress.json')
    if not progress:
        progress = read(out / 'norm_run/progress.json')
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
    total = progress.get('total', 1 if mode == 'smoke' else 12)
    return dict(done=done, error=error, alive=alive, gpu=gpu,
                index=total if done else progress.get('index', 0), total=total,
                phase=progress.get('phase', '初始化'), scene=progress.get('scene'), branch=progress.get('branch'),
                fragment_index=progress.get('fragment_index'), fragment_total=progress.get('fragment_total'),
                elapsed=job.get('elapsed_seconds', max(0, time.time() - job.get('started_unix', time.time()))),
                reason=summary.get('primary_error') or summary.get('error') or job.get('error', '未知'))


def fetch(mode, attempt):
    command = '/usr/bin/python3.10 -I -B ' + ROOT + '/supervision_v1/supervise.py probe --mode ' + mode + ' --attempt ' + str(attempt)
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', command],
                                capture_output=True, text=True, encoding='utf-8', timeout=45)
        return json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('probe', 'watch'))
    parser.add_argument('--mode', choices=('smoke', 'full'), required=True)
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.action == 'probe':
        print(json.dumps(probe(args.mode, args.attempt)))
        return 0
    previous = None
    while True:
        state = fetch(args.mode, args.attempt)
        if state is None:
            print('[监督] SSH暂不可用，稍后重试', flush=True)
            time.sleep(10)
            continue
        eta = '0秒' if state['done'] else '估算中'
        if not state['done'] and previous and state['index'] > previous['index']:
            rate = (state['elapsed'] - previous['elapsed']) / (state['index'] - previous['index'])
            eta = '约{:.1f}分钟'.format(max(0, rate * (state['total'] - state['index'])) / 60)
        resource = 'GPU7利用率/显存未取得'
        if state['gpu'] is not None:
            util, used, total, free = state['gpu']
            resource = 'GPU7 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(util, used/1024, total/1024, 100*used/total, free/1024)
        phase = {'load_source': '加载源模型', 'prepare': '准备原场景片段', 'source': '独立源预测',
                 'adapt': '归一化熵梯度累积', 'backward': '熵反向累积', 'update': '单步归一化更新',
                 'evaluate': '更新后场景预测', 'restore': '恢复源模型状态', 'scene_predictions': '场景预测封存',
                 'finished': '完成', 'completed': '完成', 'start': '初始化', 'scene': '场景初始化',
                 'graph_load': '载入固定空间图', 'graph_pool': '概率体素池化',
                 'graph_propagate': '固定空间图传播', 'graph_lift': '恢复原点概率',
                 'graph_save': '组合预测封存', 'graph_start': '固定图处理',
                 'graph_finished': '固定图完成', 'seal': '核验完整组合封存'}.get(state['phase'], state['phase'])
        detail = ''
        if state['branch']:
            detail += ' | ' + {'zero_update': '零更新对照', 'norm_entropy': '归一化适配',
                              'source_graph': '原模型加图', 'norm_graph': '归一化加图'}.get(state['branch'], state['branch'])
        if state['fragment_index'] is not None and state['fragment_total']:
            detail += ' | 片段{}/{}'.format(state['fragment_index'], state['fragment_total'])
        reason = state['reason'].get('message', state['reason'].get('type', '未知')) if isinstance(state['reason'], dict) else state['reason']
        label = '完成' if state['done'] else '异常：' + str(reason)[:140] if state['error'] else '运行中'
        print('[{}] {} {}/{}（{:.1f}%）{} | 已用{:.0f}秒 | 当前阶段剩余{} | {} | {}'.format(
            time.strftime('%H:%M:%S'), phase, state['index'], state['total'], 100*state['index']/state['total'] if state['total'] else 0,
            detail, state['elapsed'], eta, resource, label), flush=True)
        if state['done'] or state['error']:
            rc = 0 if state['done'] else 1
            print('[SUPV] FINAL rc=' + str(rc), flush=True)
            return rc
        if not state['alive']:
            time.sleep(10)
            again = fetch(args.mode, args.attempt)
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
