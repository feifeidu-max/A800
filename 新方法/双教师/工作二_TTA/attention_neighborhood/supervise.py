#!/usr/bin/env python3
"""Read-only N8 stage supervisor; normal output is concise Chinese."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_attention_20261107'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}


def probe(stage, attempt):
    name = stage + '_attempt' + str(attempt)
    root = Path(ROOT)
    job = read(root / 'jobs' / (name + '.json'))
    out = root / 'runs' / name
    run, progress = read(out / 'run.json'), read(out / 'progress.json')
    alive = False
    try:
        process = Path('/proc') / str(int(job.get('pid', 0)))
        command = (process / 'cmdline').read_bytes().split(b'\0')
        state = (process / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        alive = (process.stat().st_uid == os.getuid()
                 and any(value.startswith((ROOT + '/code_v').encode())
                         and value.endswith(b'/dispatch.py') for value in command)
                 and state not in ('Z', 'X'))
    except (OSError, ValueError):
        pass
    gpu = None
    try:
        result = subprocess.run(['nvidia-smi', '-i', '7',
            '--query-gpu=utilization.gpu,memory.used,memory.total,memory.free',
            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=8, check=True)
        gpu = [float(value.strip()) for value in result.stdout.strip().split(',')]
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    done = job.get('status') == 'completed' and run.get('status') == 'completed'
    error = (job.get('status') in ('failed', 'budget_exhausted')
             or (job.get('status') == 'completed' and not done))
    total = progress.get('total', progress.get('scene_total', 0))
    index = progress.get('index', progress.get('scene_index', 0))
    elapsed = (job.get('elapsed_seconds', 0) if done or error
               else max(0, time.time() - job.get('started_unix', time.time())))
    return dict(alive=alive, done=done, error=error, gpu=gpu, elapsed=elapsed,
                phase=progress.get('phase', 'initializing'), index=index, total=total,
                fragment=progress.get('fragment_index'), fragments=progress.get('fragment_total'),
                scene=progress.get('scene'), reason=run.get('error', job.get('error', '')))


def fetch(stage, attempt):
    try:
        command = (PYTHON + ' -I -B ' + ROOT + '/supervision/supervise.py probe --stage '
                   + stage + ' --attempt ' + str(attempt))
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
            '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3', 'a800', command],
            capture_output=True, text=True, timeout=55)
        return json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('probe', 'watch'))
    parser.add_argument('--stage', choices=('smoke', 'dev'), required=True)
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('Positive attempt required')
    if args.mode == 'probe':
        print(json.dumps(probe(args.stage, args.attempt)))
        return 0
    previous = None
    phase_names = {'initializing': '初始化', 'start': '初始化', 'load_model': '加载冻结源模型',
                   'source_forward': '源模型前向', 'prepare_scene': '准备场景',
                   'source_and_shared_QKV': '共享前向与邻域分支',
                   'verify_frozen_source_and_geometry': '核验冻结输入',
                   'begin_complete_scene': '开始完整场景',
                   'scene_predictions_committed': '场景预测已封存',
                   'evaluate_sealed_base_train_labels': '封存后评价基类',
                   'replay': '原路径重演', 'build_neighbors': '几何构图',
                   'global_geometry': '全局几何分支', 'window_geometry': '窗内几何对照',
                   'shuffled_geometry': '置乱几何对照', 'scene_committed': '场景保存',
                   'evaluate': '封存后评价', 'finished': '完成', 'completed': '完成'}
    while True:
        state = fetch(args.stage, args.attempt)
        if state is None:
            print('[监督] SSH暂不可用，稍后重试', flush=True)
            time.sleep(10)
            continue
        now, index, total = time.monotonic(), state['index'], state['total']
        eta = '估算中'
        if previous and previous[0] == state['phase'] and index > previous[1] and total > index:
            eta = '约{:.0f}秒'.format((now - previous[2]) * (total - index) / (index - previous[1]))
        resource = 'GPU7利用率/显存：未取得'
        if state['gpu'] is not None:
            util, used, capacity, free = state['gpu']
            resource = 'GPU7 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(
                util, used / 1024, capacity / 1024, 100 * used / capacity, free / 1024)
        status = '完成' if state['done'] else ('异常：' + str(state['reason'])[:160] if state['error'] else '运行中')
        percent = '{:.1f}%'.format(index * 100 / total) if total else '估算中'
        fragment = ''
        if state.get('fragments'):
            displayed_fragment = state.get('fragment', 0)
            if state['phase'] == 'source_and_shared_QKV':
                displayed_fragment += 1
            fragment = ' 片段{}/{}'.format(displayed_fragment, state['fragments'])
        print('[{}] N8 {} {}/{}（{}） {}{} | 已用{:.0f}秒 | 当前阶段剩余{} | {} | {}'.format(
            time.strftime('%H:%M:%S'), phase_names.get(state['phase'], state['phase']), index, total,
            percent, state.get('scene') or '', fragment, state['elapsed'], eta, resource, status), flush=True)
        previous = (state['phase'], index, now)
        if state['done']:
            print('[SUPV] FINAL rc=0', flush=True)
            return 0
        if state['error']:
            print('[SUPV] FINAL rc=1', flush=True)
            return 1
        if not state['alive']:
            time.sleep(10)
            again = fetch(args.stage, args.attempt)
            if again is not None and again['done']:
                print('[SUPV] FINAL rc=0', flush=True)
                return 0
            if again is not None and not again['alive']:
                print('[SUPV] FINAL driver未运行', flush=True)
                return 1
        time.sleep(60)


if __name__ == '__main__':
    raise SystemExit(main())
