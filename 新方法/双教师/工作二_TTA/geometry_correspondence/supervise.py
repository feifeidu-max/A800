#!/usr/bin/env python3
"""Read-only CPU N9 stage terminal supervisor."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_geometry_20261107'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'


def read(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def probe(stage, attempt):
    name = stage + '_attempt' + str(attempt)
    root = Path(ROOT)
    job = read(root / 'jobs' / (name + '.json'))
    out = root / 'runs' / name
    progress = read(out / 'progress.json')
    run, summary = read(out / 'run.json'), read(out / 'summary.json')
    alive = False
    try:
        process = Path('/proc') / str(int(job.get('pid', 0)))
        command = (process / 'cmdline').read_bytes().split(b'\0')
        state = (process / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        alive = (process.stat().st_uid == os.getuid()
                 and (ROOT + '/code_v1/launch.py').encode() in command and state not in ('Z', 'X'))
    except (OSError, ValueError):
        pass
    done = (job.get('status') == 'completed' and
            any(value.get('status') == 'completed' for value in (run, summary)))
    error = (job.get('status') in ('failed', 'budget_exhausted')
             or (job.get('status') == 'completed' and not done))
    total = progress.get('total', progress.get('scene_total', progress.get('total_scenes', 0)))
    index = progress.get('index', progress.get('done', progress.get('scene_index', progress.get('completed_scenes', 0))))
    if not isinstance(index, (int, float)):
        index = 0
    elapsed = (job.get('elapsed_seconds', 0) if done or error
               else max(0, time.time() - job.get('started_unix', time.time())))
    return dict(alive=alive, done=done, error=error, elapsed=elapsed,
                phase=progress.get('phase', 'initializing'), index=index, total=total,
                scene=progress.get('scene'), reason=summary.get('error', run.get('error', job.get('error', ''))))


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
    parser.add_argument('--stage', choices=('context', 'probe'), required=True)
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('Positive attempt required')
    if args.mode == 'probe':
        print(json.dumps(probe(args.stage, args.attempt)))
        return 0
    previous = None
    names = {'initializing': '初始化', 'start': '初始化', 'freeze_inputs': '冻结输入',
             'extract': '提取无标签上下文', 'extract_context': '提取无标签上下文',
             'scene_committed': '上下文场景保存', 'matching': '刚体对应检验',
             'predict': '固定支持推理', 'evaluate': '封存后评价', 'finished': '完成',
             'completed': '完成', 'context_scene': '提取无标签上下文', 'support_pairs': '刚体对应检验',
             'pairs': '刚体对应检验', 'room_completed': '留出房间完成', 'infer': '支持推理初始化'}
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
        label = '完成' if state['done'] else ('异常：' + str(state['reason'])[:160] if state['error'] else '运行中')
        percent = '{:.1f}%'.format(index * 100 / total) if total else '估算中'
        print('[{}] N9 {} {}/{}（{}） {} | 已用{:.0f}秒 | 当前阶段剩余{} | CPU4线程 | GPU不使用，显存不适用 | {}'.format(
            time.strftime('%H:%M:%S'), names.get(state['phase'], state['phase']), index, total,
            percent, state.get('scene') or '', state['elapsed'], eta, label), flush=True)
        previous = (state['phase'], index, now)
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
        time.sleep(60)


if __name__ == '__main__':
    raise SystemExit(main())
