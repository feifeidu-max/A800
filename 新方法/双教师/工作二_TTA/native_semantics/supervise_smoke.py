#!/usr/bin/env python3
"""Read-only Chinese supervisor for one fixed N7-A native semantic smoke."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_native_semantics_20261107'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def probe(attempt):
    name = 'smoke_attempt' + str(attempt)
    root = Path(ROOT)
    job = read(root / 'jobs' / (name + '.json'))
    run = read(root / 'runs' / name / 'run.json')
    progress = read(root / 'runs' / name / 'progress.json')
    alive = False
    try:
        process = Path('/proc') / str(int(job.get('pid', 0)))
        cmd = (process / 'cmdline').read_bytes().split(b'\0')
        state = (process / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        alive = (process.stat().st_uid == os.getuid()
                 and (ROOT + '/code/dispatch_smoke.py').encode() in cmd and state not in ('Z', 'X'))
    except (OSError, ValueError):
        pass
    gpu = None
    try:
        output = subprocess.run(['nvidia-smi', '-i', '7',
            '--query-gpu=utilization.gpu,memory.used,memory.total,memory.free', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=8, check=True).stdout
        gpu = [float(value.strip()) for value in output.strip().split(',')]
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    done = job.get('status') == 'completed' and run.get('status') == 'completed'
    error = job.get('status') in ('failed', 'budget_exhausted') or (job.get('status') == 'completed' and not done)
    return dict(alive=alive, done=done, error=error, phase=progress.get('phase', 'initializing'),
                index=progress.get('index', 0), total=progress.get('total', 0), gpu=gpu,
                elapsed=(job.get('elapsed_seconds', 0) if done or error
                         else max(0, time.time() - job.get('started_unix', time.time()))),
                reason=run.get('error', job.get('error', '')))


def fetch(attempt):
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
            '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3', 'a800',
            PYTHON + ' -I -B ' + ROOT + '/code/supervise_smoke.py probe --attempt ' + str(attempt)],
            capture_output=True, text=True, timeout=55)
        return json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('probe', 'watch'))
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.mode == 'probe':
        print(json.dumps(probe(args.attempt)))
        return 0
    previous = None
    phase_names = {
        'start_CPU': '初始化', 'initializing': '初始化',
        'verify_private_runtime_and_fixed_inputs_CPU': '核对模型与输入',
        'synthetic_voxel_mapping_and_GPU_mean_gate': '体素均值与映射验证',
        'restricted_fixed_legacy_CPU_load': '载入固定三维权重',
        'official_CLIP_B16_text_only_GPU7': '编码57类文本',
        'one_full_scene_native_forward_GPU7': '完整点云推理',
        'verify_inputs_and_seal_all_outputs_CPU': '核验并封存产物',
        'finished_N7_A': '完成',
    }
    while True:
        state = fetch(args.attempt)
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
        status = '完成' if state['done'] else ('异常：' + str(state['reason'])[:180] if state['error'] else '运行中')
        percent = '{:.1f}%'.format(index * 100 / total) if total else '估算中'
        print('[{}] N7无真值冒烟 {} {}/{}（{}） | 已用{:.0f}秒 | 当前阶段剩余{} | {} | {}'.format(
            time.strftime('%H:%M:%S'), phase_names.get(state['phase'], state['phase']),
            index, total, percent, state['elapsed'], eta, resource, status), flush=True)
        previous = (state['phase'], index, now)
        if state['done']:
            print('[SUPV] FINAL rc=0', flush=True)
            return 0
        if state['error']:
            print('[SUPV] FINAL rc=1', flush=True)
            return 1
        if not state['alive']:
            time.sleep(10)
            again = fetch(args.attempt)
            if again is not None and again['done']:
                print('[SUPV] FINAL rc=0', flush=True)
                return 0
            if again is not None and not again['alive']:
                print('[SUPV] FINAL driver未运行', flush=True)
                return 1
        time.sleep(60)


if __name__ == '__main__':
    raise SystemExit(main())
