#!/usr/bin/env python3
"""Read-only GPU7 monitor for the manually launched N3 smoke."""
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


def probe(attempt):
    root = Path(ROOT)
    name = 'smoke' if attempt == 1 else 'smoke_attempt2'
    job = read(root / 'jobs' / (name + '.json'))
    run, progress = read(root / 'runs' / name / 'run.json'), read(root / 'runs' / name / 'progress.json')
    active = False
    try:
        proc = Path('/proc') / str(int(job.get('pid', 0)))
        cmd = (proc / 'cmdline').read_bytes().split(b'\0')
        state = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        active = proc.stat().st_uid == os.getuid() and (ROOT + '/code/dispatch_smoke.py').encode() in cmd and state not in ('Z', 'X')
    except (OSError, ValueError):
        pass
    gpu = None
    try:
        result = subprocess.run(['nvidia-smi', '-i', '7', '--query-gpu=utilization.gpu,memory.used,memory.total,memory.free',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=8, check=True)
        gpu = [float(x.strip()) for x in result.stdout.strip().split(',')]
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    done = job.get('status') == 'completed' and run.get('status') == 'completed'
    error = job.get('status') in ('failed', 'budget_exhausted') or (job.get('status') == 'completed' and not done)
    return dict(alive=active, done=done, error=error, phase=progress.get('phase', 'initializing'),
                index=progress.get('index', 0), total=progress.get('total', 0),
                elapsed=max(0, time.time()-job.get('started_unix', time.time())),
                gpu=gpu, reason=run.get('error', job.get('error', '')))


def fetch(attempt):
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15',
                                 '-o', 'ServerAliveCountMax=3', 'a800', PYTHON + ' -I -B ' + ROOT + '/code/supervise_smoke.py probe --attempt ' + str(attempt)],
                                capture_output=True, text=True, timeout=55)
        return json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('probe', 'watch'))
    p.add_argument('--attempt', type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    if args.mode == 'probe':
        print(json.dumps(probe(args.attempt)))
        return 0
    names = {'start_CPU': '初始化', 'verify_code_weight_geometry_CPU': '核对代码权重与几何',
             'import_verified_dependencies_and_official_package_CPU': '加载已核验依赖',
             'safe_checkpoint_and_strict_encoder_CPU': '构建冻结编码器',
             'official_transform_and_point_identity_CPU': '预处理与原点映射',
             'single_complete_scene_forward_GPU7': '完整场景特征提取',
             'save_lossless_features_and_recheck_SHA_CPU': '保存特征并复核身份',
             'finished_GPU7_smoke': '完成'}
    while True:
        state = fetch(args.attempt)
        if state is None:
            print('[监督] SSH暂不可用，稍后重试', flush=True)
            time.sleep(10)
            continue
        gpu = 'GPU7利用率/显存：未取得'
        if state['gpu'] is not None:
            util, used, total, free = state['gpu']
            gpu = 'GPU7 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(util, used/1024, total/1024, 100*used/total, free/1024)
        label = '完成' if state['done'] else ('异常：' + str(state['reason'])[:160] if state['error'] else '运行中')
        pct = '{:.1f}%'.format(100*state['index']/state['total']) if state['total'] else '估算中'
        print('[{}] N3冒烟 {} {}/{}（{}） | 已用{:.0f}秒 | 剩余估算中 | {} | {}'.format(time.strftime('%H:%M:%S'),
              names.get(state['phase'], state['phase']), state['index'], state['total'], pct, state['elapsed'], gpu, label), flush=True)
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
                return 0
            if again is not None and not again['alive']:
                print('[SUPV] FINAL driver未运行', flush=True)
                return 1
        time.sleep(60)


if __name__ == '__main__':
    raise SystemExit(main())
