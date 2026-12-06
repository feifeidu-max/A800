#!/usr/bin/env python3
"""Read-only blocking monitor for N3-B1 cached independent features."""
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
    job = read(root / 'jobs/cache.json')
    run, progress = read(root / 'runs/features/run.json'), read(root / 'runs/features/progress.json')
    alive = False
    try:
        proc = Path('/proc') / str(int(job.get('pid', 0)))
        cmd = (proc / 'cmdline').read_bytes().split(b'\0')
        state = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        alive = proc.stat().st_uid == os.getuid() and (ROOT + '/code/dispatch_cache.py').encode() in cmd and state not in ('Z', 'X')
    except (OSError, ValueError):
        pass
    gpu = None
    try:
        response = subprocess.run(['nvidia-smi', '-i', '7', '--query-gpu=utilization.gpu,memory.used,memory.total,memory.free',
                                   '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=8, check=True)
        gpu = [float(v.strip()) for v in response.stdout.strip().split(',')]
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    done = job.get('status') == 'completed' and run.get('status') == 'completed'
    error = job.get('status') in ('failed', 'budget_exhausted') or (job.get('status') == 'completed' and not done)
    return dict(alive=alive, done=done, error=error, phase=progress.get('phase', 'initializing'),
                index=progress.get('geometry_index', progress.get('index', 0)) if progress.get('phase') == 'freeze_all_geometry_SHA_before_array_reads_CPU' else progress.get('index', 0),
                total=progress.get('geometry_total', progress.get('total', 0)) if progress.get('phase') == 'freeze_all_geometry_SHA_before_array_reads_CPU' else progress.get('total', 0), scene=progress.get('scene'),
                elapsed=max(0, time.time()-job.get('started_unix', time.time())), gpu=gpu,
                reason=run.get('error', job.get('error', '')))


def fetch():
    try:
        response = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15',
                                   '-o', 'ServerAliveCountMax=3', 'a800', PYTHON+' -I -B '+ROOT+'/code/supervise_cache.py probe'],
                                  capture_output=True, text=True, timeout=55)
        return json.loads(response.stdout) if response.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def duration(seconds):
    return '{}分{:02d}秒'.format(int(seconds)//60, int(seconds)%60)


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
        index, total, now = state['index'], state['total'], time.monotonic()
        eta = '估算中'
        if previous and state['phase'] == previous[0] and index > previous[1] and total > index:
            eta = '约' + duration((now-previous[2])*(total-index)/(index-previous[1]))
        gpu = 'GPU7利用率/显存：未取得'
        if state['gpu'] is not None:
            util, used, capacity, free = state['gpu']
            gpu = 'GPU7 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(util, used/1024, capacity/1024, 100*used/capacity, free/1024)
        status = '完成' if state['done'] else ('异常：'+str(state['reason'])[:160] if state['error'] else '运行中')
        pct = '{:.1f}%'.format(100*index/total) if total else '估算中'
        label = {'extract_full_scene_GPU7': '独立特征提取', 'freeze_all_geometry_SHA_before_array_reads_CPU': '冻结几何输入',
                 'validate_fixed_roots_CPU': '核对固定资源', 'load_one_frozen_encoder_GPU7': '加载冻结编码器',
                 'assemble_support_and_verify_frozen_model_CPU': '装配支持特征并核验模型',
                 'final_all_input_SHA_verification_CPU': '复核全部输入', 'finished_cache': '特征缓存完成'}.get(state['phase'], '初始化')
        print('[{}] N3 {} {}/{}（{}）{} | 已用{} | 当前阶段剩余{} | {} | {}'.format(time.strftime('%H:%M:%S'),
              label, index, total, pct, ' '+str(state['scene']) if state.get('scene') else '', duration(state['elapsed']), eta, gpu, status), flush=True)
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
