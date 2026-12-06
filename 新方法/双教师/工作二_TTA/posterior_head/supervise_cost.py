#!/usr/bin/env python3
"""Independent read-only CPU-cost supervision; does not read held predictions."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_posterior_head_20261107'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'


def read(path):
    try: return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError): return {}


def probe(attempt):
    name = 'cost_attempt'+str(attempt); root = Path(ROOT)
    job = read(root/'jobs'/(name+'.json')); out = root/'runs'/name
    summary = read(out/'summary.json'); phase = '核验与加载完整支持缓存'
    if (out/'split_seal.json').is_file(): phase = '固定单折MAP与联合曲率求解'
    if (out/'coefficients.npz').is_file(): phase = '同MAP与两种后验预测'
    if (out/'prediction_seal.json').is_file(): phase = '核对输入并提交终态'
    complete = job.get('status') == 'completed' and job.get('returncode') == 0
    done = complete and summary.get('completed') is True and summary.get('decision') == 'cost_completed'
    error = (job.get('status') in ('failed', 'budget_exhausted') or summary.get('completed') is False
             or (complete and not done))
    alive = False
    try:
        process = Path('/proc')/str(int(job.get('pid', 0)))
        command = (process/'cmdline').read_bytes().split(b'\0')
        state = (process/'stat').read_text().rsplit(')', 1)[1].split()[0]
        alive = (process.stat().st_uid == os.getuid() and state not in ('Z', 'X')
                 and (ROOT+'/code_cost_v1/dispatch_cost.py').encode() in command)
    except (OSError, ValueError): pass
    return dict(done=done, error=error, alive=alive, phase='完成' if done else phase,
        elapsed=job.get('elapsed_seconds', max(0, time.time()-job.get('started_unix', time.time()))),
        reason=summary.get('error', job.get('error', '终态不一致')),
        cpu_threads=4, gpu_used=False)


def fetch(attempt):
    try:
        command = PYTHON+' -I -B '+ROOT+'/cost_supervision_v1/supervise_cost.py probe --attempt '+str(attempt)
        reply = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
            '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3', 'a800', command],
            capture_output=True, text=True, encoding='utf-8', timeout=55)
        return json.loads(reply.stdout) if reply.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError): return None


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('mode', choices=('probe', 'watch'))
    parser.add_argument('--attempt', type=int, default=1); args = parser.parse_args()
    if args.attempt < 1: raise ValueError('Positive attempt required')
    if args.mode == 'probe': print(json.dumps(probe(args.attempt), ensure_ascii=False)); return 0
    while True:
        state = fetch(args.attempt)
        if state is None:
            print('[监督] SSH暂不可用，稍后重试', flush=True); time.sleep(10); continue
        label = '完成' if state['done'] else ('异常：'+str(state['reason'])[:160] if state['error'] else '运行中')
        print('[{}] N11 {} {}/1（{}） | 已用{:.0f}秒 | 当前阶段剩余估算中 | CPU4线程 | GPU不使用，显存不适用 | {}'.format(
            time.strftime('%H:%M:%S'), state['phase'], int(state['done']), '100%' if state['done'] else '未完成', state['elapsed'], label), flush=True)
        if state['done'] or state['error']:
            code = 0 if state['done'] else 1; print('[SUPV] FINAL rc='+str(code), flush=True); return code
        if not state['alive']:
            time.sleep(10); again = fetch(args.attempt)
            if again and again['done']: print('[SUPV] FINAL rc=0', flush=True); return 0
            if again and not again['alive']: print('[SUPV] FINAL driver未运行', flush=True); return 1
        time.sleep(60)


if __name__ == '__main__': raise SystemExit(main())
