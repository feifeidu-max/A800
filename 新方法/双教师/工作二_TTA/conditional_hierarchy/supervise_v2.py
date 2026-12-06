#!/usr/bin/env python3
"""Read-only terminal supervision for one N12-A GPU7 engineering task."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_conditional_hierarchy_20261107'
PYTHON = '/usr/bin/python3.10'


def read(path):
    try: return json.loads(path.read_text())
    except (OSError, ValueError): return {}


def probe(attempt):
    name = 'smoke_v2_attempt'+str(attempt); root = Path(ROOT); out = root/'runs'/name
    job = read(root/'jobs'/(name+'.json')); summary = read(out/'summary.json')
    phase, index = '加载输入与独立环境', 0
    if (out/'split_seal.json').is_file(): phase, index = '加载公开模型并预测完整房间', 1
    if (out/'predictions.npz').is_file(): phase, index = '核查分批与逆序预测一致性', 2
    if (out/'output_seal.json').is_file(): phase, index = '封存工程输出', 3
    done = job.get('status') == 'completed' and job.get('returncode') == 0 and summary.get('engineering_passed') is True
    error = job.get('status') in ('failed','budget_exhausted') or summary.get('decision') == 'stop'
    alive = False
    try:
        proc = Path('/proc')/str(int(job.get('pid',0))); cmd = (proc/'cmdline').read_bytes().split(b'\0')
        life = (proc/'stat').read_text().rsplit(')',1)[1].split()[0]
        alive = proc.stat().st_uid == os.getuid() and life not in ('Z','X') and (ROOT+'/smoke_code_v2/dispatch.py').encode() in cmd
    except (OSError,ValueError): pass
    gpu = None
    try:
        value = subprocess.run(['nvidia-smi','-i','7','--query-gpu=utilization.gpu,memory.used,memory.total,memory.free',
            '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
        if value.returncode == 0: gpu = [float(x.strip()) for x in value.stdout.strip().split(',')]
    except (OSError,ValueError,subprocess.SubprocessError): pass
    return dict(done=done,error=error,alive=alive,gpu=gpu,index=3 if done else index,total=3,
        phase='完成' if done else phase,reason=summary.get('error',job.get('error','未知')),
        elapsed=job.get('elapsed_seconds',max(0,time.time()-job.get('started_unix',time.time()))))


def fetch(attempt):
    try:
        command = PYTHON+' -I -B '+ROOT+'/smoke_supervision_v2/supervise.py probe --attempt '+str(attempt)
        reply = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','a800',command],
            capture_output=True,text=True,encoding='utf-8',timeout=45)
        return json.loads(reply.stdout) if reply.returncode == 0 else None
    except (OSError,ValueError,subprocess.SubprocessError): return None


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('mode',choices=('probe','watch'))
    parser.add_argument('--attempt',type=int,default=1); args = parser.parse_args()
    if args.attempt < 1: raise ValueError('Positive attempt required')
    if args.mode == 'probe': print(json.dumps(probe(args.attempt))); return 0
    while True:
        state = fetch(args.attempt)
        if not state: print('[监督] SSH暂不可用，稍后重试',flush=True); time.sleep(10); continue
        resource = 'GPU7利用率/显存未取得'
        if state['gpu'] is not None:
            util,used,total,free = state['gpu']
            resource = 'GPU7 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(util,used/1024,total/1024,100*used/total,free/1024)
        label = '完成' if state['done'] else ('异常：'+str(state['reason'])[:160] if state['error'] else '运行中')
        print('[{}] N12 {} {}/3（{:.0f}%） | 已用{:.0f}秒 | 当前阶段剩余估算中 | {} | {}'.format(
            time.strftime('%H:%M:%S'),state['phase'],state['index'],100*state['index']/3,state['elapsed'],resource,label),flush=True)
        if state['done'] or state['error']:
            rc = 0 if state['done'] else 1; print('[SUPV] FINAL rc='+str(rc),flush=True); return rc
        if not state['alive']:
            time.sleep(10); again = fetch(args.attempt)
            if again and again['done']: print('[SUPV] FINAL rc=0',flush=True); return 0
            if again and not again['alive']: print('[SUPV] FINAL driver未运行',flush=True); return 1
        time.sleep(60)


if __name__ == '__main__': raise SystemExit(main())
