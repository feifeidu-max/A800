#!/usr/bin/env python3
"""Read-only supervision of fixed N14 transport engineering."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT='/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_pic_context_20261107'
PYTHON='/usr/bin/python3.10'


def read(path):
    try: return json.loads(path.read_text())
    except (OSError,ValueError): return {}


def probe(attempt):
    name='smoke_attempt'+str(attempt); root=Path(ROOT); job=read(root/'jobs'/(name+'.json'))
    out=root/'runs'/name; summary=read(out/'summary.json'); progress=read(out/'progress.json')
    phase=progress.get('phase','初始化'); index=progress.get('index',0); total=progress.get('total',2)
    done=job.get('status')=='completed' and job.get('returncode')==0 and summary.get('engineering_passed') is True
    error=job.get('status') in ('failed','budget_exhausted') or summary.get('status') in ('failed','timeout') or summary.get('decision')=='stop'; alive=False
    try:
        proc=Path('/proc')/str(int(job.get('pid',0))); cmd=(proc/'cmdline').read_bytes().split(b'\0')
        life=(proc/'stat').read_text().rsplit(')',1)[1].split()[0]
        alive=proc.stat().st_uid==os.getuid() and life not in ('Z','X') and (ROOT+'/code_v1/dispatch.py').encode() in cmd
    except (OSError,ValueError): pass
    gpu=None
    try:
        reply=subprocess.run(['nvidia-smi','-i','7','--query-gpu=utilization.gpu,memory.used,memory.total,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
        if reply.returncode==0: gpu=[float(x.strip()) for x in reply.stdout.strip().split(',')]
    except (OSError,ValueError,subprocess.SubprocessError): pass
    return dict(done=done,error=error,alive=alive,phase=phase,gpu=gpu,index=total if done else index,total=total,
        elapsed=job.get('elapsed_seconds',max(0,time.time()-job.get('started_unix',time.time()))),reason=summary.get('error',summary.get('primary_error',{}).get('message',job.get('error','未知'))))


def fetch(attempt):
    try:
        command=PYTHON+' -I -B '+ROOT+'/supervision/supervise.py probe --attempt '+str(attempt)
        reply=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','a800',command],capture_output=True,text=True,encoding='utf-8',timeout=45)
        return json.loads(reply.stdout) if reply.returncode==0 else None
    except (OSError,ValueError,subprocess.SubprocessError): return None


def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=('probe','watch')); p.add_argument('--attempt',type=int,default=1); a=p.parse_args()
    if a.attempt<1: raise ValueError('Positive attempt required')
    if a.mode=='probe': print(json.dumps(probe(a.attempt))); return 0
    while True:
        state=fetch(a.attempt)
        if not state: print('[监督] SSH暂不可用，稍后重试',flush=True); time.sleep(10); continue
        resource='GPU7利用率/显存未取得'
        if state['gpu'] is not None:
            util,used,total,free=state['gpu']; resource='GPU7 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(util,used/1024,total/1024,100*used/total,free/1024)
        phase={'identity_before_support_labels':'核对合法提示','forward':'支持条件颜色重建','complete':'完成'}.get(state['phase'],state['phase'])
        label='完成' if state['done'] else ('异常：'+str(state['reason'])[:160] if state['error'] else '运行中')
        print('[{}] N14 {} {}/{}（{:.0f}%） | 已用{:.0f}秒 | 当前阶段剩余估算中 | {} | {}'.format(time.strftime('%H:%M:%S'),phase,state['index'],state['total'],100*state['index']/state['total'] if state['total'] else 0,state['elapsed'],resource,label),flush=True)
        if state['done'] or state['error']:
            rc=0 if state['done'] else 1; print('[SUPV] FINAL rc='+str(rc),flush=True); return rc
        if not state['alive']:
            time.sleep(10); again=fetch(a.attempt)
            if again and again['done']: print('[SUPV] FINAL rc=0',flush=True); return 0
            if again and not again['alive']: print('[SUPV] FINAL driver未运行',flush=True); return 1
        time.sleep(60)


if __name__=='__main__': raise SystemExit(main())
