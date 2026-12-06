#!/usr/bin/env python3
"""Read-only terminal supervision of one fixed complete N13 support probe."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT='/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_relation_transport_20261107'
PYTHON='/usr/bin/python3.10'


def read(path):
    try: return json.loads(path.read_text())
    except (OSError,ValueError): return {}


def probe(attempt):
    root=Path(ROOT); name='support_attempt'+str(attempt); out=root/'runs'/name
    job=read(root/'jobs'/(name+'.json')); progress=read(out/'progress.json'); summary=read(out/'summary.json')
    done=job.get('status')=='completed' and job.get('returncode')==0 and summary.get('completed') is True
    error=job.get('status') in ('failed','budget_exhausted') or summary.get('status') in ('failed','timeout')
    phase=progress.get('phase',progress.get('stage','初始化')); index=progress.get('index',progress.get('completed_pairs',0)); total=progress.get('total',57080)
    if (out/'matching_seal.json').is_file(): phase='整房间留出分类'
    if (out/'prediction_seal.json').is_file(): phase='统一评分与封存'
    if done: phase,index,total='完成',1,1
    alive=False
    try:
        proc=Path('/proc')/str(int(job.get('pid',0))); cmd=(proc/'cmdline').read_bytes().split(b'\0')
        life=(proc/'stat').read_text().rsplit(')',1)[1].split()[0]
        alive=proc.stat().st_uid==os.getuid() and life not in ('Z','X') and (ROOT+'/code_support_v1/dispatch.py').encode() in cmd
    except (OSError,ValueError): pass
    gpu=None
    try:
        reply=subprocess.run(['nvidia-smi','-i','7','--query-gpu=utilization.gpu,memory.used,memory.total,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
        if reply.returncode==0: gpu=[float(x.strip()) for x in reply.stdout.strip().split(',')]
    except (OSError,ValueError,subprocess.SubprocessError): pass
    return dict(done=done,error=error,alive=alive,phase=phase,index=index,total=total,gpu=gpu,
        reason=summary.get('error',job.get('error','未知')),elapsed=job.get('elapsed_seconds',max(0,time.time()-job.get('started_unix',time.time()))))


def fetch(attempt):
    try:
        cmd=PYTHON+' -I -B '+ROOT+'/support_supervision_v1/supervise.py probe --attempt '+str(attempt)
        reply=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','a800',cmd],capture_output=True,text=True,encoding='utf-8',timeout=45)
        return json.loads(reply.stdout) if reply.returncode==0 else None
    except (OSError,ValueError,subprocess.SubprocessError): return None


def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=('probe','watch')); p.add_argument('--attempt',type=int,default=1); a=p.parse_args()
    if a.attempt<1: raise ValueError('Positive attempt required')
    if a.mode=='probe': print(json.dumps(probe(a.attempt))); return 0
    previous=None
    while True:
        state=fetch(a.attempt)
        if not state: print('[监督] SSH暂不可用，稍后重试',flush=True); time.sleep(10); continue
        now=time.monotonic(); index,total=state['index'],state['total']; eta='估算中'
        if previous and previous[0]==state['phase'] and index>previous[1] and total>index:
            eta='约{:.0f}秒'.format((now-previous[2])*(total-index)/(index-previous[1]))
        resource='GPU7利用率/显存未取得'
        if state['gpu'] is not None:
            util,used,capacity,free=state['gpu']; resource='GPU7 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(util,used/1024,capacity/1024,100*used/capacity,free/1024)
        phase={'matching':'跨点集结构软传输','bind_inputs':'核验固定输入','folds':'整房间留出分类','scoring':'统一评分'}.get(state['phase'],state['phase'])
        label='完成' if state['done'] else ('异常：'+str(state['reason'])[:160] if state['error'] else '运行中')
        print('[{}] N13 {} {}/{}（{:.1f}%） | 已用{:.0f}秒 | 当前阶段剩余{} | {} | {}'.format(time.strftime('%H:%M:%S'),phase,index,total,100*index/total if total else 0,state['elapsed'],eta,resource,label),flush=True)
        previous=(state['phase'],index,now)
        if state['done'] or state['error']:
            rc=0 if state['done'] else 1; print('[SUPV] FINAL rc='+str(rc),flush=True); return rc
        if not state['alive']:
            time.sleep(10); again=fetch(a.attempt)
            if again and again['done']: print('[SUPV] FINAL rc=0',flush=True); return 0
            if again and not again['alive']: print('[SUPV] FINAL driver未运行',flush=True); return 1
        time.sleep(60)


if __name__=='__main__': raise SystemExit(main())
