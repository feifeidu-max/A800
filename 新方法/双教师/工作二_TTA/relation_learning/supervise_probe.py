#!/usr/bin/env python3
"""Read-only GPU7 progress supervisor for one manually launched N4 probe."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_relation_20261107'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def probe():
    root = Path(ROOT)
    job = read(root/'jobs/probe.json')
    run, p = read(root/'runs/probe/run.json'), read(root/'runs/probe/progress.json')
    alive = False
    try:
        proc = Path('/proc')/str(int(job.get('pid', 0)))
        cmd = (proc/'cmdline').read_bytes().split(b'\0')
        state = (proc/'stat').read_text().rsplit(')', 1)[1].split()[0]
        alive = proc.stat().st_uid == os.getuid() and (ROOT+'/code/dispatch_probe.py').encode() in cmd and state not in ('Z','X')
    except (OSError, ValueError):
        pass
    gpu = None
    try:
        output = subprocess.run(['nvidia-smi','-i','7','--query-gpu=utilization.gpu,memory.used,memory.total,memory.free',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=8, check=True).stdout
        gpu = [float(v.strip()) for v in output.strip().split(',')]
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    done = job.get('status') == 'completed' and run.get('status') == 'completed'
    error = job.get('status') in ('failed','budget_exhausted') or (job.get('status') == 'completed' and not done)
    return dict(alive=alive, done=done, error=error, phase=p.get('phase','initializing'), index=p.get('index',0), total=p.get('total',0),
                seed=p.get('seed'), branch=p.get('branch'), step=p.get('step'), steps=p.get('steps'),
                queryroom_index=p.get('queryroom_index'), queryroom_total=p.get('queryroom_total'),
                elapsed=max(0,time.time()-job.get('started_unix',time.time())), gpu=gpu,
                reason=run.get('error',job.get('error','')))


def fetch():
    try:
        r = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=15',
                            '-o','ServerAliveCountMax=3','a800',PYTHON+' -I -B '+ROOT+'/code/supervise_probe.py probe'],
                           capture_output=True,text=True,timeout=55)
        return json.loads(r.stdout) if r.returncode == 0 else None
    except (OSError,ValueError,subprocess.SubprocessError):
        return None


def main():
    p = argparse.ArgumentParser(); p.add_argument('mode',choices=('probe','watch')); args=p.parse_args()
    if args.mode=='probe':
        print(json.dumps(probe())); return 0
    previous=None
    while True:
        state=fetch()
        if state is None:
            print('[监督] SSH暂不可用，稍后重试',flush=True); time.sleep(10); continue
        now,index,total=time.monotonic(),state['index'],state['total']; eta='估算中'
        if previous and previous[0]==state['phase'] and index>previous[1] and total>index:
            eta='约{:.0f}秒'.format((now-previous[2])*(total-index)/(index-previous[1]))
        resource='GPU7利用率/显存：未取得'
        if state['gpu'] is not None:
            util,used,cap,free=state['gpu']
            resource='GPU7 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(util,used/1024,cap/1024,100*used/cap,free/1024)
        label='完成' if state['done'] else ('异常：'+str(state['reason'])[:160] if state['error'] else '运行中')
        phase='关系训练' if total==3600 else '跨房间关系推断/验收'
        pct='{:.1f}%'.format(index*100/total) if total else '估算中'
        detail=''
        if state.get('branch'):
            detail=' seed={} {}'.format(state.get('seed'),state['branch'])
        if state.get('step') is not None:
            detail+=' {}/{}步'.format(state['step'],state.get('steps',600))
        print('[{}] N4 {} {}/{}（{}）{} | 已用{:.0f}秒 | 当前阶段剩余{} | {} | {}'.format(
              time.strftime('%H:%M:%S'),phase,index,total,pct,detail,state['elapsed'],eta,resource,label),flush=True)
        previous=(state['phase'],index,now)
        if state['done']:
            print('[SUPV] FINAL rc=0',flush=True); return 0
        if state['error']:
            print('[SUPV] FINAL rc=1',flush=True); return 1
        if not state['alive']:
            time.sleep(10); again=fetch()
            if again is not None and again['done']: return 0
            if again is not None and not again['alive']:
                print('[SUPV] FINAL driver未运行',flush=True); return 1
        time.sleep(60)


if __name__=='__main__':
    raise SystemExit(main())
