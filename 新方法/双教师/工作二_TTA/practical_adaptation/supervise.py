#!/usr/bin/env python3
"""Read-only blocking progress for practical scene prediction, evaluation and caching."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_practical_adaptation_20261107'


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def probe(stage, attempt):
    root,name = Path(ROOT),stage+'_attempt'+str(attempt)
    job = read(root/'jobs'/(name+'.json'))
    out = root/'runs'/name
    summary = read(out/'summary.json') or read(out/'run.json')
    progress = read(out/'progress.json')
    done = job.get('status')=='completed' and job.get('returncode')==0 and summary.get('completed') is True
    error = job.get('status') in ('failed','budget_exhausted') or summary.get('status') in ('failed','timeout','budget_exhausted')
    alive = False
    try:
        proc = Path('/proc')/str(int(job.get('pid',0)))
        command = (proc/'cmdline').read_bytes().split(b'\0')
        life = (proc/'stat').read_text().rsplit(')',1)[1].split()[0]
        alive = proc.stat().st_uid==os.getuid() and life not in ('Z','X') and (ROOT+'/code_dispatch_v1/dispatch.py').encode() in command
    except (OSError,ValueError):
        pass
    gpu = None
    if stage != 'evaluate':
        try:
            result = subprocess.run(['nvidia-smi','-i','7','--query-gpu=utilization.gpu,memory.used,memory.total,memory.free',
                '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
            if result.returncode==0:
                gpu = [float(x.strip()) for x in result.stdout.strip().split(',')]
        except (OSError,ValueError,subprocess.SubprocessError):
            pass
    total = progress.get('total',12 if stage=='cache' else 7)
    return dict(done=done,error=error,alive=alive,gpu=gpu,index=total if done else progress.get('index',0),total=total,
        phase=progress.get('phase','初始化'),scene=progress.get('scene'),
        elapsed=job.get('elapsed_seconds',max(0,time.time()-job.get('started_unix',time.time()))),
        reason=summary.get('primary_error') or summary.get('error') or job.get('error','未知'))


def fetch(stage,attempt):
    command = '/usr/bin/python3.10 -I -B '+ROOT+'/supervision_v1/supervise.py probe --stage '+stage+' --attempt '+str(attempt)
    try:
        result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','a800',command],
            capture_output=True,text=True,encoding='utf-8',timeout=45)
        return json.loads(result.stdout) if result.returncode==0 else None
    except (OSError,ValueError,subprocess.SubprocessError):
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=('probe','watch'))
    p.add_argument('--stage',required=True,choices=('dev','evaluate','cache'))
    p.add_argument('--attempt',type=int,default=1)
    args = p.parse_args()
    if args.mode=='probe':
        print(json.dumps(probe(args.stage,args.attempt)))
        return 0
    previous = None
    while True:
        state = fetch(args.stage,args.attempt)
        if state is None:
            print('[监督] SSH暂不可用，稍后重试',flush=True)
            time.sleep(10)
            continue
        eta = '0秒' if state['done'] else '估算中'
        if not state['done'] and previous and state['phase']==previous['phase'] and state['index']>previous['index']:
            seconds = (state['elapsed']-previous['elapsed'])/(state['index']-previous['index'])
            eta = '约{:.0f}秒'.format(max(0,seconds*(state['total']-state['index'])))
        resource = 'CPU4，不使用GPU' if args.stage=='evaluate' else 'GPU7利用率/显存未取得'
        if state['gpu'] is not None:
            util,used,total,free = state['gpu']
            resource = 'GPU7 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(util,used/1024,total/1024,100*used/total,free/1024)
        phase = {'fit':'全支持轻量拟合','scene_predictions':'完整场景预测','extract':'验证场景源提取','complete':'完成',
            'source_cache':'验证场景源提取','evaluate':'封存后基类评价'}.get(state['phase'],state['phase'])
        label = '完成' if state['done'] else '异常：'+str(state['reason'])[:140] if state['error'] else '运行中'
        print('[{}] {} {}/{}（{:.1f}%） | 已用{:.0f}秒 | 当前阶段剩余{} | {} | {}'.format(
            time.strftime('%H:%M:%S'),phase,state['index'],state['total'],100*state['index']/state['total'] if state['total'] else 0,
            state['elapsed'],eta,resource,label),flush=True)
        if state['done'] or state['error']:
            rc = 0 if state['done'] else 1
            print('[SUPV] FINAL rc='+str(rc),flush=True)
            return rc
        if not state['alive']:
            time.sleep(10)
            again = fetch(args.stage,args.attempt)
            if again and again['done']:
                print('[SUPV] FINAL rc=0',flush=True)
                return 0
            if again and not again['alive']:
                print('[SUPV] FINAL driver未运行',flush=True)
                return 1
        previous = state
        time.sleep(60)


if __name__ == '__main__':
    raise SystemExit(main())
