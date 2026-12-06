"""Observe an entire registered stage batch; do not submit or inspect individual results."""
import argparse
import datetime
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

REMOTE = r'''
import datetime,json,os,subprocess,sys
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
job=root/'jobs'/sys.argv[1]
assert job.parent==root/'jobs' and job.is_dir()
p=job/'state.json'
state=json.loads(p.read_text()) if p.is_file() else {'status':'initializing'}
now=datetime.datetime.now(datetime.timezone.utc)
r={'utc':now.isoformat(),'job':job.name,'state':state}
started=state.get('started_utc')
if started:
    r['elapsed_seconds']=max(0,(now-datetime.datetime.fromisoformat(started)).total_seconds())
child=state.get('child_pid')
if isinstance(child,int):
    p=Path('/proc')/str(child)
    r['child_exists']=p.is_dir()
    if p.is_dir():
        r['child_same_uid']=p.stat().st_uid==os.getuid()
        r['child_state']=[s for s in (p/'status').read_text().splitlines() if s.startswith(('Name:','State:'))]
current=state.get('current')
if current:
    for folder in sorted((root/'runs').glob(current+'_'+str(state.get('stage'))+'_*')):
        progress=folder/'progress.json'
        if progress.is_file():
            r['fragment']=json.loads(progress.read_text())
terminal=job/'done.json'
if terminal.is_file():
    r['terminal']=json.loads(terminal.read_text())
cp=subprocess.run(['nvidia-smi','-i','7','--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15)
if cp.returncode==0:
    fields=[v.strip() for v in cp.stdout.strip().split(',')]
    if len(fields)==6 and fields[0]=='7' and fields[1]=='GPU-dba07b47-cd1f-ee6a-5831-9da05744791f':
        r['gpu']={'physical_gpu':7,'utilization':int(fields[2]),'used_mib':int(fields[3]),'total_mib':int(fields[4]),'free_mib':int(fields[5])}
print(json.dumps(r,ensure_ascii=False))
'''

STAGES={'support':'支持库批次','select':'CPU选参批次','query':'双种子查询批次','evaluate':'独立评价批次','smoke':'前向预检批次'}


def duration(seconds):
    if seconds is None:
        return '估算中'
    minutes,seconds=divmod(max(0,int(seconds)),60)
    hours,minutes=divmod(minutes,60)
    return ('%d小时%02d分' % (hours,minutes)) if hours else ('%d分%02d秒' % (minutes,seconds))


def display(value):
    clock=value.get('utc',value.get('local_utc',''))[11:19]
    state=value.get('state',{})
    stage=STAGES.get(state.get('stage'),'批次')
    if value.get('connection_error'):
        return '[%s] 连接暂不可用，保留远端任务，重试 %d/10' % (clock,value['connection_failures'])
    complete,total=state.get('completed',0),state.get('total',0)
    fragment=value.get('fragment',{})
    n,d=fragment.get('complete',0),fragment.get('total',0)
    fraction=complete+(float(n)/d if d and complete<total else 0)
    elapsed=value.get('elapsed_seconds')
    eta=elapsed*(total-fraction)/fraction if elapsed is not None and fraction>=1 and total>fraction else None
    percent=100*complete/total if total else 0
    parts=['[%s] %s %d/%d（%.1f%%）' % (clock,stage,complete,total,percent)]
    if d:
        parts.append('当前片段 %d/%d' % (n,d))
    parts.append('已用 '+duration(elapsed))
    parts.append('本阶段剩余约 '+duration(eta) if eta is not None else '本阶段剩余估算中')
    gpu=value.get('gpu')
    if gpu:
        parts.append('GPU7 %d%%' % gpu['utilization'])
        parts.append('整卡显存 %.2f/%.2f GiB（%.1f%%），余 %.2f GiB' %
                     (gpu['used_mib']/1024,gpu['total_mib']/1024,
                      100*gpu['used_mib']/gpu['total_mib'],gpu['free_mib']/1024))
    else:
        parts.append('GPU7/显存未取得')
    terminal=value.get('terminal')
    if terminal:
        parts.append('本批完成' if terminal['status']=='complete' else '异常：'+str(terminal.get('error','见阶段日志')))
    elif value.get('child_exists') is False and state.get('status')=='running':
        parts.append('进程结束，等待阶段终态')
    else:
        parts.append('运行中')
    return ' | '.join(parts)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser()
    p.add_argument('--job',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--interval',type=int,default=60)
    a=p.parse_args()
    if not a.job.replace('_','').isalnum():
        raise ValueError('invalid registered job name')
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=False)
    failures=0
    with (out/'events.jsonl').open('x',encoding='utf-8') as events:
        while True:
            try:
                command='/usr/bin/python3 -I -B -c '+shlex.quote(REMOTE)+' '+shlex.quote(a.job)
                cp=subprocess.run(['ssh','-o','ConnectTimeout=20','a800',command],capture_output=True,timeout=50)
                if cp.returncode:
                    raise RuntimeError('ssh returncode %d' % cp.returncode)
                value=json.loads(cp.stdout)
                failures=0
            except (subprocess.TimeoutExpired,ValueError,RuntimeError) as exc:
                failures+=1
                value={'connection_error':str(exc),'connection_failures':failures}
            value['local_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
            events.write(json.dumps(value,ensure_ascii=False)+'\n')
            events.flush()
            print(display(value),flush=True)
            if value.get('terminal') or failures>=10:
                with (out/'terminal.json').open('x',encoding='utf-8') as stream:
                    json.dump(value,stream,ensure_ascii=False,indent=2)
                return 2 if failures>=10 else 0 if value['terminal']['status']=='complete' else 1
            time.sleep(a.interval)


if __name__=='__main__':
    raise SystemExit(main())
