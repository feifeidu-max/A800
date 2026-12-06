"""Account for all finished stage wall times; no dataset or GT access."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

ROOT=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')


def need(value,message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    a=p.parse_args()
    ledger=json.loads((ROOT/'plans_v1/source_ledger.json').read_text())
    per_key={key:{'support_seconds':None,'select_seconds':None,
                  'query_seconds':{},'evaluate_seconds':None} for key in sorted(ledger['entries'])}
    jobs=[]
    for job in sorted((ROOT/'jobs').iterdir()):
        path=job/'done.json'
        if not path.is_file():
            continue
        state=json.loads(path.read_text())
        if state.get('stage') not in ('support','select','query','evaluate'):
            continue
        need(state['status']=='complete','stage job failed or unfinished: '+job.name)
        jobs.append({'job':job.name,'stage':state['stage'],'started_utc':state['started_utc'],
                     'ended_utc':state['ended_utc'],'done_sha256':sha(path)})
        for result in state['results']:
            folder=Path(result['output'])
            seal=json.loads((folder/'seal.json').read_text())
            need(result['returncode']==0 and sha(folder/'seal.json')==result['output_sha256'],'job result identity')
            key,stage,seed=seal['key'],seal['stage'],seal['seed']
            need(key in per_key,'unknown key')
            value=result['seconds']
            need(isinstance(value,(int,float)) and value>=0,'invalid duration')
            if stage=='query':
                need(str(seed) not in per_key[key]['query_seconds'],'duplicate query stage')
                per_key[key]['query_seconds'][str(seed)]=value
            else:
                field=stage+'_seconds'
                need(per_key[key][field] is None,'duplicate stage '+key+'/'+stage)
                per_key[key][field]=value
    stage_seconds={name:0.0 for name in ('support','select','query','evaluate')}
    for key,row in per_key.items():
        need(all(row[name+'_seconds'] is not None for name in ('support','select','evaluate')),'missing stage cost: '+key)
        need(set(row['query_seconds'])=={'20261106','20261107'},'missing query RNG cost: '+key)
        for name in ('support','select','evaluate'):
            stage_seconds[name]+=row[name+'_seconds']
        stage_seconds['query']+=sum(row['query_seconds'].values())
        row['all_stage_subprocess_seconds']=sum(row[name+'_seconds'] for name in ('support','select','evaluate'))+sum(row['query_seconds'].values())
    started=min(datetime.datetime.fromisoformat(job['started_utc']) for job in jobs)
    ended=max(datetime.datetime.fromisoformat(job['ended_utc']) for job in jobs)
    query_job=next(job for job in jobs if job['job']=='query_all40_a1')
    support_job=next(job for job in jobs if job['job']=='support_all_a1')
    report={'schema_version':1,'status':'complete','jobs':jobs,'per_registration':per_key,
            'stage_subprocess_wall_seconds':stage_seconds,
            'all_stage_subprocess_wall_seconds':sum(stage_seconds.values()),
            'gpu_stage_subprocess_wall_hours':(stage_seconds['support']+stage_seconds['query'])/3600,
            'gpu_hours_are_allocated_single_gpu_stage_wall_time_not_kernel_time':True,
            'query_batch_wall_hours':(datetime.datetime.fromisoformat(query_job['ended_utc'])-datetime.datetime.fromisoformat(query_job['started_utc'])).total_seconds()/3600,
            'support_batch_wall_hours':(datetime.datetime.fromisoformat(support_job['ended_utc'])-datetime.datetime.fromisoformat(support_job['started_utc'])).total_seconds()/3600,
            'elapsed_from_support_start_to_evaluation_end_hours':(ended-started).total_seconds()/3600,
            'subprocess_durations_include_stage_setup_and_integrity_checks':True,
            'elapsed_duration_includes_controller_waits_and_CPU_overlap':True,
            'environment_recovery_smoke_and_failed_preflight_costs_excluded':True,
            'evaluate_cost_source':'registered stage launcher result.seconds; evaluator has no cost.json',
            'summary_registration_total_seconds_is_partial':True,
            'summary_partial_excludes_support_and_evaluate':True,'query_gt_read':False}
    out=Path(a.out)
    need(out.parent==ROOT/'reports' and not out.exists(),'fresh report required')
    with out.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ('jobs','per_registration')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
