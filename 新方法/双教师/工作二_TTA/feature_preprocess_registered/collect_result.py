#!/usr/bin/env python3
"""Collect a terminal registered stage without launching, fitting or reading targets."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_registered_20261108'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regis',type=int,choices=(2,3,4,5),required=True)
    parser.add_argument('--stage',choices=('select','smoke','full','evaluate'),required=True)
    parser.add_argument('--seed',type=int,choices=(20261106,20261107))
    parser.add_argument('--attempt',type=int,default=1)
    parser.add_argument('--capture-json',type=Path,required=True)
    args=parser.parse_args()
    if args.attempt<1 or args.capture_json.exists():
        raise ValueError('positive attempt and fresh capture required')
    if args.stage in ('smoke','full'):
        if args.seed is None or (args.stage=='smoke' and args.seed!=20261106):
            raise ValueError('prediction seed required')
        name='regis{}_{}_seed{}_attempt{}'.format(args.regis,args.stage,args.seed,args.attempt)
    else:
        if args.seed is not None:
            raise ValueError('CPU stage does not use seed')
        name='regis{}_{}_attempt{}'.format(args.regis,args.stage,args.attempt)
    filename='selection_seal.json' if args.stage=='select' else 'evaluation_seal.json' if args.stage=='evaluate' else 'prediction_seal.json'
    code='''import hashlib,json
from pathlib import Path
root=Path(ROOT_VALUE)
name=NAME_VALUE
out=root/'runs'/name
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
job,summary=read(root/'jobs'/(name+'.json')),read(out/'summary.json')
assert job['status']=='completed' and job['returncode']==0
assert summary['status']=='completed' and summary['completed'] is True and summary['engineering_passed'] is True
filename=FILENAME_VALUE
seal=read(out/filename)
value=sha(out/filename)
key=filename.replace('.json','_sha256')
assert summary[key]==job[key]==value
assert seal['status']=='sealed' and seal['regis']==REGIS_VALUE
result=dict(run_name=name,regis=REGIS_VALUE,stage=STAGE_VALUE,seal_sha256=value,sealed_members=len(seal['files']),summary=summary,job_elapsed_seconds=job.get('elapsed_seconds'))
if STAGE_VALUE=='select':
    selected=read(out/'selection.json')
    result.update(winner=selected['winner'],selected_nll=selected['selected_nll'],baseline_nll=selected['baseline_nll'],variants={k:{x:v[x] for x in ('alpha','lambda_rel','temperature','selected_nll')} for k,v in selected['variants'].items()})
if STAGE_VALUE=='evaluate':
    evaluation=read(out/'evaluation.json')
    result['mean_metrics']=evaluation['mean_metrics']
    result['mean_delta_pp_vs_source']=evaluation['mean_delta_pp_vs_source']
    result['mean_delta_pp_vs_raw']=evaluation['mean_delta_pp_vs_raw']
assert sha(out/filename)==value
print(json.dumps(result,ensure_ascii=False))
'''.replace('ROOT_VALUE',repr(ROOT)).replace('FILENAME_VALUE',repr(filename)).replace('NAME_VALUE',repr(name)).replace('REGIS_VALUE',repr(args.regis)).replace('STAGE_VALUE',repr(args.stage))
    result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','a800','/usr/bin/python3.10 -I -B -'],
                          input=code,text=True,encoding='utf-8',capture_output=True,timeout=45)
    args.capture_json.parent.mkdir(parents=True,exist_ok=True)
    with args.capture_json.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr),stream,ensure_ascii=False,indent=2)
        stream.write('\n')
    print(result.stdout,end='')
    if result.stderr:
        print(result.stderr,end='')
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__=='__main__':
    main()
