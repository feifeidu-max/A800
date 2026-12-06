#!/usr/bin/env python3
"""Read a finished manually dispatched stage without fitting or evaluating."""
import argparse
import json
import subprocess

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_support_hm_selection_20261109'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--stage', choices=('select','smoke','dev12','dev24','evaluate12','evaluate24'), required=True)
parser.add_argument('--attempt', type=int, default=1)
args = parser.parse_args()
if args.attempt < 1:
    raise ValueError('positive attempt required')
code = '''import hashlib,json
from pathlib import Path
root=Path(ROOT_VALUE)
stage=STAGE_VALUE
name=stage+'_attempt'+str(ATTEMPT_VALUE)
out=root/'runs'/name
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
summary=read(out/'summary.json')
job=read(root/'jobs'/(name+'.json'))
assert job['status']=='completed' and job['returncode']==0
assert summary['completed'] is True and summary['engineering_passed'] is True
filename='selection_seal.json' if stage=='select' else 'evaluation_seal.json' if stage.startswith('evaluate') else 'prediction_seal.json'
seal_path=out/filename
expected=hashlib.sha256(seal_path.read_bytes()).hexdigest()
key=filename.replace('.json','_sha256')
assert summary[key]==job[key]==expected
seal=read(seal_path)
result=dict(stage=stage,seal_sha256=expected,sealed_members=len(seal['files']),summary=summary,job_elapsed_seconds=job.get('elapsed_seconds'))
if stage=='select':
    value=read(out/'selection.json')
    for field in ('winner','source_metrics','selected_metrics','improvement_hm','raw_tuple','nll_winner','model_reused','duplicate_of','fit_count','temperature_fit_count','oof_fit_count','final_fit_count'):
        result[field]=value[field]
if stage.startswith('evaluate'):
    value=read(out/'evaluation.json')
    result['aggregate']={b:dict(metrics={k:item['metrics'][k] for k in ('base_iou','novel_iou','hm','accuracy')},delta_pp_vs_original_linear=item['delta_pp_vs_original_linear']) for b,item in value['aggregate'].items()}
print(json.dumps(result,ensure_ascii=False))
'''.replace('ROOT_VALUE',repr(ROOT)).replace('STAGE_VALUE',repr(args.stage)).replace('ATTEMPT_VALUE',repr(args.attempt))
result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','a800','/usr/bin/python3.10 -I -B -'],
                      input=code,text=True,encoding='utf-8',capture_output=True,timeout=45)
print(result.stdout,end='')
if result.stderr:
    print(result.stderr,end='')
raise SystemExit(result.returncode)
