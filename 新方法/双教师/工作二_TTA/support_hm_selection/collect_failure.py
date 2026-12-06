#!/usr/bin/env python3
"""Collect bounded failure evidence from one owned stage without changing it."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_support_hm_selection_20261109'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--stage', choices=('select','smoke','dev12','dev24','evaluate12','evaluate24'), required=True)
parser.add_argument('--attempt', type=int, default=1)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
if args.attempt < 1 or args.out.exists():
    raise ValueError('positive attempt and fresh capture required')
code = '''import json
from pathlib import Path
root=Path(ROOT_VALUE)
name=STAGE_VALUE+'_attempt'+str(ATTEMPT_VALUE)
result={}
for relative in ('jobs/'+name+'.json','runs/'+name+'/summary.json','runs/'+name+'/failure_cost.json','runs/'+name+'/timeout.json'):
    path=root/relative
    if path.is_file() and not path.is_symlink():
        assert path.stat().st_size<=1000000
        result[relative]=json.loads(path.read_text(encoding='utf-8'))
log=root/'logs'/(name+'.log')
if log.is_file() and not log.is_symlink():
    with log.open('rb') as stream:
        stream.seek(max(0,log.stat().st_size-16000))
        result['log_end']=stream.read(16000).decode('utf-8',errors='replace')
print(json.dumps(result,ensure_ascii=False))
'''.replace('ROOT_VALUE',repr(ROOT)).replace('STAGE_VALUE',repr(args.stage)).replace('ATTEMPT_VALUE',repr(args.attempt))
result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','a800','/usr/bin/python3.10 -I -B -'],
                      input=code,text=True,encoding='utf-8',capture_output=True,timeout=45)
with args.out.open('x',encoding='utf-8',newline='\n') as stream:
    json.dump(dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr),stream,ensure_ascii=False,indent=2)
    stream.write('\n')
print(result.stdout,end='')
if result.stderr: print(result.stderr,end='')
raise SystemExit(result.returncode)
