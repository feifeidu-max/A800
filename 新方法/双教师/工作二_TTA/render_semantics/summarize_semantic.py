#!/usr/bin/env python3
"""Print compact N6-B recorded metrics without re-evaluating point data."""
import argparse
import json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('result_dir',type=Path);a=p.parse_args()
s=json.loads((a.result_dir/'summary.json').read_text())
print(json.dumps({k:v for k,v in s.items() if not isinstance(v,(dict,list))}))
for domain,branches in s.get('domains',{}).items():
    for branch,entry in branches.items():
        if not isinstance(entry,dict):
            print(json.dumps({'domain':domain,branch:entry}));continue
        row={k:v for k,v in entry.items() if not isinstance(v,(dict,list))}
        row['present_base_classes']=entry.get('present_base_classes')
        print(json.dumps({'domain':domain,'branch':branch,**row}))
for k in ('gates','coverage','timings','model_runtime'):
    if k in s:
        v=s[k];print(json.dumps({k:{x:y for x,y in v.items() if not isinstance(y,(dict,list))} if isinstance(v,dict) else v}))
t=a.result_dir/'timings.json'
if t.exists():
    print(json.dumps({'timings_record':json.loads(t.read_text())}))
