"""Prepare a single fixed source-prefix probe stage without submitting it."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--prefix',choices=('formal','diagnostic'),required=True)
    ap.add_argument('--attempt',required=True)
    args=ap.parse_args()
    assert args.attempt.replace('_','').isalnum()
    folder=Path(__file__).resolve().parents[1]/'stage_requests'
    value=json.loads((folder/'replay_diag01.json').read_text(encoding='utf-8'))
    old=value['argv']
    run='/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_cross_domain_20261106_gpu'
    argv=old[:3]+[run+'/round2/prefixcode01/probe_formal_source_prefix.py']
    i=4
    while i<len(old):
        name=old[i]
        if name=='--save-predictions':
            i+=1
        elif name in ('--repeat-source','--warmup'):
            i+=2
        else:
            argv.extend([name,run+'/round2/'+args.attempt if name=='--out' else old[i+1]])
            i+=2
    argv.extend(['--registry',run+'/round2/final_registry01/models.json','--prefix',args.prefix])
    value['argv']=argv
    path=folder/(args.attempt+'.json')
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
    print(str(path))


if __name__=='__main__':main()
