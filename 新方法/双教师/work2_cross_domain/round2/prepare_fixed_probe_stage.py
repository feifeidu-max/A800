"""Prepare a single fixed-algorithm probe request; no task submission."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=('prefix','replay'),required=True)
    ap.add_argument('--attempt',required=True)
    ap.add_argument('--runtime-version',default='fixedruntimecode01')
    ap.add_argument('--runtime-sha256',default='28015ca005c167e1463aa832e7848fad38eec75894172da7afd53762ed609fbd')
    args=ap.parse_args()
    assert args.attempt.replace('_','').isalnum() and args.runtime_version.replace('_','').isalnum()
    folder=Path(__file__).resolve().parents[1]/'stage_requests'
    source='prefix_formal01.json' if args.mode=='prefix' else 'replay_diag01.json'
    request=json.loads((folder/source).read_text(encoding='utf-8'))
    run='/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_cross_domain_20261106_gpu'
    argv=request['argv']
    argv[3]=run+'/round2/fixedprobecode01/run_fixed_source_probe.py'
    argv[argv.index('--out')+1]=run+'/round2/'+args.attempt
    argv.extend(['--mode',args.mode,'--base-code-root',run+'/round2/'+('prefixcode01' if args.mode=='prefix' else 'replaycode01'),
        '--runtime-code-root',run+'/round2/'+args.runtime_version,'--policy',run+'/round2/fixedpolicy01/policy.json',
        '--expected-runtime-sha256',args.runtime_sha256,
        '--expected-policy-sha256','27d91b41241d3c09755ad8de8cabc87ee7ac1b4eca1a5fe6b8591b33f3e41387'])
    with (folder/(args.attempt+'.json')).open('x',encoding='utf-8') as handle:json.dump(request,handle,indent=2)
    print(str(folder/(args.attempt+'.json')))


if __name__=='__main__':main()
