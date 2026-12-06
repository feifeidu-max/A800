"""Compare two instrumented fresh-process sparse-layer observations; no GT."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def read(root, name):
    path=Path(root)/name
    value=json.loads(path.read_text(encoding='utf-8'))
    return value,hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--first',required=True)
    ap.add_argument('--second',required=True)
    ap.add_argument('--out',required=True)
    args=ap.parse_args()
    a,asha=read(args.first,'observed_prefix.json')
    b,bsha=read(args.second,'observed_prefix.json')
    pa,_=read(args.first,'prefix_probe.json')
    pb,_=read(args.second,'prefix_probe.json')
    assert a['source_code_sha256']==b['source_code_sha256']
    first=[r for r in a['observer_report']['records'] if r['module_call']==1]
    second=[r for r in b['observer_report']['records'] if r['module_call']==1]
    assert len(first)==len(second)==23 and [r['module'] for r in first]==[r['module'] for r in second]
    rows=[]
    for x,y in zip(first,second):
        assert x['configuration']==y['configuration'] and x['tuner']['policy_key']==y['tuner']['policy_key']
        assert x['tuner']['status']==y['tuner']['status']=='hit'
        same=lambda field: x[field]==y[field]
        rows.append(dict(module=x['module'],key=x['tuner']['policy_key'],
            input_feature_exact=x['input']['features']['sha256']==y['input']['features']['sha256'],
            input_indices_exact=x['input']['indices']['sha256']==y['input']['indices']['sha256'],
            output_feature_exact=x['output']['features']['sha256']==y['output']['features']['sha256'],
            output_indices_exact=x['output']['indices']['sha256']==y['output']['indices']['sha256'],
            indice_data_exact=same('indice_data'),
            descriptor_exact=x['tuner']['descriptor_repr']==y['tuner']['descriptor_repr'],
            first_descriptor=x['tuner']['descriptor_repr'],second_descriptor=y['tuner']['descriptor_repr']))
    divergence=next((r for r in rows if not r['output_feature_exact']),None)
    report=dict(schema='spconv_cross_process_layer_comparison_v1',
        source_files=dict(first=asha,second=bsha),layers=len(rows),
        first_final_feature=pa['first']['first4096_sha256'],second_final_feature=pb['first']['first4096_sha256'],
        first_history_exact=pa['historical_feature_exact'],second_history_exact=pb['historical_feature_exact'],
        changed_descriptor_layers=sum(not r['descriptor_exact'] for r in rows),
        changed_output_layers=sum(not r['output_feature_exact'] for r in rows),
        first_divergence=divergence,rows=rows,
        scope='Instrumented fresh processes; association between selected descriptors and layer hashes. No GT and not by itself a causal intervention.')
    with Path(args.out).open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},ensure_ascii=False))


if __name__=='__main__':main()
