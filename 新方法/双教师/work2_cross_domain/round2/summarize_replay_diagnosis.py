"""Compact an exact replay diagnosis without reading GT or modifying inputs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--diagnostic',required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    path=Path(args.diagnostic)
    value=json.loads(path.read_text(encoding='utf-8'))
    canonical=lambda x: hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    assert value['report_sha256']==canonical({k:v for k,v in value.items() if k!='report_sha256'})
    assert value['complete'] and value['completed_fragments']==value['total_fragments']==53
    pairs={key:{k:v for k,v in row.items() if k in
        ('exact','points','mismatch_count','mismatch_fraction','margin_changed','margin_all','mean_abs','max_abs')}
        for key,row in value['prediction_comparisons'].items()}
    report=dict(schema='replay_diagnosis_summary_v1',source_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_report_sha256=value['report_sha256'],conclusions=value['conclusions'],
        source_feature_anchor=value['replay_first_feature_anchor'],
        geometry_inputs_exact=value['formal_geometry_inputs_exact'],pairs=pairs,
        same_feature_head_comparisons={name:dict(exact_fragments=sum(r['comparisons'][name]['exact'] for r in value['fragments']),
            total_fragments=53) for name in ('direct_vs_full68','direct_vs_shared_single','shared_single_vs_full68')},
        repeated_source_feature_exact_fragments=sum(r['source_repeat']['features']['exact'] for r in value['fragments']),
        frozen_source_and_heads_verified=value['frozen_source_and_all_heads_verified_after'],
        elapsed_seconds=value['elapsed_seconds'],
        scope='No GT. Same-process repeats exact, but historical first features and raw predictions differ. Cause not yet identified.')
    report['summary_sha256']=canonical(report)
    with Path(args.out).open('x',encoding='utf-8') as f: json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(dict(conclusions=report['conclusions'],pairs=pairs),ensure_ascii=False))


if __name__=='__main__': main()
