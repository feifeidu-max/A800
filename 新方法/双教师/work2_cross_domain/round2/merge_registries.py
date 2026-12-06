"""Merge main and ablation model registries only when duplicate tensors agree."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--main',required=True)
    ap.add_argument('--ablation',required=True)
    ap.add_argument('--out',required=True)
    args=ap.parse_args()
    records=[read(args.main),read(args.ablation)]
    for r in records:
        assert r['schema']=='cross_domain_frozen_heads_v1' and r['status']=='complete'
        assert r['manifest_sha256']==digest({k:v for k,v in r.items() if k!='manifest_sha256'})
    common=['protocol_sha256','source_checkpoint_sha256','feature_seed','frozen_base_sha256']
    assert all(records[0][k]==records[1][k] for k in common)
    models={}
    duplicates=[]
    for origin,registry in zip(('main','ablation'),records):
        for row in registry['models']:
            assert Path(row['checkpoint']).is_absolute() and sha(row['checkpoint'])==row['checkpoint_sha256']
            if row['id'] in models:
                previous=models[row['id']]
                keys=['candidate','role','shot','trial','seed','head_sha256','frozen_base_sha256',
                      'cache_identity_sha256','initial_head_sha256','steps','head_type','baseline_id','feature_space']
                assert all(row.get(k)==previous.get(k) for k in keys), 'Duplicate model did not reproduce: '+row['id']
                duplicates.append(dict(id=row['id'],head_sha256=row['head_sha256'],main_checkpoint=previous['checkpoint'],
                    ablation_checkpoint=row['checkpoint'],separate_spec_checkpoint_bytes_may_differ=True))
            else:
                models[row['id']]=row
    assert len(records[0]['models'])==60 and len(records[1]['models'])==14 and len(duplicates)==6 and len(models)==68
    for row in models.values():
        if row['role']!='baseline':
            base=models[row['baseline_id']]
            assert base['role']=='baseline' and all(base[k]==row[k] for k in ('shot','trial','seed','cache_identity_sha256'))
    merged=dict(schema='cross_domain_frozen_heads_v1',status='complete',**{k:records[0][k] for k in common},
        models=list(models.values()),source_registries=[dict(path=str(Path(p).resolve()),file_sha256=sha(p)) for p in (args.main,args.ablation)],
        duplicate_reproducibility=duplicates,selection='all preregistered main and ablation models; no query-based filtering')
    merged['manifest_sha256']=digest(merged)
    output=Path(args.out)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as handle:json.dump(merged,handle,ensure_ascii=False,indent=2)
    print(json.dumps(dict(models=len(models),reproduced_duplicates=len(duplicates),manifest_sha256=merged['manifest_sha256'])))


if __name__=='__main__':
    main()
