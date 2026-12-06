#!/usr/bin/env python3
"""Fetch one completed registered stage into a fresh archive with an external seal."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

ROOT='/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_registered_20261108'


def need(value,message):
    if not value:
        raise ValueError(message)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regis',type=int,choices=(2,3,4,5),required=True)
    parser.add_argument('--stage',choices=('select','smoke','full','evaluate'),required=True)
    parser.add_argument('--seed',type=int,choices=(20261106,20261107))
    parser.add_argument('--attempt',type=int,default=1)
    parser.add_argument('--seal-sha256',required=True)
    parser.add_argument('--out-dir',type=Path,required=True)
    args=parser.parse_args()
    need(args.attempt>0 and re.fullmatch(r'[0-9a-f]{64}',args.seal_sha256),'external SHA and positive attempt')
    if args.stage in ('smoke','full'):
        need(args.seed is not None and (args.stage!='smoke' or args.seed==20261106),'prediction seed')
        name='regis{}_{}_seed{}_attempt{}'.format(args.regis,args.stage,args.seed,args.attempt)
    else:
        need(args.seed is None,'CPU stage does not use seed')
        name='regis{}_{}_attempt{}'.format(args.regis,args.stage,args.attempt)
    filename='selection_seal.json' if args.stage=='select' else 'evaluation_seal.json' if args.stage=='evaluate' else 'prediction_seal.json'
    expected_stage='feature_preprocess_registered_rng2' if args.stage=='evaluate' else args.stage
    count={'select':6,'smoke':6,'full':939,'evaluate':5}[args.stage]
    out=args.out_dir.absolute()
    need(not out.exists() and not out.is_symlink(),'fresh archive output required')
    out.mkdir(parents=True,exist_ok=False)
    bundle=out/'bundle.tar.gz'
    with bundle.open('xb') as stream:
        result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','a800',
            'tar -czf - -C '+ROOT+'/runs '+name],stdout=stream,stderr=subprocess.PIPE,timeout=180)
    if result.returncode:
        (out/'transport_error.txt').write_bytes(result.stderr)
        raise RuntimeError('transport failed; partial archive preserved')
    need(bundle.stat().st_size<=1_000_000_000,'compressed archive exceeds bound')
    with tarfile.open(bundle,'r:gz') as archive:
        members={}
        for item in archive.getmembers():
            text=item.name.rstrip('/')
            if item.isdir() and text==name:
                continue
            parts=text.split('/')
            need(item.isfile() and len(parts)==2 and parts[0]==name
                 and re.fullmatch(r'[A-Za-z0-9_.-]+',parts[1]) and parts[1] not in members
                 and item.size<=150_000_000,'unsafe archive member')
            members[parts[1]]=item
        need(len(members)<=2000 and sum(x.size for x in members.values())<=1_500_000_000,'archive exceeds bound')
        need(filename in members and 'summary.json' in members,'completion files missing')
        raw=archive.extractfile(members[filename]).read()
        need(hashlib.sha256(raw).hexdigest()==args.seal_sha256,'external seal mismatch')
        seal=json.loads(raw)
        summary=json.loads(archive.extractfile(members['summary.json']).read())
        need(seal.get('schema_version')==1 and seal.get('status')=='sealed' and seal.get('stage')==expected_stage
             and seal.get('regis')==args.regis and summary.get('regis')==args.regis
             and summary.get('status')=='completed' and summary.get('completed') is True
             and summary.get('engineering_passed') is True and summary.get('automatic_next_stage') is False
             and summary.get(filename.replace('.json','_sha256'))==args.seal_sha256,'completion identity')
        if args.stage in ('smoke','full'):
            need(seal.get('seed')==args.seed and seal.get('query_labels_read') is False
                 and seal.get('evaluation_performed') is False and summary.get('source_model_forward_executed') is True,'prediction scope')
        if args.stage=='select':
            need(seal.get('query_labels_read') is False and summary.get('source_model_forward_executed') is False,'selection scope')
        files=seal['files']
        need(len(files)==count and set(files)<=set(members)
             and set(members)<=set(files)|{filename,'summary.json','run.json','progress.json'},'archive inventory')
        target=out/'artifacts'; target.mkdir(exist_ok=False)
        for member in sorted(members):
            data=archive.extractfile(members[member]).read()
            if member in files:
                need(hashlib.sha256(data).hexdigest()==files[member],'sealed member differs: '+member)
            with (target/member).open('xb') as stream:
                stream.write(data)
    info=dict(regis=args.regis,stage=args.stage,seed=args.seed,run_name=name,seal_sha256=args.seal_sha256,
        sealed_member_count=count,all_members_sha256_verified=True,query_labels_read_by_download=False,
        model_forward_executed_by_download=False,full_probability_reconstruction_performed=False)
    with (out/'download.json').open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(info,stream,ensure_ascii=False,indent=2); stream.write('\n')
    print(json.dumps(info,ensure_ascii=False))


if __name__=='__main__':
    main()
