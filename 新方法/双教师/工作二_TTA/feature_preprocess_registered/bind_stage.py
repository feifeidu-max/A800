#!/usr/bin/env python3
"""Bind completed registered stages without launching the next worker."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_registered_20261108')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regis',type=int,choices=(2,3,4,5),required=True)
    parser.add_argument('--stage',choices=('smoke','full','evaluate'),required=True)
    parser.add_argument('--seed',type=int,choices=(20261106,20261107))
    parser.add_argument('--attempt',type=int,default=1)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--manifest-sha256',required=True)
    for label in ('selection','smoke','first','second'):
        parser.add_argument('--'+label+'-dir')
        parser.add_argument('--'+label+'-seal-sha256')
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    manifest=Path(args.manifest); out=Path(args.out)
    assert manifest == ROOT/'plans_v1/code_manifest_v1.json' and out.parent == manifest.parent
    assert not manifest.is_symlink() and sha(manifest)==args.manifest_sha256
    assert not out.exists() and not out.is_symlink()
    value=json.loads(manifest.read_text(encoding='utf-8'))
    path=ROOT/'code_dispatch_v1/dispatch.py'
    assert not path.is_symlink() and sha(path)==value['dispatcher_sha256']
    spec=importlib.util.spec_from_file_location('_registered_binding_dispatch',str(path))
    dispatch=importlib.util.module_from_spec(spec); spec.loader.exec_module(dispatch)
    dispatch.manifest_info(manifest,args.manifest_sha256)
    run_name=dispatch.name_of(args.regis,args.stage,args.seed,args.attempt)
    common=dispatch.load_common(value['common_sha256'])
    ctx=common.load_context(SimpleNamespace(regis=args.regis,manifest=str(manifest),
        manifest_sha256=args.manifest_sha256,out_dir=str(ROOT/'runs'/run_name)),
        'evaluate' if args.stage=='evaluate' else 'full')
    fields=dispatch.binding_fields(args.stage,args.seed)
    required={x[0] for x in fields}
    assert all((getattr(args,label+'_dir') is not None and getattr(args,label+'_seal_sha256') is not None)
               if label in required else (getattr(args,label+'_dir') is None and getattr(args,label+'_seal_sha256') is None)
               for label in ('selection','smoke','first','second'))
    result=dict(schema_version=1,manifest_sha256=args.manifest_sha256,regis=args.regis)
    selection_seal=None
    for label,stage,seed in fields:
        directory=getattr(args,label+'_dir'); expected=getattr(args,label+'_seal_sha256')
        root=dispatch.sealed_dir(directory,args.regis,stage,seed)
        inputs=common.base_inputs(ctx,'select') if label=='selection' else common.prediction_inputs(ctx,args.selection_seal_sha256,selection_seal)
        seal=dispatch.verify_stage(common,ctx,root,stage,seed,expected,inputs,
            selection_sha=args.selection_seal_sha256 if label!='selection' else None,require_job=True)
        if label=='selection':
            selection_seal=seal
        result[label+'_dir']=directory; result[label+'_seal_sha256']=expected
    common.rebind_context(ctx)
    common.write_json(out,result)
    print(json.dumps(dict(binding=str(out),binding_sha256=sha(out),automatic_launch=False)))


if __name__=='__main__':
    main()
