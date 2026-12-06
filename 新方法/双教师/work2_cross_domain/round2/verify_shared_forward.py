"""Verify exact shared-source forward on real cached and random features."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap=argparse.ArgumentParser()
    for name in ('code-root','linear-code-root','cache','trained','out'):
        ap.add_argument('--'+name,required=True)
    ap.add_argument('--device',default='cuda:0',choices=['cpu','cuda:0'])
    args=ap.parse_args()
    sys.path.insert(0,str(Path(args.code_root).resolve()))
    from novel_head import CrossDomainHead,SOURCE_BASE_NAMES
    from head_train import tensor_state_hash
    shared=load('shared_forward',Path(__file__).with_name('shared_head_forward.py'))
    linear=load('linear_forward',Path(args.linear_code_root)/'linear_head.py')
    device=torch.device(args.device)
    if device.type=='cuda':
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='7'
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(.15,0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    root=Path(args.cache)
    manifest=json.loads((root/'manifest.json').read_text())
    source_state=torch.load(root/manifest['source_head']['file'],weights_only=True,map_location='cpu')
    heads={}
    for name in ('Sinit_20261106','B1_20261106','A1_20261106'):
        payload=torch.load(Path(args.trained)/('head_'+name+'.pth'),weights_only=True,map_location='cpu')
        head=CrossDomainHead.from_source_state(source_state,SOURCE_BASE_NAMES,seed=20261106)
        head.load_state_dict(payload['state_dict'],strict=True)
        assert tensor_state_hash(head)==payload['head_sha256']
        heads[name]=head.to(device).requires_grad_(False).eval()
    for space in ('full','residual'):
        for seed in (20261106,20261107):
            name='linear_%s_%d'%(space,seed)
            heads[name]=linear.LinearNovelHead(next(iter(heads.values())),seed,space).to(device).requires_grad_(False).eval()
    assert len({tensor_state_hash(h,('base_proto','classifier')) for h in heads.values()})==1
    arrays=[]
    for meta in manifest['entries'][:2]:
        path=root/meta['entry_file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['entry_sha256']
        with np.load(path,allow_pickle=False) as value:
            arrays.append(torch.from_numpy(value['features'].copy()))
    real=torch.cat(arrays)[:12001]
    generator=torch.Generator().manual_seed(7331)
    random=torch.randn((8193,256),generator=generator)
    reports=[]
    for kind,features in [('real_cached',real),('random',random)]:
        features=features.to(device)
        if device.type=='cuda':torch.cuda.synchronize()
        before=time.perf_counter()
        with torch.inference_mode():
            reference={name:torch.cat([head(part).cpu() for part in features.split(4096)]) for name,head in heads.items()}
        if device.type=='cuda':torch.cuda.synchronize()
        old_seconds=time.perf_counter()-before
        before=time.perf_counter()
        candidate=shared.shared_fragment_logits_cpu(features,heads)
        if device.type=='cuda':torch.cuda.synchronize()
        new_seconds=time.perf_counter()-before
        for name in heads:
            a,b=reference[name],candidate[name]
            pa=torch.cat([p.softmax(-1) for p in a.split(4096)])
            pb=torch.cat([p.softmax(-1) for p in b.split(4096)])
            suma=torch.zeros_like(pa)
            sumb=torch.zeros_like(pb)
            indices=[torch.arange(len(pa)),torch.arange(len(pa)-1,-1,-1),torch.arange(0,len(pa),2)]
            for ids in indices:
                suma[ids]+=pa[ids]
                sumb[ids]+=pb[ids]
            inv=torch.arange(len(pa)-1,-1,-1)
            row=dict(features=kind,head=name,points=len(pa),logits_exact=torch.equal(a,b),
                logits_max_abs=float((a-b).abs().max()),softmax_exact=torch.equal(pa,pb),
                overlap_sums_exact=torch.equal(suma,sumb),raw_predictions_exact=torch.equal(suma.argmax(-1)[inv],sumb.argmax(-1)[inv]),
                original_seconds=old_seconds,shared_seconds=new_seconds)
            reports.append(row)
    report=dict(schema='shared_source_forward_equivalence_v1',device=str(device),
        verified=all(all(r[k] for k in ('logits_exact','softmax_exact','overlap_sums_exact','raw_predictions_exact')) for r in reports),
        torch=str(torch.__version__),source_cache_identity=manifest['cache_identity_sha256'],
        code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),Path(__file__).with_name('shared_head_forward.py'),Path(args.linear_code_root)/'linear_head.py']},
        checks=reports,scope='seven heads; two real authorized support feature shards and random features; preserved 4096 chunk and CPU probability order')
    with Path(args.out).open('x',encoding='utf-8') as handle:json.dump(report,handle,indent=2)
    print(json.dumps(report,indent=2))
    return 0 if report['verified'] else 1


if __name__=='__main__':
    raise SystemExit(main())
