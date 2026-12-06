#!/usr/bin/env python3
"""Inspect a pinned public checkpoint using weights-only CPU loading."""
import argparse
import hashlib
import json
from pathlib import Path
import time

EXPECTED='56f7c801a4efea0fd670b2ac3bc22453f7a7d7b566a56244c82a61d2284b0315'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(1048576),b''): h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--output',required=True); a=p.parse_args()
    target=Path(a.output); assert not target.exists(); assert sha(a.checkpoint)==EXPECTED
    import torch
    started=time.perf_counter(); value=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    assert isinstance(value,dict)
    candidates={}
    for key in ('model','base_model'):
        if key not in value: continue
        state=value[key]; assert isinstance(state,dict) and all(isinstance(k,str) and torch.is_tensor(v) for k,v in state.items())
        candidates[key]=dict(count=len(state),all_module_prefix=all(k.startswith('module.') for k in state),
            any_module_prefix=any(k.startswith('module.') for k in state),
            tensor_elements=sum(v.numel() for v in state.values()),
            tensors={k:dict(shape=list(v.shape),dtype=str(v.dtype),finite=bool(torch.isfinite(v).all())) for k,v in state.items()})
    assert candidates and sha(a.checkpoint)==EXPECTED
    result=dict(checkpoint_sha256=EXPECTED,weights_only=True,device='cpu',top_keys=list(value),candidates=candidates,
        elapsed_seconds=time.perf_counter()-started,model_constructed=False,query_GT_read=False)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x',encoding='utf-8') as stream: json.dump(result,stream,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='candidates'}))
    print(json.dumps({k:{n:v for n,v in x.items() if n!='tensors'} for k,x in candidates.items()}))


if __name__=='__main__': main()
