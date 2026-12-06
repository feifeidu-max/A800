#!/usr/bin/env python3
"""One label-free GPU7 transport engineering batch; no source model or scoring."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[_key]='4'
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import threading
import time
import traceback
import numpy as np

FIXED={'candidate_seal.json':'b2a058d59137481067846e15b13f42c5ef905e5aa023e8a6f5acdaaeb2e3c989',
    'candidates.npz':'5c89e4206e321a269958e3b191d172ba33dee191edcf07d4c891615ef161382d',
    'context_seal.json':'ef2b09af9ddf12219626563ec40bbad3d20c539faf5ecc3a83afc50704453ed0',
    'patches.npz':'33536599f91b6b32d64805532372e665e4daa6720f6f4f83a4045a04746dd251'}
BUDGET=120


def need(ok,message):
    if not bool(ok): raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''): h.update(block)
    return h.hexdigest()


def write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('x',encoding='utf-8') as stream: json.dump(value,stream,indent=2,allow_nan=False)
    os.replace(tmp,path)


def save(path,values):
    tmp=path.with_suffix('.npz.tmp')
    with tmp.open('xb') as stream: np.savez(stream,**values)
    os.replace(tmp,path)


def load(path):
    with np.load(path,allow_pickle=False) as source: return {k:source[k] for k in source.files}


def sattolo(size,seed):
    rng=np.random.Generator(np.random.PCG64(seed)); order=np.arange(size,dtype=np.int64)
    for i in range(size-1,0,-1):
        j=int(rng.integers(0,i)); order[i],order[j]=order[j],order[i]
    return order


def prepare(candidate_dir,context_dir):
    paths={name:Path(candidate_dir if name.startswith('candidate') else context_dir)/name for name in FIXED}
    for name,path in paths.items(): need(sha(path)==FIXED[name],'frozen asset SHA: '+name)
    c,x=load(paths['candidates.npz']),load(paths['patches.npz'])
    for key in ('scene','point_id','coord'):
        actual=x['center_point_id'] if key=='point_id' else x[key][:,0] if key=='coord' else x[key]
        need(actual.dtype==c[key].dtype and actual.shape==c[key].shape and actual.tobytes()==c[key].tobytes(),'patch/candidate identity')
    need(np.array_equal(c['query_row'],np.arange(7135)) and c['candidate_row'].shape==(7135,8),'candidate schema')
    query=np.repeat(np.arange(7135,dtype=np.int64),8)[:512]; support=c['candidate_row'].reshape(-1)[:512]
    need(len(query)==512 and np.all((support>=0)&(support<7135)),'fixed first512 pairs')
    rooms=np.asarray([str(s)[:9] for s in c['scene']]); need(np.all(rooms[query]!=rooms[support]),'cross-room candidates')
    need(x['coord'].shape==(7135,33,3) and x['normal'].shape==(7135,33,3) and np.all(x['status']==0)
         and np.all(x['valid_count']==33) and np.isfinite(x['coord']).all() and np.isfinite(x['normal']).all(),'fixed complete contexts')
    data=dict(pair_ordinal=np.arange(512,dtype=np.int64),query_row=query,support_row=support,
        query_coord=x['coord'][query],support_coord=x['coord'][support],query_normal=x['normal'][query],support_normal=x['normal'][support],
        query_mask=np.arange(33)[None,:]<x['valid_count'][query,None],support_mask=np.arange(33)[None,:]<x['valid_count'][support,None],
        relation_permutation=np.stack([np.r_[0,sattolo(32,20261107+i)+1] for i in range(512)]))
    return data,paths


class Terminal:
    def __init__(self,out): self.out,self.started,self.lock,self.finished=out,time.monotonic(),threading.RLock(),False
    def check(self): need(time.monotonic()-self.started<BUDGET,'fixed120 budget exceeded')
    def record(self,result):
        result=dict(labels_read=False,query_GT_read=False,method_success=False,automatic_next_stage=False,**result)
        errors=[]
        for name in ('summary.json','run.json','progress.json'):
            try: write(self.out/name,result)
            except Exception as error: errors.append(str(error))
        if errors: raise OSError('; '.join(errors))
    def fail(self,error):
        with self.lock:
            try: self.record(dict(status='failed',completed=False,decision='stop',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc()))
            finally: self.finished=True
    def expire(self):
        with self.lock:
            if not self.finished:
                try: self.fail(TimeoutError('fixed120 budget exceeded'))
                finally: os._exit(124)
    def complete(self,result):
        with self.lock:
            self.check(); self.record(dict(result,status='completed',completed=True,engineering_passed=True,elapsed_seconds=time.monotonic()-self.started)); self.check(); self.finished=True


def main():
    parser=argparse.ArgumentParser()
    for key in ('candidate-dir','context-dir','operators','operators-sha256','out-dir'): parser.add_argument('--'+key,required=True)
    a=parser.parse_args(); out=Path(a.out_dir).resolve(); need(not out.exists(),'fresh output required'); out.mkdir(parents=True)
    terminal=Terminal(out); timer=threading.Timer(BUDGET,terminal.expire); timer.daemon=True; timer.start()
    try:
        terminal.record(dict(status='running',completed=False,phase='bind_inputs'))
        data,paths=prepare(a.candidate_dir,a.context_dir); terminal.check(); need(sha(a.operators)==a.operators_sha256,'operator SHA')
        save(out/'pairs.npz',data)
        spec=importlib.util.spec_from_file_location('_n13_operators',a.operators); op=importlib.util.module_from_spec(spec); spec.loader.exec_module(op)
        import torch
        from threadpoolctl import threadpool_limits
        need(os.environ.get('CUDA_VISIBLE_DEVICES')=='7' and torch.cuda.is_available() and torch.cuda.device_count()==1,'only GPU7 visible')
        torch.set_num_threads(4); torch.cuda.init(); torch.cuda.set_device(0); torch.cuda.reset_peak_memory_stats(0)
        rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state(0))
        try:
            random.seed(20261107); np.random.seed(20261107); torch.manual_seed(20261107); torch.cuda.manual_seed(20261107)
            tensor=lambda name:torch.as_tensor(data[name],device='cuda:0',dtype=torch.bool if name.endswith('mask') else torch.long if name=='relation_permutation' else torch.float64)
            args=[tensor(k) for k in ('query_coord','query_normal','support_coord','support_normal','query_mask','support_mask')]
            terminal.record(dict(status='running',completed=False,phase='transport_512',pair_count=512))
            torch.cuda.synchronize(); started=time.perf_counter()
            with threadpool_limits(limits=4),torch.inference_mode():
                result=op.solve_pair_batch(*args,relation_permutation=tensor('relation_permutation'))
            torch.cuda.synchronize(); seconds=time.perf_counter()-started; terminal.check()
            expected={'uniform','OT','radial_OT','FGW','relation_shuffle'}
            need(set(result)==expected,'exact five transport branches')
            arrays={}; details={}
            def flatten(prefix,value):
                if torch.is_tensor(value): arrays[prefix]=value.detach().cpu().numpy()
                elif isinstance(value,dict):
                    for key,item in value.items(): flatten(prefix+'__'+key,item)
                elif type(value) in (int,float,bool,str) or value is None: details[prefix]=value
                else: raise TypeError('Unsupported saved field: '+prefix)
            for branch,value in result.items():
                need(set(value)=={'coupling','C_M','C_G','E','gate','diagnostics'},'branch schema')
                need(value['coupling'].shape==(512,33,33) and value['coupling'].dtype==torch.float64,'coupling shape/dtype')
                flatten(branch,value)
            arrays['query_mass']=op.masses(args[4]).detach().cpu().numpy()
            arrays['support_mass']=op.masses(args[5]).detach().cpu().numpy()
            save(out/'transport.npz',arrays)
            write(out/'cost.json',dict(seconds=seconds,pair_count=512,gpu=7,cpu_threads=4,peak_allocated_bytes=torch.cuda.max_memory_allocated(0),peak_reserved_bytes=torch.cuda.max_memory_reserved(0),details=details,estimate_only_full57080_seconds=seconds*57080/512))
            for branch,value in result.items():
                need(value['gate']['passed'].shape==(512,) and bool(value['gate']['passed'].all()),'transport numerical gate: '+branch)
                for key in ('C_M','C_G','E'):
                    v=value[key]; need(v.shape==(512,) and bool(torch.isfinite(v).all()) and bool(((v>=-1e-12)&(v<=1+1e-12)).all()),'cost range '+branch+':'+key)
        finally:
            random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2]); torch.cuda.set_rng_state(rng[3],0)
            need(torch.equal(torch.get_rng_state(),rng[2]) and torch.equal(torch.cuda.get_rng_state(0),rng[3]),'torch RNG restored')
        for name,path in paths.items(): terminal.check(); need(sha(path)==FIXED[name],'asset changed')
        need(sha(a.operators)==a.operators_sha256,'operators changed')
        write(out/'runtime.json',dict(torch=torch.__version__,cuda=torch.version.cuda,physical_gpu=7,device=torch.cuda.get_device_name(0),operator_sha256=a.operators_sha256,inputs=FIXED,source_model_loaded=False,rng_restored=True))
        files={name:sha(out/name) for name in ('pairs.npz','transport.npz','cost.json','runtime.json')}
        write(out/'output_seal.json',dict(status='sealed',files=files,labels_read=False))
        terminal.complete(dict(pair_count=512,transport_seconds=seconds,output_seal_sha256=sha(out/'output_seal.json'))); return 0
    except Exception as error:
        terminal.fail(error); print(str(error),file=sys.stderr); return 1
    finally: timer.cancel()


if __name__=='__main__': raise SystemExit(main())
