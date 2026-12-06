#!/usr/bin/env python3
"""N13-B fixed support worker: label-free matching seal -> LOO seal -> evaluation."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[_key]='4'
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re
import sys
import threading
import time
import zipfile
import numpy as np
sys.dont_write_bytecode=True

ROWS,SCANS,ROOMS,CLASSES,BASE,K,BATCH,BUDGET=7135,237,191,57,12,8,512,600
TRANSPORT=('uniform','OT','radial_OT','relation_shuffle','FGW')
BRANCHES=('source','direct')+TRANSPORT
OP_SHA='c0e84e2d2c0df6ae1a14c5238b72f426363588d8ae21683a2b84b0c673a81260'
BANK_SHA='0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
MANIFEST_SHA='ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
FIXED={'candidate_seal.json':'b2a058d59137481067846e15b13f42c5ef905e5aa023e8a6f5acdaaeb2e3c989','candidates.npz':'5c89e4206e321a269958e3b191d172ba33dee191edcf07d4c891615ef161382d','context_seal.json':'ef2b09af9ddf12219626563ec40bbad3d20c539faf5ecc3a83afc50704453ed0','patches.npz':'33536599f91b6b32d64805532372e665e4daa6720f6f4f83a4045a04746dd251'}

def need(ok,message):
    if not bool(ok): raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''): h.update(block)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def load(path):
    with np.load(path,allow_pickle=False) as data: return {k:data[k] for k in data.files}

def write(path,value):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    try:
        with tmp.open('x',encoding='utf-8') as stream: json.dump(value,stream,indent=2,allow_nan=False)
        os.replace(tmp,path)
    finally:
        if tmp.exists(): tmp.unlink()

def save(path,values):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    try:
        with tmp.open('xb') as stream: np.savez(stream,**values)
        os.replace(tmp,path)
    finally:
        if tmp.exists(): tmp.unlink()

def verify_seal(out,name):
    receipt=read(out/name); need(receipt['status']=='sealed','unsealed '+name)
    for name,digest in receipt['files'].items():
        need('/' not in name and '\\' not in name and ':' not in name and name not in ('.','..'),'unsafe seal path')
        need(not (out/name).is_symlink() and sha(out/name)==digest,'sealed output changed: '+name)
    return receipt

def bind_inputs(paths,expected):
    actual={name:sha(path) for name,path in paths.items()}
    need(actual==expected,'input/code SHA mismatch'); return actual

def load_inputs(a):
    paths={n:Path(a.candidate_dir if n.startswith('candidate') else a.context_dir)/n for n in FIXED}
    paths.update(bank=Path(a.bank),bank_manifest=Path(a.bank_manifest),operators=Path(a.operators),worker=Path(__file__))
    identity=dict(FIXED,bank=BANK_SHA,bank_manifest=MANIFEST_SHA,operators=OP_SHA,worker=sha(__file__))
    bind_inputs(paths,identity); c,x,meta=load(paths['candidates.npz']),load(paths['patches.npz']),read(a.bank_manifest)
    with np.load(a.bank,allow_pickle=False) as bank:
        for key in ('scene','point_id','coord'):
            v=bank[key]; need(v.dtype==c[key].dtype and v.shape==c[key].shape and v.tobytes()==c[key].tobytes(),'bank row identity')
    rooms=np.asarray([str(s)[:9] for s in c['scene']]); n=len(rooms); ids=c['candidate_row']; p0=c['source_p0']
    need(n==ROWS and len(np.unique(rooms))==ROOMS and len(np.unique(c['scene']))==SCANS and all(re.fullmatch(r'scene\d{4}_\d{2}',str(s)) for s in c['scene']),'support inventory')
    need(c['query_row'].dtype==np.int64 and np.array_equal(c['query_row'],np.arange(n)) and ids.dtype==np.int64 and ids.shape==(n,K),'candidate row schema')
    need(np.all((ids>=0)&(ids<n)) and np.all(np.diff(np.sort(ids,axis=1),axis=1)>0) and np.all(rooms[ids]!=rooms[:,None]),'cross-room distinct candidates')
    need(p0.dtype==np.float32 and p0.shape==(n,CLASSES) and np.isfinite(p0).all() and np.all((p0>=0)&(p0<=1)) and np.allclose(p0.sum(1),1,atol=1e-5,rtol=0),'p0 schema')
    need(c['sim'].dtype==np.float64 and c['sim'].shape==ids.shape and np.isfinite(c['sim']).all() and np.all(np.abs(c['sim'])<=1+1e-12),'cosine schema')
    need(meta['control_memory_sha256']==BANK_SHA and meta['control_nodes']==n and meta['num_classes']==CLASSES and meta['num_base']==BASE,'authorization manifest')
    need(set(meta['allowed_labels_by_scene'])==set(map(str,c['scene'])),'manifest scenes')
    for key,actual in (('scene',x['scene']),('point_id',x['center_point_id']),('coord',x['coord'][:,0])):
        need(actual.dtype==c[key].dtype and actual.shape==c[key].shape and actual.tobytes()==c[key].tobytes(),'context row identity')
    need(np.array_equal(x['bank_row'],np.arange(n)) and np.array_equal(x['point_id'][:,0],c['point_id']),'context point identity')
    need(x['coord'].shape==x['normal'].shape==(n,33,3) and np.isfinite(x['coord']).all() and np.isfinite(x['normal']).all() and np.all(x['valid_count']==33) and np.all(x['status']==0) and np.all(x['eligible']),'frozen complete contexts')
    for name in ('candidate_seal.json','context_seal.json'):
        seal=read(paths[name]); need(seal['status']=='sealed' and seal['labels_read'] is False,'label-free asset seal')
    return c,x,rooms,meta,paths,identity

def sattolo(seed):
    rng=np.random.Generator(np.random.PCG64(seed)); order=np.arange(1,33,dtype=np.int64)
    for i in range(31,0,-1):
        j=int(rng.integers(0,i)); order[i],order[j]=order[j],order[i]
    return np.r_[0,order]

def labels_at(bank,mask):
    """Interpret selected rows only; ZIP seeks may decompress uninterpreted held bytes."""
    need(mask.dtype==bool and mask.ndim==1,'label mask'); selected=np.flatnonzero(mask)
    with zipfile.ZipFile(bank) as archive,archive.open('label.npy') as stream:
        version=np.lib.format.read_magic(stream); need(version in ((1,0),(2,0)),'label format')
        header=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
        shape,fortran,dtype=header(stream); need(shape==mask.shape and not fortran and dtype.kind in 'iu','label schema')
        start=stream.tell(); result=np.empty(len(selected),np.int64)
        bounds=np.r_[0,np.flatnonzero(np.diff(selected)!=1)+1,len(selected)]
        for a,b in zip(bounds[:-1],bounds[1:]):
            if a==b: continue
            stream.seek(start+int(selected[a])*dtype.itemsize); raw=stream.read(int(b-a)*dtype.itemsize)
            need(len(raw)==(b-a)*dtype.itemsize,'truncated labels'); result[a:b]=np.frombuffer(raw,dtype=dtype)
    need(np.all((result>=0)&(result<CLASSES)),'label range'); return result

class Terminal:
    def __init__(self,out): self.out,self.started,self.lock,self.finished=out,time.monotonic(),threading.RLock(),False
    def check(self):
        if time.monotonic()-self.started>=BUDGET: raise TimeoutError('fixed600 budget exceeded')
    def progress(self,phase,index,total):
        with self.lock: self.check(); write(self.out/'progress.json',dict(status='running',phase=phase,index=index,total=total))
    def finish(self,result,error=None):
        with self.lock:
            if self.finished: return
            status='timeout' if isinstance(error,TimeoutError) else 'failed' if error else 'completed'
            record=dict(result,status=status,completed=error is None,decision='stop' if error else result['decision'],method_success=False,automatic_next_stage=False,unlock_locked_validation=False,elapsed_seconds=time.monotonic()-self.started)
            if error: record['error']=type(error).__name__+': '+str(error)
            errors=[]
            for name in ('summary.json','run.json','progress.json'):
                try: write(self.out/name,record)
                except Exception as problem: errors.append(name+': '+str(problem))
            self.finished=True
            if errors: raise OSError('; '.join(errors))
    def expire(self):
        with self.lock:
            if not self.finished:
                try: self.finish({},TimeoutError('fixed600 budget exceeded'))
                finally: os._exit(2)

def match_all(c,x,op,terminal,torch,device='cuda:0'):
    n=len(c['query_row']); total=n*K; shape=(len(TRANSPORT),n,K)
    arrays={k:np.empty(shape,np.float64) for k in ('E','C_M','C_G','row_marginal_linf','column_marginal_linf')}
    receipts=[]; sync=torch.cuda.synchronize if device.startswith('cuda') else lambda:None
    for start in range(0,total,BATCH):
        terminal.check(); begin=time.perf_counter(); ordinal=np.arange(start,min(start+BATCH,total),dtype=np.int64)
        qr=ordinal//K; sr=c['candidate_row'].reshape(-1)[ordinal]; size=len(ordinal)
        tensor=lambda a,dtype:torch.as_tensor(a,dtype=dtype,device=device)
        args=[tensor(x[key][ids],torch.float64) for ids in (qr,sr) for key in ('coord','normal')]
        masks=[tensor(np.arange(33)[None,:]<x['valid_count'][ids,None],torch.bool) for ids in (qr,sr)]
        perm=tensor(np.stack([sattolo(20261107+int(i)) for i in ordinal]),torch.int64)
        sync(); tick=time.perf_counter()
        with torch.inference_mode(): result=op.solve_pair_batch(*args,*masks,relation_permutation=perm)
        sync(); solve_seconds=time.perf_counter()-tick; terminal.check(); need(set(result)==set(TRANSPORT),'five branches required')
        receipt=dict(start=int(start),stop=int(start+size),solve_seconds=solve_seconds,branches={})
        for b,name in enumerate(TRANSPORT):
            v=result[name]; T=v['coupling']; gate=v['gate']; need(T.shape==(size,33,33) and T.dtype==torch.float64,'coupling schema')
            need(gate['passed'].shape==(size,) and bool(gate['passed'].all()),'coupling hard gate: '+name)
            need(all(bool(gate[k].all()) for k in ('finite','nonnegative','pinned','padding_zero')),'coupling flags')
            for key in arrays:
                t=gate[key] if key.endswith('_linf') else v[key]
                need(t.shape==(size,) and t.dtype==torch.float64 and bool(torch.isfinite(t).all()),'energy/gate schema')
                a=t.detach().cpu().numpy(); need(np.all(a>=-1e-12) and np.all(a<= (1e-6 if key.endswith('_linf') else 1+1e-12)),'energy/gate range')
                arrays[key][b].reshape(-1)[ordinal]=a
            need(np.allclose(v['E'].detach().cpu().numpy(),.5*(v['C_M']+v['C_G']).detach().cpu().numpy(),atol=1e-12,rtol=0),'energy formula')
            receipt['branches'][name]=dict(coupling_sha256=hashlib.sha256(T.detach().cpu().numpy().tobytes()).hexdigest(),row_linf_max=float(gate['row_marginal_linf'].max()),column_linf_max=float(gate['column_marginal_linf'].max()))
        receipt['batch_seconds']=time.perf_counter()-begin; receipts.append(receipt)
        del result,T,v,args,masks,perm
        terminal.progress('matching',start+size,total)
    arrays.update(branch=np.asarray(TRANSPORT),pair_ordinal=np.arange(total,dtype=np.int64).reshape(n,K),query_row=c['query_row'],pair_query_row=np.repeat(c['query_row'],K).reshape(n,K),support_row=c['candidate_row'],candidate_slot=np.broadcast_to(np.arange(K),(n,K)).copy())
    arrays['gate_max']=np.stack([arrays[k].max((1,2)) for k in ('row_marginal_linf','column_marginal_linf')],axis=1)
    return arrays,receipts

def room_scores(y,rooms,local,pair_scores):
    need(np.all((local>=0)&(local<len(y))),'candidate outside training complement')
    denominator=np.asarray([len(np.unique(rooms[y==c])) for c in range(CLASSES)])
    need(np.all(denominator>0),'class missing from training rooms'); scores=np.zeros((6,len(local),CLASSES),np.float64)
    for q,ids in enumerate(local):
        maxima={}
        for j,row in enumerate(ids):
            key=(int(y[row]),str(rooms[row])); maxima[key]=np.maximum(maxima.get(key,0.),pair_scores[:,q,j])
        for (c,_),value in maxima.items(): scores[:,q,c]+=value/denominator[c]
    need(np.isfinite(scores).all() and np.all((scores>=0)&(scores<=1+1e-12)),'evidence range'); return scores

def predict_folds(bank,c,rooms,meta,energy,out,terminal):
    seal=verify_seal(out,'matching_seal.json'); need(seal['labels_interpreted'] is False,'matching not label-free')
    n=len(rooms); d=np.clip((1+c['sim'])/2,0.,1.); pair=np.concatenate([d[None],d[None]*np.exp(-energy/.05)],axis=0)
    prob=np.broadcast_to(c['source_p0'],(7,n,CLASSES)).copy(); evidence=np.empty((6,n,CLASSES),np.float64)
    folds,fold_id=np.unique(rooms,return_inverse=True)
    for f,room in enumerate(folds):
        terminal.check(); trainmask=rooms!=room; train=np.flatnonzero(trainmask); query=np.flatnonzero(~trainmask)
        y=labels_at(bank,trainmask)
        for scene in np.unique(c['scene'][trainmask]):
            need(set(map(int,y[c['scene'][trainmask]==scene])).issubset(set(meta['allowed_labels_by_scene'][str(scene)])),'unauthorized label')
        local=np.full(n,-1,np.int64); local[train]=np.arange(len(train))
        s=room_scores(y,rooms[trainmask],local[c['candidate_row'][query]],pair[:,query]); evidence[:,query]=s
        for b in range(6):
            active=np.any(s[b]!=0,axis=1); rows=query[active]; weighted=c['source_p0'][rows].astype(np.float64)*(1+s[b,active])
            prob[b+1,rows]=weighted/weighted.sum(1,keepdims=True)
        terminal.progress('folds',f+1,len(folds))
    need(prob[0].tobytes()==c['source_p0'].tobytes() and np.isfinite(prob).all(),'prediction/source identity')
    save(out/'scores.npz',dict(branch=np.asarray(BRANCHES[1:]),pair_score=pair,class_evidence=evidence))
    save(out/'predictions.npz',dict(branch=np.asarray(BRANCHES),prob=prob,pred=prob.argmax(2).astype(np.int64),query_row=c['query_row'],scene=c['scene'],point_id=c['point_id'],coord=c['coord'],fold_id=fold_id,fold_room=folds))

def evaluate(labels,rooms,pred):
    results=[]
    for p in pred:
        acc=[float(np.mean([np.mean(p[(labels==c)&(rooms==r)]==c) for r in np.unique(rooms[labels==c])])) for c in range(CLASSES)]
        need(np.isfinite(acc).all(),'evaluation class absent'); b,n=float(np.mean(acc[:BASE])*100),float(np.mean(acc[BASE:])*100)
        results.append(dict(B_A=b,N_A=n,H_A=2*b*n/(b+n) if b+n else 0.,class_accuracy=acc))
    best=min(range(1,6),key=lambda i:(-results[i]['H_A'],i)); comparisons={}
    for ref in (0,best):
        corrected=int(((pred[6]==labels)&(pred[ref]!=labels)).sum()); damaged=int(((pred[6]!=labels)&(pred[ref]==labels)).sum())
        comparisons[BRANCHES[ref]]=dict(corrected=corrected,damaged=damaged,net_corrected=corrected-damaged)
    main,source=results[6],results[0]
    gates=dict(novel_gain=main['N_A']-source['N_A']>=.5,harmonic_gain=main['H_A']-source['H_A']>=.5,base_safe=main['B_A']-source['B_A']>=-.3,versus_best_control=main['H_A']-results[best]['H_A']>=.3,net_source=comparisons['source']['net_corrected']>0,net_control=comparisons[BRANCHES[best]]['net_corrected']>0,differs_from_best=bool(np.any(pred[6]!=pred[best])))
    return dict(results=dict(zip(BRANCHES,results)),best_control=BRANCHES[best],comparisons=comparisons,performance_gates=gates,performance_gates_passed=all(gates.values()),decision='probe_pass' if all(gates.values()) else 'stop')

def evaluate_after_seal(bank,out,rooms):
    matching=verify_seal(out,'matching_seal.json'); seal=verify_seal(out,'prediction_seal.json')
    need(seal['matching_seal_sha256']==sha(out/'matching_seal.json') and seal['inputs']==matching['inputs'],'prediction/matching binding')
    data=load(out/'predictions.npz'); need(tuple(data['branch'])==BRANCHES and np.array_equal(data['pred'],data['prob'].argmax(2)),'prediction schema')
    labels=labels_at(bank,np.ones(len(rooms),bool))
    result=evaluate(labels,rooms,data['pred']); save(out/'evaluation.npz',dict(label=labels,room=rooms,pred=data['pred']))
    return result

def execute(a,out,terminal,matcher,environment):
    t=time.perf_counter(); c,x,rooms,meta,paths,identity=load_inputs(a); bind_seconds=time.perf_counter()-t
    t=time.perf_counter(); energy,receipts=matcher(c,x,terminal); matching_seconds=time.perf_counter()-t
    need(np.array_equal(energy['pair_ordinal'].reshape(-1),np.arange(len(rooms)*K)) and len(receipts)==(len(rooms)*K+BATCH-1)//BATCH,'incomplete matching coverage')
    t=time.perf_counter(); save(out/'energies.npz',energy); write(out/'batch_receipts.json',receipts); write(out/'runtime.json',environment)
    bind_inputs(paths,identity); write(out/'matching_seal.json',dict(status='sealed',labels_interpreted=False,inputs=identity,files={n:sha(out/n) for n in ('energies.npz','batch_receipts.json','runtime.json')},all_couplings_saved=False,independent_fullcost_recomputation_possible=False)); io_seconds=time.perf_counter()-t
    t=time.perf_counter(); predict_folds(a.bank,c,rooms,meta,energy['E'],out,terminal); inference_seconds=time.perf_counter()-t
    bind_inputs(paths,identity); terminal.check()
    write(out/'prediction_seal.json',dict(status='sealed',inputs=identity,matching_seal_sha256=sha(out/'matching_seal.json'),predictions_before_full_label_evaluation=True,files={n:sha(out/n) for n in ('predictions.npz','scores.npz')}))
    t=time.perf_counter(); result=evaluate_after_seal(a.bank,out,rooms); evaluation_seconds=time.perf_counter()-t
    bind_inputs(paths,identity); terminal.check()
    cost=dict(bind_inputs_seconds=bind_seconds,matching_seconds=matching_seconds,inference_including_output_seconds=inference_seconds,evaluation_including_output_seconds=evaluation_seconds,matching_io_seconds=io_seconds,batch_count=len(receipts),pair_count=len(rooms)*K,source_historical_cost='not_measured_by_this_worker',candidate_context_historical_cost='not_measured_by_this_worker',not_full_deployment_benchmark=True,runtime=environment)
    write(out/'cost.json',cost)
    result.update(prediction_seal_sha256=sha(out/'prediction_seal.json'),matching_seal_sha256=sha(out/'matching_seal.json'),training_labels_used=True,held_labels_used_for_predictions=False,full_labels_evaluated_after_seal=True,formal_eligible=False,limitations=['Support class-room accuracy, not scene IoU/HM; frozen source has seen support.','No full coupling archive: saved energies cannot independently be recomputed.','ZIP seeks may decompress uninterpreted held-label bytes.'])
    return result

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('candidate-dir','context-dir','bank','bank-manifest','operators','out-dir'): parser.add_argument('--'+key,required=True)
    a=parser.parse_args(argv); out=Path(a.out_dir).resolve(); need(not out.exists(),'fresh output required'); out.mkdir(parents=True)
    terminal=Terminal(out); timer=threading.Timer(BUDGET,terminal.expire); timer.daemon=True; timer.start(); rng=None
    try:
        terminal.progress('initializing',0,1); need(sha(a.operators)==OP_SHA,'fixed operator SHA')
        import torch
        from threadpoolctl import threadpool_limits
        need(os.environ.get('CUDA_VISIBLE_DEVICES')=='7' and torch.cuda.is_available() and torch.cuda.device_count()==1,'GPU7 only')
        init=time.perf_counter(); torch.set_num_threads(4); torch.cuda.init(); torch.cuda.set_device(0); torch.cuda.reset_peak_memory_stats(0)
        rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state(0))
        random.seed(20261107); np.random.seed(20261107); torch.manual_seed(20261107); torch.cuda.manual_seed(20261107)
        spec=importlib.util.spec_from_file_location('_n13_fixed_support_operators',a.operators); op=importlib.util.module_from_spec(spec); spec.loader.exec_module(op)
        environment=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=7,cpu_threads=4,device=torch.cuda.get_device_name(0),initialization_seconds=time.perf_counter()-init,source_model_loaded=False)
        def matcher(c,x,term):
            values=match_all(c,x,op,term,torch); environment.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(0),peak_reserved_bytes=torch.cuda.max_memory_reserved(0)); return values
        with threadpool_limits(limits=4): result=execute(a,out,terminal,matcher,environment)
        terminal.check()
    except Exception as error:
        terminal.finish({},error); return 2 if isinstance(error,TimeoutError) else 1
    finally:
        try:
            if rng is not None:
                random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2]); torch.cuda.set_rng_state(rng[3],0)
                need(torch.equal(torch.get_rng_state(),rng[2]) and torch.equal(torch.cuda.get_rng_state(0),rng[3]),'RNG restore failed')
        except Exception as error:
            terminal.finish({},error)
        finally: timer.cancel()
    if terminal.finished: return 1
    with terminal.lock:
        try: terminal.check(); result['rng_restored']=True; terminal.finish(result)
        except Exception as error: terminal.finish({},error); return 2 if isinstance(error,TimeoutError) else 1
    return 0

if __name__=='__main__': raise SystemExit(main())
