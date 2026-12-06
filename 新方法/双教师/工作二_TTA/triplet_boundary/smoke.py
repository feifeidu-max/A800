#!/usr/bin/env python3
"""N21-A frozen-support triplet engineering worker; no held-label evaluation."""
import time
_ENTRY = time.monotonic()
import argparse
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import traceback
from types import ModuleType
import numpy as np
import zipfile
sys.dont_write_bytecode = True
ROWS, SCANS, ROOMS, CLASSES, DIM, INNER = 7135, 237, 191, 57, 256, 180
SEEDS = (42,43)
BRANCHES = ('ce_only','triplet_allroom','triplet_rowshuffle','triplet_crossroom')
SOURCE_SHA = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
HEAD_SHA = 'eb792525afa0d023934130c2527707392c77f45579bb2ab2b477b14381d63944'
REFERENCE_SHA = '193211d75dbbd45574873a5aabdd0ae736188d97e864e69862eb303e9d7da2a3'
MUTABLE = {'summary.json','run.json','progress.json','snapshot_seal.json'}
LIMITATIONS = [
    'The fixed backbone and support head already saw all support; this holdout isolates only the added residual.',
    'Mean-feature difference readout is not the original per-visit source inference.',
    'Seeds 42/43 are residual-feature seeds, not two formal source inference seeds.',
    'CE covers all57 classes; triplets only cover training classes with at least two physical rooms.',
    'ZIP seeks can decompress uninterpreted held bytes; held label values are never interpreted here.',
    'Engineering checks and response changes are not accuracy, effectiveness or research-goal completion.',
    'Cached support fitting costs do not measure end-to-end scene deployment.',
]


def need(ok,message):
    if not bool(ok): raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()


def array(x): return x.detach().cpu().contiguous().numpy() if hasattr(x,'detach') else np.asarray(x)


def load_npz(path):
    with np.load(path,allow_pickle=False) as f: result={k:f[k] for k in f.files}
    need(all(v.dtype.kind!='O' for v in result.values()),'object arrays forbidden'); return result


def pack_tree(value):
    arrays={}
    def visit(v):
        if isinstance(v,dict):
            need(all(isinstance(k,str) for k in v),'string state keys'); return {'dict':{k:visit(v[k]) for k in sorted(v)}}
        if isinstance(v,(list,tuple)): return {'tuple' if isinstance(v,tuple) else 'list':[visit(x) for x in v]}
        if v is None: return {'none':True}
        a=array(v); need(a.dtype.kind in 'biufcUS' and (a.dtype.kind not in 'fc' or np.isfinite(a).all()),'nonfinite/object state')
        key='array_%05d'%len(arrays); arrays[key]=a
        return {'array':key,'scalar':not isinstance(v,(np.ndarray,np.generic)) and not hasattr(v,'detach')}
    arrays['_structure_json']=np.asarray(json.dumps(visit(value),sort_keys=True,allow_nan=False)); return arrays


def unpack_tree(arrays):
    def visit(v):
        if 'dict' in v: return {k:visit(x) for k,x in v['dict'].items()}
        for kind in ('list','tuple'):
            if kind in v:
                items=[visit(x) for x in v[kind]]; return tuple(items) if kind=='tuple' else items
        if 'none' in v: return None
        a=arrays[v['array']].copy(); return a.item() if v['scalar'] else a
    return visit(json.loads(str(arrays['_structure_json'])))


def fingerprint(v):
    h=hashlib.sha256()
    for k,a in sorted(pack_tree(v).items()): h.update(k.encode()); h.update(a.dtype.str.encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def write(path,value,arrays=False,replace=False):
    path=Path(path); target=path.with_name(path.name+'.tmp') if replace else path
    if arrays: need(all(isinstance(v,np.ndarray) and v.dtype.kind!='O' for v in value.values()),'no-pickle NPZ arrays')
    with target.open('xb' if arrays else 'x',**({} if arrays else {'encoding':'utf-8'})) as f:
        if arrays: np.savez(f,**value)
        else: json.dump(value,f,indent=2,allow_nan=False); f.write('\n')
        f.flush(); os.fsync(f.fileno())
    if replace: os.replace(target,path)


class Terminal:
    def __init__(self,out,started=None):
        self.out,self.started=Path(out),time.monotonic() if started is None else started
        self.lock,self.expired,self.finished=threading.RLock(),threading.Event(),False
        self.secondary,self.cost=[],{}
    def check(self):
        need(not self.finished,'terminal already finished')
        if self.expired.is_set() or time.monotonic()-self.started>=INNER: raise TimeoutError('N21-A inner180 budget exhausted')
    def put(self,name,value,arrays=False,cleanup=False):
        with self.lock:
            need(Path(name).name==name and name not in MUTABLE,'immutable artifact name')
            if not cleanup: self.check()
            write(self.out/name,value,arrays)
    def progress(self,phase,index=0):
        with self.lock:
            self.check(); write(self.out/'progress.json',dict(status='running',phase=phase,index=index,total=8),replace=True)
    def expire(self,interrupt=None):
        with self.lock:
            if self.finished: return
            self.expired.set()
        if interrupt is None:
            import _thread
            interrupt=_thread.interrupt_main
        interrupt()
    def finish(self,result,error=None):
        with self.lock:
            if self.finished: return False
            if error is None:
                try: self.check(); need(result.get('fit_count')==8 and result.get('decision')=='engineering_only','incomplete engineering result'); verify_seal(self.out)
                except BaseException as problem: error=problem
            ok=error is None and not self.secondary
            record=dict(result,status='completed' if ok else 'timeout' if isinstance(error,TimeoutError) else 'failed',completed=ok,
                decision='engineering_only' if ok else 'stop',engineering_passed=ok,method_success=False,formal_eligible=False,
                automatic_next_stage=False,held_labels_interpreted=False,held_evaluation=False,query_labels_read=False,unlock_locked_validation=False,
                elapsed_seconds=time.monotonic()-self.started,secondary_errors=self.secondary.copy(),limitations=LIMITATIONS)
            if error is not None: record['primary_error']=dict(type=type(error).__name__,message=str(error),traceback=''.join(traceback.format_exception(type(error),error,error.__traceback__)))
            failures=[]
            for name in ('summary.json','run.json','progress.json'):
                try: write(self.out/name,record,replace=True)
                except BaseException as problem: failures.append(name+': '+repr(problem))
            if failures:
                self.secondary.extend(failures); record.update(status='failed',completed=False,decision='stop',engineering_passed=False,secondary_errors=self.secondary.copy())
                for name in ('summary.json','run.json','progress.json'):
                    try: write(self.out/name,record,replace=True)
                    except BaseException as problem: print('secondary terminal write: '+repr(problem),file=sys.stderr)
            self.finished=True; return bool(record['completed'])


def verify_seal(out):
    out=Path(out); receipt=json.loads((out/'snapshot_seal.json').read_text(encoding='utf-8'))
    need(receipt['status']=='sealed' and receipt['fit_count']==8 and not receipt['held_labels_interpreted'],'snapshot metadata')
    need(set(receipt['files']).isdisjoint(MUTABLE),'mutable files in snapshot')
    for name,digest in receipt['files'].items(): need(Path(name).name==name and not (out/name).is_symlink() and sha(out/name)==digest,'sealed artifact changed: '+name)
    need({p.name for p in out.iterdir() if p.name not in MUTABLE}==set(receipt['files']),'unsealed artifact present'); return receipt


def module(path,expected,name):
    raw=Path(path).read_bytes(); need(hashlib.sha256(raw).hexdigest()==expected,'operator SHA before import')
    result=ModuleType(name); result.__file__=str(path); sys.modules[name]=result
    exec(compile(raw,str(path),'exec'),result.__dict__); return result


def labels_at(path,mask):
    need(isinstance(mask,np.ndarray) and mask.dtype==bool and mask.ndim==1 and mask.any(),'train label mask'); selected=np.flatnonzero(mask)
    with zipfile.ZipFile(path) as archive,archive.open('label.npy') as stream:
        version=np.lib.format.read_magic(stream); need(version in ((1,0),(2,0)),'label format')
        header=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
        shape,fortran,dtype=header(stream); need(shape==mask.shape and not fortran and dtype.kind in 'iu','label schema')
        start=stream.tell(); result=np.empty(len(selected),np.int64); bounds=np.r_[0,np.flatnonzero(np.diff(selected)!=1)+1,len(selected)]
        for a,b in zip(bounds[:-1],bounds[1:]):
            if a==b: continue
            stream.seek(start+int(selected[a])*dtype.itemsize); raw=stream.read(int(b-a)*dtype.itemsize)
            need(len(raw)==(b-a)*dtype.itemsize,'truncated train labels'); result[a:b]=np.frombuffer(raw,dtype=dtype)
    need(np.all((result>=0)&(result<CLASSES)),'train label range/ignore forbidden'); return result


def source_gate(source,bank,meta):
    need(set(source)=={'row_index','scene','point_id','coord','feat','prob'},'label-free source fields')
    need(len(source['scene'])==ROWS and source['row_index'].dtype==np.int64 and np.array_equal(source['row_index'],np.arange(ROWS)),'row identity')
    for key in ('scene','point_id','coord','feat'):
        a,b=source[key],bank[key]; need(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),'source/bank byte identity: '+key)
    scene,ids,q,p0=(source[k] for k in ('scene','point_id','feat','prob'))
    need(scene.dtype.kind=='U' and ids.dtype==np.int64 and scene.shape==ids.shape==(ROWS,) and np.all(ids>=0) and len(set(zip(scene.tolist(),ids.tolist())))==ROWS,'unique raw identity')
    need(all(re.fullmatch(r'scene\d{4}_\d{2}',str(s)) for s in scene) and len(np.unique(scene))==SCANS,'scan inventory')
    need(source['coord'].dtype==np.float32 and source['coord'].shape==(ROWS,3) and np.isfinite(source['coord']).all() and q.dtype==np.float32 and q.shape==(ROWS,DIM) and np.isfinite(q).all(),'finite source geometry/features')
    need(p0.dtype==np.float32 and p0.shape==(ROWS,CLASSES) and np.isfinite(p0).all() and np.all((p0>=0)&(p0<=1)) and np.allclose(p0.sum(1),1,atol=1e-5,rtol=0),'source p0; do not normalize')
    need(meta['control_memory_sha256']==BANK_SHA and meta['control_nodes']==ROWS and meta['num_classes']==CLASSES and meta['num_base']==12 and set(meta['allowed_labels_by_scene'])==set(scene.tolist()),'authorization manifest')


def split_for(source):
    rooms=np.asarray([str(s)[:9] for s in source['scene']]); unique,count=np.unique(rooms,return_counts=True); need(len(unique)==ROOMS,'physical-room inventory')
    room=min(zip(count.tolist(),unique.tolist()))[1]; held=rooms==room
    return dict(row_index=source['row_index'].copy(),scene=source['scene'].copy(),point_id=source['point_id'].copy(),coord=source['coord'].copy(),room=rooms,
        train_mask=~held,held_mask=held,train_row=np.flatnonzero(~held),held_row=np.flatnonzero(held),held_room=np.asarray(room),room_inventory=unique,room_point_count=count)


def train_gate(source,split,y,meta):
    rows=split['train_row']; scene=source['scene'][rows]; rooms=split['room'][rows]
    for name in np.unique(scene): need(set(map(int,y[scene==name])).issubset(set(meta['allowed_labels_by_scene'][str(name)])),'unauthorized train label')
    need(np.array_equal(np.unique(y),np.arange(CLASSES)),'all57 training classes required')
    need(np.all(source['prob'][rows,y]>0),'legal training target p0=0')
    count=np.asarray([len(np.unique(rooms[y==c])) for c in range(CLASSES)],np.int64); eligible=np.flatnonzero(count>=2)
    need(len(eligible)>0,'no eligible cross-room metric class')
    weight=np.zeros(len(y),np.float64)
    for c in eligible:
        for room in np.unique(rooms[y==c]):
            local=(y==c)&(rooms==room); weight[local]=1./(len(eligible)*int(count[c])*int(local.sum()))
    need(abs(weight.sum()-1.)<=1e-12,'metric weight sum')
    return dict(row=rows.copy(),label=y.copy(),room=rooms.copy(),class_room_count=count,eligible_classes=eligible,metric_weight=weight)


def prepare(args,terminal):
    keys=('source_cache','bank','bank_manifest','head_state','operators','reference_operators','protocol','reference_state_42','reference_state_43')
    paths={k:Path(getattr(args,k)).absolute() for k in keys}; paths['worker']=Path(__file__).absolute()
    need(args.reference_operators_sha256==REFERENCE_SHA,'fixed N16 reference operator SHA')
    expected=dict(source_cache=SOURCE_SHA,bank=BANK_SHA,bank_manifest=MANIFEST_SHA,head_state=HEAD_SHA,operators=args.operators_sha256,
        reference_operators=REFERENCE_SHA,protocol=args.protocol_sha256,worker=args.worker_sha256,
        reference_state_42=args.reference_state_42_sha256,reference_state_43=args.reference_state_43_sha256)
    need(all(isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) for v in expected.values()),'full SHA bindings required')
    need(all(sha(paths[k])==v for k,v in expected.items()),'frozen input/code/protocol SHA mismatch')
    source,head=load_npz(paths['source_cache']),load_npz(paths['head_state']); need(paths['head_state'].stat().st_size==1111152,'frozen small head byte count')
    meta=json.loads(paths['bank_manifest'].read_text(encoding='utf-8'))
    with np.load(paths['bank'],allow_pickle=False) as f:
        need(set(f.files)=={'scene','point_id','coord','feat','label','patch'},'bank schema'); bank={k:f[k] for k in ('scene','point_id','coord','feat')}
    source_gate(source,bank,meta); split=split_for(source)
    terminal.put('inputs.npz',source,True); terminal.put('head_state.npz',head,True); terminal.put('split_identity.npz',split,True)
    terminal.put('input_identity.json',dict(inputs=expected,paths={k:str(v) for k,v in paths.items()},source_p0_normalized=False,module_seeds=list(SEEDS),formal_two_source_seeds=False,limitations=LIMITATIONS))
    terminal.put('split_seal.json',dict(status='sealed',labels_interpreted=False,inputs=expected,held_room=str(split['held_room']),
        files={n:sha(terminal.out/n) for n in ('inputs.npz','head_state.npz','split_identity.npz','input_identity.json')}))
    terminal.check(); need(sha(paths['bank'])==BANK_SHA,'bank changed before train labels'); y=labels_at(paths['bank'],split['train_mask'])
    training=train_gate(source,split,y,meta); terminal.put('training_inputs.npz',training,True)
    return dict(source=source,head_arrays=head,split=split,training=training,paths=paths,inputs=expected)


def rng_capture(torch,cuda=True): return dict(python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state().clone(),torch_cuda=torch.cuda.get_rng_state(0).clone() if cuda else None)


def rng_restore(torch,v,cuda=True):
    random.setstate(v['python']); np.random.set_state(v['numpy']); torch.set_rng_state(v['torch_cpu'])
    if cuda: torch.cuda.set_rng_state(v['torch_cuda'],0)


def backend_capture(torch):
    return dict(threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),dtype=torch.get_default_dtype(),matmul=torch.backends.cuda.matmul.allow_tf32,
        cudnn=torch.backends.cudnn.allow_tf32,enabled=torch.backends.cudnn.enabled,benchmark=torch.backends.cudnn.benchmark,cdeterministic=torch.backends.cudnn.deterministic,
        deterministic=torch.are_deterministic_algorithms_enabled(),warn=torch.is_deterministic_algorithms_warn_only_enabled())


@contextlib.contextmanager
def runtime_scope(torch,terminal,device='cuda:0'):
    cuda=device.startswith('cuda'); backend=backend_capture(torch); initial,primary=None,None
    try:
        if cuda:
            need(os.environ.get('CUDA_VISIBLE_DEVICES')=='7' and torch.cuda.is_available() and torch.cuda.device_count()==1,'only GPU7 visible')
            need(all(os.environ.get(k)=='4' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'CPU4 dispatch environment')
            torch.cuda.set_device(0); torch.cuda.init(); torch.cuda.reset_peak_memory_stats(0)
        initial=rng_capture(torch,cuda); terminal.put('rng_before.npz',pack_tree(initial),True)
        torch.set_num_threads(4); torch.set_default_dtype(torch.float64); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        terminal.put('runtime.json',dict(torch=str(torch.__version__),numpy=np.__version__,cuda=torch.version.cuda,device=device,dtype='float64',TF32=False,CPU4=True,interop_threads=backend['interop'],updates=200))
        yield
    except BaseException as problem: primary=problem; raise
    finally:
        errors=[]
        if cuda:
            try: terminal.cost.update(peak_allocated_bytes=int(torch.cuda.max_memory_allocated(0)),peak_reserved_bytes=int(torch.cuda.max_memory_reserved(0)))
            except BaseException as problem: errors.append(('memory',problem))
        for kind in ('rng','backend'):
            try:
                if kind=='rng' and initial is not None:
                    rng_restore(torch,initial,cuda); restored=rng_capture(torch,cuda); need(fingerprint(initial)==fingerprint(restored),'RNG restoration failed')
                    terminal.put('rng_restored.npz',pack_tree(restored),True,cleanup=True)
                if kind=='backend':
                    torch.set_num_threads(backend['threads']); torch.set_default_dtype(backend['dtype']); torch.backends.cuda.matmul.allow_tf32=backend['matmul']
                    for key,attr in (('cudnn','allow_tf32'),('enabled','enabled'),('benchmark','benchmark'),('cdeterministic','deterministic')): setattr(torch.backends.cudnn,attr,backend[key])
                    torch.use_deterministic_algorithms(backend['deterministic'],warn_only=backend['warn']); need(backend_capture(torch)==backend,'backend/intra restoration or interop changed')
                    terminal.put('restoration.json',dict(rng_restored=initial is not None,backend_restored=True,intra_restored=True,interop_unchanged=True),cleanup=True)
            except BaseException as problem: errors.append((kind,problem))
        terminal.secondary.extend(k+': '+repr(p) for k,p in errors)
        if errors and primary is None: raise errors[0][1]


def triplet_gate(triplets,training,feat):
    pack_tree(triplets); rows,y,rooms=(training[k] for k in ('row','label','room')); n=len(rows)
    for key,expected in (('row',rows),('label',y),('room',rooms),('eligible_classes',training['eligible_classes']),('class_room_count',training['class_room_count'])):
        need(np.array_equal(array(triplets[key]),expected),'triplet input/eligible identity: '+key)
    order=np.argsort(rows,kind='stable'); expected_anchor=order[np.isin(y[order],training['eligible_classes'])]
    anchor=array(triplets['anchor_index']); need(np.array_equal(anchor,expected_anchor) and np.array_equal(triplets['anchor_row'],rows[anchor]),'fixed canonical anchor rows')
    need(np.array_equal(triplets['excluded_classes'],np.setdiff1d(np.arange(CLASSES),training['eligible_classes'])),'excluded metric classes')
    need(np.allclose(triplets['metric_weight'],training['metric_weight'][anchor],atol=1e-15,rtol=0),'fixed class-room metric weights')
    need(np.array_equal(triplets['anchor_count_by_class'],np.bincount(y[anchor],minlength=CLASSES)),'anchor class count')
    shuffled=np.empty_like(y); shuffled[order]=np.random.Generator(np.random.PCG64(20261107)).permutation(y[order])
    need(np.array_equal(triplets['shuffled_label'],shuffled),'fixed canonical-row label permutation')
    q=np.asarray(feat,np.float64); norm=np.linalg.norm(q,axis=1); need(np.isfinite(q).all() and np.all(norm>0),'frozen feature zero/nonfinite norm')
    need(str(triplets['feature_sha256'])==hashlib.sha256(np.ascontiguousarray(q).tobytes()).hexdigest(),'triplet feature identity')
    unit=(q/norm[:,None])[order]; squared=np.square(unit).sum(1)
    for branch in BRANCHES[1:]:
        for kind in ('anchor','positive','negative'):
            index=array(triplets[branch+'_'+kind+'_index']); need(index.dtype==np.int64 and index.shape==anchor.shape and np.all((index>=0)&(index<n)),'triplet index bounds')
            need(np.array_equal(triplets[branch+'_'+kind+'_row'],rows[index]),'triplet bank row identity')
        ai,pi,ni=(array(triplets[branch+'_'+kind+'_index']) for kind in ('anchor','positive','negative'))
        used=shuffled if branch=='triplet_rowshuffle' else y
        need(np.array_equal(ai,anchor) and np.all(ai!=pi) and np.all(ai!=ni) and np.all(used[ai]==used[pi]) and np.all(used[ai]!=used[ni]),'fixed triplet same/different relation')
        if branch!='triplet_allroom': need(np.all(rooms[ai]!=rooms[pi]) and np.all(rooms[ai]!=rooms[ni]),'cross-room triplet relation')
    # Validate every nearest choice in bounded blocks, preserving smallest original-row tie order.
    for start in range(0,len(anchor),128):
        stop=min(start+128,len(anchor)); local=anchor[start:stop]; aunit=q[local]/norm[local,None]
        distance=np.square(aunit).sum(1)[:,None]+squared[None,:]-2*(aunit@unit.T)
        need(np.isfinite(distance).all() and distance.min()>=-1e-10,'nearest squared-distance roundoff'); np.maximum(distance,0.,out=distance)
        for branch in BRANCHES[1:]:
            used=shuffled if branch=='triplet_rowshuffle' else y
            allowed=local[:,None]!=order[None,:]
            if branch!='triplet_allroom': allowed &= rooms[local,None]!=rooms[None,order]
            same=used[local,None]==used[None,order]
            for kind,candidates in (('positive',allowed&same),('negative',allowed&~same)):
                need(np.all(candidates.any(1)),'fixed anchor lacks candidate')
                chosen=order[np.where(candidates,distance,np.inf).argmin(1)]
                need(np.array_equal(triplets[branch+'_'+kind+'_index'][start:stop],chosen),'nearest/tie bank-row rule failed')
    return dict(passed=True,anchor_count=len(anchor),eligible_classes=training['eligible_classes'].tolist(),nearest_checked='all anchors, canonical bank-row tie order')


def state_gate(result,branch,seed):
    pack_tree(result); need(all(k in result for k in ('state','scaler','featuremap','trace','diagnostics')),'fit result API')
    need(result['diagnostics']['updates']==200 and len(result['trace'])==201 and [int(t['step']) for t in result['trace']]==list(range(201)),'fixed200 update trace')
    state=result['state']; need(str(state['branch']) in (branch,'unconstrained') and int(state['seed'])==seed,'arm identity')
    for key,shape in (('A',(16,DIM)),('mu',(DIM,)),('U',(DIM,16)),('P',(DIM,DIM))): need(array(state[key]).dtype==np.float64 and array(state[key]).shape==shape,'float64 state '+key)
    need(np.array_equal(state['P'],np.eye(DIM)) and float(array(state['s']))>0,'unconstrained P and positive scale'); return state


def predict_gate(op,feat,p0,state,head,base):
    before=fingerprint(state); result=op.predict(feat,p0,state,head,base); need(fingerprint(state)==before,'predict mutated state'); pack_tree(result)
    prob,delta=array(result['prob']),array(result['delta']); need(prob.shape==p0.shape and delta.shape==feat.shape and delta.dtype==np.float64 and np.isfinite(prob).all() and np.isfinite(delta).all(),'finite prediction shape')
    need(np.all((prob>=0)&(prob<=1)) and np.all(prob[p0==0]==0),'source probability support')
    if not np.any(state['A']): need(prob.dtype==p0.dtype and prob.tobytes()==p0.tobytes() and not np.any(delta),'zeroA exact anchor')
    else: need(prob.dtype==np.float64 and np.allclose(prob.sum(1),1.,atol=1e-12,rtol=0),'float64 probability normalization')
    return prob,delta


def close(a,b,message):
    need(a.shape==b.shape and np.isfinite(a).all() and np.max(np.abs(a-b),initial=0)<=1e-10,message); return float(np.max(np.abs(a-b),initial=0))


def structural(op,feat,p0,state,head,base):
    q,p=feat[:16],p0[:16]; full,_=predict_gate(op,q,p,state,head,base); errors={}
    for chunk in (1,7,8):
        actual=np.concatenate([predict_gate(op,q[i:i+chunk],p[i:i+chunk],state,head,base)[0] for i in range(0,len(q),chunk)])
        errors['chunk%d'%chunk]=close(actual,full,'query batching gate')
    errors['reverse']=close(predict_gate(op,q[::-1].copy(),p[::-1].copy(),state,head,base)[0][::-1],full,'reverse query gate')
    order=np.random.Generator(np.random.PCG64(20261121)).permutation(CLASSES); movedhead=base.prepare_head(head,device=str(head['B'].device) if hasattr(head['B'],'device') else 'cpu',class_order=order)
    movedstate=copy.deepcopy(state); movedstate['head_order']=order.copy()
    errors['class_permutation']=close(predict_gate(op,q,p[:,order].copy(),movedstate,movedhead,base)[0],full[:,order],'joint class/head/p0 permutation gate')
    return dict(passed=True,max_absolute=errors,absolute_tolerance=1e-10)


def sync(torch,device):
    if device.startswith('cuda'): torch.cuda.synchronize(0)


def run_fits(data,terminal,op,base,torch,device='cuda:0'):
    source,split,training=(data[k] for k in ('source','split','training')); train,held=split['train_row'],split['held_row']
    q,p0=source['feat'][train],source['prob'][train]; head=base.prepare_head(data['head_arrays'],device=device)
    head_before=fingerprint(head); raw_before=fingerprint(data['head_arrays']); tick=time.perf_counter()
    triplets=op.prepare_triplets(q,training['label'],training['room'],train.copy()); triplet_gate(triplets,training,q)
    terminal.cost['triplet_prepare_seconds']=time.perf_counter()-tick; terminal.put('triplets.npz',pack_tree(triplets),True); triplet_before=fingerprint(triplets)
    records=[]; shared={}
    for seed in SEEDS:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if device.startswith('cuda'): torch.cuda.manual_seed(seed)
        start=rng_capture(torch,device.startswith('cuda')); terminal.put('rng_seed%d_start.npz'%seed,pack_tree(start),True)
        for branch in BRANCHES:
            terminal.check(); rng_restore(torch,start,device.startswith('cuda')); sync(torch,device); tick=time.perf_counter()
            result=op.fit_one(q,p0,training['label'],training['room'],train.copy(),head,branch,seed,base,triplets=triplets,device=device)
            sync(torch,device); fit_seconds=time.perf_counter()-tick; terminal.cost.setdefault('arms',[]).append(dict(seed=seed,branch=branch,training_seconds=fit_seconds))
            terminal.check(); state=state_gate(result,branch,seed); tag='%d_%s'%(seed,branch)
            need(fingerprint(head)==head_before and fingerprint(data['head_arrays'])==raw_before and fingerprint(triplets)==triplet_before,'fit mutated frozen head/triplets')
            current=fingerprint({k:state[k] for k in ('mu','s','U')})
            if seed in shared: need(shared[seed]==current,'branches must share scaler/U')
            shared[seed]=current; terminal.put('state_'+tag+'.npz',pack_tree(result),True)
            terminal.put('trace_'+tag+'.json',dict(seed=seed,branch=branch,initial=result['trace'][0],final=result['trace'][-1],full_trace_in='state_'+tag+'.npz'))
            tick=time.perf_counter(); zero=copy.deepcopy(state); zero['A']=np.zeros_like(state['A']); predict_gate(op,source['feat'][held],source['prob'][held],zero,head,base)
            prob,delta=predict_gate(op,source['feat'][held],source['prob'][held],state,head,base); ce=None
            if branch=='ce_only':
                reference=load_npz(data['paths']['reference_state_'+str(seed)]); reference=unpack_tree(reference) if '_structure_json' in reference else reference
                reference=reference['state'] if 'state' in reference else reference
                ce={k:close(array(state[k]),array(reference[k]),'CE_only/reference state '+k) for k in ('A','mu','s','U','P','head_order')}
                expected=array(base.predict(source['feat'][held],source['prob'][held],reference,head)['prob']); ce['probability']=close(prob,expected,'CE_only/reference probability')
            structure=structural(op,source['feat'][held],source['prob'][held],state,head,base) if branch=='triplet_crossroom' else None
            need(fingerprint(head)==head_before and fingerprint(data['head_arrays'])==raw_before,'prediction mutated frozen head')
            terminal.put('predictions_'+tag+'.npz',dict(row_index=held.copy(),scene=source['scene'][held].copy(),point_id=source['point_id'][held].copy(),
                source_prob=source['prob'][held].copy(),prob=prob.astype(np.float64),delta=delta.copy(),branch=np.asarray(branch),seed=np.asarray(seed,np.int64)),True)
            sync(torch,device); seconds=time.perf_counter()-tick; terminal.cost['arms'][-1]['prediction_seconds']=seconds
            record=dict(seed=seed,branch=branch,finite=True,zeroA_exact=True,CE_reference=ce,structural=structure,training_seconds=fit_seconds,prediction_seconds=seconds)
            terminal.put('gates_'+tag+'.json',record); records.append(record); terminal.progress('arm_prediction_saved',len(records))
    need(len(records)==8,'all8 finite fits required'); terminal.put('gates.json',dict(arms=records,head_unchanged=True,triplets_unchanged=True,held_labels_interpreted=False)); return records


def gpu_statistics():
    r=subprocess.run(['nvidia-smi','--id=7','--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=3)
    return dict(csv=r.stdout.strip(),captured_unix=time.time())


def execute(args,terminal):
    primary=None
    try:
        tick=time.perf_counter(); data=prepare(args,terminal); terminal.cost['input_prepare_seconds']=time.perf_counter()-tick
        import torch
        with runtime_scope(torch,terminal):
            base=module(data['paths']['reference_operators'],REFERENCE_SHA,'_n21_frozen_N16'); op=module(data['paths']['operators'],data['inputs']['operators'],'_n21_frozen_triplet')
            terminal.put('gpu_before.json',gpu_statistics()); records=run_fits(data,terminal,op,base,torch); terminal.put('gpu_after.json',gpu_statistics())
        terminal.check(); need(all(sha(data['paths'][k])==v for k,v in data['inputs'].items()),'input/code changed during run')
        total=sum(r['training_seconds'] for r in records); terminal.cost.update(fit_total_seconds=total,predict_total_seconds=sum(r['prediction_seconds'] for r in records),
            estimated_191fold_fit_seconds=191*total,full_B_fit_budget_feasible=191*total<=7200,reference_additional_fits=0,elapsed_before_seal_seconds=time.monotonic()-terminal.started)
        terminal.put('cost.json',terminal.cost); names=sorted(p.name for p in terminal.out.iterdir() if p.name not in MUTABLE)
        terminal.check(); write(terminal.out/'snapshot_seal.json',dict(status='sealed',inputs=data['inputs'],fit_count=8,held_labels_interpreted=False,held_evaluation=False,files={n:sha(terminal.out/n) for n in names}))
        verify_seal(terminal.out); return dict(decision='engineering_only',fit_count=8,held_room=str(data['split']['held_room']),full_B_fit_budget_feasible=191*total<=7200,snapshot_seal_sha256=sha(terminal.out/'snapshot_seal.json'))
    except BaseException as problem: primary=problem; raise
    finally:
        if primary is not None:
            try: terminal.cost.update(partial=True,elapsed_seconds=time.monotonic()-terminal.started); terminal.put('failure_cost.json',terminal.cost,cleanup=True)
            except BaseException as problem: terminal.secondary.append('failure cost: '+repr(problem))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source-cache','bank','bank-manifest','head-state','operators','operators-sha256','reference-operators','reference-operators-sha256',
                'reference-state-42','reference-state-42-sha256','reference-state-43','reference-state-43-sha256','protocol','protocol-sha256','worker-sha256','out-dir'): p.add_argument('--'+key,required=True)
    return p


def main(argv=None):
    args=parser().parse_args(argv); out=Path(args.out_dir).absolute(); need(not out.exists(),'fresh output required'); out.mkdir(parents=True,exist_ok=False)
    terminal=Terminal(out,started=_ENTRY if argv is None else None); timer=threading.Timer(max(.001,INNER-(time.monotonic()-terminal.started)),terminal.expire); timer.daemon=True; timer.start(); result,error={},None
    try: terminal.check(); result=execute(args,terminal); terminal.check()
    except BaseException as problem:
        error=TimeoutError('N21-A inner180 budget exhausted') if isinstance(problem,KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem: error.__traceback__=problem.__traceback__
    finally: timer.cancel(); completed=terminal.finish(result,error)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error,TimeoutError) else 1


if __name__=='__main__': raise SystemExit(main())
