#!/usr/bin/env python3
"""Fixed full-support CE and half-strength seven-scene prediction; never read query GT."""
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
import zipfile
import numpy as np
sys.dont_write_bytecode = True

ROWS, SCANS, ROOMS, CLASSES, DIM, INNER, CHUNK = 7135, 237, 191, 57, 256, 600, 8192
SEEDS = (42, 43)
SCENES = ('scene0392_00','scene0181_01','scene0276_00','scene0445_01','scene0336_01','scene0656_01','scene0617_00')
BRANCHES = ('source','CE42_half','CE42_full','CE43_half','CE43_full')
SOURCE_SHA = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
HEAD_SHA = 'eb792525afa0d023934130c2527707392c77f45579bb2ab2b477b14381d63944'
HEAD_BYTES = 1111152
OPS_SHA = '193211d75dbbd45574873a5aabdd0ae736188d97e864e69862eb303e9d7da2a3'
DEV_SHA = '329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
REGISTRATION_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
MUTABLE = {'summary.json','run.json','progress.json','prediction_seal.json'}
LIMITATIONS = [
    'The frozen source backbone and support head have already seen the complete support set.',
    'These seven development scans are train-origin, not unseen training-data generalization.',
    'Only base targets are authorized for separate evaluation; do not claim novel IoU or HM.',
    'Residual feature seeds 42/43 use the same source inference seed 20261106, not formal two-source seeds.',
    'Mean-feature residual readout is not per-visit source inference; half strength scales A, not probabilities.',
    'A development prediction is not full validation or formal effectiveness evidence.',
]


def need(ok,message):
    if not bool(ok): raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()


def array(v): return v.detach().cpu().contiguous().numpy() if hasattr(v,'detach') else np.asarray(v)


def load_npz(path):
    with np.load(path,allow_pickle=False) as f: result={k:f[k] for k in f.files}
    need(all(v.dtype.kind!='O' for v in result.values()),'object array forbidden'); return result


def pack_tree(value):
    arrays={}
    def visit(v):
        if isinstance(v,dict):
            need(all(isinstance(k,str) for k in v),'state dictionary string keys'); return {'dict':{k:visit(v[k]) for k in sorted(v)}}
        if isinstance(v,(tuple,list)): return {'tuple' if isinstance(v,tuple) else 'list':[visit(x) for x in v]}
        if v is None: return {'none':True}
        a=array(v); need(a.dtype.kind in 'biufcUS' and (a.dtype.kind not in 'fc' or np.isfinite(a).all()),'nonfinite/object state')
        key='array_%05d'%len(arrays); arrays[key]=a
        return {'array':key,'scalar':not isinstance(v,(np.ndarray,np.generic)) and not hasattr(v,'detach')}
    arrays['_structure_json']=np.asarray(json.dumps(visit(value),sort_keys=True,allow_nan=False)); return arrays


def unpack_tree(arrays):
    def visit(v):
        if 'dict' in v: return {k:visit(x) for k,x in v['dict'].items()}
        for kind in ('tuple','list'):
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
    if arrays: need(all(isinstance(v,np.ndarray) and v.dtype.kind!='O' for v in value.values()),'NPZ arrays only; no pickle')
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
        if self.expired.is_set() or time.monotonic()-self.started>=INNER: raise TimeoutError('development inner600 budget exhausted')
    def put(self,name,value,arrays=False,cleanup=False):
        with self.lock:
            need(Path(name).name==name and name not in MUTABLE,'immutable artifact name')
            if not cleanup: self.check()
            write(self.out/name,value,arrays)
    def progress(self,phase,index,total):
        with self.lock:
            self.check(); write(self.out/'progress.json',dict(status='running',phase=phase,index=index,total=total,elapsed_seconds=time.monotonic()-self.started),replace=True)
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
                try: self.check(); need(result.get('fit_count')==2 and result.get('scene_count')==len(SCENES),'incomplete fits/scenes'); verify_seal(self.out)
                except BaseException as problem: error=problem
            ok=error is None and not self.secondary
            record=dict(result,status='completed' if ok else 'timeout' if isinstance(error,TimeoutError) else 'failed',completed=ok,
                decision='predictions_sealed' if ok else 'stop',query_labels_read=False,query_targets_read=False,evaluation_performed=False,
                automatic_next_stage=False,formal_eligible=False,method_success=False,novel_HM_reported=False,
                elapsed_seconds=time.monotonic()-self.started,secondary_errors=self.secondary.copy(),limitations=LIMITATIONS)
            if error is not None: record['primary_error']=dict(type=type(error).__name__,message=str(error),traceback=''.join(traceback.format_exception(type(error),error,error.__traceback__)))
            failures=[]
            for name in ('summary.json','run.json','progress.json'):
                try: write(self.out/name,record,replace=True)
                except BaseException as problem: failures.append(name+': '+repr(problem))
            if failures:
                self.secondary.extend(failures); record.update(status='failed',completed=False,decision='stop',secondary_errors=self.secondary.copy())
                for name in ('summary.json','run.json','progress.json'):
                    try: write(self.out/name,record,replace=True)
                    except BaseException as problem: print('terminal secondary failure: '+repr(problem),file=sys.stderr)
            self.finished=True; return bool(record['completed'])


def verify_seal(out):
    out=Path(out); receipt=json.loads((out/'prediction_seal.json').read_text(encoding='utf-8'))
    need(receipt['schema_version']==1 and receipt['status']=='sealed' and receipt['branches']==list(BRANCHES) and not receipt['query_labels_read'],'prediction seal metadata')
    need(set(receipt['files']).isdisjoint(MUTABLE),'mutable files in seal')
    for name,digest in receipt['files'].items(): need(Path(name).name==name and not (out/name).is_symlink() and sha(out/name)==digest,'sealed artifact changed: '+name)
    need({p.name for p in out.iterdir() if p.name not in MUTABLE}==set(receipt['files']),'unsealed artifact present')
    need(len(receipt['scene_predictions'])==len(SCENES),'incomplete scene predictions'); return receipt


def module(path,expected):
    raw=Path(path).read_bytes(); need(hashlib.sha256(raw).hexdigest()==expected,'N16 operator SHA before import')
    result=ModuleType('_practical_frozen_N16'); result.__file__=str(path); sys.modules[result.__name__]=result
    exec(compile(raw,str(path),'exec'),result.__dict__); return result


def labels_at(path):
    with zipfile.ZipFile(path) as archive,archive.open('label.npy') as stream:
        version=np.lib.format.read_magic(stream); need(version in ((1,0),(2,0)),'support label format')
        header=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
        shape,fortran,dtype=header(stream); need(shape==(ROWS,) and not fortran and dtype.kind in 'iu','support label schema')
        raw=stream.read(ROWS*dtype.itemsize); need(len(raw)==ROWS*dtype.itemsize,'truncated support labels')
        labels=np.frombuffer(raw,dtype=dtype).astype(np.int64)
    need(np.all((labels>=0)&(labels<CLASSES)),'support label range/ignore forbidden'); return labels


def source_gate(source,bank,meta):
    need(set(source)=={'row_index','scene','point_id','coord','feat','prob'},'label-free source fields')
    need(len(source['scene'])==ROWS and source['row_index'].dtype==np.int64 and np.array_equal(source['row_index'],np.arange(ROWS)),'source row identity')
    for key in ('scene','point_id','coord','feat'):
        a,b=source[key],bank[key]; need(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),'source/bank identity: '+key)
    scene,ids,q,p0=(source[k] for k in ('scene','point_id','feat','prob'))
    need(scene.dtype.kind=='U' and ids.dtype==np.int64 and scene.shape==ids.shape==(ROWS,) and np.all(ids>=0) and len(set(zip(scene.tolist(),ids.tolist())))==ROWS,'unique support point identity')
    need(all(re.fullmatch(r'scene\d{4}_\d{2}',str(s)) for s in scene) and len(np.unique(scene))==SCANS and len({str(s)[:9] for s in scene})==ROOMS,'support scan/room inventory')
    need(source['coord'].dtype==np.float32 and source['coord'].shape==(ROWS,3) and np.isfinite(source['coord']).all() and q.dtype==np.float32 and q.shape==(ROWS,DIM) and np.isfinite(q).all(),'support geometry/features')
    need(p0.dtype==np.float32 and p0.shape==(ROWS,CLASSES) and np.isfinite(p0).all() and np.all((p0>=0)&(p0<=1)) and np.allclose(p0.sum(1),1,atol=1e-5,rtol=0),'support p0 must remain unchanged')
    need(meta['control_memory_sha256']==BANK_SHA and meta['control_nodes']==ROWS and meta['num_classes']==CLASSES and meta['num_base']==12 and set(meta['allowed_labels_by_scene'])==set(scene.tolist()),'support authorization manifest')
    need(meta['config_sha256']==CONFIG_SHA and meta['checkpoint_sha256']==CHECKPOINT_SHA and meta['feature_io_sha256']==EXTRACTOR_SHA and
         meta['model_sha256_before']==meta['model_sha256_after']==MODEL_SHA and meta['seed']==20261106,'frozen support source recipe')


def support_labels(source,labels,meta):
    scene=source['scene']; rooms=np.asarray([str(s)[:9] for s in scene]); need(labels.shape==(ROWS,) and labels.dtype==np.int64,'support label axes')
    for name in np.unique(scene): need(set(map(int,labels[scene==name])).issubset(set(meta['allowed_labels_by_scene'][str(name)])),'unauthorized support label')
    need(np.array_equal(np.unique(labels),np.arange(CLASSES)),'all57 classes required')
    need(np.all(source['prob'][np.arange(ROWS),labels]>0),'legal support target p0=0')
    weight=np.empty(ROWS,np.float64); class_room_count=np.empty(CLASSES,np.int64)
    for c in range(CLASSES):
        names=np.unique(rooms[labels==c]); class_room_count[c]=len(names)
        for room in names:
            selected=(labels==c)&(rooms==room); weight[selected]=1./(CLASSES*len(names)*int(selected.sum()))
    need(np.allclose(np.bincount(labels,weights=weight,minlength=CLASSES),1./CLASSES,atol=1e-14,rtol=0),'class/room/point weight')
    return dict(row_index=np.arange(ROWS,dtype=np.int64),label=labels.copy(),scene=scene.copy(),room=rooms,weight=weight,class_room_count=class_room_count)


def recipe_gate(run,query_manifest,root):
    identity=run['identity']; need(run['status']=='completed' and identity['partition']=='development' and identity['split']=='train' and identity['seed']==20261106,'dev run recipe')
    need(run['model_sha256_before']==run['model_sha256_after']==identity['model_sha256']==MODEL_SHA and identity['bank_manifest_sha256']==MANIFEST_SHA,'dev model/support identity')
    need(EXTRACTOR_SHA in identity['source_sha256'].values() and all(v in identity['resource_sha256'].values() for v in (CONFIG_SHA,CHECKPOINT_SHA,REGISTRATION_SHA,BANK_SHA)),'fixed extractor/config/checkpoint/registration recipe')
    need(query_manifest['schema_version']==1 and query_manifest['partition']=='development' and query_manifest['split']=='train' and
         query_manifest['num_classes']==57 and query_manifest['num_base']==12 and query_manifest['source_seed']==20261106,'query manifest recipe')
    need(query_manifest['dev_run_sha256']==DEV_SHA and query_manifest['dev_identity_sha256']==run['identity_sha256'] and query_manifest['source_model_sha256']==MODEL_SHA,'query manifest/dev identity')
    need(Path(query_manifest['dev_root']).resolve()==root.resolve(),'query manifest dev root')
    entries=query_manifest['scenes']; need(tuple(x['scene'] for x in entries)==SCENES and tuple(x['scene'] for x in identity['scenes'])==SCENES,'fixed seven-scene order')
    need(set(run['scene_commit_sha256'])==set(SCENES),'fixed seven commits')
    for item in entries:
        scene=item['scene']; folder=(root/'scenes'/scene).resolve()
        need(Path(item['query_path']).resolve()==folder/'query.npz' and Path(item['commit_path']).resolve()==folder/'commit.json','fixed per-scene query/commit paths')
        need(item['commit_sha256']==run['scene_commit_sha256'][scene] and re.fullmatch('[0-9a-f]{64}',item['query_sha256']) and type(item['n_points']) is int and item['n_points']>0,'scene manifest digests/count')
    return entries


def prepare(args,terminal):
    paths={k:Path(getattr(args,k)).absolute() for k in ('source_cache','bank','bank_manifest','head_state','reference_operators','query_manifest','protocol')}
    paths['dev_run']=Path(args.dev_root).absolute()/'run.json'; paths['worker']=Path(__file__).absolute()
    need(args.reference_operators_sha256==OPS_SHA and args.dev_run_sha256==DEV_SHA,'fixed N16/dev SHA')
    expected=dict(source_cache=SOURCE_SHA,bank=BANK_SHA,bank_manifest=MANIFEST_SHA,head_state=HEAD_SHA,reference_operators=OPS_SHA,
        dev_run=DEV_SHA,query_manifest=args.query_manifest_sha256,protocol=args.protocol_sha256,worker=args.worker_sha256)
    need(all(isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) for v in expected.values()),'full input/code/protocol SHA bindings')
    need(all(sha(paths[k])==v for k,v in expected.items()),'fixed input/code/protocol SHA mismatch')
    source,head=load_npz(paths['source_cache']),load_npz(paths['head_state']); need(paths['head_state'].stat().st_size==HEAD_BYTES,'fixed head byte count')
    meta=json.loads(paths['bank_manifest'].read_text(encoding='utf-8')); run=json.loads(paths['dev_run'].read_text(encoding='utf-8'))
    manifest=json.loads(paths['query_manifest'].read_text(encoding='utf-8')); entries=recipe_gate(run,manifest,Path(args.dev_root))
    with np.load(paths['bank'],allow_pickle=False) as bank:
        need(set(bank.files)=={'scene','point_id','coord','feat','label','patch'},'support bank schema'); identity={k:bank[k] for k in ('scene','point_id','coord','feat')}
    source_gate(source,identity,meta); terminal.put('support_inputs.npz',source,True); terminal.put('head_state.npz',head,True)
    terminal.put('input_identity.json',dict(inputs=expected,paths={k:str(v) for k,v in paths.items()},source_seed=20261106,residual_seeds=list(SEEDS),
        source_p0_normalized=False,query_labels_read=False,query_targets_read=False,limitations=LIMITATIONS))
    terminal.check(); need(sha(paths['bank'])==BANK_SHA,'bank changed before support labels'); labels=labels_at(paths['bank']); training=support_labels(source,labels,meta)
    terminal.put('support_training.npz',training,True)
    return dict(source=source,head_arrays=head,training=training,paths=paths,inputs=expected,run=run,entries=entries)


def query_gate(query,n):
    need(set(query)=={'point_id','coord','feat','prob'},'query only identity/geometry/feature/probability')
    ids,coord,feat,p0=(query[k] for k in ('point_id','coord','feat','prob'))
    need(ids.dtype==np.int64 and ids.shape==(n,) and np.array_equal(ids,np.arange(n)),'query raw point_id order/range')
    for key,value,shape in (('coord',coord,(n,3)),('feat',feat,(n,DIM)),('prob',p0,(n,CLASSES))):
        need(value.dtype==np.float32 and value.shape==shape and np.isfinite(value).all(),'query finite float32 '+key)
    need(np.all((p0>=0)&(p0<=1)) and np.allclose(p0.sum(1),1.,atol=1e-5,rtol=0),'query p0 unmodified and normalized tolerance')


def read_scene(entry,run,terminal):
    scene=entry['scene']; query_path,commit_path=(Path(entry[k]) for k in ('query_path','commit_path'))
    need(not query_path.is_symlink() and not commit_path.is_symlink() and sha(commit_path)==entry['commit_sha256'],'fixed scene commit SHA')
    commit=json.loads(commit_path.read_text(encoding='utf-8'))
    need(commit['status']=='committed' and commit['scene']==scene and commit['physical_room']==scene[:9] and
         commit['identity_sha256']==run['identity_sha256'] and commit['n_points']==entry['n_points'] and
         commit['files']['query.npz']==entry['query_sha256'],'scene commit/query/source identity')
    terminal.check(); need(sha(query_path)==entry['query_sha256'],'query SHA before loading')
    with np.load(query_path,allow_pickle=False) as f:
        need(set(f.files)=={'point_id','coord','feat','prob'},'query NPZ whitelist'); query={k:f[k] for k in ('point_id','coord','feat','prob')}
    query_gate(query,entry['n_points']); return query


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
        terminal.put('runtime.json',dict(torch=str(torch.__version__),numpy=np.__version__,cuda=torch.version.cuda,device=device,dtype='float64',TF32=False,
            CPU_threads=4,interop_threads=backend['interop'],fit_updates=200,query_chunk=CHUNK,residual_seeds=list(SEEDS),source_seed=20261106))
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
                    rng_restore(torch,initial,cuda); restored=rng_capture(torch,cuda); need(fingerprint(initial)==fingerprint(restored),'RNG restoration failed'); terminal.put('rng_restored.npz',pack_tree(restored),True,cleanup=True)
                if kind=='backend':
                    torch.set_num_threads(backend['threads']); torch.set_default_dtype(backend['dtype']); torch.backends.cuda.matmul.allow_tf32=backend['matmul']
                    for key,attr in (('cudnn','allow_tf32'),('enabled','enabled'),('benchmark','benchmark'),('cdeterministic','deterministic')): setattr(torch.backends.cudnn,attr,backend[key])
                    torch.use_deterministic_algorithms(backend['deterministic'],warn_only=backend['warn']); need(backend_capture(torch)==backend,'backend/intra restoration or interop changed')
                    terminal.put('restoration.json',dict(rng_restored=initial is not None,backend_restored=True,intra_restored=True,interop_unchanged=True),cleanup=True)
            except BaseException as problem: errors.append((kind,problem))
        terminal.secondary.extend(k+': '+repr(p) for k,p in errors)
        if errors and primary is None: raise errors[0][1]


def sync(torch,device):
    if device.startswith('cuda'): torch.cuda.synchronize(0)


def fit_states(data,terminal,op,torch,device='cuda:0'):
    source,training=data['source'],data['training']; head=op.prepare_head(data['head_arrays'],device=device)
    before=fingerprint(head); raw_before=fingerprint(data['head_arrays']); input_before=fingerprint((source,training)); states={}
    for seed in SEEDS:
        terminal.check(); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if device.startswith('cuda'): torch.cuda.manual_seed(seed)
        terminal.put('rng_seed%d_start.npz'%seed,pack_tree(rng_capture(torch,device.startswith('cuda'))),True)
        sync(torch,device); tick=time.perf_counter()
        result=op.fit_one(source['feat'],source['prob'],training['label'],training['room'],head,'unconstrained',seed,device=device)
        sync(torch,device); seconds=time.perf_counter()-tick; terminal.cost.setdefault('fits',[]).append(dict(seed=seed,seconds=seconds))
        terminal.check(); pack_tree(result); need(all(k in result for k in ('state','scaler','featuremap','trace','diagnostics')),'N16 fit result API')
        need(result['diagnostics']['updates']==200 and len(result['trace'])==201 and [int(v['step']) for v in result['trace']]==list(range(201)),'200 updates/201 trace')
        state=result['state']; need(str(state['branch'])=='unconstrained' and int(state['seed'])==seed and np.array_equal(state['P'],np.eye(DIM)), 'fixed CE state')
        need(array(state['A']).dtype==np.float64 and array(state['A']).shape==(16,DIM) and float(array(state['s']))>0,'finite float64 CE state')
        need(fingerprint(head)==before and fingerprint(data['head_arrays'])==raw_before,'fit mutated frozen source head')
        need(fingerprint((source,training))==input_before,'fit mutated full-support inputs')
        terminal.put('state_%d_full.npz'%seed,pack_tree(result),True); states[seed]=state
        terminal.put('trace_%d.json'%seed,dict(seed=seed,initial=result['trace'][0],final=result['trace'][-1],full_trace_in='state_%d_full.npz'%seed,training_seconds=seconds))
        terminal.progress('fit',len(states),2)
    return head,states


def predict_gate(op,feat,p0,state,head):
    result=op.predict(feat,p0,state,head); prob,delta=array(result['prob']),array(result['delta'])
    need(prob.shape==p0.shape and delta.shape==feat.shape and delta.dtype==np.float64 and np.isfinite(prob).all() and np.isfinite(delta).all(),'finite prediction schema')
    need(np.all((prob>=0)&(prob<=1)) and np.all(prob[p0==0]==0),'p0 zero-support semantics')
    if not np.any(state['A']): need(prob.dtype==p0.dtype and prob.tobytes()==p0.tobytes() and not np.any(delta),'zero-A source exact bytes')
    else: need(prob.dtype==np.float64 and np.allclose(prob.sum(1),1.,atol=1e-12,rtol=0),'finite normalized adapted output')
    return prob,delta


def sample_gate(op,query,head,states):
    n=min(16,len(query['point_id'])); q,p0=query['feat'][:n],query['prob'][:n]
    probabilities=[p0.astype(np.float64)]; deltas=[np.zeros_like(q,np.float64)]; checks={}
    for seed in SEEDS:
        full=states[seed]; zero=copy.deepcopy(full); zero['A']=np.zeros_like(full['A'])
        anchor,_=predict_gate(op,q,p0,zero,head); need(anchor.dtype==p0.dtype and anchor.tobytes()==p0.tobytes(),'source anchor')
        for factor,label in ((.5,'half'),(1.,'full')):
            state=copy.deepcopy(full); state['A']=full['A']*factor
            prob,delta=predict_gate(op,q,p0,state,head); probabilities.append(prob.astype(np.float64)); deltas.append(delta)
            errors=[]
            for chunk in (1,7,8):
                parts=np.concatenate([predict_gate(op,q[i:i+chunk],p0[i:i+chunk],state,head)[0] for i in range(0,n,chunk)])
                errors.append(float(np.max(np.abs(parts-prob),initial=0)))
            reverse=predict_gate(op,q[::-1].copy(),p0[::-1].copy(),state,head)[0][::-1]
            errors.append(float(np.max(np.abs(reverse-prob),initial=0))); need(max(errors)<=1e-10,'query chunk/reverse probability gate')
            checks['CE%d_%s'%(seed,label)]=dict(chunk1=errors[0],chunk7=errors[1],chunk8=errors[2],reverse=errors[3])
    return dict(point_id=query['point_id'][:n].copy(),coord=query['coord'][:n].copy(),feat=q.copy(),source_prob=p0.copy(),
        prob=np.asarray(probabilities),delta=np.asarray(deltas),branches=np.asarray(BRANCHES)),checks


def predict_scenes(data,terminal,op,torch,head,states,device='cuda:0'):
    head_before=fingerprint(head); state_before={s:fingerprint(states[s]) for s in SEEDS}; records=[]
    for si,entry in enumerate(data['entries']):
        terminal.check(); tick=time.perf_counter(); query=read_scene(entry,data['run'],terminal); read_seconds=time.perf_counter()-tick
        scene,n=entry['scene'],entry['n_points']; scene_tick=time.perf_counter(); query_before=fingerprint(query)
        sample_tick=time.perf_counter(); sample,checks=sample_gate(op,query,head,states); sample_seconds=time.perf_counter()-sample_tick
        predictions=np.empty((len(BRANCHES),n),np.uint8); predictions[0]=query['prob'].argmax(1).astype(np.uint8)
        durations=[]
        for seed in SEEDS:
            for factor in (.5,1.):
                state=copy.deepcopy(states[seed]); state['A']=states[seed]['A']*factor; branch=1+len(durations)
                sync(torch,device); start=time.perf_counter()
                for i in range(0,n,CHUNK):
                    terminal.check(); prob,_=predict_gate(op,query['feat'][i:i+CHUNK],query['prob'][i:i+CHUNK],state,head)
                    predictions[branch,i:i+len(prob)]=prob.argmax(1).astype(np.uint8)
                sync(torch,device); durations.append(dict(branch=BRANCHES[branch],seconds=time.perf_counter()-start))
        need(fingerprint(head)==head_before and all(fingerprint(states[s])==state_before[s] for s in SEEDS),'scene prediction mutated frozen head/state')
        need(fingerprint(query)==query_before,'scene prediction mutated query inputs')
        need(sha(entry['query_path'])==entry['query_sha256'] and sha(entry['commit_path'])==entry['commit_sha256'],'query/commit changed during prediction')
        name='predictions_'+scene+'.npz'; terminal.put(name,dict(scene=np.asarray(scene),point_id=query['point_id'].copy(),pred=predictions,branches=np.asarray(BRANCHES)),True)
        terminal.put('sample_'+scene+'.npz',sample,True); terminal.put('checks_'+scene+'.json',dict(source_zero_anchor_exact=True,half_is_scaled_parameter=True,
            query_chunk=CHUNK,chunk_reverse_maxabs=checks,query_labels_read=False,query_targets_read=False))
        records.append(dict(scene=scene,n_points=n,path=name,sha256=sha(terminal.out/name)))
        terminal.cost.setdefault('scenes',[]).append(dict(scene=scene,query_read_seconds=read_seconds,sample_checks_seconds=sample_seconds,branch_prediction_seconds=durations,
            scene_prediction_and_save_seconds=time.perf_counter()-scene_tick))
        del query,predictions,sample; terminal.progress('scene_predictions',si+1,len(data['entries']))
    return records


def gpu_statistics():
    r=subprocess.run(['nvidia-smi','--id=7','--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=3)
    return dict(csv=r.stdout.strip(),captured_unix=time.time())


def execute(args,terminal):
    primary=None
    try:
        tick=time.perf_counter(); data=prepare(args,terminal); terminal.cost['input_prepare_seconds']=time.perf_counter()-tick
        terminal.check(); tick=time.perf_counter(); import torch
        terminal.cost['torch_import_seconds']=time.perf_counter()-tick
        with runtime_scope(torch,terminal):
            op=module(data['paths']['reference_operators'],OPS_SHA); terminal.put('gpu_before.json',gpu_statistics())
            head,states=fit_states(data,terminal,op,torch); records=predict_scenes(data,terminal,op,torch,head,states)
            terminal.put('gpu_after.json',gpu_statistics())
        terminal.check(); need(all(sha(data['paths'][k])==v for k,v in data['inputs'].items()),'fixed input changed during run')
        terminal.cost.update(fit_total_seconds=sum(v['seconds'] for v in terminal.cost['fits']),elapsed_before_seal_seconds=time.monotonic()-terminal.started,
            source_extraction_executed=False,source_extraction_cost_included=False,cost_scope='preexisting same-pass cache, one full-support fit per residual seed and fixed scene readout')
        terminal.put('cost.json',terminal.cost); names=sorted(p.name for p in terminal.out.iterdir() if p.name not in MUTABLE)
        terminal.check(); write(terminal.out/'prediction_seal.json',dict(schema_version=1,status='sealed',branches=list(BRANCHES),inputs=data['inputs'],
            files={n:sha(terminal.out/n) for n in names},scene_predictions=records,query_labels_read=False,query_targets_read=False,evaluation_performed=False))
        verify_seal(terminal.out); return dict(fit_count=2,scene_count=len(records),prediction_seal_sha256=sha(terminal.out/'prediction_seal.json'))
    except BaseException as problem: primary=problem; raise
    finally:
        if primary is not None:
            try: terminal.cost.update(partial=True,elapsed_seconds=time.monotonic()-terminal.started); terminal.put('failure_cost.json',terminal.cost,cleanup=True)
            except BaseException as problem: terminal.secondary.append('failure cost: '+repr(problem))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source-cache','bank','bank-manifest','head-state','reference-operators','reference-operators-sha256','dev-root','dev-run-sha256',
                'query-manifest','query-manifest-sha256','protocol','protocol-sha256','worker-sha256','out-dir'): p.add_argument('--'+key,required=True)
    return p


def main(argv=None):
    args=parser().parse_args(argv); out=Path(args.out_dir).absolute(); need(not out.exists(),'fresh output directory required'); out.mkdir(parents=True,exist_ok=False)
    terminal=Terminal(out,started=_ENTRY if argv is None else None); timer=threading.Timer(max(.001,INNER-(time.monotonic()-terminal.started)),terminal.expire); timer.daemon=True; timer.start(); result,error={},None
    try: terminal.check(); result=execute(args,terminal); terminal.check()
    except BaseException as problem:
        error=TimeoutError('development inner600 budget exhausted') if isinstance(problem,KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem: error.__traceback__=problem.__traceback__
    finally: timer.cancel(); completed=terminal.finish(result,error)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error,TimeoutError) else 1


if __name__=='__main__': raise SystemExit(main())
