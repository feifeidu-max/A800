#!/usr/bin/env python3
"""Predict fixed validation-development scenes from two sealed CE states; no fitting or GT."""
import time
_ENTRY = time.monotonic()
import argparse
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import subprocess
import sys
import threading
import traceback
from types import ModuleType
import numpy as np
sys.dont_write_bytecode = True

INNER, CHUNK, CLASSES, DIM, SCENES = 600, 8192, 57, 256, 12
SEEDS = (42, 43)
BRANCHES = ('source','CE42_half','CE42_full','CE43_half','CE43_full')
DEV_SEAL_SHA = '2ff8f8b61bb62e458929e001183f9c31cfbd592b3ddd0f6593af89dcc2f7d1cd'
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
OPS_SHA = '193211d75dbbd45574873a5aabdd0ae736188d97e864e69862eb303e9d7da2a3'
HEAD_SHA = 'eb792525afa0d023934130c2527707392c77f45579bb2ab2b477b14381d63944'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
REGISTRATION_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
BANK_MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
SOURCE_CACHE_SHA = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
MUTABLE = {'summary.json','run.json','progress.json','prediction_seal.json'}
LIMITATIONS = [
    'The source backbone and support head already saw the complete support set.',
    'The twelve validation scenes are a development subset of previously exposed validation data, not a new blind test.',
    'Residual seeds 42/43 share source inference seed 20261106 and are not formal two-source-seed results.',
    'Half strength scales A from the same fitted state; it is not probability mixing or WiSE-FT reproduction.',
    'Mean-feature residual readout is not original per-visit source inference.',
    'Predictions are not evaluated here; no validation labels or raw geometry are opened.',
]


def need(ok,message):
    if not bool(ok): raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()


def json_sha(v): return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()


def array(v): return v.detach().cpu().contiguous().numpy() if hasattr(v,'detach') else np.asarray(v)


def unpack_tree(arrays):
    def visit(v):
        if 'dict' in v: return {k:visit(x) for k,x in v['dict'].items()}
        for kind in ('tuple','list'):
            if kind in v:
                items=[visit(x) for x in v[kind]]; return tuple(items) if kind=='tuple' else items
        if 'none' in v: return None
        a=arrays[v['array']].copy(); return a.item() if v['scalar'] else a
    return visit(json.loads(str(arrays['_structure_json'])))


def load_npz(path):
    with np.load(path,allow_pickle=False) as f: result={k:f[k] for k in f.files}
    need(all(a.dtype.kind!='O' for a in result.values()),'object arrays forbidden'); return result


def fingerprint(value):
    h=hashlib.sha256()
    def visit(v):
        if isinstance(v,dict):
            for k in sorted(v): h.update(k.encode()); visit(v[k])
        elif isinstance(v,(list,tuple)):
            for item in v: visit(item)
        elif v is None: h.update(b'None')
        else:
            a=array(v); need(a.dtype.kind in 'biufcUS' and (a.dtype.kind not in 'fc' or np.isfinite(a).all()),'nonfinite/object state')
            h.update(a.dtype.str.encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    visit(value); return h.hexdigest()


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
        if self.expired.is_set() or time.monotonic()-self.started>=INNER: raise TimeoutError('validation prediction inner600 budget exhausted')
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
                try:
                    self.check(); need(result.get('fit_count')==0 and result.get('pretrained_fit_count')==2 and result.get('scene_count')==SCENES,'incomplete no-fit predictions'); verify_output(self.out)
                except BaseException as problem: error=problem
            ok=error is None and not self.secondary
            record=dict(result,status='completed' if ok else 'timeout' if isinstance(error,TimeoutError) else 'failed',completed=ok,
                decision='predictions_sealed' if ok else 'stop',query_labels_read=False,query_targets_read=False,raw_geometry_read=False,
                evaluation_performed=False,automatic_next_stage=False,formal_eligible=False,method_success=False,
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
                    except BaseException as problem: print('secondary terminal failure: '+repr(problem),file=sys.stderr)
            self.finished=True; return bool(record['completed'])


def safe_path(root,name):
    need(isinstance(name,str) and name and '\\' not in name and ':' not in name,'unsafe seal member')
    parts=PurePosixPath(name); need(not parts.is_absolute() and '..' not in parts.parts and str(parts)==name,'unsafe seal member')
    path=Path(root)
    for part in parts.parts:
        path=path/part; need(not path.is_symlink(),'sealed path symlink')
    need(path.is_file(),'missing sealed file: '+name); return path


def verify_dev(root,expected,check):
    root=Path(root); seal_path=root/'prediction_seal.json'
    need(expected==DEV_SEAL_SHA and not seal_path.is_symlink() and sha(seal_path)==expected,'fixed development seal SHA')
    seal=json.loads(seal_path.read_text(encoding='utf-8')); need(seal['schema_version']==1 and seal['status']=='sealed' and tuple(seal['branches'])==BRANCHES and not seal['query_labels_read'],'development seal metadata')
    inputs=seal['inputs']; need(inputs['reference_operators']==OPS_SHA and inputs['head_state']==HEAD_SHA and inputs['bank']==BANK_SHA and
        inputs['bank_manifest']==BANK_MANIFEST_SHA and inputs['source_cache']==SOURCE_CACHE_SHA,'development fitted source/ops identity')
    for name,digest in seal['files'].items():
        check(); need(re.fullmatch('[0-9a-f]{64}',digest) and sha(safe_path(root,name))==digest,'development sealed file changed: '+name)
    need(all(k in seal['files'] for k in ('state_42_full.npz','state_43_full.npz','head_state.npz')) and seal['files']['head_state.npz']==HEAD_SHA,'two fitted states and head required')
    states={}
    for seed in SEEDS:
        fit=unpack_tree(load_npz(safe_path(root,'state_%d_full.npz'%seed))); state=fit['state']
        need(fit['diagnostics']['updates']==200 and len(fit['trace'])==201 and [int(v['step']) for v in fit['trace']]==list(range(201)),'pretrained 200-update trace')
        need(str(state['branch'])=='unconstrained' and int(state['seed'])==seed and np.array_equal(state['P'],np.eye(DIM)) and
             array(state['A']).dtype==np.float64 and array(state['A']).shape==(16,DIM) and float(array(state['s']))>0,'pretrained CE state')
        fingerprint(state); states[seed]=state
    need(sha(seal_path)==expected,'development seal changed'); return seal,states,load_npz(safe_path(root,'head_state.npz'))


def validate_plan(plan):
    need(plan['schema_version']==1 and plan['partition']=='validation_development' and plan['split']=='val' and plan['source_seed']==20261106 and
        plan['num_classes']==57 and plan['num_base']==12 and plan['bank_manifest_sha256']==BANK_MANIFEST_SHA and plan['excluded_support_room_count']==191,'fixed validation plan identity')
    need(plan['labels_read'] is False and plan['selection_used_labels'] is False and plan['selection_used_predictions'] is False,'label-free scene selection')
    scenes=plan['scenes']; names=[x['scene'] for x in scenes]; rooms=[x['physical_room'] for x in scenes]
    need(len(names)==SCENES and names==sorted(names) and len(set(names))==len(set(rooms))==SCENES and
        all(re.fullmatch(r'scene\d{4}_\d{2}',s) and room==s[:9] for s,room in zip(names,rooms)) and not set(rooms)&set(plan['excluded_locked_rooms']),'fixed validation scene inventory')
    return scenes


def verify_cache(root,expected,plan,plan_sha,protocol_sha,check):
    root=Path(root); path=root/'cache_seal.json'; need(not path.is_symlink() and sha(path)==expected,'validation cache seal SHA')
    seal=json.loads(path.read_text(encoding='utf-8')); names=[s['scene'] for s in plan]; ident=seal['input_identity']
    need(seal['schema_version']==1 and seal['status']=='sealed' and seal['cache_kind']=='source_val_development' and
        seal['scene_count']==SCENES and seal['scene_list']==names and seal['labels_read'] is False and seal['query_gt_loaded'] is False,'validation cache seal inventory')
    need(ident['plan_sha256']==plan_sha and ident['protocol_sha256']==protocol_sha and ident['extractor_sha256']==EXTRACTOR_SHA and
        ident['config_sha256']==CONFIG_SHA and ident['checkpoint_sha256']==CHECKPOINT_SHA and ident['registration_sha256']==REGISTRATION_SHA and
        ident['model_state_sha256']==MODEL_SHA and ident['source_seed']==20261106 and ident['split']=='val','cache source recipe identity')
    need(seal['input_identity_sha256']==json_sha(ident) and seal['model_state_before']==seal['model_state_after']==MODEL_SHA,'cache source identity digest')
    records=seal['scenes']; need([r['scene'] for r in records]==names,'cache scene order')
    expected_files={'runtime.json'}|{'scenes/'+s+'/'+f for s in names for f in ('query.npz','commit.json')}
    need(set(seal['files'])==expected_files,'cache seal exact file inventory'); check(); need(sha(safe_path(root,'runtime.json'))==seal['files']['runtime.json'],'cache runtime SHA')
    for item,record in zip(plan,records):
        name=item['scene']; prefix='scenes/'+name+'/'
        need(type(record['points']) is int and record['points']>0 and seal['files'][prefix+'query.npz']==record['query_sha256'] and
             seal['files'][prefix+'commit.json']==record['commit_sha256'],'cache scene hash/count identity')
        commit_path=safe_path(root,prefix+'commit.json'); check(); need(sha(commit_path)==record['commit_sha256'],'cache commit SHA')
        commit=json.loads(commit_path.read_text(encoding='utf-8')); checks=commit['extractor_checks']
        need(commit['status']=='committed' and commit['scene']==name and commit['physical_room']==name[:9] and commit['split']=='val' and
            commit['query_sha256']==record['query_sha256'] and commit['points']==record['points'] and commit['source_seed']==20261106 and
            commit['seed']==int(json_sha([20261106,'val',name])[:8],16) and commit['model_state_sha256']==MODEL_SHA,'cache commit identity')
        need(commit['labels_read'] is False and commit['query_gt_loaded'] is False and commit['coord_bitwise_equal'] is True and
             checks['same_forward'] is True and checks['query_gt_loaded'] is False and checks['point_id_is_raw_row'] is True and checks['amp'] is False and
             checks['scene_seed']==commit['seed'] and checks['raw_points']==record['points'] and checks['min_point_visits']>=1,'same-pass no-label extraction checks')
        need(commit['geometry_sha256_before']['coord']==commit['geometry_sha256_after']['coord']==item['geometry']['coord']['sha256'],'fixed plan coordinate identity')
    need(sha(path)==expected,'cache seal changed during validation'); return seal


def query_gate(query,n):
    need(set(query)=={'point_id','coord','feat','prob'},'query whitelist')
    ids,coord,feat,p0=(query[k] for k in ('point_id','coord','feat','prob'))
    need(ids.dtype==np.int64 and ids.shape==(n,) and np.array_equal(ids,np.arange(n)),'raw query point ID order')
    for name,v,shape in (('coord',coord,(n,3)),('feat',feat,(n,DIM)),('prob',p0,(n,CLASSES))):
        need(v.dtype==np.float32 and v.shape==shape and np.isfinite(v).all(),'finite float32 query '+name)
    need(np.all((p0>=0)&(p0<=1)) and np.allclose(p0.sum(1),1.,atol=1e-5,rtol=0),'query p0 unchanged/normalization')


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
        initial=rng_capture(torch,cuda); torch.set_num_threads(4); torch.set_default_dtype(torch.float64)
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        terminal.put('runtime.json',dict(torch=str(torch.__version__),numpy=np.__version__,cuda=torch.version.cuda,device=device,dtype='float64',TF32=False,
            CPU_threads=4,interop_threads=backend['interop'],fit_count=0,pretrained_fit_count=2,query_chunk=CHUNK,source_seed=20261106))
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
                    rng_restore(torch,initial,cuda); need(fingerprint(initial)==fingerprint(rng_capture(torch,cuda)),'RNG restoration failed')
                if kind=='backend':
                    torch.set_num_threads(backend['threads']); torch.set_default_dtype(backend['dtype']); torch.backends.cuda.matmul.allow_tf32=backend['matmul']
                    for key,attr in (('cudnn','allow_tf32'),('enabled','enabled'),('benchmark','benchmark'),('cdeterministic','deterministic')): setattr(torch.backends.cudnn,attr,backend[key])
                    torch.use_deterministic_algorithms(backend['deterministic'],warn_only=backend['warn']); need(backend_capture(torch)==backend,'backend/intra restoration or interop changed')
                    terminal.put('restoration.json',dict(rng_restored=initial is not None,backend_restored=True,intra_restored=True,interop_unchanged=True),cleanup=True)
            except BaseException as problem: errors.append((kind,problem))
        terminal.secondary.extend(k+': '+repr(p) for k,p in errors)
        if errors and primary is None: raise errors[0][1]


def module(path,expected):
    raw=Path(path).read_bytes(); need(hashlib.sha256(raw).hexdigest()==expected,'frozen operator SHA before import')
    result=ModuleType('_practical_val_frozen_N16'); result.__file__=str(path); sys.modules[result.__name__]=result
    exec(compile(raw,str(path),'exec'),result.__dict__); return result


def sync(torch,device):
    if device.startswith('cuda'): torch.cuda.synchronize(0)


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
            state=copy.deepcopy(full); state['A']=full['A']*factor; prob,delta=predict_gate(op,q,p0,state,head)
            probabilities.append(prob.astype(np.float64)); deltas.append(delta); errors=[]
            for chunk in (1,7,8):
                parts=np.concatenate([predict_gate(op,q[i:i+chunk],p0[i:i+chunk],state,head)[0] for i in range(0,n,chunk)])
                errors.append(float(np.max(np.abs(parts-prob),initial=0)))
            reverse=predict_gate(op,q[::-1].copy(),p0[::-1].copy(),state,head)[0][::-1]
            errors.append(float(np.max(np.abs(reverse-prob),initial=0))); need(max(errors)<=1e-10,'query chunk/reverse probability gate')
            checks['CE%d_%s'%(seed,label)]=dict(chunk1=errors[0],chunk7=errors[1],chunk8=errors[2],reverse=errors[3])
    return dict(point_id=query['point_id'][:n].copy(),coord=query['coord'][:n].copy(),feat=q.copy(),source_prob=p0.copy(),
        prob=np.asarray(probabilities),delta=np.asarray(deltas),branches=np.asarray(BRANCHES)),checks


def predict_scenes(data,terminal,op,torch,device='cuda:0'):
    states,head_raw=data['states'],data['head']; head=op.prepare_head(head_raw,device=device)
    head_before=fingerprint(head); raw_before=fingerprint(head_raw); state_before={s:fingerprint(states[s]) for s in SEEDS}; records=[]
    for i,record in enumerate(data['cache']['scenes']):
        terminal.check(); scene,n=record['scene'],record['points']; name='scenes/'+scene+'/query.npz'; path=safe_path(data['cache_root'],name)
        tick=time.perf_counter(); need(sha(path)==record['query_sha256'],'query SHA before loading'); query=load_npz(path); query_gate(query,n)
        read_seconds=time.perf_counter()-tick; scene_tick=time.perf_counter(); query_before=fingerprint(query)
        tick=time.perf_counter(); sample,checks=sample_gate(op,query,head,states); sample_seconds=time.perf_counter()-tick
        predictions=np.empty((len(BRANCHES),n),np.uint8); predictions[0]=query['prob'].argmax(1).astype(np.uint8); durations=[]
        for seed in SEEDS:
            for factor in (.5,1.):
                state=copy.deepcopy(states[seed]); state['A']=states[seed]['A']*factor; branch=1+len(durations)
                sync(torch,device); start=time.perf_counter()
                for pos in range(0,n,CHUNK):
                    terminal.check(); prob,_=predict_gate(op,query['feat'][pos:pos+CHUNK],query['prob'][pos:pos+CHUNK],state,head)
                    predictions[branch,pos:pos+len(prob)]=prob.argmax(1).astype(np.uint8)
                sync(torch,device); durations.append(dict(branch=BRANCHES[branch],seconds=time.perf_counter()-start))
        need(fingerprint(head)==head_before and fingerprint(head_raw)==raw_before and all(fingerprint(states[s])==state_before[s] for s in SEEDS),'prediction mutated head or fitted state')
        need(fingerprint(query)==query_before and sha(path)==record['query_sha256'],'query changed during prediction')
        out_name='predictions_'+scene+'.npz'
        terminal.put(out_name,dict(scene=np.asarray(scene),point_id=query['point_id'].copy(),pred=predictions,branches=np.asarray(BRANCHES)),True)
        terminal.put('sample_'+scene+'.npz',sample,True); terminal.put('checks_'+scene+'.json',dict(source_zero_anchor_exact=True,half_is_scaled_parameter=True,
            query_chunk=CHUNK,chunk_reverse_maxabs=checks,query_labels_read=False,query_targets_read=False))
        records.append(dict(scene=scene,n_points=n,path=out_name,sha256=sha(terminal.out/out_name)))
        terminal.cost.setdefault('scenes',[]).append(dict(scene=scene,query_read_seconds=read_seconds,sample_checks_seconds=sample_seconds,
            branch_prediction_seconds=durations,scene_prediction_and_save_seconds=time.perf_counter()-scene_tick))
        del query,predictions,sample; terminal.progress('scene_predictions',i+1,SCENES)
    return records


def verify_output(out):
    out=Path(out); seal=json.loads((out/'prediction_seal.json').read_text(encoding='utf-8'))
    need(seal['schema_version']==1 and seal['status']=='sealed' and tuple(seal['branches'])==BRANCHES and not seal['query_labels_read'],'prediction seal metadata')
    need(len(seal['scene_predictions'])==SCENES and set(seal['files']).isdisjoint(MUTABLE),'prediction seal inventory')
    for name,digest in seal['files'].items(): need(sha(safe_path(out,name))==digest,'sealed output changed: '+name)
    need({p.name for p in out.iterdir() if p.name not in MUTABLE}==set(seal['files']),'unsealed output present')
    for row in seal['scene_predictions']: need(seal['files'][row['path']]==row['sha256'],'scene prediction binding')
    return seal


def gpu_statistics():
    r=subprocess.run(['nvidia-smi','--id=7','--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=3)
    return dict(csv=r.stdout.strip(),captured_unix=time.time())


def execute(args,terminal):
    primary=None
    try:
        start=time.perf_counter(); paths={k:Path(getattr(args,k)).absolute() for k in ('scene_plan','reference_operators','protocol')}; paths['worker']=Path(__file__).absolute()
        need(args.dev_seal_sha256==DEV_SEAL_SHA and args.scene_plan_sha256==PLAN_SHA and args.reference_operators_sha256==OPS_SHA,'fixed dev/plan/operators SHA')
        inputs=dict(dev_predictions=args.dev_seal_sha256,cache=args.cache_seal_sha256,scene_plan=args.scene_plan_sha256,
            reference_operators=args.reference_operators_sha256,protocol=args.protocol_sha256,worker=args.worker_sha256)
        need(all(isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) for v in inputs.values()),'full SHA bindings')
        need(all(sha(paths[k])==inputs[k] for k in paths),'plan/operator/protocol/worker changed')
        plan=json.loads(paths['scene_plan'].read_text(encoding='utf-8')); scenes=validate_plan(plan)
        dev,states,head=verify_dev(args.dev_prediction_dir,args.dev_seal_sha256,terminal.check)
        cache=verify_cache(args.cache_dir,args.cache_seal_sha256,scenes,args.scene_plan_sha256,args.protocol_sha256,terminal.check)
        data=dict(states=states,head=head,cache=cache,cache_root=Path(args.cache_dir)); terminal.cost['input_seal_validation_seconds']=time.perf_counter()-start
        terminal.put('input_identity.json',dict(inputs=inputs,dev_state_sha256={str(s):dev['files']['state_%d_full.npz'%s] for s in SEEDS},
            head_sha256=dev['files']['head_state.npz'],source_seed=20261106,residual_seeds=list(SEEDS),fit_count=0,pretrained_fit_count=2,
            query_labels_read=False,query_targets_read=False,raw_geometry_read=False,limitations=LIMITATIONS))
        terminal.check(); import torch
        with runtime_scope(torch,terminal):
            op=module(paths['reference_operators'],OPS_SHA); terminal.put('gpu_before.json',gpu_statistics())
            records=predict_scenes(data,terminal,op,torch); terminal.put('gpu_after.json',gpu_statistics())
        terminal.check(); need(all(sha(paths[k])==inputs[k] for k in paths),'fixed code/plan/protocol changed')
        need(sha(Path(args.dev_prediction_dir)/'prediction_seal.json')==inputs['dev_predictions'] and sha(Path(args.cache_dir)/'cache_seal.json')==inputs['cache'],'input seal changed')
        terminal.cost.update(fit_count=0,pretrained_fit_count=2,elapsed_before_seal_seconds=time.monotonic()-terminal.started,
            source_extraction_executed=False,source_extraction_cost_included=False,cost_scope='preexisting source cache and sealed development states; validation readout only')
        terminal.put('cost.json',terminal.cost); names=sorted(p.name for p in terminal.out.iterdir() if p.name not in MUTABLE)
        terminal.check(); write(terminal.out/'prediction_seal.json',dict(schema_version=1,status='sealed',branches=list(BRANCHES),inputs=inputs,
            files={n:sha(terminal.out/n) for n in names},scene_predictions=records,query_labels_read=False,query_targets_read=False,evaluation_performed=False))
        verify_output(terminal.out); return dict(fit_count=0,pretrained_fit_count=2,scene_count=len(records),prediction_seal_sha256=sha(terminal.out/'prediction_seal.json'))
    except BaseException as problem: primary=problem; raise
    finally:
        if primary is not None:
            try: terminal.cost.update(partial=True,elapsed_seconds=time.monotonic()-terminal.started); terminal.put('failure_cost.json',terminal.cost,cleanup=True)
            except BaseException as problem: terminal.secondary.append('failure cost: '+repr(problem))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('dev-prediction-dir','dev-seal-sha256','cache-dir','cache-seal-sha256','scene-plan','scene-plan-sha256',
                'reference-operators','reference-operators-sha256','protocol','protocol-sha256','worker-sha256','out-dir'): p.add_argument('--'+key,required=True)
    return p


def main(argv=None):
    args=parser().parse_args(argv); out=Path(args.out_dir).absolute(); need(not out.exists(),'fresh output directory required'); out.mkdir(parents=True,exist_ok=False)
    terminal=Terminal(out,started=_ENTRY if argv is None else None); timer=threading.Timer(max(.001,INNER-(time.monotonic()-terminal.started)),terminal.expire); timer.daemon=True; timer.start(); result,error={},None
    try: terminal.check(); result=execute(args,terminal); terminal.check()
    except BaseException as problem:
        error=TimeoutError('validation prediction inner600 budget exhausted') if isinstance(problem,KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem: error.__traceback__=problem.__traceback__
    finally: timer.cancel(); completed=terminal.finish(result,error)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error,TimeoutError) else 1


if __name__=='__main__': raise SystemExit(main())
