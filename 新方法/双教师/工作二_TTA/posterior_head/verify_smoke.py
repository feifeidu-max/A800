#!/usr/bin/env python3
"""N11-A independent saved-evidence audit: CPU only, no producer/model/GT imports."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import time
import zipfile
import numpy as np

FILES = {'runtime.json','state.json','parity.json','selected_activations.npz','input_identity.json','head_state.npz'}
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
LIMITATIONS = ['Saved receipts cannot independently prove historical absence of GT access or actual hook execution.',
 'Original raw data and model are not reopened; identity/state/call claims are internally checked only.',
 'CPU float64 recomputes saved final linear layers and selected aggregation, not hidden activations or the backbone.',
 'Saved full-scene source aggregates are producer evidence, not an independently repeated full source forward.',
 'A pass is engineering evidence only; it does not authorize MAP, full caching, locked data or claim efficacy.']


def need(ok, message):
    if not bool(ok): raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''): h.update(block)
    return h.hexdigest()


def read(path):
    def pairs(items):
        result={}
        for key,value in items:
            need(key not in result,'duplicate JSON key'); result[key]=value
        return result
    return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite JSON')))


def load(path):
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist()
        need(len(names)==len(set(names)) and all(n.endswith('.npy') and '/' not in n and '\\' not in n for n in names),'unsafe NPZ')
    with np.load(path,allow_pickle=False) as archive: return {key:archive[key] for key in archive.files}


def equal(actual, expected, name):
    need(type(actual) is type(expected) and actual==expected,'receipt mismatch: '+name)


def softmax(value):
    value=np.asarray(value,dtype=np.float64); exp=np.exp(value-value.max(axis=-1,keepdims=True))
    return exp/exp.sum(axis=-1,keepdims=True)


def linear(base, novel, wb, wn, source, replay):
    n=len(source)
    need(base.dtype==novel.dtype==source.dtype==replay.dtype==np.float32 and base.shape==(n,12,256)
         and novel.shape==(n,45,256) and source.shape==replay.shape==(n,57),'linear arrays schema')
    need(wb.dtype==wn.dtype==np.float32 and wb.shape==wn.shape==(1,256),'last weights schema')
    need(all(np.isfinite(v).all() for v in (base,novel,source,replay,wb,wn)),'nonfinite linear evidence')
    result=np.concatenate((np.einsum('ncd,d->nc',base.astype(np.float64),wb[0].astype(np.float64)),
                           np.einsum('ncd,d->nc',novel.astype(np.float64),wn[0].astype(np.float64))),axis=1)
    absolute=np.concatenate((np.einsum('ncd,d->nc',np.abs(base.astype(np.float64)),np.abs(wb[0].astype(np.float64))),
                             np.einsum('ncd,d->nc',np.abs(novel.astype(np.float64)),np.abs(wn[0].astype(np.float64)))),axis=1)
    u=np.finfo(np.float32).eps/2; bound=(256*u/(1-256*u))*absolute+np.finfo(np.float32).tiny*256
    for name,value in (('source',source),('replay',replay)):
        need(np.all(np.abs(result-value.astype(np.float64))<=bound+1e-12),'CPU linear rounding bound: '+name)
        need(np.array_equal(result.argmax(axis=1),value.argmax(axis=1)),'CPU linear argmax: '+name)
        need(not n or np.max(np.abs(softmax(result)-softmax(value)))<=1e-5,'CPU linear softmax: '+name)
    need(np.all(np.abs(replay.astype(np.float64)-source)<=1e-5+1e-5*np.abs(source)), 'saved source tolerance')
    need(np.array_equal(source.argmax(axis=1),replay.argmax(axis=1)), 'saved source argmax')
    need(not n or np.max(np.abs(softmax(replay)-softmax(source)))<=1e-5,'saved softmax tolerance')
    return result, dict(rows=n,cpu_linear_maxabs=float(np.max(np.abs(result-source))) if n else 0.)


def aggregate(prob, rows, count):
    need(rows.dtype==np.int64 and rows.shape==(len(prob),) and np.all((rows>=0)&(rows<count)), 'visit row IDs')
    result=np.zeros((count,57),np.float64); np.add.at(result,rows,prob)
    visits=np.bincount(rows,minlength=count)
    need(np.all(visits>0),'unvisited support row')
    result/=result.sum(axis=1,keepdims=True)
    return result,visits


class Audit:
    def __init__(self,out,summary_sha,seal_sha):
        self.root=Path(out); self.out=out; self.summary_sha=summary_sha; self.seal_sha=seal_sha
        self.start=time.monotonic(); self.hashes={}; self.checks=[]

    def bind(self,name,expected=None):
        need(time.monotonic()-self.start<60,'audit budget exceeded')
        part=PurePosixPath(name)
        need(not part.is_absolute() and '\\' not in name and ':' not in name
             and all(p not in ('','.','..') for p in name.split('/')),'unsafe evidence path')
        path=self.root/name
        need(not self.root.is_symlink() and not path.is_symlink() and path.is_file(),'missing/symlink evidence')
        digest=sha(path)
        need(expected is None or digest==expected,'SHA mismatch: '+name)
        self.hashes[name]={'sha256':digest,'bytes':path.stat().st_size}
        return path

    def record(self,name): self.checks.append(dict(name=name,passed=True))

    def run(self):
        summary=read(self.bind('summary.json',self.summary_sha)); seal=read(self.bind('seal.json',self.seal_sha))
        need(set(seal['files'])==FILES,'exact six-file seal required')
        for key,value in dict(status='sealed',engineering_only=True,method_success=False,labels_read=False).items(): equal(seal[key],value,key)
        for name,digest in seal['files'].items(): self.bind(name,digest)
        need({p.name for p in self.root.iterdir()}==FILES|{'seal.json','summary.json','run.json','progress.json'},'extra/incomplete attempt files')
        state=read(self.root/'state.json'); identity=read(self.root/'input_identity.json'); runtime=read(self.root/'runtime.json'); proof=read(self.root/'parity.json')
        for key in ('model_before','model_after'): equal(state[key],MODEL_SHA,key)
        for key in ('parameters_and_buffers_unchanged','scene_rng_restored','replay_rng_unchanged'): equal(state[key],True,key)
        equal(state['rng_backend_after'],state['rng_backend_before'],'restored RNG/backend'); equal(runtime['initial'],state['rng_backend_before'],'initial state')
        equal(runtime['source_model_state'],MODEL_SHA,'runtime model'); equal(runtime['seed'],20261106,'source seed')
        equal(state['rng_backend_before']['backend']['cpu_threads'],4,'CPU threads')
        for key,value in dict(scene='scene0000_00',split='train',coord_bitwise_equal=True,all_inputs_unchanged=True,labels_decompressed=False,raw_GT_read=False,placeholder_minus_one=True,model_fields_allowlisted=True).items(): equal(identity[key],value,key)
        inputs=identity['input_sha256']; need(inputs and all(isinstance(v,str) and len(v)==64 and all(c in '0123456789abcdef' for c in v) for v in inputs.values()),'input SHA map')
        fixed={'control_memory.npz':BANK_SHA,'manifest.json':MANIFEST_SHA,'cache_source.py':'59a23039291654b3b1987eea60c7282b5986bd816cbe3404a68b394f0b7bec21','adapter.py':'e51bb494d93e94bbbabde4a72bc37705d37d6cebf59380c4283a528e09848e31','cfg_regis1.py':'4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2','regis1_model_last.pth':'9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65','feature_io.py':'1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'}
        for name,digest in fixed.items(): need([v for p,v in inputs.items() if p.replace('\\','/').endswith('/'+name)]==[digest],'fixed input '+name)
        equal(runtime['adapter_sha256'],fixed['adapter.py'],'runtime adapter'); equal(runtime['helper_sha256'],fixed['cache_source.py'],'runtime helper')
        for key in ('engineering_only','geometry_only'): equal(runtime[key],True,key)
        equal(runtime['native_model_loaded'],False,'native_model_loaded'); equal(identity['geometry_after'],identity['geometry_before'],'geometry before/after')
        need(set(identity['geometry_before'])=={'coord','color','normal'},'geometry inventory')
        for name,digest in identity['geometry_before'].items(): need([v for p,v in inputs.items() if p.endswith('/train/scene0000_00/'+name+'.npy')]==[digest],'geometry input binding')
        data=load(self.root/'selected_activations.npz'); head=load(self.root/'head_state.npz')
        visit={'base_hidden','novel_hidden','source_logits','local_index','point_id','bank_row_index','fragment_index','visit_count'}
        need(set(data)==visit|{'selected_point_id','selected_bank_row_index','selected_coord','selected_visit_count','selected_prob','source_prob'},'selected NPZ inventory')
        need(all(v.dtype==np.float32 and np.isfinite(v).all() for v in head.values()) and all(k.startswith(('classifier.','classifier_n.')) or k in ('base_proto','novel_proto') for k in head),'head state fields')
        need(head['base_proto'].shape==(12,256) and head['novel_proto'].shape==(45,256) and not any(k.endswith('4.bias') for k in head),'head layout')
        cpu,details=linear(data['base_hidden'],data['novel_hidden'],head['classifier.4.weight'],head['classifier_n.4.weight'],data['source_logits'],data['source_logits'])
        self.record('independent_float64_hidden_times_saved_last_weights'); self.linear_details=details
        ids=data['selected_point_id']; bank=data['selected_bank_row_index']; centers=len(ids); visits=len(cpu)
        need(ids.dtype==bank.dtype==np.int64 and ids.shape==bank.shape==(centers,) and centers>0 and len(np.unique(ids))==centers and np.all(ids>=0) and len(np.unique(bank))==centers and np.all((bank>=0)&(bank<7135)),'selected identities')
        equal(identity['bank_rows'],bank.tolist(),'bank row identity'); need(data['selected_coord'].dtype==np.float32 and data['selected_coord'].shape==(centers,3) and np.isfinite(data['selected_coord']).all(),'selected coordinates')
        for key,dtype in (('local_index',np.int64),('point_id',np.int64),('bank_row_index',np.int64),('fragment_index',np.int32),('visit_count',np.int32)): need(data[key].dtype==dtype and data[key].shape==(visits,),'visit field '+key)
        mapping={int(b):i for i,b in enumerate(bank)}; rows=np.array([mapping.get(int(b),-1) for b in data['bank_row_index']],np.int64)
        need(np.all(rows>=0) and np.array_equal(data['point_id'],ids[rows]),'visit support identity')
        offset=0; running=np.zeros(centers,np.int64)
        for fi,item in enumerate(proof['fragments']):
            equal(item['fragment_index'],fi,'fragment order'); equal(item['status'],'verified','fragment status'); equal(item['calls'],dict(base=1,novel=1,model=1),'capture calls')
            m=item['M']; n=item['N']; need(type(m) is int and type(n) is int and 0<=m<=n and n>0,'fragment counts'); end=offset+m
            sl=slice(offset,end); need(np.all(data['fragment_index'][sl]==fi) and len(np.unique(data['local_index'][sl]))==m and np.all((data['local_index'][sl]>=0)&(data['local_index'][sl]<n)),'fragment local rows')
            for key,saved in (('local_rows','local_index'),('point_id','point_id'),('bank_row_index','bank_row_index')): equal(item[key],data[saved][sl].tolist(),key)
            need(set(item['selected_sha256'])==visit,'fragment SHA fields')
            for key in visit: equal(item['selected_sha256'][key],hashlib.sha256(data[key][sl].tobytes()).hexdigest(),'fragment tensor '+key)
            for row,ordinal in zip(rows[sl],data['visit_count'][sl]): running[row]+=1; need(ordinal==running[row],'visit cumulative ordinal')
            p=item['parity']
            for key,value in dict(passed=True,elementwise_close=True,argmaxdiff=0,atol=1e-5,rtol=1e-5).items(): equal(p[key],value,'saved parity '+key)
            need(type(p['maxabs']) in (int,float) and np.isfinite(p['maxabs']) and p['maxabs']>=0 and type(p['softmaxmaxabs']) in (int,float) and 0<=p['softmaxmaxabs']<=1e-5,'saved parity error'); offset=end
        need(offset==visits and len(proof['fragments'])>0 and data['selected_visit_count'].dtype==np.int32 and np.array_equal(running,data['selected_visit_count']),'fragment/visit coverage')
        aggregated,counts=aggregate(softmax(data['source_logits']),rows,centers); independent,_=aggregate(softmax(cpu),rows,centers)
        for key in ('selected_prob','source_prob'):
            p=data[key]; need(p.dtype==np.float32 and p.shape==(centers,57) and np.isfinite(p).all() and np.all((p>=0)&(p<=1)) and np.all(np.abs(p.sum(1,dtype=np.float64)-1)<=1e-5),'saved probability '+key)
            need(np.max(np.abs(aggregated-p))<=1e-6 and np.array_equal(aggregated.argmax(1),p.argmax(1)),'independent visit aggregation '+key)
            need(np.max(np.abs(independent-p))<=1e-5 and np.array_equal(independent.argmax(1),p.argmax(1)),'independent CPU linear aggregation '+key)
        a=proof['aggregate']; need(a['passed'] is True and a['argmaxdiff']==0 and a['atol']==1e-6 and a['rtol']==0 and 0<=a['maxabs']<=1e-6,'saved aggregate parity')
        for key,value in dict(passed=True,selected_centers=centers,selected_visits=visits,forward_count=len(proof['fragments']),full_p0_saved=False,full_hidden_cloned=False).items(): equal(proof[key],value,key)
        need(type(proof['raw_count_min']) is int and 1<=proof['raw_count_min']<=int(counts.min()) and int(counts.max())<=proof['raw_count_max']<=len(proof['fragments']) and proof['raw_points']>int(ids.max()),'raw coverage receipts')
        self.record('fragment_proof_visits_and_independent_support_aggregation')
        expected=dict(status='completed',completed=True,smoke_passed=True,engineering_only=True,accuracy_evaluated=False,method_success=False,calibration_allowed=False,labels_read=False,next_task=False,scene='scene0000_00',phase='finished',physical_gpu=7,cpu_threads=4,seal_sha256=self.seal_sha,artifact_sha256=seal['files'],model_sha256=MODEL_SHA,fragments=len(proof['fragments']),selected_centers=centers,selected_visits=visits,raw_count_min=proof['raw_count_min'])
        for key,value in expected.items(): equal(summary[key],value,'summary '+key)
        need(0<=summary['elapsed_seconds']<180 and all(type(v) in (int,float) and np.isfinite(v) and v>=0 for v in summary['costs'].values()),'budget/cost receipts')
        for name in ('run.json','progress.json'): equal(read(self.bind(name)),summary,'terminal '+name)
        for name,receipt in list(self.hashes.items()): need(sha(self.root/name)==receipt['sha256'] and (self.root/name).stat().st_size==receipt['bytes'],'fresh hash '+name)
        self.record('fixed_identity_state_terminal_and_fresh_six_file_seal'); return self.receipt(True)

    def receipt(self,passed,error=None):
        result=dict(passed=bool(passed),out_dir=self.out,summary_sha256=self.summary_sha,
                    seal_name='seal.json',seal_sha256=self.seal_sha,verifier_sha256=sha(__file__),
                    helper_sha256=sha(__file__),checks=self.checks,hashes=self.hashes,limitations=LIMITATIONS,
                    cpu_linear_details=getattr(self,'linear_details',None),
                    elapsed_seconds=time.monotonic()-self.start,producer_imported=False,model_loaded=False,GT_read=False)
        if error is not None: result['error']=str(error)
        return result


def verify(out, summary_sha, seal_sha):
    audit=Audit(out,summary_sha,seal_sha)
    try: return audit.run()
    except Exception as error:
        audit.checks.append(dict(name='verification_failed',passed=False,error_type=type(error).__name__))
        return audit.receipt(False,error)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('out-dir','summary-sha256','seal-sha256','output-json'): parser.add_argument('--'+key,required=True)
    args=parser.parse_args(argv); output=Path(args.output_json); root=Path(args.out_dir).resolve()
    need(not output.exists() and not output.is_symlink() and root not in output.resolve().parents
         and root!=output.resolve() and output.parent.is_dir(),'fresh audit output outside attempt required')
    result=verify(args.out_dir,args.summary_sha256,args.seal_sha256)
    with output.open('x',encoding='utf-8') as stream: json.dump(result,stream,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps(dict(passed=result['passed'],checks=len(result['checks']),error=result.get('error'))))
    return 0 if result['passed'] else 1


if __name__=='__main__': raise SystemExit(main())
