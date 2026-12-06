#!/usr/bin/env python3
"""Independent saved projected-head evidence audit; no producer/model/raw GT."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
sys.dont_write_bytecode = True
import numpy as np

BASIS_SHA = 'd7248ada32499b9e4c593c709f3cfc294b4da8008648084e8ff95edfbdf87de5'
REPORT_SHA = '1d0c641bec493acfd9c3044ee3e71ebf3916013b9ce9bae92c008c633de1066b'
HEAD_SHA = 'eb792525afa0d023934130c2527707392c77f45579bb2ab2b477b14381d63944'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
SCENES = ('scene0152_02','scene0078_02')
FIELDS = {'projected_base','projected_novel','source_logits','bank_row_index','fragment_index','point_id',
          'local_index','visit_count','selected_bank_row_index','selected_point_id','selected_visit_count','source_prob'}


def need(ok, message):
    if not bool(ok): raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda:stream.read(1048576),b''): h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load(path):
    with np.load(path,allow_pickle=False) as archive:
        need(len(archive.files)==len(set(archive.files)),'duplicate NPZ keys')
        return {key:archive[key] for key in archive.files}


def equal(actual, expected, name):
    need(type(actual) is type(expected) and actual==expected,'receipt mismatch: '+name)


def same(a,b,name):
    need(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),'byte identity: '+name)


def softmax(z):
    z=np.asarray(z,dtype=np.float64)
    exp = np.exp(z-z.max(axis=1,keepdims=True))
    return exp/exp.sum(axis=1,keepdims=True)


def logits_from_projection(base,novel,basis_b,basis_n,wb,wn):
    need(base.ndim==novel.ndim==3 and base.shape[1:]==(12,2) and novel.shape[1:]==(45,90)
         and len(base)==len(novel) and basis_b.shape==(2,256) and basis_n.shape==(90,256),'projected layout')
    need(all(np.isfinite(x).all() for x in (base,novel,basis_b,basis_n,wb,wn)),'nonfinite projection inputs')
    return np.concatenate((base.astype(np.float64)@(basis_b@wb[0].astype(np.float64)),
                           novel.astype(np.float64)@(basis_n@wn[0].astype(np.float64))),axis=1)


def parity(actual,expected):
    need(actual.shape==expected.shape and actual.ndim==2 and actual.shape[1]==57
         and np.isfinite(actual).all() and np.isfinite(expected).all(),'logit layout/finite')
    diff = np.abs(actual.astype(np.float64)-expected.astype(np.float64))
    close = bool(np.all(diff<=1e-5+1e-5*np.abs(expected)))
    argmax = int(np.count_nonzero(actual.argmax(1)!=expected.argmax(1))) if len(actual) else 0
    sm = float(np.max(np.abs(softmax(actual)-softmax(expected)))) if len(actual) else 0.
    need(close and argmax==0 and sm<=1e-5,'independent projected source parity')
    return dict(maxabs=float(diff.max()) if len(actual) else 0.,argmaxdiff=argmax,softmaxmaxabs=sm,elementwise_close=close)


def visit_aggregate(logits,bank_rows,selected_rows,ordinals,counts):
    need(bank_rows.dtype==selected_rows.dtype==np.int64 and bank_rows.shape==(len(logits),)
         and selected_rows.ndim==1 and len(np.unique(selected_rows))==len(selected_rows),'visit row schema')
    mapping = {int(v):i for i,v in enumerate(selected_rows)}
    rows = np.asarray([mapping.get(int(v),-1) for v in bank_rows],np.int64)
    need(np.all(rows>=0),'visit outside selected bank rows')
    running = np.zeros(len(selected_rows),np.int64)
    for row,ordinal in zip(rows,ordinals):
        running[row]+=1; need(int(ordinal)==running[row],'visit ordinal')
    need(np.array_equal(running,counts) and np.all(running>0),'visit count/coverage')
    total = np.zeros((len(selected_rows),57),np.float64)
    np.add.at(total,rows,softmax(logits.astype(np.float64)))
    total/=total.sum(axis=1,keepdims=True)
    return total,rows


def restricted_logits(z0,base,novel,eta):
    need(eta.shape==(92,),'restricted parameter shape')
    if not np.any(eta): return z0.copy()  # Defined source anchor, not projected-weight reconstruction.
    perturb = np.concatenate((base@eta[:2],novel@eta[2:]),axis=1)
    return z0+perturb


def saved_parity(p):
    for key,value in dict(passed=True,elementwise_close=True,argmaxdiff=0,atol=1e-5,rtol=1e-5).items(): equal(p[key],value,key)
    need(type(p['maxabs']) in (int,float) and np.isfinite(p['maxabs']) and p['maxabs']>=0
         and type(p['softmaxmaxabs']) in (int,float) and 0<=p['softmaxmaxabs']<=1e-5,'saved parity values')


def audit(out,summary_sha,seal_sha,basis_dir):
    started,hashes = time.monotonic(),{}
    def bind(path,expected=None):
        need(time.monotonic()-started<60,'CPU saved-audit budget exceeded')
        need(path.is_file() and not path.is_symlink(),'missing/symlink file: '+str(path))
        digest=sha(path); need(expected is None or digest==expected,'SHA mismatch: '+str(path))
        hashes[str(path.resolve())]=digest; return path
    for digest in (summary_sha,seal_sha): need(re.fullmatch('[0-9a-f]{64}',digest) is not None,'explicit SHA required')
    summary=read(bind(out/'summary.json',summary_sha)); seal=read(bind(out/'seal.json',seal_sha))
    rootfiles={'runtime.json','state.json','input_identity.json','head_state.npz','basis.npz'}
    files=rootfiles|{'scenes/%s/%s'%(s,n) for s in SCENES for n in ('projected.npz','parity.json','seal.json')}
    need(seal['status']=='sealed' and set(seal['files'])==files and seal['stage']=='engineering'
         and seal['engineering_only'] is True and seal['labels_read'] is False and seal['calibration_allowed'] is False,'eleven-file seal')
    need({p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}==files|{'summary.json','seal.json','run.json','progress.json'},'exact attempt files')
    for name,digest in seal['files'].items(): bind(out/name,digest)
    report=read(bind(basis_dir/'span_report.json',REPORT_SHA)); span=load(bind(basis_dir/'span_arrays.npz',BASIS_SHA))
    need(report['arrays_sha256']==BASIS_SHA and report['base']['rank']==2 and report['novel']['rank']==90,'fixed basis report')
    basis=load(out/'basis.npz'); need(set(basis)=={'base_basis','novel_basis'},'basis fields')
    for kind,rank in (('base',2),('novel',90)):
        b=basis[kind+'_basis']; same(b,span[kind+'_basis'],'fixed '+kind+' basis')
        need(b.dtype==np.float64 and b.shape==(rank,256) and np.isfinite(b).all()
             and np.max(np.abs(b@b.T-np.eye(rank)))<=1e-10,'basis rank/orthonormality')
    head=load(bind(out/'head_state.npz',HEAD_SHA)); runtime=read(out/'runtime.json'); state=read(out/'state.json'); identity=read(out/'input_identity.json')
    need(all(v.dtype==np.float32 and np.isfinite(v).all() for v in head.values()),'fixed head finite')
    need(state['model_before']==state['model_after']==runtime['source_model_state']==MODEL_SHA
         and state['parameters_and_buffers_unchanged'] is True and state['rng_backend_before']==state['rng_backend_after']
         and state['rng_backend_before']['backend']['cpu_threads']==4 and runtime['native_model_loaded'] is False,'model/RNG state')
    need(runtime['stage']=='engineering' and tuple(runtime['scenes'])==SCENES and runtime['basis_arrays_sha256']==BASIS_SHA
         and runtime['basis_report_sha256']==REPORT_SHA and runtime['full_512_equivalence_claimed'] is False,'runtime restricted model')
    need(identity['all_inputs_unchanged'] is True and identity['bank_geometry_only'] is True and identity['labels_read'] is False
         and tuple(identity['scenes'])==SCENES and identity['basis_sha256']==BASIS_SHA,'no-label input receipts')
    inputs=identity['input_sha256']; paths=[Path(p) for p,d in inputs.items() if d==BANK_SHA]
    local=Path(__file__).resolve().parents[1]/'实验记录/20261106_selective_d1/bank_snapshot/control_memory.npz'
    remote=Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/bank/control_memory.npz')
    bank=next((p for p in paths+[local,remote] if p.is_file() and sha(p)==BANK_SHA),None); need(bank is not None,'fixed bank identity unavailable')
    with np.load(bind(bank,BANK_SHA),allow_pickle=False) as f: bankdata={k:f[k] for k in ('scene','point_id')}
    results={}
    for si,scene in enumerate(SCENES):
        folder=out/'scenes'/scene; proof=read(folder/'parity.json'); scene_seal=read(folder/'seal.json'); data=load(folder/'projected.npz')
        need(set(data)==FIELDS and scene_seal['status']=='sealed' and scene_seal['scene']==scene and scene_seal['labels_read'] is False
             and scene_seal['files']=={n:seal['files']['scenes/%s/%s'%(scene,n)] for n in ('projected.npz','parity.json')},'scene seal/schema')
        selected=data['selected_bank_row_index']; expected_rows=np.flatnonzero(bankdata['scene']==scene)
        same(selected,expected_rows,'selected bank order'); same(data['selected_point_id'],bankdata['point_id'][selected],'selected point identity')
        z=data['source_logits']; v=len(z); centers=len(selected)
        need(centers==(32,379)[si] and z.dtype==np.float32 and z.shape==(v,57) and np.isfinite(z).all(),'scene count/logit schema')
        for key,dtype in (('bank_row_index',np.int64),('fragment_index',np.int32),('point_id',np.int64),('local_index',np.int64),('visit_count',np.int32)):
            need(data[key].dtype==dtype and data[key].shape==(v,),'visit dtype/layout: '+key)
        need(data['selected_visit_count'].dtype==np.int32 and data['selected_visit_count'].shape==(centers,)
             and data['projected_base'].dtype==data['projected_novel'].dtype==np.float32,'projection/count dtype')
        projected=logits_from_projection(data['projected_base'],data['projected_novel'],basis['base_basis'],basis['novel_basis'],head['classifier.4.weight'],head['classifier_n.4.weight'])
        independent=parity(projected,z)
        aggregate,rows=visit_aggregate(z,data['bank_row_index'],selected,data['visit_count'],data['selected_visit_count'])
        need(np.array_equal(data['point_id'],data['selected_point_id'][rows]),'visit point identity')
        p=data['source_prob']; need(p.dtype==np.float32 and p.shape==(centers,57) and np.isfinite(p).all()
             and np.all((p>=0)&(p<=1)) and np.max(np.abs(p.sum(1)-1))<=1e-5,'source probability layout')
        err=float(np.max(np.abs(aggregate-p))); need(err<=1e-6 and np.array_equal(aggregate.argmax(1),p.argmax(1)),'independent source visit aggregation')
        anchor=restricted_logits(z,data['projected_base'],data['projected_novel'],np.zeros(92)); same(anchor,z,'eta0 source anchor')
        need(proof['passed'] is True and proof['labels_read'] is False and proof['eta0_exact'] is True and proof['full_512_equivalence_claimed'] is False
             and proof['model_before']==proof['model_after']==MODEL_SHA and proof['rng_before']==proof['rng_after']
             and proof['geometry_before']==proof['geometry_after'],'scene state/restricted receipts')
        for kind,digest in proof['geometry_before'].items(): need([d for p,d in inputs.items() if p.endswith('/train/'+scene+'/'+kind+'.npy')]==[digest],'geometry binding')
        offset=0; fragments=proof['fragments']; payload=FIELDS-{'selected_bank_row_index','selected_point_id','selected_visit_count','source_prob'}
        for fi,item in enumerate(fragments):
            n,m=item['N'],item['M']; need(type(n) is int and type(m) is int and n>0 and 0<=m<=n,'fragment counts')
            sl=slice(offset,offset+m); equal(item['fragment_index'],fi,'fragment order'); equal(item['status'],'verified','fragment status')
            equal(item['calls'],dict(base=1,novel=1,model=1),'hook calls'); saved_parity(item['replay_parity'])
            need(np.all(data['fragment_index'][sl]==fi) and len(np.unique(data['local_index'][sl]))==m
                 and np.all((data['local_index'][sl]>=0)&(data['local_index'][sl]<n)),'fragment visits/local order')
            equal(item['local_index'],data['local_index'][sl].tolist(),'local rows'); equal(item['point_id'],data['point_id'][sl].tolist(),'point rows')
            need(set(item['payload_sha256'])==payload,'fragment payload keys')
            for key in payload: equal(item['payload_sha256'][key],hashlib.sha256(data[key][sl].tobytes()).hexdigest(),'payload '+key)
            pr=item['projection']; saved_parity(pr['actual_source_weight']); saved_parity(pr['quantized_projected_source_weight']); equal(pr['eta0_exact'],True,'eta0 receipt')
            measured=parity(projected[sl],z[sl])
            need(all(abs(pr['quantized_projected_source_weight'][k]-measured[k])<=1e-10 for k in ('maxabs','softmaxmaxabs')),'projected parity receipt mismatch')
            for kind in ('base','novel'):
                r=pr[kind]; x,y=r['actual_to_span_normresidual_max'],r['coefficient_quantization_norm_max']
                need(np.isfinite(x) and np.isfinite(y) and x>=0 and y>=0 and r['parameter_radius']==10.
                     and r['residual_logit_error_bound_at_radius10']==10*x and r['quantization_logit_error_bound_at_radius10']==10*y,'residual receipt consistency')
            offset+=m
        need(offset==v and proof['support_centers']==centers and proof['selected_visits']==v and proof['fragments_count']==len(fragments)
             and len(fragments)==(50,9)[si] and proof['raw_points']==(424636,85615)[si] and 1<=proof['raw_count_min']<=int(data['selected_visit_count'].min())
             and int(data['selected_visit_count'].max())<=proof['raw_count_max']<=len(fragments),'complete/raw coverage receipts')
        a=proof['aggregate']; need(a['passed'] is True and a['argmaxdiff']==0 and a['atol']==1e-6 and a['rtol']==0. and 0<=a['maxabs']<=1e-6,'saved aggregate parity')
        cost=proof['costs']; need(all(type(x) in (int,float) and np.isfinite(x) and x>=0 for x in cost.values())
             and cost['saved_npz_bytes']==(folder/'projected.npz').stat().st_size
             and cost['projected_array_bytes']==data['projected_base'].nbytes+data['projected_novel'].nbytes
             and cost['captured_actualhidden_equivalent_bytes']==v*58368,'cost/byte receipts')
        record=summary['scene_results'][si]; need(record['scene']==scene and record['selected_visits']==v and record['support_centers']==centers
             and record['costs']==cost and record['artifact_sha256']=={k:d for k,d in seal['files'].items() if k.startswith('scenes/'+scene+'/')},'summary scene binding')
        results[scene]=dict(visits=v,centers=centers,independent_projected_parity=independent,source_probability_maxabs=err,eta0_exact=True)
    need(summary['status']=='completed' and summary['completed'] is True and summary['engineering_cache_passed'] is True
         and summary['stage']=='engineering' and summary['labels_read'] is False and summary['full_cache_allowed'] is False
         and summary['calibration_allowed'] is False and summary['full_512_equivalence_claimed'] is False
         and summary['artifact_sha256']==seal['files'] and summary['seal_sha256']==seal_sha
         and summary['wall_seconds']==600 and 0<=summary['elapsed_seconds']<600 and 0<=summary['total_seconds']<600,'summary/budget contract')
    for name in ('run.json','progress.json'): equal(read(bind(out/name)),summary,'terminal '+name)
    for path,digest in hashes.items(): need(sha(path)==digest,'input changed during audit')
    return dict(passed=True,out_dir=str(out),summary_sha256=summary_sha,seal_sha256=seal_sha,basis_dir=str(basis_dir),verified_sha256=hashes,scenes=results,
        model_loaded=False,source_forward_executed=False,raw_GT_read=False,full_512_equivalence_claimed=False,
        limitations=['Actual hidden projection residuals and full-raw coverage are receipt consistency checks; full hidden/raw points are not saved or recomputed.',
        'Source logits are independently checked only at source weights; z=z0+B eta is a defined 92D restricted model, not a full-512 posterior equivalence.',
        'eta0 exactness tests the direct captured z0 anchor; it is separate from approximate projected source-weight readout.',
        'Saved flags cannot prove historical absence of GT access; engineering audit success is not posterior fit or method effectiveness.'])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('out-dir','summary-sha256','seal-sha256','basis-dir','output-json'): parser.add_argument('--'+key,required=True)
    a=parser.parse_args(argv); out,basis,output=(Path(p).resolve() for p in (a.out_dir,a.basis_dir,a.output_json))
    need(not output.exists() and out not in output.parents and basis not in output.parents and output not in (out,basis),'fresh outside audit output')
    started=time.monotonic()
    try: result=audit(out,a.summary_sha256,a.seal_sha256,basis)
    except Exception as e: result=dict(passed=False,out_dir=str(out),summary_sha256=a.summary_sha256,seal_sha256=a.seal_sha256,error=type(e).__name__+': '+str(e))
    result.update(verifier_sha256=sha(__file__),elapsed_seconds=time.monotonic()-started)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2,allow_nan=False)
    return 0 if result['passed'] else 1


if __name__=='__main__': sys.exit(main())
