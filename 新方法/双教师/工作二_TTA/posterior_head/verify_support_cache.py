#!/usr/bin/env python3
"""N11 full237 saved-cache audit; one scene at a time, no producer/model/labels."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[_key]='4'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import threading
import time
sys.dont_write_bytecode=True
import numpy as np

HELPER_SHA='1a4b26159421c8b690cbcbe80b6d9bd9e8c4796b560b753d7e81162fe0a8b45b'
B_SUMMARY='9fbb4e88aa94b905bb4b52c1d1b784e51e260c5e79bb16833d42f690a7bb1fcc'
B_SEAL='7dcec74d0efb95113843aa0e38a4db4e374ffae0b49675f06e0d9d9fd3b144d5'
B_AUDIT='a7757a29c835ffe55bbd8ef6b51531e5b1755d244de49008d88d5d51b833762a'
PROJECTED='ca5e240efd50bd7370e7992f4b7c1382d248181ef7f562263831c09e6289f275'
MANIFEST='ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
MAX_BYTES=3*1024**3
ROOTFILES={'runtime.json','state.json','input_identity.json','head_state.npz','basis.npz'}


def need(ok,message):
    if not bool(ok): raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda:stream.read(1048576),b''): h.update(data)
    return h.hexdigest()


def norm(path): return str(path).replace('\\','/').rstrip('/')


def load_helper():
    path=Path(__file__).with_name('verify_projected.py')
    need(sha(path)==HELPER_SHA,'fixed independent numerical auditor helper SHA')
    spec=importlib.util.spec_from_file_location('_n11_full_saved_numerics',path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def files_for(scenes):
    return ROOTFILES|{'scenes/%s/%s'%(s,n) for s in scenes for n in ('projected.npz','parity.json','seal.json')}


def state_ok(state,backend,model):
    need(state['model_before']==state['model_after']==model and state['parameters_and_buffers_unchanged'] is True
         and state['rng_backend_before']==state['rng_backend_after'] and state['rng_backend_before']['backend']==backend,'own-scope state/backend')


def engineering_gate(folder,audit_path,v,bind):
    summary=v.read(bind(folder/'summary.json',B_SUMMARY)); seal=v.read(bind(folder/'seal.json',B_SEAL)); audit=v.read(bind(audit_path,B_AUDIT))
    need(audit['passed'] is True and audit['summary_sha256']==B_SUMMARY and audit['seal_sha256']==B_SEAL
         and audit['verifier_sha256']==HELPER_SHA and set(audit['scenes'])==set(v.SCENES),'exact passed B audit binding')
    need(summary['status']=='completed' and summary['completed'] is True and summary['engineering_cache_passed'] is True
         and summary['labels_read'] is False and summary['seal_sha256']==B_SEAL and summary['artifact_sha256']==seal['files']
         and seal['status']=='sealed' and set(seal['files'])==files_for(v.SCENES),'B completion/exact seal')
    verified={norm(p):d for p,d in audit['verified_sha256'].items()}; old=norm(audit['out_dir'])
    for name,digest in dict(seal['files'],**{'summary.json':B_SUMMARY,'seal.json':B_SEAL}).items():
        need(verified.get(old+'/'+name)==digest,'B audit artifact identity'); bind(folder/name,digest)
    old_basis=norm(audit['basis_dir'])
    need(verified.get(old_basis+'/span_arrays.npz')==v.BASIS_SHA and verified.get(old_basis+'/span_report.json')==v.REPORT_SHA,'B audit basis identity')
    return summary,seal,audit


def origin_ok(origin,inputs):
    need(set(origin)=={'engineering_dir','summary_sha256','seal_sha256','audit_sha256','producer_projected_sha256'}
         and origin['summary_sha256']==B_SUMMARY and origin['seal_sha256']==B_SEAL and origin['audit_sha256']==B_AUDIT
         and origin['producer_projected_sha256']==PROJECTED,'reuse origin identity')
    stored={norm(p):d for p,d in inputs.items()}; old=norm(origin['engineering_dir'])
    need(stored.get(old+'/summary.json')==B_SUMMARY and stored.get(old+'/seal.json')==B_SEAL
         and B_AUDIT in stored.values(),'reuse origin input binding')


def scene_audit(folder,scene,bank,meta,basis,head,backend,inputs,record,v):
    proof=v.read(folder/'parity.json'); seal=v.read(folder/'seal.json'); data=v.load(folder/'projected.npz')
    need(set(data)==v.FIELDS and seal['status']=='sealed' and seal['scene']==scene and seal['engineering_only'] is True
         and seal['labels_read'] is False and set(seal['files'])=={'projected.npz','parity.json'},'scene seal/schema')
    for name,digest in seal['files'].items(): need(sha(folder/name)==digest,'scene hash')
    rows=np.flatnonzero(bank['scene']==scene); v.same(data['selected_bank_row_index'],rows,'selected bank rows')
    v.same(data['selected_point_id'],bank['point_id'][rows],'bank point identity')
    z=data['source_logits']; n=len(z); centers=len(rows)
    need(centers>0 and z.dtype==np.float32 and z.shape==(n,57) and np.isfinite(z).all(),'captured logits')
    for key,dtype in (('bank_row_index',np.int64),('fragment_index',np.int32),('point_id',np.int64),('local_index',np.int64),('visit_count',np.int32)):
        need(data[key].dtype==dtype and data[key].shape==(n,),'visit field '+key)
    need(data['selected_visit_count'].dtype==np.int32 and data['selected_visit_count'].shape==(centers,)
         and data['projected_base'].dtype==data['projected_novel'].dtype==np.float32,'projected dtype/count')
    projected=v.logits_from_projection(data['projected_base'],data['projected_novel'],basis['base_basis'],basis['novel_basis'],head['classifier.4.weight'],head['classifier_n.4.weight'])
    metrics=v.parity(projected,z)
    aggregate,local=v.visit_aggregate(z,data['bank_row_index'],rows,data['visit_count'],data['selected_visit_count'])
    need(np.array_equal(data['point_id'],bank['point_id'][rows][local]),'visit source point identity')
    p=data['source_prob']; need(p.dtype==np.float32 and p.shape==(centers,57) and np.isfinite(p).all()
         and np.all((p>=0)&(p<=1)) and np.all(np.abs(p.sum(1)-1)<=1e-5),'source probability')
    error=float(np.max(np.abs(aggregate-p))); need(error<=1e-6 and np.array_equal(aggregate.argmax(1),p.argmax(1)),'independent visit/source probability')
    v.same(v.restricted_logits(z,data['projected_base'],data['projected_novel'],np.zeros(92)),z,'eta0 exact source anchor')
    need(proof['scene']==scene and proof['passed'] is True and proof['labels_read'] is False and proof['eta0_exact'] is True
         and proof['full_512_equivalence_claimed'] is False and proof['model_before']==proof['model_after']==v.MODEL_SHA
         and proof['rng_before']==proof['rng_after'] and proof['rng_before']['backend']==backend
         and proof['geometry_before']==proof['geometry_after'],'scene own-scope source/state')
    need(set(proof['geometry_before'])=={'coord','color','normal'},'geometry keys')
    for kind,digest in proof['geometry_before'].items(): need([d for p,d in inputs.items() if norm(p).endswith('/train/'+scene+'/'+kind+'.npy')]==[digest],'geometry SHA receipt')
    offset=0; fragments=proof['fragments']; payload=v.FIELDS-{'selected_bank_row_index','selected_point_id','selected_visit_count','source_prob'}
    for fi,item in enumerate(fragments):
        size,m=item['N'],item['M']; need(type(size) is int and type(m) is int and size>0 and 0<=m<=size,'fragment counts')
        sl=slice(offset,offset+m); v.equal(item['fragment_index'],fi,'fragment order'); v.equal(item['status'],'verified','fragment status')
        v.equal(item['calls'],dict(base=1,novel=1,model=1),'calls'); v.saved_parity(item['replay_parity'])
        need(np.all(data['fragment_index'][sl]==fi) and len(np.unique(data['local_index'][sl]))==m
             and np.all((data['local_index'][sl]>=0)&(data['local_index'][sl]<size)),'fragment visit/local order')
        v.equal(item['local_index'],data['local_index'][sl].tolist(),'local index'); v.equal(item['point_id'],data['point_id'][sl].tolist(),'point ID')
        need(set(item['payload_sha256'])==payload,'payload exact fields')
        for key in payload: v.equal(item['payload_sha256'][key],hashlib.sha256(data[key][sl].tobytes()).hexdigest(),'payload '+key)
        pr=item['projection']; v.saved_parity(pr['actual_source_weight']); v.saved_parity(pr['quantized_projected_source_weight']); v.equal(pr['eta0_exact'],True,'eta0 receipt')
        measured=v.parity(projected[sl],z[sl]); need(all(abs(pr['quantized_projected_source_weight'][k]-measured[k])<=1e-10 for k in ('maxabs','softmaxmaxabs')),'projected parity receipt')
        for kind in ('base','novel'):
            r=pr[kind]; x,y=r['actual_to_span_normresidual_max'],r['coefficient_quantization_norm_max']
            need(np.isfinite(x) and np.isfinite(y) and x>=0 and y>=0 and r['parameter_radius']==10.
                 and r['residual_logit_error_bound_at_radius10']==10*x and r['quantization_logit_error_bound_at_radius10']==10*y,'actual residual receipt consistency')
        offset+=m
    need(offset==n and proof['support_centers']==centers and proof['selected_visits']==n and proof['fragments_count']==len(fragments)
         and proof['raw_points']==meta['checks']['raw_points'] and 1<=proof['raw_count_min']<=int(data['selected_visit_count'].min())
         and int(data['selected_visit_count'].max())<=proof['raw_count_max']<=len(fragments),'visit/raw coverage receipts')
    a=proof['aggregate']; need(a['passed'] is True and a['argmaxdiff']==0 and a['atol']==1e-6 and a['rtol']==0 and 0<=a['maxabs']<=1e-6,'saved aggregate')
    cost=proof['costs']; need(all(type(x) in (int,float) and np.isfinite(x) and x>=0 for x in cost.values())
         and cost['saved_npz_bytes']==(folder/'projected.npz').stat().st_size
         and cost['projected_array_bytes']==data['projected_base'].nbytes+data['projected_novel'].nbytes
         and cost['captured_actualhidden_equivalent_bytes']==n*58368,'scene cost/byte consistency')
    need(record['scene']==scene and record['selected_visits']==n and record['support_centers']==centers,'summary scene inventory')
    v.equal(record['original_producer_costs'] if scene in v.SCENES else record['costs'],cost,'source costs')
    return dict(visits=n,centers=centers,fragments=len(fragments),projected_parity=metrics,source_probability_maxabs=error),rows.tolist()


def audit(a,v):
    start=time.monotonic(); hashes={}
    def bind(path,expected=None):
        need(time.monotonic()-start<180,'fixed CPU180 audit budget exceeded'); path=Path(path)
        need(path.is_file() and not path.is_symlink(),'missing/symlink input')
        digest=sha(path); need(expected is None or digest==expected,'SHA mismatch: '+str(path)); hashes[str(path.resolve())]=digest; return path
    out,basis_dir,engineering=(Path(p).resolve() for p in (a.out_dir,a.basis_dir,a.engineering_dir))
    for digest in (a.summary_sha256,a.seal_sha256): need(re.fullmatch('[0-9a-f]{64}',digest) is not None,'explicit SHA required')
    summary=v.read(bind(out/'summary.json',a.summary_sha256)); seal=v.read(bind(out/'seal.json',a.seal_sha256))
    need(not any(p.is_symlink() for p in out.rglob('*')),'symlink inside full cache')
    need(summary['status']=='completed' and summary['completed'] is True and summary['full_cache_completed'] is True,'incomplete full cache')
    bankpath=bind(Path(a.bank).resolve(),v.BANK_SHA); manifest=v.read(bind(bankpath.with_name('manifest.json'),MANIFEST))
    with np.load(bankpath,allow_pickle=False) as f: bank={k:f[k] for k in ('scene','point_id','coord')}
    scenes=sorted(np.unique(bank['scene']).tolist()); need(len(scenes)==237 and len(bank['scene'])==7135
         and len({s[:9] for s in scenes})==191 and set(scenes)==set(manifest['memory_scenes']),'bank scene inventory')
    need(bank['point_id'].dtype==np.int64 and bank['coord'].dtype==np.float32 and bank['coord'].shape==(7135,3)
         and np.isfinite(bank['coord']).all() and len(set(zip(bank['scene'].tolist(),bank['point_id'].tolist())))==7135,'bank identity')
    files=files_for(scenes); need(len(files)==716 and set(seal['files'])==files and seal['status']=='sealed'
         and seal['full_cache_completed'] is True and seal['labels_read'] is False and seal['calibration_allowed'] is False,'exact716 full seal')
    need({p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}==files|{'summary.json','seal.json','run.json','progress.json'},'extra/missing full files')
    for name,digest in seal['files'].items(): bind(out/name,digest)
    bsummary,bseal,baudit=engineering_gate(engineering,Path(a.engineering_audit).resolve(),v,bind)
    bind(basis_dir/'span_arrays.npz',v.BASIS_SHA); bind(basis_dir/'span_report.json',v.REPORT_SHA)
    span=v.load(basis_dir/'span_arrays.npz'); basis=v.load(out/'basis.npz'); head=v.load(bind(out/'head_state.npz',v.HEAD_SHA))
    need(set(basis)=={'base_basis','novel_basis'},'basis exact fields')
    for kind,rank in (('base',2),('novel',90)):
        value=basis[kind+'_basis']; v.same(value,span[kind+'_basis'],'fixed basis')
        need(value.dtype==np.float64 and value.shape==(rank,256) and np.isfinite(value).all() and np.max(np.abs(value@value.T-np.eye(rank)))<=1e-10,'basis orthonormality')
    need(seal['files']['head_state.npz']==bseal['files']['head_state.npz'] and seal['files']['basis.npz']==bseal['files']['basis.npz'],'B/full head basis bytes')
    need(all(value.dtype==np.float32 and np.isfinite(value).all() for value in head.values()),'fixed head finite')
    runtime,state,identity=(v.read(out/name) for name in ('runtime.json','state.json','input_identity.json'))
    old_runtime,old_state=(v.read(engineering/name) for name in ('runtime.json','state.json'))
    backend=state['rng_backend_before']['backend']; state_ok(state,backend,v.MODEL_SHA); state_ok(old_state,backend,v.MODEL_SHA)
    need(backend['cpu_threads']==4 and runtime['source_model_state']==old_runtime['source_model_state']==v.MODEL_SHA
         and runtime['scene_seed_rule']==old_runtime['scene_seed_rule'] and runtime['native_model_loaded'] is False,'source backend/seed policy')
    need(runtime['stage']=='full_support_cache' and runtime['scenes']==scenes and runtime['basis_arrays_sha256']==v.BASIS_SHA
         and runtime['basis_report_sha256']==v.REPORT_SHA and runtime['full_512_equivalence_claimed'] is False,'runtime restricted identity')
    need(identity['labels_read'] is False and identity['bank_geometry_only'] is True and identity['all_inputs_unchanged'] is True
         and identity['scenes']==scenes and identity['point_rows_exactly_once']==7135 and identity['basis_sha256']==v.BASIS_SHA,'input identity scope')
    reused=summary['reused_from']; need(set(reused)==set(v.SCENES) and identity['reused_from']==seal['reused_from']==reused,'exact reused2')
    for origin in reused.values(): origin_ok(origin,identity['input_sha256'])
    records=summary['scene_results']; need([r['scene'] for r in records]==scenes,'237 summary scene order')
    metas={r['scene']:r for r in manifest['scene_records']}; completed=[]; results={}
    for scene,record in zip(scenes,records):
        need(time.monotonic()-start<180,'fixed CPU180 audit budget exceeded')
        scene_files={k:d for k,d in seal['files'].items() if k.startswith('scenes/'+scene+'/')}
        need(record['artifact_sha256']==scene_files,'scene summary seal binding')
        if scene in reused:
            need(record['reused_from']==reused[scene] and record['source_forward_executed_this_run'] is False,'reuse forward/origin flags')
            need(all(bseal['files'][k]==d for k,d in scene_files.items()),'reused exact B artifacts')
        else: need(record['reused_from'] is None and record['source_forward_executed_this_run'] is True,'new scene forward flag')
        result,rows=scene_audit(out/'scenes'/scene,scene,bank,metas[scene],basis,head,backend,identity['input_sha256'],record,v)
        results[scene]=result; completed.extend(rows)  # scene arrays go out of scope before the next read.
    need(sorted(completed)==list(range(7135)) and len(completed)==7135,'all7135 rows exactly once')
    size=sum((out/name).stat().st_size for name in files if name.endswith('.npz'))
    need(size<=MAX_BYTES and summary['all_npz_bytes']==size and summary['max_npz_bytes']==MAX_BYTES,'all NPZ <=3GiB exact byte count')
    need(summary['stage']=='full_support_cache' and summary['scenes_completed']==237 and summary['new_forward_scenes']==235
         and summary['support_centers']==7135 and summary['labels_read'] is False and summary['method_success'] is False
         and summary['calibration_allowed'] is False and summary['formal_eligible'] is False and summary['full_512_equivalence_claimed'] is False
         and summary['artifact_sha256']==seal['files'] and summary['seal_sha256']==a.seal_sha256
         and summary['wall_seconds']==3600 and 0<=summary['elapsed_seconds']<3600 and 0<=summary['total_seconds']<3600,'full summary/budget')
    for name in ('run.json','progress.json'): v.equal(v.read(bind(out/name)),summary,'terminal '+name)
    for path,digest in hashes.items(): need(sha(path)==digest,'saved input changed during audit')
    return dict(passed=True,full_cache_completed=True,out_dir=str(out),summary_sha256=a.summary_sha256,seal_sha256=a.seal_sha256,
        engineering_summary_sha256=B_SUMMARY,engineering_seal_sha256=B_SEAL,engineering_audit_sha256=B_AUDIT,helper_sha256=HELPER_SHA,
        scenes=results,scene_count=237,unique_bank_rows=7135,all_npz_bytes=size,verified_sha256=hashes,
        model_loaded=False,source_forward_executed=False,raw_GT_read=False,labels_decompressed=False,cpu_threads=4,
        limitations=['Scene actual-hidden residuals, raw coverage and historical no-GT behavior are saved receipt checks, not new forwards or raw-data verification.',
        'Only source-weight projected logits and visit aggregation are recomputed; defined z=z0+B eta is restricted92D, not full512 posterior equivalence.',
        'Reused scenes retain their original B producer/state; RNG equality is required within each scope, not across separate initial processes.',
        'All saved arrays are checked one scene at a time; engineering cache success does not establish posterior fit or semantic improvement.'])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('out-dir','summary-sha256','seal-sha256','basis-dir','bank','engineering-dir','engineering-audit','output-json'): p.add_argument('--'+key,required=True)
    a=p.parse_args(argv); output=Path(a.output_json).resolve(); roots=[Path(x).resolve() for x in (a.out_dir,a.basis_dir,a.engineering_dir)]
    need(not output.exists() and all(output!=r and r not in output.parents for r in roots)
         and output not in (Path(a.bank).resolve(),Path(a.engineering_audit).resolve()),'fresh audit output outside inputs')
    start=time.monotonic(); done=threading.Event()
    timer=threading.Timer(180,lambda: None if done.is_set() else os._exit(2)); timer.daemon=True; timer.start()
    try:
        try: result=audit(a,load_helper())
        except Exception as e: result=dict(passed=False,out_dir=a.out_dir,summary_sha256=a.summary_sha256,seal_sha256=a.seal_sha256,error=type(e).__name__+': '+str(e))
        result.update(verifier_sha256=sha(__file__),elapsed_seconds=time.monotonic()-start)
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2,allow_nan=False)
        done.set(); return 0 if result['passed'] else 1
    finally: timer.cancel()


if __name__=='__main__': sys.exit(main())
