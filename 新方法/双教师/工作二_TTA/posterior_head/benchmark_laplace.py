#!/usr/bin/env python3
"""One CPU engineering timing with source-argmax pseudo targets, never real labels."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[_key]='4'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import sys
import threading
import time
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

SCENES=('scene0152_02','scene0078_02')
LAPLACE_SHA='c693d3ae44fa39b47368b94ca1ebcca42a7f789ca565d6e41be539467964d835'
BANK_SHA='0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
BUDGET=120


def need(ok,message):
    if not bool(ok): raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path,value):
    temporary=path.with_suffix('.tmp')
    try:
        with temporary.open('x',encoding='utf-8') as f: json.dump(value,f,indent=2,allow_nan=False)
        os.replace(temporary,path)
    finally:
        if temporary.exists(): temporary.unlink()


def load_inputs(cache,bank,seal_sha,check):
    need(sha(cache/'seal.json')==seal_sha and sha(bank)==BANK_SHA,'fixed input SHA mismatch')
    seal,summary=read(cache/'seal.json'),read(cache/'summary.json')
    expected={'runtime.json','state.json','input_identity.json','head_state.npz','basis.npz'}
    expected|={'scenes/%s/%s'%(s,n) for s in SCENES for n in ('projected.npz','parity.json','seal.json')}
    need(seal['status']=='sealed' and seal['labels_read'] is False and set(seal['files'])==expected,'eleven-file seal required')
    need(summary['status']=='completed' and summary['engineering_cache_passed'] is True
         and summary['seal_sha256']==seal_sha and summary['artifact_sha256']==seal['files'],'cache summary mismatch')
    for name,digest in seal['files'].items():
        check(); p=PurePosixPath(name); path=cache/name
        need(not p.is_absolute() and all(v not in ('','.','..') for v in name.split('/'))
             and '\\' not in name and ':' not in name and not path.is_symlink() and sha(path)==digest,'sealed artifact changed')
    with np.load(bank,allow_pickle=False) as archive:
        scene,ids,coord=(archive[k] for k in ('scene','point_id','coord'))  # No label member access.
    counts={str(s):int(np.count_nonzero(scene==s)) for s in np.unique(scene)}
    selected=min(counts,key=lambda s:(-counts[s],s))
    need(selected=='scene0078_02' and counts[selected]==379,'fixed structural scene changed')
    with np.load(cache/('scenes/'+selected+'/projected.npz'),allow_pickle=False) as archive:
        data={key:archive[key] for key in archive.files}
    rows=data['selected_bank_row_index']; visits=data['bank_row_index']; pointids=data['selected_point_id']
    need(rows.dtype==visits.dtype==pointids.dtype==np.int64 and rows.shape==(379,)
         and np.array_equal(rows,np.flatnonzero(scene==selected)) and np.array_equal(pointids,ids[rows])
         and coord.dtype==np.float32 and np.isfinite(coord[rows]).all(),'bank identity mismatch')
    lookup={int(row):i for i,row in enumerate(rows)}
    local=np.array([lookup.get(int(row),-1) for row in visits],np.int64)
    need(local.shape==(2472,) and np.all(local>=0) and np.array_equal(data['point_id'],pointids[local])
         and np.array_equal(np.bincount(local,minlength=379),data['selected_visit_count']),'visit mapping mismatch')
    p=data['source_prob']
    need(p.dtype==np.float32 and p.shape==(379,57) and np.isfinite(p).all() and np.all(p>=0)
         and np.max(np.abs(p.sum(1,dtype=np.float64)-1))<=1e-5,'source probability mismatch')
    return data,local,seal,dict(scene=selected,points=379,visits=2472,bank_members_read=['scene','point_id','coord'])


def benchmark(data,visit_row,operator,check):
    base,novel,z0=(data[k] for k in ('projected_base','projected_novel','source_logits'))
    args=(base,novel,z0,visit_row); targets=data['source_prob'].argmax(1).astype(np.int64)
    weights=np.ones(len(targets),np.float64)
    anchor=operator.posterior_predict(*args,np.zeros(92),deadline_check=check)
    error=float(np.max(np.abs(anchor['prob']-data['source_prob'])))
    need(error<=1e-6 and np.array_equal(anchor['prob'].argmax(1),targets),'eta0 source aggregation parity failed')
    fitted=operator.fit_map(*args,targets,weights,1.,deadline_check=check)
    times={}
    for name,cov,diagonal in (('same_MAP',None,False),('diagonal_eta',fitted['covariance'],True),('joint',fitted['covariance'],False)):
        started=time.perf_counter()
        result=operator.posterior_predict(*args,fitted['eta'],cov,diagonal=diagonal,deadline_check=check)
        times[name]=dict(seconds=time.perf_counter()-started,samples=result['sample_count'])
        del result
    check()
    return fitted,dict(anchor_maxabs=error,anchor_argmax_disagreements=0,anchor_seconds=anchor['elapsed_seconds'],
        map_iterations=fitted['iterations'],map_maxabs_gradient=fitted['maxabs_gradient'],map_timing=fitted['timing'],
        prediction_timing=times,prior_precision=1.,total_effective_weight=float(weights.sum()),
        point_weight=1.,pseudo_targets_for_timing_only=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('cache-dir','bank','laplace-path','seal-sha256','out-dir'): parser.add_argument('--'+key,required=True)
    args=parser.parse_args(argv); out=Path(args.out_dir).resolve(); cache=Path(args.cache_dir).resolve()
    need(not out.exists() and cache not in out.parents and out not in cache.parents,'fresh separate output directory required')
    out.mkdir(parents=True); started=time.monotonic(); lock=threading.RLock(); finished=threading.Event()
    state=dict(status='running',completed=False,decision='incomplete',pseudo_targets_for_timing_only=True,
        real_labels_read=False,accuracy_evaluated=False,formal_eligible=False,posterior_reusable_for_formal_OOF=False)
    def check():
        if time.monotonic()-started>=BUDGET: raise TimeoutError('fixed CPU120 budget exceeded')
    def fail(error):
        state.update(status='timeout' if isinstance(error,TimeoutError) else 'failed',completed=False,decision='stop',error=str(error))
        for name in ('summary.json','run.json'):
            try: write(out/name,state)
            except Exception as problem: print(str(problem),file=sys.stderr)
    def expired():
        with lock:
            if not finished.is_set():
                try: fail(TimeoutError('fixed CPU120 budget exceeded'))
                finally: os._exit(124)
    timer=threading.Timer(BUDGET,expired); timer.daemon=True; timer.start()
    try:
        write(out/'run.json',state); helper=Path(args.laplace_path).resolve()
        need(sha(helper)==LAPLACE_SHA,'frozen laplace operator changed')
        spec=importlib.util.spec_from_file_location('_n11_frozen_laplace',helper)
        operator=importlib.util.module_from_spec(spec); spec.loader.exec_module(operator)
        data,rows,seal,identity=load_inputs(cache,Path(args.bank),args.seal_sha256,check)
        with threadpool_limits(limits=4):
            pools=threadpool_info(); need(bool(pools) and all(p['num_threads']==4 for p in pools),'CPU4 thread pools required')
            fitted,report=benchmark(data,rows,operator,check)
        np.savez(out/'timing_only_posterior.npz',eta=fitted['eta'],hessian=fitted['hessian'],covariance=fitted['covariance'],pseudo_targets_for_timing_only=True)
        arrays=sum(v.nbytes for v in data.values())+rows.nbytes
        report.update(identity=identity,threadpools=pools,cache_seal_sha256=args.seal_sha256,laplace_sha256=LAPLACE_SHA,
            script_sha256=sha(__file__),input_array_bytes=arrays,memory_measurement='byte estimate only, not process peak',
            estimated_chunk_working_bytes=5*128*min(256,len(rows))*57*8+256*45*90*8+256*92*8,
            extrapolation_191_same_subset_fit_seconds=fitted['timing']['total_seconds']*191,
            extrapolation_assumption='Unmeasured: 191 identical 379-point/2472-visit fits; not a full-support OOF estimate.',
            limitations=['Pseudo targets from source argmax only; no accuracy, calibration or supervision efficacy conclusion.',
                        'No full-support cache, held-out fold or 191-fold experiment was executed.',
                        'Timing-only posterior must not be reused for formal fitting or prediction.'])
        need(sha(helper)==LAPLACE_SHA and sha(cache/'seal.json')==args.seal_sha256,'inputs changed during timing')
        for name,digest in seal['files'].items(): check(); need(sha(cache/name)==digest,'cache changed during timing')
        with lock:
            check(); state.update(report,status='completed',completed=True,decision='timing_completed',elapsed_seconds=time.monotonic()-started)
            for name in ('summary.json','run.json'): write(out/name,state)
            check(); finished.set()
        print(json.dumps(state,ensure_ascii=False)); return 0
    except Exception as error:
        with lock: fail(error); finished.set()
        print(str(error),file=sys.stderr); return 1
    finally: timer.cancel()


if __name__=='__main__': raise SystemExit(main())
