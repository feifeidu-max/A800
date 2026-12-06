#!/usr/bin/env python3
"""Fixed N11 saved-array predictive-span preflight; no model/checkpoint/GT."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
sys.dont_write_bytecode = True
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

SUMMARY = '2b955fa97573f5b131bfbe0f68c8aeb452252aae56aad016fd23a1b113229e7a'
SEAL = '65d978df73d063a3c544293bba4890edcd2497209525650f6fc5c155eb17d336'
FILES = {'runtime.json','state.json','parity.json','selected_activations.npz','input_identity.json','head_state.npz'}
RELATIVE_THRESHOLD, BUDGET = 1e-8, 30


def need(ok, message):
    if not bool(ok): raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''): h.update(chunk)
    return h.hexdigest()


def write(path, data):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(data,stream,indent=2,allow_nan=False)


def rays(proto, w0, w2):
    p = np.array(proto,dtype=np.float64,copy=True)
    norm = np.linalg.norm(p,axis=1)
    need(p.ndim==2 and p.shape[1]==256 and np.isfinite(p).all() and np.all(norm>0),'prototype schema/norm')
    p /= norm[:,None]
    unit = np.stack((p,-p),axis=1)
    hidden = np.maximum(unit @ np.asarray(w0,dtype=np.float64).T,0)
    hidden = np.maximum(hidden @ np.asarray(w2,dtype=np.float64).T,0)
    return hidden.reshape(-1,256)


def span(matrix):
    a = np.asarray(matrix,dtype=np.float64)
    _, singular, vt = np.linalg.svd(a,full_matrices=False)
    cutoff = RELATIVE_THRESHOLD*singular[0] if len(singular) else 0.
    rank = int(np.count_nonzero(singular>cutoff))
    basis = vt[:rank].copy()
    return basis,dict(rank=rank,singular_values=singular.tolist(),relative_threshold=RELATIVE_THRESHOLD,
        absolute_cutoff=float(cutoff),condition_nonzero=float(singular[0]/singular[rank-1]) if rank else None)


def residual(actual, reconstructed):
    delta = np.linalg.norm(actual-reconstructed,axis=-1)
    norms = np.linalg.norm(actual,axis=-1)
    relative = np.divide(delta,norms,out=np.zeros_like(delta),where=norms>0)
    need(not np.any((norms==0)&(delta>0)),'zero actual hidden with nonzero reconstruction')
    return dict(max_absolute=float(delta.max(initial=0)),rms_absolute=float(np.sqrt(np.mean(delta**2))),
        max_relative=float(relative.max(initial=0)),rms_relative=float(np.sqrt(np.mean(relative**2))),
        zero_hidden_vectors=int(np.count_nonzero(norms==0)))


def one_ray(actual, ray_matrix):
    h = np.asarray(actual,dtype=np.float64)
    directions = ray_matrix.reshape(h.shape[1],2,256)
    norm2 = np.sum(directions**2,axis=2)
    numerator = np.einsum('vcd,csd->vcs',h,directions)
    scalar = np.divide(numerator,norm2[None],out=np.zeros_like(numerator),where=norm2[None]>0)
    scalar = np.maximum(scalar,0)  # A ray uses a nonnegative scale; sign is the selected +/- direction.
    fitted = scalar[:,:,:,None]*directions[None]
    errors = np.sum((h[:,:,None,:]-fitted)**2,axis=3)
    sign = errors.argmin(axis=2).astype(np.int8)  # Exact tie chooses the positive direction.
    chosen = np.take_along_axis(fitted,sign[:,:,None,None],axis=2)[:,:,0,:]
    scale = np.take_along_axis(scalar,sign[:,:,None],axis=2)[:,:,0]
    return chosen,sign,scale


def softmax(z):
    e = np.exp(z-z.max(axis=1,keepdims=True))
    return e/e.sum(axis=1,keepdims=True)


def dot_report(base, novel, wb, wn, expected):
    logits = np.concatenate((base @ wb[0],novel @ wn[0]),axis=1)
    error = np.abs(logits-expected)
    return dict(max_absolute=float(error.max()),elementwise_tolerance_passed=bool(np.all(error<=1e-5+1e-5*np.abs(expected))),
        argmax_differences=int(np.count_nonzero(logits.argmax(1)!=expected.argmax(1))),
        softmax_max_absolute=float(np.max(np.abs(softmax(logits)-softmax(expected)))),atol=1e-5,rtol=1e-5)


def inspect(head, data):
    result, arrays, actuals, projections, fits = {},{},[],[],[]
    for kind, count, prefix in (('base',12,'classifier'),('novel',45,'classifier_n')):
        a = rays(head[kind+'_proto'],head[prefix+'.0.weight'],head[prefix+'.2.weight'])
        need(a.shape==(count*2,256),'ray shape')
        basis, spectrum = span(a)
        h = np.asarray(data[kind+'_hidden'],dtype=np.float64)
        need(h.ndim==3 and h.shape[1:]==(count,256) and np.isfinite(h).all(),'actual hidden schema')
        coeff = h @ basis.T
        projected = coeff @ basis
        fitted, sign, scalar = one_ray(h,a)
        arrays.update({kind+'_rays':a,kind+'_basis':basis,kind+'_coeff':coeff,kind+'_ray_sign':sign,kind+'_ray_scalar':scalar})
        result[kind] = dict(**spectrum,span_residual=residual(h,projected),single_class_ray_residual=residual(h,fitted))
        maximum = result[kind]['span_residual']['max_absolute']
        result[kind]['residual_logit_bounds'] = dict(normresidual_max=maximum, prior_precision=1.0,
            prior_whitened_dual_norm=maximum/np.sqrt(1.0), fixed_parameter_radius=10.0,
            worst_case_logit_error_at_radius_10=maximum*10.0,
            interpretation='Cauchy-Schwarz bound only; no posterior or parameter selection was performed.')
        actuals.append(h); projections.append(projected); fits.append(fitted)
    expected = np.asarray(data['source_logits'],dtype=np.float64)
    wb,wn = (np.asarray(head[p+'.4.weight'],dtype=np.float64) for p in ('classifier','classifier_n'))
    result['source_weight_dot'] = {name:dot_report(*hidden,wb,wn,expected)
                                  for name,hidden in (('actual_hidden',actuals),('span_projection',projections),('single_class_ray',fits))}
    visits = len(expected); rb,rn = result['base']['rank'],result['novel']['rank']
    result['byte_estimate'] = dict(visits=visits,actual_hidden_float32=visits*57*256*4,
        span_coeff_float32=visits*(12*rb+45*rn)*4,basis_float64=(rb+rn)*256*8,
        rays_float64=114*256*8,one_ray_scalar_float32_plus_sign_int8=visits*57*5,
        excludes_identity_metadata_and_reconstruction_error=True)
    return result,arrays


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke-dir',required=True); parser.add_argument('--out-dir',required=True)
    args = parser.parse_args(argv)
    source,out = Path(args.smoke_dir).resolve(),Path(args.out_dir).resolve()
    need(not out.exists() and source not in out.parents and out not in source.parents,'fresh separate output required')
    out.mkdir(parents=True)
    started,done,lock = time.monotonic(),threading.Event(),threading.RLock()
    def check(): need(time.monotonic()-started<BUDGET,'fixed CPU30 wall budget exceeded')
    def expire():
        with lock:
            if not done.is_set():
                try: write(out/'timeout.json',dict(status='timeout',completed=False))
                finally: os._exit(2)
    timer = threading.Timer(BUDGET,expire); timer.daemon=True; timer.start()
    try:
        hashes = {'summary.json':SUMMARY,'seal.json':SEAL}
        need(sha(source/'summary.json')==SUMMARY and sha(source/'seal.json')==SEAL,'fixed A summary/seal SHA')
        summary,seal = (json.loads((source/n).read_text(encoding='utf-8')) for n in ('summary.json','seal.json'))
        need(summary['smoke_passed'] is True and summary['labels_read'] is False and summary['seal_sha256']==SEAL
             and set(seal['files'])==FILES and summary['artifact_sha256']==seal['files'],'fixed six-file contract')
        hashes.update(seal['files'])
        for name,digest in hashes.items(): need(sha(source/name)==digest,'input SHA: '+name)
        def load(name):
            with np.load(source/name,allow_pickle=False) as f: return {k:f[k] for k in f.files}
        head,data = load('head_state.npz'),load('selected_activations.npz')
        need(all(v.dtype==np.float32 and np.isfinite(v).all() for v in head.values()),'saved float32 weights/prototypes')
        with threadpool_limits(limits=4,user_api='blas'):
            pools = threadpool_info(); need(all(p['num_threads']==4 for p in pools if p['user_api']=='blas'),'CPU4')
            result,arrays = inspect(head,data)
        check()
        for name,digest in hashes.items(): need(sha(source/name)==digest,'input changed: '+name)
        with (out/'span_arrays.npz').open('xb') as f: np.savez(f,**arrays)
        result.update(status='completed',engineering_only=True,method_success=False,labels_read=False,model_loaded=False,
            checkpoint_loaded=False,gpu_used=False,cpu_threads=4,numpy_version=np.__version__,threadpools=pools,
            source_dir=str(source),input_sha256=hashes,script_sha256=sha(__file__),
            arrays_sha256=sha(out/'span_arrays.npz'),relative_svd_threshold=RELATIVE_THRESHOLD,
            ray_order='class-major positive then negative; sign0 positive/sign1 negative; nonnegative scalar LS',
            limitations=['Saved float32 weights/hidden are evaluated in float64; the positive-ray identity is mathematical, not bitwise replay.',
                'One scene, 16 support centers and repeated fragment visits; not a full-bank rank or semantic efficacy result.',
                'Rank and residual diagnostics do not establish a posterior, compression choice or accuracy improvement.'])
        with lock:
            check(); result['elapsed_seconds']=time.monotonic()-started
            write(out/'span_report.json',result); check(); done.set()
        print(json.dumps(dict(elapsed_seconds=result['elapsed_seconds'],base_rank=result['base']['rank'],novel_rank=result['novel']['rank'],
            source_weight_dot=result['source_weight_dot'])))
        return 0
    except Exception as error:
        with lock:
            write(out/'failure.json',dict(status='failed',error=type(error).__name__+': '+str(error))); done.set()
        raise
    finally: timer.cancel()


if __name__=='__main__':
    sys.exit(main())
