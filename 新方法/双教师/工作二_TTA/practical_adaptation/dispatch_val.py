#!/usr/bin/env python3
"""Manually dispatch fixed validation readout or post-seal evaluation."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE/'dual_teacher_v4/work2_practical_adaptation_20261107'
SELF = ROOT/'code_dispatch_val_v1/dispatch_val.py'
ENV = str(BASE/'dual_teacher_v4/work2_conditional_hierarchy_20261107/env_v1/bin/python')
HELPER = BASE/'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK = BASE/'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
PROTOCOL_SHA = '18fbe01cea5c8f1d0facb524e91279720fa5efb61304c9dfcc577b54d47f70a8'
DEV_SHA = '2ff8f8b61bb62e458929e001183f9c31cfbd592b3ddd0f6593af89dcc2f7d1cd'
CACHE_SHA = '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'
OPS_SHA = '193211d75dbbd45574873a5aabdd0ae736188d97e864e69862eb303e9d7da2a3'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''): h.update(block)
    return h.hexdigest()


def common():
    if sha(HELPER)!=HELPER_SHA: raise ValueError('Owned cleanup helper changed')
    spec=importlib.util.spec_from_file_location('_practical_val_cleanup',HELPER)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def specification(stage,attempt):
    plan,protocol=ROOT/'plans_v1/scene_plan_val.json',ROOT/'protocol_v1.md'
    if sha(plan)!=PLAN_SHA or sha(protocol)!=PROTOCOL_SHA: raise ValueError('Frozen plan or protocol changed')
    code=ROOT/('code_val_v1' if stage=='val' else 'code_eval_val_v1')
    worker=code/('run_val.py' if stage=='val' else 'evaluate_val.py')
    argv=[ENV,'-I','-B',str(worker),'--scene-plan',str(plan),'--scene-plan-sha256',PLAN_SHA,
          '--protocol',str(protocol),'--protocol-sha256',PROTOCOL_SHA,'--worker-sha256',sha(worker),
          '--out-dir',str(ROOT/'runs'/(stage+'_attempt'+str(attempt)))]
    if stage=='val':
        dev,cache=ROOT/'runs/dev_attempt1',ROOT/'runs/cache_attempt1'
        ops=BASE/'dual_teacher_v4/work2_nullspace_residual_20261107/code_v1/operators.py'
        if sha(dev/'prediction_seal.json')!=DEV_SHA or sha(cache/'cache_seal.json')!=CACHE_SHA or sha(ops)!=OPS_SHA:
            raise ValueError('Frozen fitted state or source cache changed')
        argv.extend(['--dev-prediction-dir',str(dev),'--dev-seal-sha256',DEV_SHA,'--cache-dir',str(cache),
                     '--cache-seal-sha256',CACHE_SHA,'--reference-operators',str(ops),'--reference-operators-sha256',OPS_SHA])
        names,inner,outer=('run_val.py','test_run_val.py'),600,630
    else:
        predictions=ROOT/'runs/val_attempt1'
        summary=json.loads((predictions/'summary.json').read_text())
        seal=sha(predictions/'prediction_seal.json')
        if not (summary.get('completed') is True and summary.get('scene_count')==12 and summary.get('fit_count')==0
                and summary.get('query_labels_read') is False and summary.get('prediction_seal_sha256')==seal):
            raise ValueError('Complete no-label validation predictions required')
        extractor=BASE/'dual_teacher_v4/work2_joint_20261106/code/feature_io.py'
        if sha(extractor)!=EXTRACTOR_SHA: raise ValueError('Fixed evaluation mapping changed')
        argv.extend(['--prediction-dir',str(predictions),'--prediction-seal-sha256',seal,'--data-root','/datasets/public/ScanNet200',
                     '--extractor',str(extractor),'--extractor-sha256',EXTRACTOR_SHA])
        names,inner,outer=('evaluate_val.py','test_evaluate_val.py'),120,150
    return dict(stage=stage,attempt=attempt,argv=argv,source_sha256={n:sha(code/n) for n in names},
                dispatcher_sha256=sha(SELF),gpu=7 if stage=='val' else None,cpu_threads=4,
                wall_seconds=inner,outer_wall_seconds=outer,automatic_next_stage=False)


def run_owned(spec,info,state,helper):
    env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='7' if spec['stage']=='val' else '',
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    child=None
    try:
        child=subprocess.Popen(spec['argv'],env=env,cwd=str(SELF.parent),start_new_session=True)
        info['child_pid']=child.pid; helper.save(state,info)
        try:
            rc=child.wait(timeout=spec['outer_wall_seconds']); return rc,'completed' if rc==0 else 'failed'
        except subprocess.TimeoutExpired: return 124,'budget_exhausted'
    finally:
        if child is not None: helper.stop_owned_child(child)


def main():
    import fcntl
    p=argparse.ArgumentParser(); p.add_argument('--stage',required=True,choices=('val','eval_val'))
    p.add_argument('--attempt',type=int,default=1); p.add_argument('--worker',action='store_true'); args=p.parse_args()
    if args.attempt<1: raise ValueError('Positive attempt required')
    helper,jobs=common(),ROOT/'jobs'; name=args.stage+'_attempt'+str(args.attempt)
    state,launch,log=(jobs/(name+s) for s in ('.json','.launch.json','.log'))
    if args.worker:
        info=dict(status='running',stage=args.stage,pid=os.getpid(),started_unix=time.time(),cpu_threads=4); helper.save(state,info)
        try:
            spec=json.loads(launch.read_text())
            if spec!=specification(args.stage,args.attempt): raise ValueError('Frozen validation launch changed')
            if args.stage=='val':
                with GPU_LOCK.open('a') as lock:
                    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB); rc,status=run_owned(spec,info,state,helper)
            else: rc,status=run_owned(spec,info,state,helper)
        except Exception as error:
            rc,status=1,'failed'; info['error']=type(error).__name__+': '+str(error)
        info.update(status=status,returncode=rc,elapsed_seconds=time.time()-info['started_unix'],finished_unix=time.time())
        helper.save(state,info); print(json.dumps(info),flush=True); return rc
    with (jobs/'dispatch_val.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT/'runs'/name).exists(): raise ValueError('Existing validation attempt retained')
        spec=specification(args.stage,args.attempt)
        with launch.open('x') as stream: json.dump(spec,stream,indent=2)
        with log.open('xb') as stream:
            child=subprocess.Popen(['/usr/bin/python3.10','-I','-B',str(SELF),'--worker','--stage',args.stage,'--attempt',str(args.attempt)],
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,cwd=str(SELF.parent),start_new_session=True)
        result=dict(pid=child.pid,stage=args.stage,submitted_unix=time.time(),log=str(log))
        helper.save(jobs/(name+'.submitted.json'),result); print(json.dumps(result),flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
