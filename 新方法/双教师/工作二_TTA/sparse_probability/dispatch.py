#!/usr/bin/env python3
"""Manually launch fixed sparse-neighbour predictions or sealed evaluation."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE=Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT=BASE/'dual_teacher_v4/work2_sparse_probability_20261107'
PRIOR=BASE/'dual_teacher_v4/work2_practical_adaptation_20261107'
SELF=ROOT/'code_dispatch_v1/dispatch.py'
ENV=str(BASE/'dual_teacher_v4/work2_conditional_hierarchy_20261107/env_v1/bin/python')
HELPER=BASE/'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA='9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK=BASE/'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'
FIXED=dict(scene_plan='fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a',
    dev_predictions='2ff8f8b61bb62e458929e001183f9c31cfbd592b3ddd0f6593af89dcc2f7d1cd',
    cache='2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038',
    baseline_predictions='9b44c400a64587ab2cdf4f9e2e43ceb8abc892677b10ae3ae4f4a0920687c685',
    reference_operators='193211d75dbbd45574873a5aabdd0ae736188d97e864e69862eb303e9d7da2a3',
    protocol='1957895fe12f4e3f56241b7cdb118e3f47f0a5e182a40df5c4c56fc87c3fdbfd',
    reference_evaluator='bb1021c8b74cb11ec38cadcaf4143459b7289012155aa51796e2fc3b92a175db',
    extractor='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''): h.update(block)
    return h.hexdigest()


def common():
    if sha(HELPER)!=HELPER_SHA: raise ValueError('Owned cleanup helper changed')
    spec=importlib.util.spec_from_file_location('_sparse_probability_cleanup',HELPER)
    helper=importlib.util.module_from_spec(spec); spec.loader.exec_module(helper); return helper


def specification(stage,attempt):
    protocol=ROOT/'protocol_v1.md'; plan=PRIOR/'plans_v1/scene_plan_val.json'
    if sha(protocol)!=FIXED['protocol'] or sha(plan)!=FIXED['scene_plan']: raise ValueError('Frozen graph plan/protocol changed')
    code=ROOT/('code_v1' if stage=='scene' else 'code_evaluate_v1')
    worker=code/('run_scene.py' if stage=='scene' else 'evaluate.py')
    argv=[ENV,'-I','-B',str(worker),'--scene-plan',str(plan),'--scene-plan-sha256',FIXED['scene_plan'],
          '--protocol',str(protocol),'--protocol-sha256',FIXED['protocol'],'--worker-sha256',sha(worker),
          '--out-dir',str(ROOT/'runs'/(stage+'_attempt'+str(attempt)))]
    if stage=='scene':
        paths=dict(dev_prediction_dir=PRIOR/'runs/dev_attempt1',cache_dir=PRIOR/'runs/cache_attempt1',
            baseline_prediction_dir=PRIOR/'runs/val_attempt1',operators=code/'operators.py',
            reference_operators=BASE/'dual_teacher_v4/work2_nullspace_residual_20261107/code_v1/operators.py')
        for key,path in paths.items(): argv.extend(['--'+key.replace('_','-'),str(path)])
        for key,root,keysha in (('dev',paths['dev_prediction_dir'],'dev_predictions'),('cache',paths['cache_dir'],'cache'),
                                ('baseline',paths['baseline_prediction_dir'],'baseline_predictions')):
            seal=root/('cache_seal.json' if key=='cache' else 'prediction_seal.json')
            if sha(seal)!=FIXED[keysha]: raise ValueError('Frozen previous seal changed')
            argv.extend(['--'+key+'-seal-sha256',FIXED[keysha]])
        if sha(paths['reference_operators'])!=FIXED['reference_operators']: raise ValueError('Frozen CE readout changed')
        argv.extend(['--operators-sha256',sha(paths['operators']),'--reference-operators-sha256',FIXED['reference_operators']])
        names,inner,outer=('operators.py','test_operators.py','run_scene.py','test_run_scene.py'),1200,1230
    else:
        predictions=ROOT/'runs/scene_attempt1'; summary=json.loads((predictions/'summary.json').read_text())
        seal=sha(predictions/'prediction_seal.json')
        if not (summary.get('completed') is True and summary.get('scene_count')==12 and summary.get('fit_count')==0
                and summary.get('prediction_seal_sha256')==seal and summary.get('query_labels_read') is False):
            raise ValueError('Complete no-label sparse predictions required')
        reference=PRIOR/'code_eval_val_v1/evaluate_val.py'
        extractor=BASE/'dual_teacher_v4/work2_joint_20261106/code/feature_io.py'
        if sha(reference)!=FIXED['reference_evaluator'] or sha(extractor)!=FIXED['extractor']:
            raise ValueError('Frozen evaluation or class mapping changed')
        argv.extend(['--prediction-dir',str(predictions),'--prediction-seal-sha256',seal,
            '--data-root','/datasets/public/ScanNet200','--extractor',str(extractor),'--extractor-sha256',FIXED['extractor'],
            '--reference-evaluator',str(reference),'--reference-evaluator-sha256',FIXED['reference_evaluator']])
        names,inner,outer=('evaluate.py','test_evaluate.py'),120,150
    return dict(stage=stage,attempt=attempt,argv=argv,inputs=FIXED,dispatcher_sha256=sha(SELF),
        source_sha256={n:sha(code/n) for n in names},gpu=7 if stage=='scene' else None,cpu_threads=4,
        wall_seconds=inner,outer_wall_seconds=outer,automatic_next_stage=False)


def run_owned(spec,info,state,helper):
    env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='7' if spec['stage']=='scene' else '',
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
    p=argparse.ArgumentParser(); p.add_argument('--stage',required=True,choices=('scene','evaluate'))
    p.add_argument('--attempt',type=int,default=1); p.add_argument('--worker',action='store_true'); args=p.parse_args()
    if args.attempt<1: raise ValueError('Positive attempt required')
    helper,jobs=common(),ROOT/'jobs'; name=args.stage+'_attempt'+str(args.attempt)
    state,launch,log=(jobs/(name+s) for s in ('.json','.launch.json','.log'))
    if args.worker:
        info=dict(status='running',stage=args.stage,pid=os.getpid(),started_unix=time.time(),cpu_threads=4); helper.save(state,info)
        try:
            spec=json.loads(launch.read_text())
            if spec!=specification(args.stage,args.attempt): raise ValueError('Frozen sparse launch changed')
            if args.stage=='scene':
                with GPU_LOCK.open('a') as lock:
                    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB); rc,status=run_owned(spec,info,state,helper)
            else: rc,status=run_owned(spec,info,state,helper)
        except Exception as error:
            rc,status=1,'failed'; info['error']=type(error).__name__+': '+str(error)
        info.update(status=status,returncode=rc,elapsed_seconds=time.time()-info['started_unix'],finished_unix=time.time())
        helper.save(state,info); print(json.dumps(info),flush=True); return rc
    with (jobs/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT/'runs'/name).exists(): raise ValueError('Existing attempt retained')
        spec=specification(args.stage,args.attempt)
        with launch.open('x') as stream: json.dump(spec,stream,indent=2)
        with log.open('xb') as stream:
            child=subprocess.Popen(['/usr/bin/python3.10','-I','-B',str(SELF),'--worker','--stage',args.stage,'--attempt',str(args.attempt)],
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,cwd=str(SELF.parent),start_new_session=True)
        result=dict(pid=child.pid,stage=args.stage,submitted_unix=time.time(),log=str(log))
        helper.save(jobs/(name+'.submitted.json'),result); print(json.dumps(result),flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
