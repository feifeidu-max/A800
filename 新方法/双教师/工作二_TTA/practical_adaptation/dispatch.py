#!/usr/bin/env python3
"""Manual, frozen stages for practical CE scene checks; no automatic chaining."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE / 'dual_teacher_v4/work2_practical_adaptation_20261107'
DISPATCH = ROOT / 'code_dispatch_v1/dispatch.py'
ENV = str(BASE / 'dual_teacher_v4/work2_conditional_hierarchy_20261107/env_v1/bin/python')
SOURCE_ENV = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
HELPER = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK = BASE / 'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'
OPS = BASE / 'dual_teacher_v4/work2_nullspace_residual_20261107/code_v1/operators.py'
OPS_SHA = '193211d75dbbd45574873a5aabdd0ae736188d97e864e69862eb303e9d7da2a3'
PROTOCOL_SHA = '18fbe01cea5c8f1d0facb524e91279720fa5efb61304c9dfcc577b54d47f70a8'
QUERY_SHA = 'c79f15999cb688cb02068fde87338edc13f83ffdb090444ece480d21672c0f85'
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
DEV_ROOT = BASE / 'dual_teacher_v4/work2_selective_20261106/runs/dev'
DEV_SHA = '329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921'
BUDGETS = dict(dev=(600,630), evaluate=(120,150), cache=(1800,1830))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def common():
    if sha(HELPER) != HELPER_SHA:
        raise ValueError('Owned cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_practical_owned_cleanup', HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def specification(stage, attempt):
    code = ROOT / ('code_' + stage + '_v1')
    protocol = ROOT / 'protocol_v1.md'
    query = ROOT / 'plans_v1/query_manifest_dev.json'
    if sha(protocol) != PROTOCOL_SHA or sha(query) != QUERY_SHA:
        raise ValueError('Frozen scene protocol or plan changed')
    worker_name = dict(dev='run_dev.py',evaluate='evaluate_dev.py',cache='cache_val.py')[stage]
    worker = code / worker_name
    argv = [SOURCE_ENV if stage == 'cache' else ENV, '-I', '-B', str(worker)]
    if stage == 'dev':
        bank = BASE / 'dual_teacher_v4/work2_selective_20261106/runs/bank'
        paths = dict(source_cache=BASE / 'dual_teacher_v4/work2_native_semantics_20261107/runs/source_cache_attempt1/source_support.npz',
            bank=bank / 'control_memory.npz',bank_manifest=bank / 'manifest.json',
            head_state=BASE / 'dual_teacher_v4/work2_posterior_head_20261107/runs/smoke_attempt1/head_state.npz',
            reference_operators=OPS,dev_root=DEV_ROOT,query_manifest=query)
        for key,path in paths.items():
            argv.extend(['--'+key.replace('_','-'),str(path)])
        argv.extend(['--reference-operators-sha256',OPS_SHA,'--dev-run-sha256',DEV_SHA,'--query-manifest-sha256',QUERY_SHA])
        names = ('run_dev.py','test_run_dev.py')
    elif stage == 'evaluate':
        predictions = ROOT / 'runs/dev_attempt1'
        summary = json.loads((predictions / 'summary.json').read_text())
        seal_sha = sha(predictions / 'prediction_seal.json')
        if not (summary.get('completed') is True and summary.get('fit_count') == 2 and summary.get('scene_count') == 7
                and summary.get('prediction_seal_sha256') == seal_sha and summary.get('query_labels_read') is False):
            raise ValueError('Complete prediction-only stage required before evaluation')
        argv.extend(['--prediction-dir',str(predictions),'--prediction-seal-sha256',seal_sha,
                     '--query-manifest',str(query),'--query-manifest-sha256',QUERY_SHA])
        names = ('evaluate_dev.py','test_evaluate_dev.py')
    else:
        plan = ROOT / 'plans_v1/scene_plan_val.json'
        if sha(plan) != PLAN_SHA:
            raise ValueError('Frozen validation-development plan changed')
        paths = dict(scene_plan=plan,
            extractor=BASE / 'dual_teacher_v4/work2_joint_20261106/code/feature_io.py',
            config=BASE / 'dual_teacher_v4/work2/cfg_regis1.py',
            checkpoint=Path('/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth'))
        expected = dict(scene_plan=PLAN_SHA,extractor='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
            config='4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2',
            checkpoint='9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65')
        for key,path in paths.items():
            argv.extend(['--'+key.replace('_','-'),str(path),'--'+key.replace('_','-')+'-sha256',expected[key]])
        names = ('cache_val.py','test_cache_val.py')
    argv.extend(['--protocol',str(protocol),'--protocol-sha256',PROTOCOL_SHA,'--worker-sha256',sha(worker),
                 '--out-dir',str(ROOT / 'runs' / (stage+'_attempt'+str(attempt)))])
    return dict(argv=argv,stage=stage,attempt=attempt,worker_sha256=sha(worker),dispatch_sha256=sha(DISPATCH),
        source_sha256={name:sha(code/name) for name in names},protocol_sha256=PROTOCOL_SHA,
        query_manifest_sha256=QUERY_SHA,gpu=None if stage=='evaluate' else 7,cpu_threads=4,
        wall_seconds=BUDGETS[stage][0],outer_wall_seconds=BUDGETS[stage][1],automatic_next_stage=False)


def run_owned(spec,info,state,helper):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='' if spec['stage']=='evaluate' else '7',OMP_NUM_THREADS='4',
               MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    child = None
    try:
        child = subprocess.Popen(spec['argv'],env=env,cwd=str(ROOT/('code_'+spec['stage']+'_v1')),start_new_session=True)
        info['child_pid'] = child.pid
        helper.save(state,info)
        try:
            rc = child.wait(timeout=spec['outer_wall_seconds'])
            return rc,'completed' if rc==0 else 'failed'
        except subprocess.TimeoutExpired:
            return 124,'budget_exhausted'
    finally:
        if child is not None:
            helper.stop_owned_child(child)


def main():
    import fcntl
    p = argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=tuple(BUDGETS))
    p.add_argument('--attempt',type=int,default=1)
    p.add_argument('--worker',action='store_true')
    args = p.parse_args()
    if args.attempt < 1:
        raise ValueError('Positive attempt required')
    helper,jobs = common(),ROOT/'jobs'
    name = args.stage+'_attempt'+str(args.attempt)
    state,launch,log = (jobs/(name+suffix) for suffix in ('.json','.launch.json','.log'))
    if args.worker:
        info = dict(status='running',pid=os.getpid(),started_unix=time.time(),stage=args.stage,cpu_threads=4)
        helper.save(state,info)
        try:
            spec = json.loads(launch.read_text())
            if spec != specification(args.stage,args.attempt):
                raise ValueError('Frozen stage launch changed')
            if args.stage == 'evaluate':
                rc,status = run_owned(spec,info,state,helper)
            else:
                with GPU_LOCK.open('a') as lock:
                    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                    rc,status = run_owned(spec,info,state,helper)
        except Exception as error:
            rc,status = 1,'failed'
            info['error'] = type(error).__name__+': '+str(error)
        info.update(status=status,returncode=rc,elapsed_seconds=time.time()-info['started_unix'],finished_unix=time.time())
        helper.save(state,info)
        print(json.dumps(info),flush=True)
        return rc
    with (jobs/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT/'runs'/name).exists():
            raise ValueError('Existing attempt retained')
        spec = specification(args.stage,args.attempt)
        with launch.open('x') as stream:
            json.dump(spec,stream,indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen(['/usr/bin/python3.10','-I','-B',str(DISPATCH),'--worker','--stage',args.stage,'--attempt',str(args.attempt)],
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,cwd=str(DISPATCH.parent),start_new_session=True)
        result = dict(pid=child.pid,submitted_unix=time.time(),stage=args.stage,log=str(log))
        helper.save(jobs/(name+'.submitted.json'),result)
        print(json.dumps(result),flush=True)
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
