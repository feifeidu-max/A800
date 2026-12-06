#!/usr/bin/env python3
"""Start one frozen full support probe; never launch subsequent experiments."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE=Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT=BASE/'dual_teacher_v4/work2_relation_transport_20261107'
CODE=ROOT/'code_support_v1'
PYTHON=str(BASE/'dual_teacher_v4/work2_conditional_hierarchy_20261107/env_v1/bin/python')
SYSTEM='/usr/bin/python3.10'
HELPER=BASE/'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA='9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK=BASE/'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''): h.update(block)
    return h.hexdigest()


def helper():
    if sha(HELPER)!=HELPER_SHA: raise ValueError('Owned cleanup helper changed')
    spec=importlib.util.spec_from_file_location('_n13_cleanup',HELPER)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def specification(attempt):
    inputs=BASE/'dual_teacher_v4/work2_geometry_20261107/runs'
    names=('operators.py','test_operators.py','run_support.py','test_run_support.py','dispatch.py','protocol.md')
    code={n:sha(CODE/n) for n in names}
    bank=BASE/'dual_teacher_v4/work2_selective_20261106/runs/bank'
    argv=[PYTHON,'-I','-B',str(CODE/'run_support.py'),'--candidate-dir',str(inputs/'candidate_attempt1'),
        '--context-dir',str(inputs/'context_attempt1'),'--bank',str(bank/'control_memory.npz'),
        '--bank-manifest',str(bank/'manifest.json'),'--operators',str(CODE/'operators.py'),
        '--out-dir',str(ROOT/'runs'/('support_attempt'+str(attempt)))]
    audit=ROOT/'runs/smoke_v2_attempt1'
    if (sha(audit/'summary.json')!='2647b36255a5109db60de8eb0ff279edd571c90b7787bda3363cf28a9255a155'
        or sha(audit/'output_seal.json')!='968cd92cac5fef66451912a8115221dc77a9aba136f2ee86e4ba4927091f048a'):
        raise ValueError('Frozen successful engineering evidence changed')
    summary=json.loads((audit/'summary.json').read_text())
    if summary.get('engineering_passed') is not True or summary.get('completed') is not True:
        raise ValueError('Successful engineering evidence required')
    return dict(argv=argv,attempt=attempt,source_sha256=code,gpu=7,cpu_threads=4,
        engineering_summary_sha256=sha(audit/'summary.json'),engineering_seal_sha256=sha(audit/'output_seal.json'),
        wall_seconds=600,outer_wall_seconds=630,automatic_next_stage=False)


def main():
    import fcntl
    parser=argparse.ArgumentParser(); parser.add_argument('--attempt',type=int,default=1)
    parser.add_argument('--worker',action='store_true'); a=parser.parse_args()
    if a.attempt<1: raise ValueError('Positive attempt required')
    common=helper(); jobs=ROOT/'jobs'; name='support_attempt'+str(a.attempt)
    state,launch,log=(jobs/(name+s) for s in ('.json','.launch.json','.log'))
    if a.worker:
        info=dict(status='running',pid=os.getpid(),started_unix=time.time(),gpu=7,cpu_threads=4); common.save(state,info)
        try:
            with GPU_LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                spec=json.loads(launch.read_text())
                if spec!=specification(a.attempt): raise ValueError('Frozen N13 launch changed')
                env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='7',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1')
                child=None
                try:
                    child=subprocess.Popen(spec['argv'],env=env,cwd=str(CODE),start_new_session=True)
                    info['child_pid']=child.pid; common.save(state,info)
                    try:
                        rc=child.wait(timeout=630); status='completed' if rc==0 else 'failed'
                    except subprocess.TimeoutExpired: rc,status=124,'budget_exhausted'
                finally:
                    if child is not None: common.stop_owned_child(child)
        except Exception as error:
            rc,status=1,'failed'; info['error']=str(error)
        info.update(status=status,returncode=rc,elapsed_seconds=time.time()-info['started_unix'],finished_unix=time.time())
        common.save(state,info); print(json.dumps(info),flush=True); return rc
    with (jobs/'dispatch_support.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT/'runs'/name).exists(): raise ValueError('Existing attempt retained')
        spec=specification(a.attempt)
        with launch.open('x') as stream: json.dump(spec,stream,indent=2)
        with log.open('xb') as stream:
            child=subprocess.Popen([SYSTEM,'-I','-B',str(CODE/'dispatch.py'),'--worker','--attempt',str(a.attempt)],
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,cwd=str(CODE),start_new_session=True)
        result=dict(pid=child.pid,submitted_unix=time.time(),log=str(log)); common.save(jobs/(name+'.submitted.json'),result); print(json.dumps(result)); return 0


if __name__=='__main__': raise SystemExit(main())
