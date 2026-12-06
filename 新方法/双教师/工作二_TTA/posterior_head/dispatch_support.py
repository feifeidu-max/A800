#!/usr/bin/env python3
"""Launch one label-free complete support cache; never launch fitting."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE=Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT=BASE/'dual_teacher_v4/work2_posterior_head_20261107'
CODE=ROOT/'code_support_v1'
PYTHON='/duqifei/duqifei/.conda/envs/pointcept/bin/python'
N7=BASE/'dual_teacher_v4/work2_native_semantics_20261107/code'
HELPER=N7/'dispatch_smoke.py'
HELPER_SHA='9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK=BASE/'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()


def common():
    if sha(HELPER)!=HELPER_SHA: raise ValueError('Frozen process cleanup helper changed')
    spec=importlib.util.spec_from_file_location('_n11c_owned_cleanup',str(HELPER))
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def specification(attempt):
    paths={'source':N7/'cache_source.py','adapter':ROOT/'code_v1/adapter.py',
        'smoke':ROOT/'code_v1/smoke_capture.py','projected':ROOT/'code_projected_v1/cache_projected.py',
        'basis':ROOT/'basis_v1/span_arrays.npz','basis_report':ROOT/'basis_v1/span_report.json',
        'engineering_summary':ROOT/'runs/projected_attempt1/summary.json',
        'engineering_seal':ROOT/'runs/projected_attempt1/seal.json',
        'engineering_audit':ROOT/'audits/projected_attempt1_audit.json'}
    expected={'source':'59a23039291654b3b1987eea60c7282b5986bd816cbe3404a68b394f0b7bec21',
        'adapter':'e51bb494d93e94bbbabde4a72bc37705d37d6cebf59380c4283a528e09848e31',
        'smoke':'e8d614c72a38d6480b529b518ae4452a46ea6cc7bd487ab27888f249a1a3e536',
        'projected':'ca5e240efd50bd7370e7992f4b7c1382d248181ef7f562263831c09e6289f275',
        'basis':'d7248ada32499b9e4c593c709f3cfc294b4da8008648084e8ff95edfbdf87de5',
        'basis_report':'1d0c641bec493acfd9c3044ee3e71ebf3916013b9ce9bae92c008c633de1066b',
        'engineering_summary':'9fbb4e88aa94b905bb4b52c1d1b784e51e260c5e79bb16833d42f690a7bb1fcc',
        'engineering_seal':'7dcec74d0efb95113843aa0e38a4db4e374ffae0b49675f06e0d9d9fd3b144d5',
        'engineering_audit':'a7757a29c835ffe55bbd8ef6b51531e5b1755d244de49008d88d5d51b833762a'}
    if any(sha(path)!=expected[key] for key,path in paths.items()): raise ValueError('Fixed support-cache input changed')
    files=('cache_support.py','test_cache_support.py','dispatch_support.py','protocol.md')
    argv=[PYTHON,'-I','-B',str(CODE/'cache_support.py'),
        '--bank-dir',str(BASE/'dual_teacher_v4/work2_selective_20261106/runs/bank'),
        '--source-helper',str(paths['source']),'--adapter',str(paths['adapter']),
        '--smoke-helper',str(paths['smoke']),'--basis-dir',str(ROOT/'basis_v1'),
        '--projected-helper',str(paths['projected']),'--engineering-dir',str(ROOT/'runs/projected_attempt1'),
        '--engineering-audit',str(paths['engineering_audit']),
        '--out-dir',str(ROOT/'runs'/('support_attempt'+str(attempt)))]
    return dict(argv=argv,attempt=attempt,input_sha256=expected,source_sha256={n:sha(CODE/n) for n in files},
        gpu=7,cpu_threads=4,wall_seconds=3600,outer_wall_seconds=3630,automatic_next_stage=False)


def main():
    import fcntl
    parser=argparse.ArgumentParser(); parser.add_argument('--attempt',type=int,default=1)
    parser.add_argument('--worker',action='store_true'); args=parser.parse_args()
    if args.attempt<1: raise ValueError('Positive attempt required')
    helper=common(); jobs=ROOT/'jobs'; jobs.mkdir(parents=True,exist_ok=True)
    name='support_attempt'+str(args.attempt)
    state,launch,log=(jobs/(name+s) for s in ('.json','.launch.json','.log'))
    if args.worker:
        info=dict(pid=os.getpid(),status='running',started_unix=time.time(),gpu=7,log=str(log))
        helper.save(state,info)
        try:
            with GPU_LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                spec=json.loads(launch.read_text())
                if spec!=specification(args.attempt): raise ValueError('Frozen support-cache launch changed')
                env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='7',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                    OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1')
                child=None
                try:
                    child=subprocess.Popen(spec['argv'],env=env,cwd=str(CODE),start_new_session=True)
                    info['child_pid']=child.pid; helper.save(state,info)
                    try:
                        rc=child.wait(timeout=3630); status='completed' if rc==0 else 'failed'
                    except subprocess.TimeoutExpired: rc,status=124,'budget_exhausted'
                finally:
                    if child is not None: helper.stop_owned_child(child)
        except Exception as error:
            rc,status=1,'failed'; info['error']=str(error)
        info.update(status=status,returncode=rc,elapsed_seconds=time.time()-info['started_unix'],finished_unix=time.time())
        helper.save(state,info); print(json.dumps(info),flush=True); return rc
    with (jobs/'dispatch_support.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT/'runs'/name).exists(): raise ValueError('Existing full-support attempt retained')
        spec=specification(args.attempt)
        with launch.open('x') as stream: json.dump(spec,stream,indent=2)
        with log.open('xb') as stream:
            child=subprocess.Popen([PYTHON,'-I','-B',str(CODE/'dispatch_support.py'),'--worker','--attempt',str(args.attempt)],
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,cwd=str(CODE),start_new_session=True)
        result=dict(pid=child.pid,submitted_unix=time.time(),log=str(log))
        helper.save(jobs/(name+'.submitted.json'),result); print(json.dumps(result))
    return 0


if __name__=='__main__': raise SystemExit(main())
