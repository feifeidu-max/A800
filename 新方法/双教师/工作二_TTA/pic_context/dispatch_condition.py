#!/usr/bin/env python3
"""Run one pinned PIC-Sep interface experiment on GPU7; never auto-evaluate."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE=Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT=BASE/'dual_teacher_v4/work2_pic_context_20261107'
CODE=ROOT/'code_condition_v1'
PYTHON=str(BASE/'dual_teacher_v4/work2_conditional_hierarchy_20261107/env_v1/bin/python')
SYSTEM='/usr/bin/python3.10'
HELPER=BASE/'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA='9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK=BASE/'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'
FIXED=dict(bank='0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
    manifest='ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
    query='52ba1aa491768f1be8c479049b398a0c29a6ac988021f92ced4b9a3e7f0740c2',
    palette='d4dd661f9305ffdc287d7b903dbc868833143e48711e12c0727004b917aae6d8',
    source='bff46688fc080e39e7704be44d62cfb1b5b2edf57e2c7e96072117962e559c16',
    adapter='9e3a6461fc3bef286c5dca0512226a6fb45dacb4658047e34d66121a901217f5',
    checkpoint='56f7c801a4efea0fd670b2ac3bc22453f7a7d7b566a56244c82a61d2284b0315')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(1048576),b''): h.update(b)
    return h.hexdigest()


def common():
    if sha(HELPER)!=HELPER_SHA: raise ValueError('Frozen owned cleanup helper changed')
    spec=importlib.util.spec_from_file_location('_n14_owned_cleanup',HELPER)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def specification(attempt):
    bank=BASE/'dual_teacher_v4/work2_selective_20261106/runs/bank'
    paths=dict(bank=bank/'control_memory.npz',manifest=bank/'manifest.json',
        query=Path('/datasets/public/ScanNet200/train/scene0000_00/coord.npy'),
        palette=ROOT/'source_inputs_v1/color_map_final.npy',source=ROOT/'source_inputs_v1/PIC_Sep.py',
        adapter=ROOT/'code_v1/adapter.py',checkpoint=ROOT/'artifacts_v1/PIC-Sep-ckpt-best.pth')
    if any(sha(p)!=FIXED[k] for k,p in paths.items()): raise ValueError('Frozen PIC input changed')
    info=json.loads((ROOT/'inspection_v1/checkpoint_metadata.json').read_text())
    if not (info['checkpoint_sha256']==FIXED['checkpoint'] and info['weights_only'] is True
            and info['candidates']['base_model']['count']==201 and info['candidates']['base_model']['all_module_prefix'] is True):
        raise ValueError('Explicit checkpoint key/prefix inspection required')
    argv=[PYTHON,'-I','-B',str(CODE/'condition_probe.py'),'--bank',str(paths['bank']),'--bank-manifest',str(paths['manifest']),
        '--query-coord',str(paths['query']),'--palette',str(paths['palette']),'--source-model',str(paths['source']),
        '--adapter',str(paths['adapter']),'--adapter-sha256',FIXED['adapter'],'--checkpoint',str(paths['checkpoint']),
        '--checkpoint-sha256',FIXED['checkpoint'],'--checkpoint-key','base_model','--strip-module-prefix',
        '--smoke-helper',str(ROOT/'code_v1/smoke.py'),'--smoke-helper-sha256','3d8c227e283cc0e3a4974adcd0b534f2e64031b6abfa50c2b8fece318b75081d',
        '--baseline-dir',str(ROOT/'runs/smoke_attempt1'),
        '--baseline-summary-sha256','fc3713e2ff403bb9cb957d42447b3bd2fb6e7fa47589000b82ab86ede5c52b44',
        '--baseline-seal-sha256','bdfb53d70b8990d2f230a76f47d5dd8ff7996c7934e100f8d503d4eb776456bb',
        '--out-dir',str(ROOT/'runs'/('condition_attempt'+str(attempt)))]
    files=('condition_probe.py','test_condition_probe.py','dispatch.py','protocol.md')
    return dict(argv=argv,attempt=attempt,input_sha256=FIXED,source_sha256={n:sha(CODE/n) for n in files},
        checkpoint_inspection_sha256=sha(ROOT/'inspection_v1/checkpoint_metadata.json'),gpu=7,cpu_threads=4,
        wall_seconds=120,outer_wall_seconds=150,automatic_next_stage=False)


def main():
    import fcntl
    p=argparse.ArgumentParser(); p.add_argument('--attempt',type=int,default=1); p.add_argument('--worker',action='store_true'); a=p.parse_args()
    if a.attempt<1: raise ValueError('Positive attempt required')
    helper=common(); jobs=ROOT/'jobs'; name='condition_attempt'+str(a.attempt)
    state,launch,log=(jobs/(name+s) for s in ('.json','.launch.json','.log'))
    if a.worker:
        info=dict(status='running',pid=os.getpid(),started_unix=time.time(),gpu=7,cpu_threads=4); helper.save(state,info)
        try:
            with GPU_LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                spec=json.loads(launch.read_text())
                if spec!=specification(a.attempt): raise ValueError('Frozen PIC launch changed')
                env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='7',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                    OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1')
                child=None
                try:
                    child=subprocess.Popen(spec['argv'],env=env,cwd=str(CODE),start_new_session=True)
                    info['child_pid']=child.pid; helper.save(state,info)
                    try:
                        rc=child.wait(timeout=150); status='completed' if rc==0 else 'failed'
                    except subprocess.TimeoutExpired: rc,status=124,'budget_exhausted'
                finally:
                    if child is not None: helper.stop_owned_child(child)
        except Exception as error:
            rc,status=1,'failed'; info['error']=str(error)
        info.update(status=status,returncode=rc,elapsed_seconds=time.time()-info['started_unix'],finished_unix=time.time())
        helper.save(state,info); print(json.dumps(info),flush=True); return rc
    with (jobs/'dispatch_condition.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT/'runs'/name).exists(): raise ValueError('Existing PIC attempt retained')
        spec=specification(a.attempt)
        with launch.open('x') as stream: json.dump(spec,stream,indent=2)
        with log.open('xb') as stream:
            child=subprocess.Popen([SYSTEM,'-I','-B',str(CODE/'dispatch.py'),'--worker','--attempt',str(a.attempt)],
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,cwd=str(CODE),start_new_session=True)
        result=dict(pid=child.pid,submitted_unix=time.time(),log=str(log)); helper.save(jobs/(name+'.submitted.json'),result); print(json.dumps(result)); return 0


if __name__=='__main__': raise SystemExit(main())
