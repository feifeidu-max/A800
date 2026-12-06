#!/usr/bin/env python3
"""One N11-B engineering cache on GPU7; no full-cache or fit dispatch."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE / 'dual_teacher_v4/work2_posterior_head_20261107'
CODE = ROOT / 'code_projected_v1'
A_CODE = ROOT / 'code_v1'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
SOURCE = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code/cache_source.py'
HELPER = SOURCE.with_name('dispatch_smoke.py')
GPU_LOCK = BASE / 'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'
FIXED = {'source': '59a23039291654b3b1987eea60c7282b5986bd816cbe3404a68b394f0b7bec21',
         'adapter': 'e51bb494d93e94bbbabde4a72bc37705d37d6cebf59380c4283a528e09848e31',
         'smoke': 'e8d614c72a38d6480b529b518ae4452a46ea6cc7bd487ab27888f249a1a3e536',
         'basis': 'd7248ada32499b9e4c593c709f3cfc294b4da8008648084e8ff95edfbdf87de5',
         'report': '1d0c641bec493acfd9c3044ee3e71ebf3916013b9ce9bae92c008c633de1066b',
         'helper': '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()


def common():
    if sha(HELPER) != FIXED['helper']: raise ValueError('Owned-process helper changed')
    spec = importlib.util.spec_from_file_location('_n11b_owned_cleanup', str(HELPER))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def specification(attempt):
    paths = dict(source=SOURCE, adapter=A_CODE/'adapter.py', smoke=A_CODE/'smoke_capture.py',
                 basis=ROOT/'basis_v1/span_arrays.npz', report=ROOT/'basis_v1/span_report.json', helper=HELPER)
    if any(sha(path) != FIXED[key] for key, path in paths.items()): raise ValueError('Fixed N11-B input changed')
    files = ('cache_projected.py', 'test_cache_projected.py', 'dispatch_projected.py', 'protocol.md')
    argv = [PYTHON, '-I', '-B', str(CODE/'cache_projected.py'), '--stage', 'engineering',
            '--bank-dir', str(BASE/'dual_teacher_v4/work2_selective_20261106/runs/bank'),
            '--source-helper', str(SOURCE), '--adapter', str(paths['adapter']), '--smoke-helper', str(paths['smoke']),
            '--basis-dir', str(ROOT/'basis_v1'), '--out-dir', str(ROOT/'runs'/('projected_attempt'+str(attempt)))]
    return dict(argv=argv, attempt=attempt, input_sha256=FIXED,
                source_sha256={name:sha(CODE/name) for name in files}, gpu=7, cpu_threads=4,
                wall_seconds=600, outer_wall_seconds=630, automatic_next_stage=False)


def main():
    import fcntl
    parser = argparse.ArgumentParser(); parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--worker', action='store_true'); args = parser.parse_args()
    if args.attempt < 1: raise ValueError('Positive attempt required')
    helper = common(); jobs = ROOT/'jobs'; jobs.mkdir(parents=True, exist_ok=True)
    name = 'projected_attempt'+str(args.attempt)
    state, launch, log = (jobs/(name+s) for s in ('.json', '.launch.json', '.log'))
    if args.worker:
        info = dict(pid=os.getpid(), status='running', started_unix=time.time(), gpu=7, log=str(log))
        helper.save(state, info)
        try:
            with GPU_LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)
                spec = json.loads(launch.read_text())
                if spec != specification(args.attempt): raise ValueError('Frozen launch changed')
                env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4',
                    MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1',
                    N11_ADAPTER_SHA256=FIXED['adapter'])
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, cwd=str(CODE), start_new_session=True)
                    info['child_pid'] = child.pid; helper.save(state, info)
                    try:
                        rc = child.wait(timeout=630); status = 'completed' if rc == 0 else 'failed'
                    except subprocess.TimeoutExpired: rc, status = 124, 'budget_exhausted'
                finally:
                    if child is not None: helper.stop_owned_child(child)
        except Exception as error:
            rc, status = 1, 'failed'; info['error'] = str(error)
        info.update(status=status, returncode=rc, elapsed_seconds=time.time()-info['started_unix'], finished_unix=time.time())
        helper.save(state, info); print(json.dumps(info), flush=True); return rc
    with (jobs/'dispatch_projected.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT/'runs'/name).exists(): raise ValueError('Existing projected attempt retained')
        spec = specification(args.attempt)
        with launch.open('x') as stream: json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PYTHON,'-I','-B',str(CODE/'dispatch_projected.py'),'--worker','--attempt',str(args.attempt)],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, cwd=str(CODE), start_new_session=True)
        result = dict(pid=child.pid,submitted_unix=time.time(),log=str(log))
        helper.save(jobs/(name+'.submitted.json'),result); print(json.dumps(result))
    return 0


if __name__ == '__main__': raise SystemExit(main())
