#!/usr/bin/env python3
"""Dispatch one frozen N11-A smoke on GPU7; never start another stage."""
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
CODE = ROOT / 'code_v1'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
BANK = BASE / 'dual_teacher_v4/work2_selective_20261106/runs/bank'
N7 = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code'
SOURCE = N7 / 'cache_source.py'
SOURCE_SHA = '59a23039291654b3b1987eea60c7282b5986bd816cbe3404a68b394f0b7bec21'
HELPER = N7 / 'dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK = BASE / 'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def helper():
    if sha(HELPER) != HELPER_SHA:
        raise ValueError('Frozen owned-process helper changed')
    spec = importlib.util.spec_from_file_location('_n11_owned_cleanup', str(HELPER))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def specification(attempt):
    if sha(SOURCE) != SOURCE_SHA:
        raise ValueError('Frozen source helper changed')
    files = ('adapter.py', 'test_adapter.py', 'smoke_capture.py', 'test_smoke_capture.py',
             'dispatch.py', 'protocol.md')
    argv = [PYTHON, '-I', '-B', str(CODE / 'smoke_capture.py'), '--bank-dir', str(BANK),
            '--source-helper', str(SOURCE), '--adapter', str(CODE / 'adapter.py'),
            '--out-dir', str(ROOT / 'runs' / ('smoke_attempt' + str(attempt))), '--wall-seconds', '180']
    return dict(argv=argv, attempt=attempt, source_sha256={n: sha(CODE / n) for n in files},
                source_helper_sha256=SOURCE_SHA, helper_sha256=HELPER_SHA, gpu=7,
                cpu_threads=4, wall_seconds=180, outer_wall_seconds=210, automatic_next_stage=False)


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('Positive attempt required')
    common = helper()
    jobs = ROOT / 'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    name = 'smoke_attempt' + str(args.attempt)
    state, launch, log = (jobs / (name + suffix) for suffix in ('.json', '.launch.json', '.log'))
    if args.worker:
        info = dict(pid=os.getpid(), status='running', started_unix=time.time(), gpu=7, log=str(log))
        common.save(state, info)
        try:
            with GPU_LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                spec = json.loads(launch.read_text())
                if spec != specification(args.attempt):
                    raise ValueError('Frozen smoke inputs changed')
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                           OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1',
                           N11_ADAPTER_SHA256=spec['source_sha256']['adapter.py'])
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, cwd=str(CODE), start_new_session=True)
                    info['child_pid'] = child.pid
                    common.save(state, info)
                    try:
                        rc = child.wait(timeout=210)
                        status = 'completed' if rc == 0 else 'failed'
                    except subprocess.TimeoutExpired:
                        rc, status = 124, 'budget_exhausted'
                finally:
                    if child is not None:
                        common.stop_owned_child(child)
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = str(error)
        info.update(status=status, returncode=rc, elapsed_seconds=time.time()-info['started_unix'],
                    finished_unix=time.time())
        common.save(state, info)
        print(json.dumps(info), flush=True)
        return rc
    with (jobs / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT / 'runs' / name).exists():
            raise ValueError('Existing N11 smoke retained')
        spec = specification(args.attempt)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PYTHON, '-I', '-B', str(CODE / 'dispatch.py'), '--worker',
                                      '--attempt', str(args.attempt)], stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, cwd=str(CODE), start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        common.save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
