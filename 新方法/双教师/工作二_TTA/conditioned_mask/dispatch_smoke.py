#!/usr/bin/env python3
"""Launch one fixed Point-SAM smoke with owned-process cleanup under the GPU7 lock."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_conditioned_mask_20261107')
DEV = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/dev')
DATA = Path('/duqifei/duqifei/fewshot/HOP3D/data/ScanNet200')
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
GPU_LOCK = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock')
MODEL_SHA = 'bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2'
DEV_SHA = '329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(temp, path)


def stop_owned_child(child):
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
    else:
        child.wait()


def specification(attempt):
    weight = ROOT/'assets/official_25f4_fb2c_v1/model.safetensors'
    if sha(weight) != MODEL_SHA or sha(DEV/'run.json') != DEV_SHA:
        raise RuntimeError('Fixed model or input root changed')
    runtime = ROOT/'runtime/pointsam_25f4_py38_v1'
    dependency = ROOT/'dependencies/torkit3d_235e_v1'
    sources = {name: sha(ROOT/'code'/name) for name in
               ('smoke_pointsam.py', 'test_smoke.py', 'prepare_runtime.py', 'dispatch_smoke.py')}
    identity = {str(path): sha(path) for path in
                (runtime/'runtime_manifest.json', dependency/'dependency_manifest.json')}
    out = ROOT/('runs/smoke_attempt'+str(attempt))
    argv = [PYTHON, '-I', '-B', str(ROOT/'code/smoke_pointsam.py'),
            '--runtime-dir', str(runtime), '--dependency-dir', str(dependency),
            '--weight', str(weight), '--dev-dir', str(DEV), '--data-root', str(DATA),
            '--out-dir', str(out), '--wall-seconds', '180']
    return dict(argv=argv, source_sha256=sources, runtime_sha256=identity,
                model_sha256=MODEL_SHA, dev_sha256=DEV_SHA, gpu=7, cpu_threads=4,
                wall_seconds=180, outer_wall_seconds=210, attempt=attempt,
                automatic_next_stage=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.attempt < 1:
        raise RuntimeError('Attempt must be positive')
    jobs = ROOT/'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    name = 'smoke_attempt'+str(args.attempt)
    state, launch, log = jobs/(name+'.json'), jobs/(name+'.launch.json'), jobs/(name+'.log')
    if args.status:
        print(state.read_text() if state.exists() else '{"status":"not_started"}')
        return 0
    if args.worker:
        info = dict(pid=os.getpid(), status='running', started_unix=time.time(), gpu=7, log=str(log))
        save(state, info)
        try:
            with GPU_LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                spec = json.loads(launch.read_text())
                if spec != specification(args.attempt):
                    raise RuntimeError('Frozen code or runtime identity changed')
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                           OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, start_new_session=True)
                    info['child_pid'] = child.pid
                    save(state, info)
                    try:
                        rc = child.wait(timeout=210)
                        status = 'completed' if rc == 0 else 'failed'
                    except subprocess.TimeoutExpired:
                        rc, status = 124, 'budget_exhausted'
                finally:
                    if child is not None:
                        stop_owned_child(child)
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = str(error)
        info.update(status=status, returncode=rc, finished_unix=time.time(),
                    elapsed_seconds=time.time()-info['started_unix'])
        save(state, info)
        print(json.dumps(info), flush=True)
        return rc
    with (jobs/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists():
            raise RuntimeError('Existing attempt retained; refuse overwrite')
        spec = specification(args.attempt)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PYTHON, '-I', '-B', str(Path(__file__).resolve()),
                                      '--worker', '--attempt', str(args.attempt)],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        save(jobs/(name+'.submitted.json'), result)
        print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
