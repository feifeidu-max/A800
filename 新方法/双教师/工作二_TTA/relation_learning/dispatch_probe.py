#!/usr/bin/env python3
"""Manually launch the fixed N4 relation probe, with one owned GPU7 process group."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_relation_20261107')
BANK = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/bank')
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
GPU_LOCK = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock')
ROOT_SHA = {'manifest.json': 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
            'control_memory.npz': '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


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


def specification():
    for name, expected in ROOT_SHA.items():
        if sha(BANK/name) != expected:
            raise RuntimeError('Fixed support input changed: '+name)
    sources = {name: sha(ROOT/'code'/name) for name in ('run_probe.py', 'test_probe.py', 'dispatch_probe.py', 'test_dispatch.py')}
    argv = [PYTHON, '-I', '-B', str(ROOT/'code/run_probe.py'), '--bank-dir', str(BANK),
            '--out-dir', str(ROOT/'runs/probe'), '--wall-seconds', '900']
    return dict(argv=argv, source_sha256=sources, input_sha256=ROOT_SHA, gpu=7, cpu_threads=4,
                wall_seconds=900, outer_wall_seconds=930, automatic_next_stage=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args()
    jobs = ROOT/'jobs'; jobs.mkdir(parents=True, exist_ok=True)
    state, launch, log = jobs/'probe.json', jobs/'probe.launch.json', jobs/'probe.log'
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
                if spec != specification():
                    raise RuntimeError('Frozen code or input specification changed')
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                           OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, start_new_session=True)
                    info['child_pid'] = child.pid; save(state, info)
                    try:
                        rc = child.wait(timeout=930)
                        status = 'completed' if rc == 0 else 'failed'
                    except subprocess.TimeoutExpired:
                        rc, status = 124, 'budget_exhausted'
                finally:
                    if child is not None:
                        stop_owned_child(child)
        except Exception as error:
            rc, status = 1, 'failed'; info['error'] = str(error)
        info.update(status=status, returncode=rc, finished_unix=time.time(), elapsed_seconds=time.time()-info['started_unix'])
        save(state, info); print(json.dumps(info), flush=True)
        return rc
    with (jobs/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists():
            raise RuntimeError('Existing job retained; refuse overwrite')
        spec = specification()
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PYTHON, '-I', '-B', str(Path(__file__).resolve()), '--worker'],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        save(jobs/'probe.submitted.json', result); print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
