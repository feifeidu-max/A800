#!/usr/bin/env python3
"""Manually launch the CPU-only fixed N6-A renderer with owned-process cleanup."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_render_semantics_20261107')
DEV = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/dev')
DATA = Path('/duqifei/duqifei/fewshot/HOP3D/data/ScanNet200')
POSE = Path('/chencen005/users/duqifei/open3dis_data/Scannet200_2D_2interval/train/scene0392_00/pose/00000.txt')
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
DEV_SHA = '329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921'
POSE_SHA = '74b7356dc9ac612d9e19c7b12f33193a0d6b601afd11c44b3e981fa42df0a56a'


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


def stop(child):
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
    else:
        child.wait()


def specification():
    if sha(DEV/'run.json') != DEV_SHA or sha(POSE) != POSE_SHA:
        raise RuntimeError('Fixed dev or pose identity changed')
    sources = {name: sha(ROOT/'code'/name) for name in
               ('render_preflight.py', 'test_render.py', 'dispatch_render.py')}
    argv = [PYTHON, '-I', '-B', str(ROOT/'code/render_preflight.py'), '--dev-dir', str(DEV),
            '--data-root', str(DATA), '--pose', str(POSE), '--out-dir', str(ROOT/'runs/render'),
            '--wall-seconds', '120']
    return dict(argv=argv, source_sha256=sources, dev_sha256=DEV_SHA, pose_sha256=POSE_SHA,
                cpu_threads=4, gpu_used=False, wall_seconds=120, outer_wall_seconds=150,
                automatic_next_stage=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args()
    jobs = ROOT/'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    state, launch, log = jobs/'render.json', jobs/'render.launch.json', jobs/'render.log'
    if args.status:
        print(state.read_text() if state.exists() else '{"status":"not_started"}')
        return 0
    if args.worker:
        info = dict(pid=os.getpid(), status='running', started_unix=time.time(), log=str(log))
        save(state, info)
        child = None
        try:
            spec = json.loads(launch.read_text())
            if spec != specification():
                raise RuntimeError('Frozen launch identity changed')
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
            child = subprocess.Popen(spec['argv'], env=env, start_new_session=True)
            info['child_pid'] = child.pid
            save(state, info)
            try:
                rc = child.wait(timeout=150)
                status = 'completed' if rc == 0 else 'failed'
            except subprocess.TimeoutExpired:
                rc, status = 124, 'budget_exhausted'
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = str(error)
        finally:
            if child is not None:
                stop(child)
        info.update(status=status, returncode=rc, finished_unix=time.time(), elapsed_seconds=time.time()-info['started_unix'])
        save(state, info)
        print(json.dumps(info), flush=True)
        return rc
    with (jobs/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists():
            raise RuntimeError('Existing renderer output retained')
        spec = specification()
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PYTHON, '-I', '-B', str(Path(__file__).resolve()), '--worker'],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        save(jobs/'render.submitted.json', result)
        print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
