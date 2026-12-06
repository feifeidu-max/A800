#!/usr/bin/env python3
"""Manually dispatch the fixed N5-B semantic-conditioned mask probe."""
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
FIXED = {
    'dev': '329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921',
    'model': 'bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2',
    'runtime': '7b85c0a06e0c48571ad4aa5ae352ab2b966a8e5f9b45cdab30d35172e8c5a35e',
    'dependency': 'f55f71f71c883ab5e32e48975f38f2dad879b80e6cad26e1435567a8383b4ab8',
    'smoke': 'ad2155ac9b2f7dd7b7a3136d4da36a8587f61fbfcb297d586bcf944f745fce20',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2), encoding='utf-8')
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
    runtime = ROOT/'runtime/pointsam_25f4_py38_v1'
    dependency = ROOT/'dependencies/torkit3d_235e_v1'
    model = ROOT/'assets/official_25f4_fb2c_v1/model.safetensors'
    smoke = ROOT/'runs/smoke_attempt1'
    roots = {'dev': DEV/'run.json', 'runtime': runtime/'runtime_manifest.json',
             'dependency': dependency/'dependency_manifest.json', 'model': model,
             'smoke': smoke/'output_seal.json'}
    for key, path in roots.items():
        if sha(path) != FIXED[key]:
            raise RuntimeError('Fixed root changed: '+key)
    result = json.loads((smoke/'summary.json').read_text())
    if not result.get('smoke_passed') or result.get('status') != 'completed':
        raise RuntimeError('Smoke has not passed')
    sources = {name: sha(ROOT/'code'/name) for name in
               ('run_probe.py', 'test_probe.py', 'smoke_pointsam.py', 'prepare_runtime.py', 'dispatch_probe.py')}
    argv = [PYTHON, '-I', '-B', str(ROOT/'code/run_probe.py'), '--runtime-dir', str(runtime),
            '--dependency-dir', str(dependency), '--weight', str(model), '--dev-dir', str(DEV),
            '--data-root', str(DATA), '--smoke-dir', str(smoke), '--out-dir', str(ROOT/'runs/probe'),
            '--wall-seconds', '900']
    return dict(argv=argv, input_sha256=FIXED, source_sha256=sources,
                gpu=7, cpu_threads=4, wall_seconds=900, outer_wall_seconds=930, automatic_next_stage=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args()
    jobs = ROOT/'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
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
                    raise RuntimeError('Frozen launch identity changed')
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                           OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, start_new_session=True)
                    info['child_pid'] = child.pid
                    save(state, info)
                    try:
                        rc = child.wait(timeout=930)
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
            raise RuntimeError('Existing job retained; refuse overwrite')
        spec = specification()
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PYTHON, '-I', '-B', str(Path(__file__).resolve()), '--worker'],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        save(jobs/'probe.submitted.json', result)
        print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
