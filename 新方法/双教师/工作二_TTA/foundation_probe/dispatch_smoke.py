#!/usr/bin/env python3
"""Launch one fixed GPU7 smoke, holding the shared research GPU lock."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_foundation_20261107')
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
DEV = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/dev')
LOCK = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock')
MODEL_SHA = 'c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50'
CONFIG_SHA = '666331ec3c0b55ca8e8011e09fb7eaad52d9b995db00f639bfe7746d699c8923'
DEV_SHA = '329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921'


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def specification(attempt):
    model, config = ROOT / 'assets/model_v2/sonata.pth', ROOT / 'assets/model_v2/config.json'
    roots = {str(model): MODEL_SHA, str(config): CONFIG_SHA, str(DEV / 'run.json'): DEV_SHA}
    for path, expected in roots.items():
        if sha(Path(path)) != expected:
            raise RuntimeError('Approved input SHA256 mismatch: ' + path)
    code = {name: sha(ROOT / 'code' / name) for name in ('smoke_sonata.py', 'test_smoke.py', 'dispatch_smoke.py')}
    argv = [PYTHON, '-I', '-B', str(ROOT / 'code/smoke_sonata.py'),
            '--source-dir', str(ROOT / 'assets/source_18c09ff'), '--weight', str(model), '--config', str(config),
            '--dev-dir', str(DEV), '--out-dir', str(ROOT / 'runs' / ('smoke' if attempt == 1 else 'smoke_attempt2')),
            '--scene-dir', '/datasets/public/ScanNet200/train/scene0392_00', '--wall-seconds', '180']
    return dict(argv=argv, input_sha256=roots, source_sha256=code, gpu=7, wall_seconds=180, outer_wall_seconds=210)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', action='store_true')
    p.add_argument('--status', action='store_true')
    p.add_argument('--attempt', type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    name = 'smoke' if args.attempt == 1 else 'smoke_attempt2'
    jobs = ROOT / 'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    state, launch, log = jobs / (name + '.json'), jobs / (name + '.launch.json'), jobs / (name + '.log')
    if args.status:
        print(state.read_text() if state.exists() else '{"status":"not_started"}')
        return 0
    if args.worker:
        record = dict(pid=os.getpid(), status='running', started_unix=time.time(), gpu=7, log=str(log))
        save(state, record)
        try:
            with LOCK.open('a') as gpu_lock:
                fcntl.flock(gpu_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                spec = json.loads(launch.read_text())
                if spec != specification(args.attempt):
                    raise RuntimeError('Frozen command, code or inputs changed')
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                           PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1')
                child = subprocess.Popen(spec['argv'], env=env, start_new_session=True)
                record['child_pid'] = child.pid
                save(state, record)
                try:
                    rc = child.wait(timeout=210)
                    status = 'completed' if rc == 0 else 'failed'
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                    rc, status = 124, 'budget_exhausted'
        except Exception as error:
            rc, status = 1, 'failed'
            record['error'] = str(error)
        record.update(status=status, returncode=rc, finished_unix=time.time(), elapsed_seconds=time.time()-record['started_unix'])
        save(state, record)
        print(json.dumps(record), flush=True)
        return rc
    with (jobs / 'dispatch.lock').open('a') as dispatch_lock:
        fcntl.flock(dispatch_lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists():
            raise RuntimeError('Existing smoke history retained; no automatic retry')
        spec = specification(args.attempt)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PYTHON, '-I', '-B', str(Path(__file__).resolve()), '--attempt', str(args.attempt), '--worker'],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
