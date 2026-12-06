#!/usr/bin/env python3
"""Launch fixed N3-B1 features once, holding the shared GPU7 lock."""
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
SELECTIVE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs')
LOCK = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock')
EXPECTED = {
    str(ROOT / 'assets/model_v2/sonata.pth'): 'c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50',
    str(ROOT / 'assets/model_v2/config.json'): '666331ec3c0b55ca8e8011e09fb7eaad52d9b995db00f639bfe7746d699c8923',
    str(SELECTIVE / 'bank/manifest.json'): 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
    str(SELECTIVE / 'bank/control_memory.npz'): '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
    str(SELECTIVE / 'dev/run.json'): '329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(temp, path)


def specification():
    for path, expected in EXPECTED.items():
        if sha(Path(path)) != expected:
            raise RuntimeError('Fixed input SHA mismatch: ' + path)
    sources = {name: sha(ROOT / 'code' / name) for name in ('cache_sonata.py', 'test_cache.py', 'smoke_sonata.py', 'test_smoke.py', 'dispatch_cache.py')}
    argv = [PYTHON, '-I', '-B', str(ROOT / 'code/cache_sonata.py'), '--source-dir', str(ROOT / 'assets/source_18c09ff'),
            '--weight', str(ROOT / 'assets/model_v2/sonata.pth'), '--config', str(ROOT / 'assets/model_v2/config.json'),
            '--bank-dir', str(SELECTIVE / 'bank'), '--dev-dir', str(SELECTIVE / 'dev'),
            '--data-root', '/duqifei/duqifei/fewshot/HOP3D/data/ScanNet200',
            '--out-dir', str(ROOT / 'runs/features'), '--wall-seconds', '3600']
    return dict(argv=argv, source_sha256=sources, input_sha256=EXPECTED, gpu=7, cpu_threads=4,
                wall_seconds=3600, outer_wall_seconds=3630, next_stage_automatic=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', action='store_true')
    p.add_argument('--status', action='store_true')
    args = p.parse_args()
    jobs = ROOT / 'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    state, launch, log = jobs / 'cache.json', jobs / 'cache.launch.json', jobs / 'cache.log'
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
                if spec != specification():
                    raise RuntimeError('Frozen input, source or command changed')
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                           PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1')
                child = subprocess.Popen(spec['argv'], env=env, start_new_session=True)
                record['child_pid'] = child.pid
                save(state, record)
                try:
                    rc = child.wait(timeout=3630)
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
            raise RuntimeError('Existing cache task retained; refuse overwrite')
        spec = specification()
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PYTHON, '-I', '-B', str(Path(__file__).resolve()), '--worker'],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        save(jobs / 'cache.submitted.json', result)
        print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
