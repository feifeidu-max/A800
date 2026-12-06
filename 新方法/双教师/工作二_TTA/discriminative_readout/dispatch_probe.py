#!/usr/bin/env python
"""One manually launched CPU research probe; no subsequent task is scheduled."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

WORK = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_readout_20261106')
SOURCE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs')
PY = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
INPUT_SHA256 = {
    'bank/manifest.json': 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
    'dev/run.json': '329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921',
    'selection/summary.json': '219397a39fe9f0c3aa6516ac7c9494b4a515281ccb2db24e27b1d6153b4c5643',
}


def check_inputs():
    actual = {name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() for name in INPUT_SHA256}
    if actual != INPUT_SHA256:
        raise RuntimeError('Approved input root SHA256 mismatch')
    return actual


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(str(temporary), str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', action='store_true')
    ap.add_argument('--status', action='store_true')
    args = ap.parse_args()
    jobs = WORK / 'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    state, launch, log = jobs / 'probe.json', jobs / 'probe.launch.json', jobs / 'probe.log'
    if args.status:
        print(state.read_text() if state.exists() else '{"status":"not_started"}')
        return 0
    if args.worker:
        spec = json.loads(launch.read_text())
        info = dict(pid=os.getpid(), stage='N1_CPU_probe', status='running', started_unix=time.time(),
                    log=str(log), device='cpu', command_sha256=hashlib.sha256(launch.read_bytes()).hexdigest())
        save(state, info)
        try:
            if spec['input_sha256'] != INPUT_SHA256:
                raise RuntimeError('Launch input hashes differ from approved roots')
            info['input_sha256'] = check_inputs()
        except (OSError, KeyError, RuntimeError) as error:
            info.update(status='failed', error=str(error), returncode=1, finished_unix=time.time())
            save(state, info)
            return 1
        for filename, value in spec['source_sha256'].items():
            if hashlib.sha256((WORK / 'code' / filename).read_bytes()).hexdigest() != value:
                info.update(status='failed', error='source_changed', returncode=1, finished_unix=time.time())
                save(state, info)
                return 1
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
        child = subprocess.Popen(spec['argv'], env=env, start_new_session=True)
        info['child_pid'] = child.pid
        save(state, info)
        try:
            rc = child.wait(timeout=1830)
            status = 'completed' if rc == 0 else 'failed'
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            rc, status = 124, 'budget_exhausted'
        info.update(status=status, returncode=rc, finished_unix=time.time(), elapsed_seconds=time.time() - info['started_unix'])
        save(state, info)
        print(json.dumps(info, indent=2), flush=True)
        return rc
    with (jobs / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists():
            raise RuntimeError('Existing job retained; inspect before explicit resume or new version')
        argv = [PY, '-I', '-B', str(WORK / 'code/run_probe.py'), '--bank-dir', str(SOURCE / 'bank'),
                '--dev-dir', str(SOURCE / 'dev'), '--out-dir', str(WORK / 'runs/N1'), '--wall-seconds', '1800']
        spec = dict(argv=argv, source_sha256={name: hashlib.sha256((WORK / 'code' / name).read_bytes()).hexdigest()
                                             for name in ('run_probe.py', 'test_probe.py', 'dispatch_probe.py')},
                    input_sha256=check_inputs(), cpu_threads=4)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PY, str(Path(__file__).resolve()), '--worker'],
                                     stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     start_new_session=True)
        receipt = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        save(jobs / 'probe.submitted.json', receipt)
        print(json.dumps(receipt, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
