#!/usr/bin/env python3
"""Manually launch the fixed N3-B2 CPU information probe after completed B1."""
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
SELECTIVE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs')
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
FIXED = {
    str(SELECTIVE / 'bank/manifest.json'): 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
    str(SELECTIVE / 'bank/control_memory.npz'): '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
    str(SELECTIVE / 'dev/run.json'): '329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921',
    str(SELECTIVE / 'selection/summary.json'): '219397a39fe9f0c3aa6516ac7c9494b4a515281ccb2db24e27b1d6153b4c5643',
    str(ROOT / 'runs/features/manifest.json'): '5eabc501c4cd72f1fd38df0bb1ff5291db777306374ee11645212debab84689f',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(temp, path)


def specification():
    for name, expected in FIXED.items():
        if sha(Path(name)) != expected:
            raise RuntimeError('Fixed source input changed')
    manifest_path = ROOT / 'runs/features/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('status') != 'completed' or manifest.get('scenes_completed') != 244:
        raise RuntimeError('Full B1 is not completed')
    roots = dict(FIXED)
    roots[str(manifest_path)] = sha(manifest_path)
    sources = {name: sha(ROOT / 'code' / name) for name in ('readout_probe.py', 'test_readout.py', 'dispatch_readout.py')}
    argv = [PYTHON, '-I', '-B', str(ROOT / 'code/readout_probe.py'), '--feature-dir', str(ROOT / 'runs/features'),
            '--bank-dir', str(SELECTIVE / 'bank'), '--dev-dir', str(SELECTIVE / 'dev'),
            '--out-dir', str(ROOT / 'runs/readout'), '--wall-seconds', '1800']
    return dict(argv=argv, input_sha256=roots, source_sha256=sources, b1_manifest_sha256=roots[str(manifest_path)],
                cpu_threads=4, wall_seconds=1800, outer_wall_seconds=1830, gpu_used=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', action='store_true')
    p.add_argument('--status', action='store_true')
    args = p.parse_args()
    jobs = ROOT / 'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    state, launch, log = jobs / 'readout.json', jobs / 'readout.launch.json', jobs / 'readout.log'
    if args.status:
        print(state.read_text() if state.exists() else '{"status":"not_started"}')
        return 0
    if args.worker:
        record = dict(status='running', pid=os.getpid(), started_unix=time.time(), device='cpu', log=str(log))
        save(state, record)
        try:
            spec = json.loads(launch.read_text())
            if spec != specification():
                raise RuntimeError('Frozen input, code or command changed')
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                       PYTHONUNBUFFERED='1', B1_MANIFEST_SHA256=spec['b1_manifest_sha256'])
            child = subprocess.Popen(spec['argv'], env=env, start_new_session=True)
            record['child_pid'] = child.pid
            save(state, record)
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
        except Exception as error:
            rc, status = 1, 'failed'
            record['error'] = str(error)
        record.update(status=status, returncode=rc, finished_unix=time.time(), elapsed_seconds=time.time()-record['started_unix'])
        save(state, record)
        print(json.dumps(record), flush=True)
        return rc
    with (jobs / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists():
            raise RuntimeError('Existing stage retained; refuse overwrite')
        spec = specification()
        with launch.open('x') as f:
            json.dump(spec, f, indent=2)
        with log.open('xb') as f:
            child = subprocess.Popen([PYTHON, '-I', '-B', str(Path(__file__).resolve()), '--worker'],
                                     stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        record = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        save(jobs / 'readout.submitted.json', record)
        print(json.dumps(record))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
