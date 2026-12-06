#!/usr/bin/env python3
"""Dispatch one fixed-parameter confirmation run under the shared GPU7 lock."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_score_confirmation_20261108'
SELF = ROOT / 'code_dispatch_v1/dispatch.py'
ENV = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
HELPER = BASE / 'work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK = BASE / 'work2_joint_20261106/runs/gpu7.lock'
FIXED = dict(calibration_worker='1a7b7d971a1d54f277f416879cf77da0ec71de1953b4afcd2ab3ded57e26a9e7',
             cache_worker='6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
             operators='c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44',
             query_plan='3a1abca0cca11ed98ccf27d9c9aeb61b4bd7423a5c4d356f9e3086c79fb451f3',
             protocol='7554f0e1a0a77cdbe257dfe3c823ab573ec2b518c82614262bfd87743c569de2',
             calibration_selection='0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da',
             score_selection='4e2d6616975f2addbdf5e5ac592cf19553430e80a4da4bedae8c77069a9baecc',
             source_cache='d11e1005fdc1243b9a9bfaba1f5a0c0e626786601b1de6f7089c86efcb946683')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def helper_module():
    if sha(HELPER) != HELPER_SHA:
        raise ValueError('owned cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_score_confirmation_cleanup', HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def specification(attempt):
    manifest_path = ROOT / 'code_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    paths = dict(calibration_worker=BASE / 'work2_score_calibration_20261108/code_v1/run.py',
                 cache_worker=BASE / 'work2_frozen_cache_20261108/code_v1/run.py',
                 operators=BASE / 'work2_score_calibration_20261108/code_v1/operators.py',
                 query_plan=BASE / 'work2_sparse_confirmation_20261107/plans_v1/scene_plan.json',
                 protocol=ROOT / 'protocol_v1.md')
    directories = dict(calibration_selection_dir=BASE / 'work2_score_calibration_20261108/runs/select_attempt1',
                       score_selection_dir=BASE / 'work2_random_discriminant_20261108/runs/select_attempt1',
                       source_cache_dir=BASE / 'work2_sparse_confirmation_20261107/runs/cache_attempt1')
    worker = ROOT / 'code_v1/run.py'
    if (any(sha(path) != FIXED[name] for name, path in paths.items())
            or sha(worker) != manifest['worker_sha256'] or manifest['protocol_sha256'] != FIXED['protocol']
            or any(sha(path / filename) != FIXED[key] for key, path, filename in (
                ('calibration_selection', directories['calibration_selection_dir'], 'selection_seal.json'),
                ('score_selection', directories['score_selection_dir'], 'selection_seal.json'),
                ('source_cache', directories['source_cache_dir'], 'cache_seal.json')))):
        raise ValueError('fixed confirmation inputs changed')
    summary = json.loads((directories['calibration_selection_dir'] / 'summary.json').read_text(encoding='utf-8'))
    if not (summary.get('completed') is True and summary.get('engineering_passed') is True
            and summary.get('any_nonzero') is True and summary.get('query_labels_read') is False
            and summary.get('selection_seal_sha256') == FIXED['calibration_selection']):
        raise ValueError('completed fixed calibration selection required')
    values = dict(stage='full', **{name: str(path) for name, path in paths.items()},
                  **{name: str(path) for name, path in directories.items()},
                  worker_sha256=manifest['worker_sha256'], out_dir=str(ROOT / 'runs' / ('full_attempt' + str(attempt))))
    argv = [ENV, '-I', '-B', str(worker)]
    for name, value in values.items():
        argv += ['--' + name.replace('_', '-'), value]
    return dict(stage='full', attempt=attempt, argv=argv, inputs=FIXED, manifest_sha256=sha(manifest_path),
                dispatcher_sha256=sha(SELF), gpu=7, cpu_threads=4, wall_seconds=2400,
                outer_wall_seconds=2430, automatic_next_stage=False)


def run_owned(spec, info, state, helper):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    child = None
    try:
        child = subprocess.Popen(spec['argv'], env=env, cwd=str(SELF.parent), start_new_session=True)
        info['child_pid'] = child.pid
        helper.save(state, info)
        try:
            rc = child.wait(timeout=spec['outer_wall_seconds'])
            return rc, 'completed' if rc == 0 else 'failed'
        except subprocess.TimeoutExpired:
            return 124, 'budget_exhausted'
    finally:
        if child is not None:
            helper.stop_owned_child(child)


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('positive attempt required')
    helper, jobs = helper_module(), ROOT / 'jobs'
    name = 'full_attempt' + str(args.attempt)
    state, launch, log = [jobs / (name + suffix) for suffix in ('.json', '.launch.json', '.log')]
    if args.worker:
        info = dict(status='running', stage='full', pid=os.getpid(), started_unix=time.time(), cpu_threads=4)
        helper.save(state, info)
        try:
            spec = json.loads(launch.read_text(encoding='utf-8'))
            if spec != specification(args.attempt):
                raise ValueError('fixed confirmation launch changed')
            with GPU_LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                rc, status = run_owned(spec, info, state, helper)
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = type(error).__name__ + ': ' + str(error)
        info.update(status=status, returncode=rc, elapsed_seconds=time.time()-info['started_unix'], finished_unix=time.time())
        helper.save(state, info)
        print(json.dumps(info), flush=True)
        return rc
    with (jobs / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT / 'runs' / name).exists():
            raise ValueError('existing attempt retained')
        spec = specification(args.attempt)
        with launch.open('x', encoding='utf-8') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen(['/usr/bin/python3.10', '-I', '-B', str(SELF), '--worker', '--attempt', str(args.attempt)],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     cwd=str(SELF.parent), start_new_session=True)
        result = dict(pid=child.pid, stage='full', submitted_unix=time.time(), log=str(log))
        helper.save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
