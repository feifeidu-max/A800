#!/usr/bin/env python3
"""Pinned N21-A launch with saved CE references and owned process cleanup."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE / 'dual_teacher_v4/work2_triplet_boundary_20261107'
CODE = ROOT / 'code_v1'
PYTHON = str(BASE / 'dual_teacher_v4/work2_conditional_hierarchy_20261107/env_v1/bin/python')
HELPER = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK = BASE / 'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'
FIXED = dict(bank='0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
    bank_manifest='ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
    source_cache='3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920',
    head_state='eb792525afa0d023934130c2527707392c77f45579bb2ab2b477b14381d63944',
    reference_operators='193211d75dbbd45574873a5aabdd0ae736188d97e864e69862eb303e9d7da2a3',
    reference_state_42='9337dcbbb3e59656bf0ce683e4d9948376f661a46db1c7c55a5a958998d66216',
    reference_state_43='10eea31ab88c210af481e36d66ba9af6de1e0dee6d73b73de4a8ae239a13071e')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def common():
    if sha(HELPER) != HELPER_SHA:
        raise ValueError('Owned cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_n21_owned_cleanup', HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def specification(attempt):
    bank = BASE / 'dual_teacher_v4/work2_selective_20261106/runs/bank'
    old = BASE / 'dual_teacher_v4/work2_nullspace_residual_20261107'
    paths = dict(bank=bank / 'control_memory.npz', bank_manifest=bank / 'manifest.json',
        source_cache=BASE / 'dual_teacher_v4/work2_native_semantics_20261107/runs/source_cache_attempt1/source_support.npz',
        head_state=BASE / 'dual_teacher_v4/work2_posterior_head_20261107/runs/smoke_attempt1/head_state.npz',
        reference_operators=old / 'code_v1/operators.py',
        reference_state_42=old / 'runs/smoke_attempt1/state_42_unconstrained.npz',
        reference_state_43=old / 'runs/smoke_attempt1/state_43_unconstrained.npz')
    if any(sha(path) != FIXED[key] for key, path in paths.items()):
        raise ValueError('Frozen N21 source or reference changed')
    argv = [PYTHON, '-I', '-B', str(CODE / 'smoke.py')]
    for key, path in paths.items():
        argv.extend(['--' + key.replace('_', '-'), str(path)])
    for key in ('reference_operators', 'reference_state_42', 'reference_state_43'):
        argv.extend(['--' + key.replace('_', '-') + '-sha256', FIXED[key]])
    for key in ('operators', 'protocol'):
        path = CODE / ('operators.py' if key == 'operators' else 'protocol.md')
        argv.extend(['--' + key, str(path), '--' + key + '-sha256', sha(path)])
    argv.extend(['--worker-sha256', sha(CODE / 'smoke.py'), '--out-dir', str(ROOT / 'runs' / ('smoke_attempt' + str(attempt)))])
    names = ('operators.py', 'test_operators.py', 'smoke.py', 'test_smoke.py', 'dispatch.py', 'protocol.md')
    return dict(argv=argv, attempt=attempt, input_sha256=FIXED,
        source_sha256={n: sha(CODE / n) for n in names}, gpu=7, cpu_threads=4,
        wall_seconds=180, outer_wall_seconds=210, automatic_next_stage=False)


def main():
    import fcntl
    p = argparse.ArgumentParser()
    p.add_argument('--attempt', type=int, default=1)
    p.add_argument('--worker', action='store_true')
    args = p.parse_args()
    if args.attempt < 1:
        raise ValueError('Positive attempt required')
    helper, jobs = common(), ROOT / 'jobs'
    name = 'smoke_attempt' + str(args.attempt)
    state, launch, log = (jobs / (name + suffix) for suffix in ('.json', '.launch.json', '.log'))
    if args.worker:
        info = dict(status='running', pid=os.getpid(), started_unix=time.time(), gpu=7, cpu_threads=4)
        helper.save(state, info)
        try:
            with GPU_LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                spec = json.loads(launch.read_text())
                if spec != specification(args.attempt):
                    raise ValueError('Frozen N21 launch changed')
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, cwd=str(CODE), start_new_session=True)
                    info['child_pid'] = child.pid
                    helper.save(state, info)
                    try:
                        rc = child.wait(timeout=210)
                        status = 'completed' if rc == 0 else 'failed'
                    except subprocess.TimeoutExpired:
                        rc, status = 124, 'budget_exhausted'
                finally:
                    if child is not None:
                        helper.stop_owned_child(child)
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
            raise ValueError('Existing N21 attempt retained')
        spec = specification(args.attempt)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen(['/usr/bin/python3.10', '-I', '-B', str(CODE / 'dispatch.py'), '--worker', '--attempt', str(args.attempt)],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, cwd=str(CODE), start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        helper.save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result), flush=True)
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
