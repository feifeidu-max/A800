#!/usr/bin/env python3
"""Manually dispatch one frozen CPU-only N20 support-visibility preflight."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE / 'dual_teacher_v4/work2_render_dense_20261107'
CODE = ROOT / 'code_coverage_v1'
PYTHON = str(BASE / 'dual_teacher_v4/work2_conditional_hierarchy_20261107/env_v1/bin/python')
HELPER = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
RENDERER_SHA = '1399266aaabfe14dcfca28718ea6fc137c4645f1e50dec84c12729d71ce70063'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def common():
    if sha(HELPER) != HELPER_SHA:
        raise ValueError('Owned cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_n20b_owned_cleanup', HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def specification(attempt):
    paths = dict(renderer=BASE / 'dual_teacher_v4/work2_render_semantics_20261107/code/render_preflight.py',
                 bank=BASE / 'dual_teacher_v4/work2_selective_20261106/runs/bank/control_memory.npz',
                 bank_manifest=BASE / 'dual_teacher_v4/work2_selective_20261106/runs/bank/manifest.json',
                 protocol=CODE / 'protocol.md', worker=CODE / 'coverage.py')
    expected = dict(renderer=RENDERER_SHA, bank=BANK_SHA, bank_manifest=MANIFEST_SHA,
                    protocol=sha(paths['protocol']), worker=sha(paths['worker']))
    if any(sha(paths[key]) != digest for key, digest in expected.items()):
        raise ValueError('Frozen coverage asset changed')
    argv = [PYTHON, '-I', '-B', str(paths['worker'])]
    for key in ('renderer', 'bank', 'bank_manifest', 'protocol'):
        argv.extend(['--' + key.replace('_', '-'), str(paths[key])])
    for key, digest in expected.items():
        argv.extend(['--' + key.replace('_', '-') + '-sha256', digest])
    argv.extend(['--data-root', '/datasets/public/ScanNet200', '--pose-root',
                 '/chencen005/users/duqifei/open3dis_data/Scannet200_2D_2interval/train',
                 '--out-dir', str(ROOT / 'runs' / ('coverage_attempt' + str(attempt)))])
    names = ('coverage.py', 'test_coverage.py', 'dispatch_coverage.py', 'protocol.md')
    return dict(argv=argv, attempt=attempt, inputs=expected,
                source_sha256={name: sha(CODE / name) for name in names}, gpu_used=False,
                cpu_threads=4, wall_seconds=1200, outer_wall_seconds=1230, automatic_next_stage=False)


def main():
    import fcntl
    p = argparse.ArgumentParser()
    p.add_argument('--attempt', type=int, default=1)
    p.add_argument('--worker', action='store_true')
    args = p.parse_args()
    if args.attempt < 1:
        raise ValueError('Positive attempt required')
    helper, jobs = common(), ROOT / 'jobs'
    name = 'coverage_attempt' + str(args.attempt)
    state, launch, log = (jobs / (name + suffix) for suffix in ('.json', '.launch.json', '.log'))
    if args.worker:
        info = dict(status='running', pid=os.getpid(), started_unix=time.time(), gpu_used=False, cpu_threads=4)
        helper.save(state, info)
        child = None
        try:
            spec = json.loads(launch.read_text())
            if spec != specification(args.attempt):
                raise ValueError('Frozen coverage launch changed')
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
            child = subprocess.Popen(spec['argv'], env=env, cwd=str(CODE), start_new_session=True)
            info['child_pid'] = child.pid
            helper.save(state, info)
            try:
                rc = child.wait(timeout=1230)
                status = 'completed' if rc == 0 else 'failed'
            except subprocess.TimeoutExpired:
                rc, status = 124, 'budget_exhausted'
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = type(error).__name__ + ': ' + str(error)
        finally:
            if child is not None:
                helper.stop_owned_child(child)
        info.update(status=status, returncode=rc, elapsed_seconds=time.time() - info['started_unix'], finished_unix=time.time())
        helper.save(state, info)
        print(json.dumps(info), flush=True)
        return rc
    with (jobs / 'coverage_dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT / 'runs' / name).exists():
            raise ValueError('Existing coverage attempt retained')
        spec = specification(args.attempt)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen(['/usr/bin/python3.10', '-I', '-B', str(CODE / 'dispatch_coverage.py'),
                                      '--worker', '--attempt', str(args.attempt)], stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, cwd=str(CODE), start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        helper.save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result), flush=True)
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
