#!/usr/bin/env python3
"""Launch one CPU-only N9 stage, retaining fresh immutable attempts."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE / 'dual_teacher_v4/work2_geometry_20261107'
CODE = ROOT / 'code_v1'
BANK = BASE / 'dual_teacher_v4/work2_selective_20261106/runs/bank'
DATA = BASE / 'data/ScanNet200'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
HELPER = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def common():
    if sha(HELPER) != HELPER_SHA:
        raise ValueError('Frozen owned-process helper changed')
    spec = importlib.util.spec_from_file_location('_n9_owned_cleanup', str(HELPER))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def specification(args):
    out = ROOT / 'runs' / (args.stage + '_attempt' + str(args.attempt))
    files = ['launch.py', 'protocol.md']
    argv = [PYTHON, '-I', '-B']
    if args.stage == 'context':
        files += ['extract_context.py', 'test_extract_context.py']
        argv += [str(CODE / 'extract_context.py'), '--bank', str(BANK / 'control_memory.npz'),
                 '--bank-manifest', str(BANK / 'manifest.json'), '--data-root', str(DATA), '--out-dir', str(out)]
        wall, evidence = 600, {}
    else:
        files += ['run_support_probe.py', 'test_run_support_probe.py', 'rigid.py', 'test_rigid.py']
        candidate = ROOT / 'runs/candidate_attempt1'
        context = ROOT / 'runs/context_attempt1'
        paths = [candidate / 'candidate_seal.json', context / 'context_seal.json']
        evidence = {str(path): sha(path) for path in paths}
        argv += [str(CODE / 'run_support_probe.py'), '--bank', str(BANK / 'control_memory.npz'),
                 '--bank-manifest', str(BANK / 'manifest.json'), '--candidate-dir', str(candidate),
                 '--context-dir', str(context), '--rigid-path', str(CODE / 'rigid.py'), '--out-dir', str(out),
                 '--candidate-seal-sha256', evidence[str(paths[0])],
                 '--context-seal-sha256', evidence[str(paths[1])]]
        wall = 300
    return dict(argv=argv, stage=args.stage, attempt=args.attempt, wall_seconds=wall,
                outer_wall_seconds=wall + 30, cpu_threads=4, gpu_used=False,
                source_sha256={name: sha(CODE / name) for name in files},
                input_seal_sha256=evidence, automatic_next_stage=False)


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('context', 'probe'), required=True)
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('Positive attempt required')
    helper = common()
    jobs = ROOT / 'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    name = args.stage + '_attempt' + str(args.attempt)
    state, launch, log = (jobs / (name + suffix) for suffix in ('.json', '.launch.json', '.log'))
    if args.worker:
        info = dict(pid=os.getpid(), status='running', stage=args.stage, started_unix=time.time(),
                    gpu_used=False, cpu_threads=4, log=str(log))
        helper.save(state, info)
        try:
            spec = json.loads(launch.read_text())
            if spec != specification(args):
                raise ValueError('Frozen CPU stage identity changed')
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
            if args.stage == 'probe':
                env['N9_RIGID_SHA256'] = spec['source_sha256']['rigid.py']
            child = None
            try:
                child = subprocess.Popen(spec['argv'], env=env, cwd=str(CODE), start_new_session=True)
                info['child_pid'] = child.pid
                helper.save(state, info)
                try:
                    rc = child.wait(timeout=spec['outer_wall_seconds'])
                    status = 'completed' if rc == 0 else 'failed'
                except subprocess.TimeoutExpired:
                    rc, status = 124, 'budget_exhausted'
            finally:
                if child is not None:
                    helper.stop_owned_child(child)
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = str(error)
        info.update(status=status, returncode=rc, elapsed_seconds=time.time() - info['started_unix'],
                    finished_unix=time.time())
        helper.save(state, info)
        print(json.dumps(info), flush=True)
        return rc
    with (jobs / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT / 'runs' / name).exists():
            raise ValueError('Existing N9 attempt retained')
        spec = specification(args)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PYTHON, '-I', '-B', str(CODE / 'launch.py'), '--worker',
                                      '--stage', args.stage, '--attempt', str(args.attempt)],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     cwd=str(CODE), start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        helper.save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
