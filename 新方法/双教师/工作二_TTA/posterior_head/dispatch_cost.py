#!/usr/bin/env python3
"""Launch one audited N11 CPU cost fold; no scoring or automatic next stage."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE / 'dual_teacher_v4/work2_posterior_head_20261107'
CODE = ROOT / 'code_cost_v1'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
HELPER = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
FIXED = {'summary': 'ce552e8931873fb45bcbe036fe0f177c10176fdda433f6acbbcfbcfcb4e2d2dc',
    'seal': 'a1f6dfbeea60ebbd39b42a9517aa82b49ba86899fffb16c06275455fd6d77ffd',
    'audit': '399a1667de4ac3e39b62e4d60f5a6475a722a49d870bccc4041bc0b33ae09552',
    'fit': '2c586a3f9219ade8f9a621587a72904681f4e85d4d7d73047b84255abc8437fc',
    'laplace': 'c693d3ae44fa39b47368b94ca1ebcca42a7f789ca565d6e41be539467964d835',
    'bank': '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
    'manifest': 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''): h.update(block)
    return h.hexdigest()


def common():
    if sha(HELPER) != HELPER_SHA: raise ValueError('Owned-child cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_n11_cost_owned_cleanup', HELPER)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def specification(attempt):
    cache = ROOT / 'runs/support_attempt1'
    bank = BASE / 'dual_teacher_v4/work2_selective_20261106/runs/bank'
    paths = dict(summary=cache/'summary.json', seal=cache/'seal.json',
        audit=ROOT/'audits/support_attempt1_audit.json', fit=CODE/'fit_support.py',
        laplace=CODE/'laplace.py', bank=bank/'control_memory.npz', manifest=bank/'manifest.json')
    if any(sha(path) != FIXED[key] for key, path in paths.items()): raise ValueError('Frozen cost input changed')
    audit = json.loads(paths['audit'].read_text())
    if not (audit['passed'] is True and audit['summary_sha256'] == FIXED['summary']
            and audit['seal_sha256'] == FIXED['seal']
            and audit['verifier_sha256'] == '430e45bf97daa7b6190ef2afc553ce40e236073507815de04b831e07be8a2c39'):
        raise ValueError('Exact complete-cache audit required')
    argv = [PYTHON, '-I', '-B', str(paths['fit']), '--stage', 'cost', '--cache-dir', str(cache),
        '--cache-seal-sha256', FIXED['seal'], '--bank', str(paths['bank']),
        '--bank-manifest', str(paths['manifest']), '--laplace-path', str(paths['laplace']),
        '--out-dir', str(ROOT/'runs'/('cost_attempt'+str(attempt)))]
    files = ('fit_support.py', 'test_fit_support.py', 'laplace.py', 'dispatch_cost.py', 'protocol.md')
    return dict(argv=argv, attempt=attempt, input_sha256=FIXED,
        source_sha256={name:sha(CODE/name) for name in files}, cpu_threads=4,
        gpu_used=False, wall_seconds=1800, outer_wall_seconds=1830, automatic_next_stage=False)


def main():
    import fcntl
    parser = argparse.ArgumentParser(); parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--worker', action='store_true'); args = parser.parse_args()
    if args.attempt < 1: raise ValueError('Positive attempt required')
    helper = common(); jobs = ROOT/'jobs'; jobs.mkdir(parents=True, exist_ok=True)
    name = 'cost_attempt'+str(args.attempt)
    state, launch, log = (jobs/(name+s) for s in ('.json', '.launch.json', '.log'))
    if args.worker:
        info = dict(pid=os.getpid(), status='running', started_unix=time.time(), gpu_used=False, cpu_threads=4)
        helper.save(state, info)
        try:
            with (jobs/'cost_cpu.lock').open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)
                spec = json.loads(launch.read_text())
                if spec != specification(args.attempt): raise ValueError('Frozen cost launch changed')
                env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4',
                    MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1',
                    N11_LAPLACE_SHA256=FIXED['laplace'])
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, cwd=str(CODE), start_new_session=True)
                    info['child_pid'] = child.pid; helper.save(state, info)
                    try:
                        rc = child.wait(timeout=1830); status = 'completed' if rc == 0 else 'failed'
                    except subprocess.TimeoutExpired: rc, status = 124, 'budget_exhausted'
                finally:
                    if child is not None: helper.stop_owned_child(child)
        except Exception as error:
            rc, status = 1, 'failed'; info['error'] = str(error)
        info.update(status=status, returncode=rc, elapsed_seconds=time.time()-info['started_unix'], finished_unix=time.time())
        helper.save(state, info); print(json.dumps(info), flush=True); return rc
    with (jobs/'dispatch_cost.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT/'runs'/name).exists(): raise ValueError('Existing cost attempt retained')
        spec = specification(args.attempt)
        with launch.open('x') as stream: json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PYTHON, '-I', '-B', str(CODE/'dispatch_cost.py'), '--worker', '--attempt', str(args.attempt)],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, cwd=str(CODE), start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        helper.save(jobs/(name+'.submitted.json'), result); print(json.dumps(result))
    return 0


if __name__ == '__main__': raise SystemExit(main())
