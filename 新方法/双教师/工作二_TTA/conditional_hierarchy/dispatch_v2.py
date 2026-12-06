#!/usr/bin/env python3
"""Dispatch one fixed N12-A GPU7 smoke; do not launch follow-up experiments."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE/'dual_teacher_v4/work2_conditional_hierarchy_20261107'
CODE = ROOT/'smoke_code_v2'
DRIVER_PYTHON = '/usr/bin/python3.10'
PYTHON = str(ROOT/'env_v1/bin/python')
HELPER = BASE/'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK = BASE/'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'
FIXED = dict(source='3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920',
    bank='0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
    manifest='ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
    model='f5bae1d31181a1bb4ab8e97d2a5e62a504e856f23b4ea62c7fcc2f8eec4995b6')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''): h.update(block)
    return h.hexdigest()


def common():
    if sha(HELPER) != HELPER_SHA: raise ValueError('Frozen owned cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_n12_owned_cleanup', HELPER)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def specification(attempt):
    bank = BASE/'dual_teacher_v4/work2_selective_20261106/runs/bank'
    paths = dict(source=BASE/'dual_teacher_v4/work2_native_semantics_20261107/runs/source_cache_attempt1/source_support.npz',
        bank=bank/'control_memory.npz', manifest=bank/'manifest.json', model=ROOT/'artifacts_v1/tabicl-classifier-v1-0208.ckpt')
    if any(sha(p) != FIXED[k] for k,p in paths.items()): raise ValueError('Frozen smoke input changed')
    receipt = ROOT/'prepare_v1/environment_receipt.json'
    prepared = json.loads(receipt.read_text())
    if not (prepared.get('completed') is True and prepared.get('status') == 'completed'
            and prepared.get('model_loaded') is False): raise ValueError('Completed independent runtime required')
    argv = [PYTHON, '-I', '-B', str(CODE/'smoke.py'), '--source-support', str(paths['source']),
        '--bank', str(paths['bank']), '--bank-manifest', str(paths['manifest']), '--model-path', str(paths['model']),
        '--out-dir', str(ROOT/'runs'/('smoke_v2_attempt'+str(attempt)))]
    names = ('smoke.py', 'test_smoke.py', 'dispatch.py', 'protocol.md')
    return dict(argv=argv, attempt=attempt, input_sha256=FIXED, environment_receipt_sha256=sha(receipt),
        source_sha256={n:sha(CODE/n) for n in names}, gpu=7, cpu_threads=4,
        inner_wall_seconds=300, outer_wall_seconds=330, automatic_next_stage=False)


def main():
    import fcntl
    parser = argparse.ArgumentParser(); parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--worker', action='store_true'); args = parser.parse_args()
    if args.attempt < 1: raise ValueError('Positive attempt required')
    helper = common(); jobs = ROOT/'jobs'; name = 'smoke_v2_attempt'+str(args.attempt)
    state, launch, log = (jobs/(name+s) for s in ('.json','.launch.json','.log'))
    if args.worker:
        info = dict(status='running', pid=os.getpid(), started_unix=time.time(), gpu=7, cpu_threads=4)
        helper.save(state, info)
        try:
            with GPU_LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)
                spec = json.loads(launch.read_text())
                if spec != specification(args.attempt): raise ValueError('Frozen N12 launch changed')
                env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                    OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', WANDB_MODE='disabled')
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, cwd=str(CODE), start_new_session=True)
                    info['child_pid'] = child.pid; helper.save(state, info)
                    try:
                        rc = child.wait(timeout=330); status = 'completed' if rc == 0 else 'failed'
                    except subprocess.TimeoutExpired: rc, status = 124, 'budget_exhausted'
                finally:
                    if child is not None: helper.stop_owned_child(child)
        except Exception as error:
            rc, status = 1, 'failed'; info['error'] = str(error)
        info.update(status=status, returncode=rc, elapsed_seconds=time.time()-info['started_unix'], finished_unix=time.time())
        helper.save(state, info); print(json.dumps(info), flush=True); return rc
    with (jobs/'dispatch_smoke_v2.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT/'runs'/name).exists(): raise ValueError('Existing smoke attempt retained')
        spec = specification(args.attempt)
        with launch.open('x') as stream: json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([DRIVER_PYTHON, '-I', '-B', str(CODE/'dispatch.py'), '--worker', '--attempt', str(args.attempt)],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, cwd=str(CODE), start_new_session=True)
        info = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        helper.save(jobs/(name+'.submitted.json'), info); print(json.dumps(info)); return 0


if __name__ == '__main__': raise SystemExit(main())
