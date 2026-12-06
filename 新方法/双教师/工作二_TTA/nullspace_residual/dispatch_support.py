#!/usr/bin/env python3
"""Manually launch N16-B only after the saved N16-A engineering gate."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE / 'dual_teacher_v4/work2_nullspace_residual_20261107'
CODE = ROOT / 'code_support_v1'
PYTHON = str(BASE / 'dual_teacher_v4/work2_conditional_hierarchy_20261107/env_v1/bin/python')
SYSTEM = '/usr/bin/python3.10'
HELPER = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK = BASE / 'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'
FIXED = dict(
    bank='0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
    manifest='ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
    source_cache='3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920',
    head_state='eb792525afa0d023934130c2527707392c77f45579bb2ab2b477b14381d63944',
    operators='193211d75dbbd45574873a5aabdd0ae736188d97e864e69862eb303e9d7da2a3',
    protocol='5810672ded6059da214113258d988fa4602ab57e025e062e5291b9c5fee8b872',
)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def common():
    if sha(HELPER) != HELPER_SHA:
        raise ValueError('Frozen owned cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_n16_b_owned_cleanup', HELPER)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def specification(attempt):
    bank = BASE / 'dual_teacher_v4/work2_selective_20261106/runs/bank'
    paths = dict(bank=bank / 'control_memory.npz', manifest=bank / 'manifest.json',
                 source_cache=BASE / 'dual_teacher_v4/work2_native_semantics_20261107/runs/source_cache_attempt1/source_support.npz',
                 head_state=BASE / 'dual_teacher_v4/work2_posterior_head_20261107/runs/smoke_attempt1/head_state.npz',
                 operators=ROOT / 'code_v1/operators.py', protocol=ROOT / 'code_v1/protocol.md')
    if any(sha(path) != FIXED[name] for name, path in paths.items()):
        raise ValueError('Frozen N16-B input changed')
    baseline = ROOT / 'runs/smoke_attempt1'
    summary = json.loads((baseline / 'summary.json').read_text())
    if not (summary.get('completed') is True and summary.get('engineering_passed') is True
            and summary.get('fit_count') == 8 and summary.get('method_success') is False):
        raise ValueError('N16-A engineering prerequisite not passed')
    if not (sha(baseline / 'summary.json') == 'ff83c0408c86da1f89eac451dc706dc1ee3add2574ab03b031f3aec2190cc26d'
            and sha(baseline / 'prediction_seal.json') == 'c9a20ed79795455b9e830e1f5d34e7ad44bd4aad013b746fdfd5687b6204a5b5'):
        raise ValueError('Fixed N16-A receipt changed')
    costs = json.loads((baseline / 'cost.json').read_text())
    projected_fit_seconds = 191 * costs['fit_total_seconds']
    if projected_fit_seconds > 7200:
        raise ValueError('N16-A projects beyond fixed full-support cost budget')
    argv = [PYTHON, '-I', '-B', str(CODE / 'run_support.py'),
            '--bank', str(paths['bank']), '--bank-manifest', str(paths['manifest']),
            '--source-cache', str(paths['source_cache']), '--head-state', str(paths['head_state']),
            '--operators', str(paths['operators']), '--operators-sha256', FIXED['operators'],
            '--evaluator', str(CODE / 'evaluate.py'), '--evaluator-sha256', sha(CODE / 'evaluate.py'),
            '--protocol', str(paths['protocol']), '--protocol-sha256', FIXED['protocol'],
            '--worker-sha256', sha(CODE / 'run_support.py'), '--baseline-dir', str(baseline),
            '--baseline-summary-sha256', sha(baseline / 'summary.json'),
            '--baseline-seal-sha256', sha(baseline / 'prediction_seal.json'),
            '--out-dir', str(ROOT / 'runs' / ('support_attempt' + str(attempt)))]
    files = ('run_support.py', 'test_run_support.py', 'evaluate.py', 'test_evaluate.py', 'dispatch.py')
    return dict(argv=argv, attempt=attempt, inputs=FIXED,
                source_sha256={name: sha(CODE / name) for name in files},
                baseline_summary_sha256=sha(baseline / 'summary.json'),
                baseline_seal_sha256=sha(baseline / 'prediction_seal.json'),
                projected_fit_seconds=projected_fit_seconds, gpu=7, cpu_threads=4,
                wall_seconds=7200, outer_wall_seconds=7230, automatic_next_stage=False)


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('Positive attempt required')
    helper, jobs = common(), ROOT / 'jobs'
    name = 'support_attempt' + str(args.attempt)
    state, launch, log = (jobs / (name + suffix) for suffix in ('.json', '.launch.json', '.log'))
    if args.worker:
        info = dict(status='running', pid=os.getpid(), started_unix=time.time(), gpu=7, cpu_threads=4)
        helper.save(state, info)
        try:
            with GPU_LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                spec = json.loads(launch.read_text())
                if spec != specification(args.attempt):
                    raise ValueError('Frozen N16-B launch changed')
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                           OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1')
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, cwd=str(CODE), start_new_session=True)
                    info['child_pid'] = child.pid
                    helper.save(state, info)
                    try:
                        rc = child.wait(timeout=7230)
                        status = 'completed' if rc == 0 else 'failed'
                    except subprocess.TimeoutExpired:
                        rc, status = 124, 'budget_exhausted'
                finally:
                    if child is not None:
                        helper.stop_owned_child(child)
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = type(error).__name__ + ': ' + str(error)
        info.update(status=status, returncode=rc, elapsed_seconds=time.time() - info['started_unix'],
                    finished_unix=time.time())
        helper.save(state, info)
        print(json.dumps(info), flush=True)
        return rc
    with (jobs / 'dispatch_support.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT / 'runs' / name).exists():
            raise ValueError('Existing N16-B attempt retained')
        spec = specification(args.attempt)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([SYSTEM, '-I', '-B', str(CODE / 'dispatch.py'),
                                      '--worker', '--attempt', str(args.attempt)],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     cwd=str(CODE), start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        helper.save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result), flush=True)
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
