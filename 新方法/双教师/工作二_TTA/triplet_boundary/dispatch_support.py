#!/usr/bin/env python3
"""Manually launch N21 support OOF after the frozen smoke and cost gates."""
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
CODE = ROOT / 'code_support_v1'
PYTHON = str(BASE / 'dual_teacher_v4/work2_conditional_hierarchy_20261107/env_v1/bin/python')
HELPER = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK = BASE / 'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'
FIXED = dict(bank='0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
    bank_manifest='ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
    source_cache='3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920',
    head_state='eb792525afa0d023934130c2527707392c77f45579bb2ab2b477b14381d63944',
    reference_operators='193211d75dbbd45574873a5aabdd0ae736188d97e864e69862eb303e9d7da2a3',
    control_predictions='6e3ccd036c6d160a81a200a5aa2b35a7373cf695009788718b955e8a1fdacc1f',
    control_input_identity='a9c6dcb9d637e8c25c3d6d281850a7fae25d7052e28ac1555a673a436e7cb01b',
    protocol='bca98a016e1d7b1a84eb04f413d7f171c6c5f40577db6abe0a1bb943af6d103c')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def common():
    if sha(HELPER) != HELPER_SHA:
        raise ValueError('Owned cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_n21b_owned_cleanup', HELPER)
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
        control_predictions=old / 'runs/support_attempt1/predictions.npz',
        control_input_identity=old / 'runs/support_attempt1/input_identity.json',
        protocol=ROOT / 'code_v1/protocol.md')
    if any(sha(path) != FIXED[key] for key, path in paths.items()):
        raise ValueError('Frozen N21 support input changed')
    baseline = ROOT / 'runs/smoke_attempt1'
    summary = json.loads((baseline / 'summary.json').read_text())
    if not (summary.get('completed') is True and summary.get('engineering_passed') is True and summary.get('fit_count') == 8
            and summary.get('decision') == 'engineering_only' and summary.get('held_evaluation') is False
            and summary.get('held_labels_interpreted') is False):
        raise ValueError('N21 smoke prerequisite not passed')
    if summary.get('snapshot_seal_sha256') != sha(baseline / 'snapshot_seal.json'):
        raise ValueError('N21 smoke seal changed')
    costs = json.loads((baseline / 'cost.json').read_text())
    projected = 191 * costs['fit_total_seconds']
    if projected > 7200:
        raise ValueError('N21 fitting projects beyond fixed support budget')
    argv = [PYTHON, '-I', '-B', str(CODE / 'run_support.py')]
    for key, path in paths.items():
        argv.extend(['--' + key.replace('_', '-'), str(path)])
    for key, path in (('operators', ROOT / 'code_v1/operators.py'), ('evaluator', CODE / 'evaluate.py')):
        argv.extend(['--' + key, str(path), '--' + key + '-sha256', sha(path)])
    argv.extend(['--protocol-sha256', FIXED['protocol'], '--worker-sha256', sha(CODE / 'run_support.py'),
        '--baseline-dir', str(baseline), '--baseline-summary-sha256', sha(baseline / 'summary.json'),
        '--baseline-seal-sha256', sha(baseline / 'snapshot_seal.json'),
        '--out-dir', str(ROOT / 'runs' / ('support_attempt' + str(attempt)))])
    names = ('run_support.py', 'test_run_support.py', 'evaluate.py', 'test_evaluate.py', 'dispatch_support.py')
    return dict(argv=argv, attempt=attempt, inputs=FIXED, source_sha256={n: sha(CODE / n) for n in names},
        baseline_summary_sha256=sha(baseline / 'summary.json'), baseline_seal_sha256=sha(baseline / 'snapshot_seal.json'),
        projected_fit_seconds=projected, gpu=7, cpu_threads=4, wall_seconds=7200, outer_wall_seconds=7230, automatic_next_stage=False)


def main():
    import fcntl
    p = argparse.ArgumentParser()
    p.add_argument('--attempt', type=int, default=1)
    p.add_argument('--worker', action='store_true')
    args = p.parse_args()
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
                    raise ValueError('Frozen support launch changed')
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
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
        info.update(status=status, returncode=rc, elapsed_seconds=time.time()-info['started_unix'], finished_unix=time.time())
        helper.save(state, info)
        print(json.dumps(info), flush=True)
        return rc
    with (jobs / 'support_dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT / 'runs' / name).exists():
            raise ValueError('Existing support attempt retained')
        spec = specification(args.attempt)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen(['/usr/bin/python3.10', '-I', '-B', str(CODE / 'dispatch_support.py'), '--worker', '--attempt', str(args.attempt)],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, cwd=str(CODE), start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        helper.save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result), flush=True)
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
