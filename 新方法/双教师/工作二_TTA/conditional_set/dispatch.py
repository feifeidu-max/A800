#!/usr/bin/env python3
"""Manually launch exactly one frozen N18 stage; never chain experiments."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE / 'dual_teacher_v4/work2_label_conditioned_set_20261107'
PYTHON = str(BASE / 'dual_teacher_v4/work2_conditional_hierarchy_20261107/env_v1/bin/python')
SYSTEM = '/usr/bin/python3.10'
HELPER = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK = BASE / 'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'
FIXED = dict(source_cache='3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920',
             bank='0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
             bank_manifest='ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42')
CONTROL_SHA = '6e3ccd036c6d160a81a200a5aa2b35a7373cf695009788718b955e8a1fdacc1f'


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def common():
    if sha(HELPER) != HELPER_SHA:
        raise ValueError('Owned cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_n18_owned_cleanup', HELPER)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def specification(stage, attempt):
    code = ROOT / ('code_v1' if stage == 'smoke' else 'code_support_v1')
    bank = BASE / 'dual_teacher_v4/work2_selective_20261106/runs/bank'
    paths = dict(bank=bank / 'control_memory.npz', bank_manifest=bank / 'manifest.json',
                 source_cache=BASE / 'dual_teacher_v4/work2_native_semantics_20261107/runs/source_cache_attempt1/source_support.npz')
    if any(sha(path) != FIXED[name] for name, path in paths.items()):
        raise ValueError('Frozen N18 input changed')
    worker = code / ('smoke.py' if stage == 'smoke' else 'run_support.py')
    argv = [PYTHON, '-I', '-B', str(worker)]
    for name, path in paths.items():
        argv.extend(['--' + name.replace('_', '-'), str(path)])
    operators, protocol = ROOT / 'code_v1/operators.py', ROOT / 'code_v1/protocol.md'
    argv.extend(['--operators', str(operators), '--operators-sha256', sha(operators),
                 '--protocol', str(protocol), '--protocol-sha256', sha(protocol),
                 '--worker-sha256', sha(worker),
                 '--out-dir', str(ROOT / 'runs' / (stage + '_attempt' + str(attempt)))])
    if stage == 'smoke':
        files = ('operators.py', 'test_operators.py', 'smoke.py', 'test_smoke.py', 'dispatch.py', 'protocol.md')
        inner, outer = 180, 210
    else:
        baseline = ROOT / 'runs/smoke_attempt1'
        summary = json.loads((baseline / 'summary.json').read_text())
        if not (summary.get('completed') is True and summary.get('engineering_passed') is True
                and summary.get('fit_count') == 8 and summary.get('held_labels_interpreted') is False
                and summary.get('method_success') is False and summary.get('decision') == 'engineering_only'):
            raise ValueError('N18-A prerequisite did not pass')
        control = BASE / 'dual_teacher_v4/work2_nullspace_residual_20261107/runs/support_attempt1/predictions.npz'
        if sha(control) != CONTROL_SHA:
            raise ValueError('Frozen CE control changed')
        argv.extend(['--control-predictions', str(control),
                     '--evaluator', str(code / 'evaluate.py'), '--evaluator-sha256', sha(code / 'evaluate.py'),
                     '--baseline-dir', str(baseline), '--baseline-summary-sha256', sha(baseline / 'summary.json'),
                     '--baseline-seal-sha256', sha(baseline / 'snapshot_seal.json')])
        files = ('run_support.py', 'test_run_support.py', 'evaluate.py', 'test_evaluate.py', 'dispatch.py')
        inner, outer = 7200, 7230
    return dict(argv=argv, stage=stage, attempt=attempt, inputs=FIXED,
                operators_sha256=sha(operators), protocol_sha256=sha(protocol),
                source_sha256={name: sha(code / name) for name in files},
                gpu=7, cpu_threads=4, wall_seconds=inner, outer_wall_seconds=outer, automatic_next_stage=False)


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('smoke', 'support'), required=True)
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('Positive attempt required')
    helper, jobs = common(), ROOT / 'jobs'
    code = ROOT / ('code_v1' if args.stage == 'smoke' else 'code_support_v1')
    name = args.stage + '_attempt' + str(args.attempt)
    state, launch, log = (jobs / (name + suffix) for suffix in ('.json', '.launch.json', '.log'))
    if args.worker:
        info = dict(status='running', pid=os.getpid(), started_unix=time.time(), gpu=7, cpu_threads=4)
        helper.save(state, info)
        try:
            with GPU_LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                spec = json.loads(launch.read_text())
                if spec != specification(args.stage, args.attempt):
                    raise ValueError('Frozen N18 launch changed')
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                           OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1')
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, cwd=str(code), start_new_session=True)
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
            info['error'] = type(error).__name__ + ': ' + str(error)
        info.update(status=status, returncode=rc, elapsed_seconds=time.time() - info['started_unix'], finished_unix=time.time())
        helper.save(state, info)
        print(json.dumps(info), flush=True)
        return rc
    with (jobs / (args.stage + '_dispatch.lock')).open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT / 'runs' / name).exists():
            raise ValueError('Existing N18 attempt retained')
        spec = specification(args.stage, args.attempt)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([SYSTEM, '-I', '-B', str(code / 'dispatch.py'), '--worker',
                                      '--stage', args.stage, '--attempt', str(args.attempt)],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     cwd=str(code), start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        helper.save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result), flush=True)
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
