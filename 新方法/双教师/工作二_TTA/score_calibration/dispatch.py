#!/usr/bin/env python3
"""Dispatch positive score calibration and fixed prediction stages manually."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE / 'dual_teacher_v4/work2_score_calibration_20261108'
PRIOR = BASE / 'dual_teacher_v4/work2_practical_adaptation_20261107'
BANK = BASE / 'dual_teacher_v4/work2_selective_20261106/runs/bank'
SUPPORT = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/runs/source_cache_attempt1'
REFERENCE = BASE / 'dual_teacher_v4/work2_random_discriminant_20261108/code_v1/run.py'
SCORES = BASE / 'dual_teacher_v4/work2_random_discriminant_20261108/runs/select_attempt1'
SELF = ROOT / 'code_dispatch_v1/dispatch.py'
ENV = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
HELPER = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK = BASE / 'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'
FIXED = dict(source_support='3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920',
             bank='0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
             bank_manifest='ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
             scene_plan='fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a',
             protocol='6fb6ac3ac39ea08a65db84b959ff896da3d47e0c93f8b8c80f562fe349395e20',
             reference_worker='5b5a921a3f0755308dab1935f705344b7db4850e211a36fdb639a42728768e92',
             score_selection='4e2d6616975f2addbdf5e5ac592cf19553430e80a4da4bedae8c77069a9baecc',
             source_cache='2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038')
BUDGETS = dict(select=(300, 330), smoke=(600, 630), full=(2400, 2430))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def helper_module():
    if sha(HELPER) != HELPER_SHA:
        raise ValueError('owned cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_score_calibration_cleanup', HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def successful_stage(path, stage, seal_name):
    summary = json.loads((path / 'summary.json').read_text(encoding='utf-8'))
    count = summary.get('fit_count')
    if not (summary.get('completed') is True and summary.get('engineering_passed') is True
            and summary.get('stage') == stage and summary.get('query_labels_read') is False
            and type(count) is int and count >= 0 and (stage == 'select' or count == 0)
            and summary.get('source_model_update_count') == 0
            and summary.get('source_model_forward_executed') is False
            and summary.get(seal_name + '_sha256') == sha(path / (seal_name + '.json'))):
        raise ValueError('completed no-label stage required: ' + stage)
    return summary


def specification(stage, attempt):
    manifest_path = ROOT / 'code_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    paths = dict(source_support=SUPPORT / 'source_support.npz', bank=BANK / 'control_memory.npz',
                 bank_manifest=BANK / 'manifest.json', scene_plan=PRIOR / 'plans_v1/scene_plan_val.json',
                 protocol=ROOT / 'protocol_v1.md', reference_worker=REFERENCE)
    worker, operators = ROOT / 'code_v1/run.py', ROOT / 'code_v1/operators.py'
    if (any(sha(path) != FIXED[name] for name, path in paths.items())
            or sha(worker) != manifest['worker_sha256'] or sha(operators) != manifest['operators_sha256']
            or manifest['protocol_sha256'] != FIXED['protocol']
            or sha(SCORES / 'selection_seal.json') != FIXED['score_selection']
            or sha(PRIOR / 'runs/cache_attempt1/cache_seal.json') != FIXED['source_cache']):
        raise ValueError('frozen calibration inputs changed')
    values = dict(stage=stage)
    for name, path in paths.items():
        values[name], values[name + '_sha256'] = str(path), FIXED[name]
    values.update(source_cache_dir=str(PRIOR / 'runs/cache_attempt1'), source_cache_seal_sha256=FIXED['source_cache'],
                  score_selection_dir=str(SCORES), score_selection_seal_sha256=FIXED['score_selection'],
                  operators=str(operators), operators_sha256=manifest['operators_sha256'],
                  worker_sha256=manifest['worker_sha256'],
                  out_dir=str(ROOT / 'runs' / (stage + '_attempt' + str(attempt))))
    if stage != 'select':
        selection = ROOT / 'runs/select_attempt1'
        summary = successful_stage(selection, 'select', 'selection_seal')
        if summary.get('any_nonzero') is not True:
            raise ValueError('all calibrated adapters preserve source; no query stage requested')
        values.update(selection_dir=str(selection), selection_seal_sha256=sha(selection / 'selection_seal.json'))
    if stage == 'full':
        summary = successful_stage(ROOT / 'runs/smoke_attempt1', 'smoke', 'prediction_seal')
        if summary.get('scene_count') != 1 or summary.get('selection_seal_sha256') != values['selection_seal_sha256']:
            raise ValueError('matching single-scene engineering stage required')
    argv = [ENV, '-I', '-B', str(worker)]
    for name, value in values.items():
        argv += ['--' + name.replace('_', '-'), value]
    inner, outer = BUDGETS[stage]
    return dict(stage=stage, attempt=attempt, argv=argv, inputs=FIXED, manifest_sha256=sha(manifest_path),
                dispatcher_sha256=sha(SELF), gpu=7, cpu_threads=4, wall_seconds=inner,
                outer_wall_seconds=outer, automatic_next_stage=False)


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
    parser.add_argument('--stage', choices=('select', 'smoke', 'full'), required=True)
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('positive attempt required')
    helper, jobs = helper_module(), ROOT / 'jobs'
    name = args.stage + '_attempt' + str(args.attempt)
    state, launch, log = [jobs / (name + suffix) for suffix in ('.json', '.launch.json', '.log')]
    if args.worker:
        info = dict(status='running', stage=args.stage, pid=os.getpid(), started_unix=time.time(), cpu_threads=4)
        helper.save(state, info)
        try:
            spec = json.loads(launch.read_text(encoding='utf-8'))
            if spec != specification(args.stage, args.attempt):
                raise ValueError('frozen calibration launch changed')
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
        spec = specification(args.stage, args.attempt)
        with launch.open('x', encoding='utf-8') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen(['/usr/bin/python3.10', '-I', '-B', str(SELF), '--worker', '--stage', args.stage,
                                      '--attempt', str(args.attempt)], stdin=subprocess.DEVNULL, stdout=stream,
                                     stderr=subprocess.STDOUT, cwd=str(SELF.parent), start_new_session=True)
        result = dict(pid=child.pid, stage=args.stage, submitted_unix=time.time(), log=str(log))
        helper.save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
