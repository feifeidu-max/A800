#!/usr/bin/env python3
"""Manually dispatch one fixed confirmation stage with owned process cleanup."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE / 'dual_teacher_v4/work2_sparse_confirmation_20261107'
PRIOR = BASE / 'dual_teacher_v4/work2_practical_adaptation_20261107'
SELF = ROOT / 'code_dispatch_v1/dispatch.py'
SOURCE_ENV = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
ENV = str(BASE / 'dual_teacher_v4/work2_conditional_hierarchy_20261107/env_v1/bin/python')
HELPER = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK = BASE / 'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'
PLAN_SHA = '3a1abca0cca11ed98ccf27d9c9aeb61b4bd7423a5c4d356f9e3086c79fb451f3'
REFERENCE_CACHE_SHA = 'ceccfd604b253e1b54502a3e6f5b47836d41fc114fea8a52b2ec5978b4a73ee9'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
OPS_SHA = '517789a44b4019cdb45c75d5eaf648ef2eab7d3abea6bea06b00acc815f9468e'
REFERENCE_EVAL_SHA = 'bb1021c8b74cb11ec38cadcaf4143459b7289012155aa51796e2fc3b92a175db'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def common():
    if sha(HELPER) != HELPER_SHA:
        raise ValueError('owned cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_confirmation_cleanup', HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def specification(stage, attempt):
    plan, protocol = ROOT / 'plans_v1/scene_plan.json', ROOT / 'protocol_v1.md'
    if sha(plan) != PLAN_SHA:
        raise ValueError('fixed confirmation plan changed')
    manifest_path = ROOT / (stage + '_manifest.json')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if sha(protocol) != manifest['protocol_sha256']:
        raise ValueError('fixed protocol changed')
    code = ROOT / ('code_cache_v1' if stage == 'cache' else 'code_scene_v1' if stage == 'scene' else 'code_evaluate_v1')
    worker = code / ('cache.py' if stage == 'cache' else 'run_scene.py' if stage == 'scene' else 'evaluate.py')
    if sha(worker) != manifest['workers'][stage]:
        raise ValueError('frozen stage worker changed')
    arguments = [SOURCE_ENV if stage == 'cache' else ENV, '-I', '-B', str(worker)]
    values = dict(scene_plan=str(plan), scene_plan_sha256=PLAN_SHA, protocol=str(protocol),
                  protocol_sha256=manifest['protocol_sha256'], worker_sha256=sha(worker),
                  out_dir=str(ROOT / 'runs' / (stage + '_attempt' + str(attempt))))
    inputs = dict(scene_plan=PLAN_SHA, protocol=manifest['protocol_sha256'], worker=sha(worker),
                  launch_manifest=sha(manifest_path))
    if stage == 'cache':
        reference = PRIOR / 'code_cache_v1/cache_val.py'
        if sha(reference) != REFERENCE_CACHE_SHA:
            raise ValueError('reference source cache worker changed')
        values.update(reference_worker=str(reference), reference_worker_sha256=REFERENCE_CACHE_SHA,
                      extractor=str(BASE / 'dual_teacher_v4/work2_joint_20261106/code/feature_io.py'),
                      extractor_sha256=EXTRACTOR_SHA, config=str(BASE / 'dual_teacher_v4/work2/cfg_regis1.py'),
                      config_sha256=CONFIG_SHA,
                      checkpoint='/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth',
                      checkpoint_sha256=CHECKPOINT_SHA)
        inputs['reference_cache'] = REFERENCE_CACHE_SHA
        inner, outer = 1800, 1830
    elif stage == 'scene':
        cache = ROOT / 'runs/cache_attempt1'
        run = json.loads((cache / 'run.json').read_text(encoding='utf-8'))
        cache_sha = sha(cache / 'cache_seal.json')
        if not (run.get('completed') is True and run.get('scene_count') == 24 and run.get('cache_seal_sha256') == cache_sha):
            raise ValueError('complete source cache required')
        operators = BASE / 'dual_teacher_v4/work2_sparse_probability_20261107/code_v1/operators.py'
        if sha(operators) != OPS_SHA:
            raise ValueError('frozen sparse operators changed')
        values.update(cache_dir=str(cache), cache_seal_sha256=cache_sha, operators=str(operators), operators_sha256=OPS_SHA)
        inputs.update(cache=cache_sha, operators=OPS_SHA)
        inner, outer = 1200, 1230
    else:
        predictions = ROOT / 'runs/scene_attempt1'
        run = json.loads((predictions / 'summary.json').read_text(encoding='utf-8'))
        pred_sha = sha(predictions / 'prediction_seal.json')
        if not (run.get('completed') is True and run.get('scene_count') == 24 and run.get('fit_count') == 0
                and run.get('prediction_seal_sha256') == pred_sha and run.get('query_labels_read') is False):
            raise ValueError('all no-label predictions required')
        reference = PRIOR / 'code_eval_val_v1/evaluate_val.py'
        if sha(reference) != REFERENCE_EVAL_SHA:
            raise ValueError('reference evaluator changed')
        values.update(prediction_dir=str(predictions), prediction_seal_sha256=pred_sha,
                      reference_evaluator=str(reference), reference_evaluator_sha256=REFERENCE_EVAL_SHA,
                      data_root='/datasets/public/ScanNet200',
                      extractor=str(BASE / 'dual_teacher_v4/work2_joint_20261106/code/feature_io.py'), extractor_sha256=EXTRACTOR_SHA)
        inputs.update(predictions=pred_sha, reference_evaluator=REFERENCE_EVAL_SHA)
        inner, outer = 120, 150
    for name, value in values.items():
        arguments += ['--' + name.replace('_', '-'), value]
    return dict(stage=stage, attempt=attempt, argv=arguments, inputs=inputs, dispatcher_sha256=sha(SELF),
                gpu=7 if stage == 'cache' else None, cpu_threads=4, wall_seconds=inner,
                outer_wall_seconds=outer, automatic_next_stage=False)


def run_owned(spec, info, state, helper):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='7' if spec['stage'] == 'cache' else '', OMP_NUM_THREADS='4',
               MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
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
    parser.add_argument('--stage', choices=('cache', 'scene', 'evaluate'), required=True)
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('positive attempt required')
    helper, jobs = common(), ROOT / 'jobs'
    name = args.stage + '_attempt' + str(args.attempt)
    state, launch, log = [jobs / (name + suffix) for suffix in ('.json', '.launch.json', '.log')]
    if args.worker:
        info = dict(status='running', stage=args.stage, pid=os.getpid(), started_unix=time.time(), cpu_threads=4)
        helper.save(state, info)
        try:
            spec = json.loads(launch.read_text(encoding='utf-8'))
            if spec != specification(args.stage, args.attempt):
                raise ValueError('frozen launch changed')
            if args.stage == 'cache':
                with GPU_LOCK.open('a') as lock:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    rc, status = run_owned(spec, info, state, helper)
            else:
                rc, status = run_owned(spec, info, state, helper)
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = type(error).__name__ + ': ' + str(error)
        info.update(status=status, returncode=rc, elapsed_seconds=time.time() - info['started_unix'], finished_unix=time.time())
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
