#!/usr/bin/env python3
"""Manually dispatch fixed RGB-gate expansion or its independent evaluation."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE / 'dual_teacher_v4/work2_bilateral_gate_20261107'
CONFIRM = BASE / 'dual_teacher_v4/work2_sparse_confirmation_20261107'
PRIOR = BASE / 'dual_teacher_v4/work2_practical_adaptation_20261107'
GRAPH = BASE / 'dual_teacher_v4/work2_sparse_probability_20261107'
SELF = ROOT / 'code_dispatch_expand_v1/dispatch.py'
ENV = str(BASE / 'dual_teacher_v4/work2_conditional_hierarchy_20261107/env_v1/bin/python')
HELPER = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
FIXED = dict(scene_plan='3a1abca0cca11ed98ccf27d9c9aeb61b4bd7423a5c4d356f9e3086c79fb451f3',
             protocol='6ba12d59980af9df955de2d1f9a68cc087633c77b4c6521938375bbec8b985dd',
             source_cache='d11e1005fdc1243b9a9bfaba1f5a0c0e626786601b1de6f7089c86efcb946683',
             graph_predictions='1ddbf0847d6b6671199a04665b6d624e93008d105080535f020959186d585f1a',
             operators='f22af85a3b77b53b8e884c2a07d561d82fe1fa475878d620b9643dff046d0dd8',
             reference_operators='517789a44b4019cdb45c75d5eaf648ef2eab7d3abea6bea06b00acc815f9468e',
             extractor='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
             reference_evaluator='bb1021c8b74cb11ec38cadcaf4143459b7289012155aa51796e2fc3b92a175db')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def common():
    if sha(HELPER) != HELPER_SHA:
        raise ValueError('owned cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_rgb_gate_expand_cleanup', HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def specification(stage, attempt):
    plan, protocol = CONFIRM / 'plans_v1/scene_plan.json', ROOT / 'protocol_expand_v1.md'
    if sha(plan) != FIXED['scene_plan'] or sha(protocol) != FIXED['protocol']:
        raise ValueError('fixed expansion plan or protocol changed')
    manifest_path = ROOT / (stage + '_manifest.json')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    code = ROOT / ('code_expand_v1' if stage == 'expand' else 'code_evaluate_expand_v1')
    worker = code / ('run_expand.py' if stage == 'expand' else 'evaluate_expand.py')
    if manifest['protocol_sha256'] != FIXED['protocol'] or sha(worker) != manifest['workers'][stage]:
        raise ValueError('frozen expansion worker changed')
    values = dict(scene_plan=str(plan), scene_plan_sha256=FIXED['scene_plan'], protocol=str(protocol),
                  protocol_sha256=FIXED['protocol'], worker_sha256=sha(worker),
                  out_dir=str(ROOT / 'runs' / (stage + '_attempt' + str(attempt))))
    inputs = dict(FIXED, worker=sha(worker), manifest=sha(manifest_path))
    if stage == 'expand':
        source, predictions = CONFIRM / 'runs/cache_attempt1', CONFIRM / 'runs/scene_attempt1'
        operators, reference = ROOT / 'code_v1/operators.py', GRAPH / 'code_v1/operators.py'
        if (sha(source / 'cache_seal.json') != FIXED['source_cache']
                or sha(predictions / 'prediction_seal.json') != FIXED['graph_predictions']
                or sha(reference) != FIXED['reference_operators'] or sha(operators) != FIXED['operators']):
            raise ValueError('fixed source, old predictions or operators changed')
        values.update(source_cache_dir=str(source), source_cache_seal_sha256=FIXED['source_cache'],
                      graph_prediction_dir=str(predictions), graph_prediction_seal_sha256=FIXED['graph_predictions'],
                      operators=str(operators), operators_sha256=FIXED['operators'],
                      reference_operators=str(reference), reference_operators_sha256=FIXED['reference_operators'])
        inner, outer = 600, 630
    else:
        predictions = ROOT / 'runs/expand_attempt1'
        summary = json.loads((predictions / 'summary.json').read_text(encoding='utf-8'))
        seal = sha(predictions / 'prediction_seal.json')
        if not (summary.get('completed') is True and summary.get('scene_count') == 24 and summary.get('fit_count') == 0
                and summary.get('query_labels_read') is False and summary.get('prediction_seal_sha256') == seal):
            raise ValueError('complete no-label expansion predictions required')
        reference = PRIOR / 'code_eval_val_v1/evaluate_val.py'
        extractor = BASE / 'dual_teacher_v4/work2_joint_20261106/code/feature_io.py'
        if sha(reference) != FIXED['reference_evaluator'] or sha(extractor) != FIXED['extractor']:
            raise ValueError('fixed mapping or evaluator changed')
        values.update(prediction_dir=str(predictions), prediction_seal_sha256=seal,
                      reference_evaluator=str(reference), reference_evaluator_sha256=FIXED['reference_evaluator'],
                      extractor=str(extractor), extractor_sha256=FIXED['extractor'], data_root='/datasets/public/ScanNet200')
        inputs['predictions'] = seal
        inner, outer = 120, 150
    argv = [ENV, '-I', '-B', str(worker)]
    for name, value in values.items():
        argv += ['--' + name.replace('_', '-'), value]
    return dict(stage=stage, attempt=attempt, argv=argv, inputs=inputs, dispatcher_sha256=sha(SELF),
                gpu=None, cpu_threads=4, wall_seconds=inner, outer_wall_seconds=outer, automatic_next_stage=False)


def run_owned(spec, info, state, helper):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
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
    parser.add_argument('--stage', choices=('expand', 'evaluate_expand'), required=True)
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
                raise ValueError('frozen expansion launch changed')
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
