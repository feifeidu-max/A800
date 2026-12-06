#!/usr/bin/env python3
"""Manually dispatch one standard-voting stage with owned process cleanup."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE / 'dual_teacher_v4/work2_standard_voting_20261107'
PRIOR = BASE / 'dual_teacher_v4/work2_practical_adaptation_20261107'
SELF = ROOT / 'code_dispatch_v2/dispatch.py'
SOURCE_ENV = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
ENV = str(BASE / 'dual_teacher_v4/work2_conditional_hierarchy_20261107/env_v1/bin/python')
HELPER = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK = BASE / 'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'
FIXED = dict(plan='fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a',
             protocol='d603f22395a5025fffd949802b32d9546966b79603cdaf4f811c5eef548ce95f',
             source_cache='2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038',
             baseline='9b44c400a64587ab2cdf4f9e2e43ceb8abc892677b10ae3ae4f4a0920687c685',
             extractor='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
             config='4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2',
             checkpoint='9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65',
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
    spec = importlib.util.spec_from_file_location('_standard_voting_cleanup', HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def specification(stage, attempt):
    plan, protocol = PRIOR / 'plans_v1/scene_plan_val.json', ROOT / 'protocol_v1.md'
    if sha(plan) != FIXED['plan'] or sha(protocol) != FIXED['protocol']:
        raise ValueError('fixed plan or protocol changed')
    manifest_path = ROOT / (stage + '_manifest_v2.json') if stage == 'cache' else ROOT / (stage + '_manifest.json')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest['protocol_sha256'] != FIXED['protocol']:
        raise ValueError('manifest protocol identity')
    code = ROOT / ('code_cache_v2' if stage == 'cache' else 'code_vote_v1' if stage == 'vote' else 'code_evaluate_v1')
    worker = code / ('cache_views.py' if stage == 'cache' else 'vote.py' if stage == 'vote' else 'evaluate.py')
    if sha(worker) != manifest['workers'][stage]:
        raise ValueError('frozen stage worker changed')
    argv = [SOURCE_ENV if stage == 'cache' else ENV, '-I', '-B', str(worker)]
    values = dict(scene_plan=str(plan), scene_plan_sha256=FIXED['plan'], protocol=str(protocol),
                  protocol_sha256=FIXED['protocol'], worker_sha256=sha(worker),
                  out_dir=str(ROOT / 'runs' / (stage + '_attempt' + str(attempt))))
    inputs = dict(FIXED, worker=sha(worker), stage_manifest=sha(manifest_path))
    extractor = BASE / 'dual_teacher_v4/work2_joint_20261106/code/feature_io.py'
    if stage == 'cache':
        values.update(extractor=str(extractor), extractor_sha256=FIXED['extractor'],
                      config=str(BASE / 'dual_teacher_v4/work2/cfg_regis1.py'), config_sha256=FIXED['config'],
                      checkpoint='/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth',
                      checkpoint_sha256=FIXED['checkpoint'])
        inner, outer = 1800, 1830
    elif stage == 'vote':
        cache = ROOT / 'runs/cache_attempt2'
        run = json.loads((cache / 'summary.json').read_text(encoding='utf-8'))
        cache_sha = sha(cache / 'cache_seal.json')
        if not (run.get('completed') is True and run.get('scene_count') == 12 and run.get('view_count') == 2
                and run.get('cache_seal_sha256') == cache_sha and run.get('query_gt_loaded') is False):
            raise ValueError('complete two-view cache required')
        source, baseline = PRIOR / 'runs/cache_attempt1', PRIOR / 'runs/val_attempt1'
        if sha(source / 'cache_seal.json') != FIXED['source_cache'] or sha(baseline / 'prediction_seal.json') != FIXED['baseline']:
            raise ValueError('old source cache or baseline changed')
        values.update(source_cache_dir=str(source), source_cache_seal_sha256=FIXED['source_cache'],
                      view_cache_dir=str(cache), view_cache_seal_sha256=cache_sha,
                      baseline_prediction_dir=str(baseline), baseline_seal_sha256=FIXED['baseline'])
        inputs['view_cache'] = cache_sha
        inner, outer = 600, 630
    else:
        predictions = ROOT / 'runs/vote_attempt1'
        run = json.loads((predictions / 'summary.json').read_text(encoding='utf-8'))
        pred_sha = sha(predictions / 'prediction_seal.json')
        if not (run.get('completed') is True and run.get('scene_count') == 12 and run.get('fit_count') == 0
                and run.get('prediction_seal_sha256') == pred_sha and run.get('query_labels_read') is False):
            raise ValueError('all no-label vote predictions required')
        reference = PRIOR / 'code_eval_val_v1/evaluate_val.py'
        if sha(reference) != FIXED['reference_evaluator']:
            raise ValueError('reference evaluator changed')
        values.update(prediction_dir=str(predictions), prediction_seal_sha256=pred_sha,
                      reference_evaluator=str(reference), reference_evaluator_sha256=FIXED['reference_evaluator'],
                      data_root='/datasets/public/ScanNet200', extractor=str(extractor), extractor_sha256=FIXED['extractor'])
        inputs['predictions'] = pred_sha
        inner, outer = 120, 150
    for name, value in values.items():
        argv += ['--' + name.replace('_', '-'), value]
    return dict(stage=stage, attempt=attempt, argv=argv, inputs=inputs, dispatcher_sha256=sha(SELF),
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
    parser.add_argument('--stage', choices=('cache', 'vote', 'evaluate'), required=True)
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
