#!/usr/bin/env python3
"""Manually start one bounded normalization-adaptation engineering/development stage."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE / 'dual_teacher_v4/work2_norm_entropy_20261107'
PRIOR = BASE / 'dual_teacher_v4/work2_practical_adaptation_20261107'
SELF = ROOT / 'code_dispatch_v1/dispatch.py'
ENV = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
HELPER = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK = BASE / 'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'
FIXED = dict(scene_plan='fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a',
             protocol='d56bf476c08799b3f51d7b76fbe1e1fd299b2bb8eeda527750fb8445e58dbc46',
             source_cache='2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038',
             extractor='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
             config='4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2',
             checkpoint='9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def common():
    if sha(HELPER) != HELPER_SHA:
        raise ValueError('owned cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_norm_entropy_cleanup', HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def specification(mode, attempt):
    plan, protocol = PRIOR / 'plans_v1/scene_plan_val.json', ROOT / 'protocol_v1.md'
    cache = PRIOR / 'runs/cache_attempt1'
    manifest_path = ROOT / 'code_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    worker, operators = ROOT / 'code_v1/run_scene.py', ROOT / 'code_v1/operators.py'
    if (sha(plan) != FIXED['scene_plan'] or sha(protocol) != FIXED['protocol']
            or sha(cache / 'cache_seal.json') != FIXED['source_cache']
            or manifest['protocol_sha256'] != FIXED['protocol']
            or sha(worker) != manifest['worker_sha256'] or sha(operators) != manifest['operators_sha256']):
        raise ValueError('frozen normalization inputs changed')
    if mode == 'full':
        smoke = ROOT / 'runs/smoke_attempt1'
        summary = json.loads((smoke / 'summary.json').read_text(encoding='utf-8'))
        if not (summary.get('completed') is True and summary.get('engineering_passed') is True
                and summary.get('mode') == 'smoke' and summary.get('scene_count') == 1
                and summary.get('query_labels_read') is False
                and summary.get('prediction_seal_sha256') == sha(smoke / 'prediction_seal.json')):
            raise ValueError('completed no-label engineering stage required')
    values = dict(mode=mode, scene_plan=str(plan), scene_plan_sha256=FIXED['scene_plan'],
                  source_cache_dir=str(cache), source_cache_seal_sha256=FIXED['source_cache'],
                  extractor=str(BASE / 'dual_teacher_v4/work2_joint_20261106/code/feature_io.py'),
                  extractor_sha256=FIXED['extractor'], config=str(BASE / 'dual_teacher_v4/work2/cfg_regis1.py'),
                  config_sha256=FIXED['config'],
                  checkpoint='/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth',
                  checkpoint_sha256=FIXED['checkpoint'], operators=str(operators), operators_sha256=manifest['operators_sha256'],
                  protocol=str(protocol), protocol_sha256=FIXED['protocol'], worker_sha256=manifest['worker_sha256'],
                  out_dir=str(ROOT / 'runs' / (mode + '_attempt' + str(attempt))))
    argv = [ENV, '-I', '-B', str(worker)]
    for name, value in values.items():
        argv += ['--' + name.replace('_', '-'), value]
    inner, outer = (600, 630) if mode == 'smoke' else (3600, 3630)
    return dict(mode=mode, attempt=attempt, argv=argv, inputs=FIXED, manifest_sha256=sha(manifest_path),
                dispatcher_sha256=sha(SELF), gpu=7, cpu_threads=4, wall_seconds=inner,
                outer_wall_seconds=outer, automatic_next_stage=False)


def run_owned(spec, info, state, helper):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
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
    parser.add_argument('--mode', choices=('smoke', 'full'), required=True)
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('positive attempt required')
    helper, jobs = common(), ROOT / 'jobs'
    name = args.mode + '_attempt' + str(args.attempt)
    state, launch, log = [jobs / (name + suffix) for suffix in ('.json', '.launch.json', '.log')]
    if args.worker:
        info = dict(status='running', mode=args.mode, pid=os.getpid(), started_unix=time.time(), cpu_threads=4)
        helper.save(state, info)
        try:
            spec = json.loads(launch.read_text(encoding='utf-8'))
            if spec != specification(args.mode, args.attempt):
                raise ValueError('frozen adaptation launch changed')
            with GPU_LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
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
        spec = specification(args.mode, args.attempt)
        with launch.open('x', encoding='utf-8') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen(['/usr/bin/python3.10', '-I', '-B', str(SELF), '--worker', '--mode', args.mode,
                                      '--attempt', str(args.attempt)], stdin=subprocess.DEVNULL, stdout=stream,
                                     stderr=subprocess.STDOUT, cwd=str(SELF.parent), start_new_session=True)
        result = dict(pid=child.pid, mode=args.mode, submitted_unix=time.time(), log=str(log))
        helper.save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
