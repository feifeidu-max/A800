#!/usr/bin/env python3
"""Launch exactly one fixed full-validation stage under the shared GPU7 lock."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_score_full_20261108'
SELF = ROOT / 'code_dispatch_v1/dispatch.py'
ENV = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
HELPER = BASE / 'work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK = BASE / 'work2_joint_20261106/runs/gpu7.lock'
FIXED = dict(extractor='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
    config='4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2',
    checkpoint='9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65',
    confirmation_worker='b1e446626554b47a0d205abd088b0e2a5376aa5d847b613399308b40bc53319a',
    calibration_worker='1a7b7d971a1d54f277f416879cf77da0ec71de1953b4afcd2ab3ded57e26a9e7',
    cache_worker='6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
    operators='c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44',
    protocol='d732faffad11ebbdd11bb7fdd2732685446d6e93b49e19caea9f28d87cdd16f3')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def name_of(stage, seed, attempt):
    return stage + '_seed' + str(seed) + '_attempt' + str(attempt)


def helper_module():
    if sha(HELPER) != HELPER_SHA:
        raise ValueError('owned cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_full_fixed_cleanup', str(HELPER))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def specification(stage, seed, attempt):
    manifest_path = ROOT / 'code_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    paths = dict(extractor=BASE / 'work2_joint_20261106/code/feature_io.py',
        config=BASE / 'work2/cfg_regis1.py',
        checkpoint=Path('/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth'),
        confirmation_worker=BASE / 'work2_score_confirmation_20261108/code_v1/run.py',
        calibration_worker=BASE / 'work2_score_calibration_20261108/code_v1/run.py',
        cache_worker=BASE / 'work2_frozen_cache_20261108/code_v1/run.py',
        operators=BASE / 'work2_score_calibration_20261108/code_v1/operators.py',
        protocol=ROOT / 'protocol_v1.md', plan=ROOT / 'plans_v1/scene_plan.json')
    worker = ROOT / 'code_v1/run.py'
    if (any(sha(path) != FIXED[key] for key, path in paths.items() if key != 'plan')
            or sha(paths['plan']) != manifest['plan_sha256'] or sha(worker) != manifest['worker_sha256']
            or manifest['protocol_sha256'] != FIXED['protocol'] or sha(SELF) != manifest['dispatcher_sha256']):
        raise ValueError('fixed full-validation code or inputs changed')
    selections = dict(calibration_selection_dir=BASE / 'work2_score_calibration_20261108/runs/select_attempt1',
                      score_selection_dir=BASE / 'work2_random_discriminant_20261108/runs/select_attempt1')
    for key, expected in (('calibration_selection_dir', '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da'),
                          ('score_selection_dir', '4e2d6616975f2addbdf5e5ac592cf19553430e80a4da4bedae8c77069a9baecc')):
        if sha(selections[key] / 'selection_seal.json') != expected:
            raise ValueError('fixed selection seal changed')
    if stage == 'smoke' and seed != 20261106:
        raise ValueError('only the predeclared smoke seed is allowed')
    if stage == 'full':
        smoke = ROOT / 'runs/smoke_seed20261106_attempt1/summary.json'
        state = json.loads(smoke.read_text(encoding='utf-8'))
        if not (state.get('status') == 'completed' and state.get('completed') is True
                and state.get('engineering_passed') is True and state.get('query_labels_read') is False):
            raise ValueError('completed label-free fixed smoke required')
    values = dict(stage=stage, seed=seed, **{key: str(path) for key, path in paths.items()},
                  **{key: str(path) for key, path in selections.items()},
                  worker_sha256=manifest['worker_sha256'], out_dir=str(ROOT / 'runs' / name_of(stage, seed, attempt)))
    argv = [ENV, '-I', '-B', str(worker)]
    for key, value in values.items():
        argv += ['--' + key.replace('_', '-'), str(value)]
    inner = 300 if stage == 'smoke' else 10800
    return dict(stage=stage, seed=seed, attempt=attempt, argv=argv, inputs=FIXED,
                manifest_sha256=sha(manifest_path), dispatcher_sha256=sha(SELF), physical_gpu=7,
                cpu_threads=4, wall_seconds=inner, outer_wall_seconds=inner + 30, automatic_next_stage=False)


def run_owned(spec, info, state_path, helper):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    child = None
    try:
        child = subprocess.Popen(spec['argv'], env=env, cwd=str(SELF.parent), start_new_session=True)
        info['child_pid'] = child.pid
        helper.save(state_path, info)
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
    parser.add_argument('--stage', choices=('smoke', 'full'), required=True)
    parser.add_argument('--seed', type=int, choices=(20261106, 20261107), required=True)
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('positive attempt required')
    helper = helper_module()
    jobs = ROOT / 'jobs'
    name = name_of(args.stage, args.seed, args.attempt)
    state, launch, log = [jobs / (name + ending) for ending in ('.json', '.launch.json', '.log')]
    if args.worker:
        info = dict(status='running', stage=args.stage, seed=args.seed, pid=os.getpid(),
                    started_unix=time.time(), cpu_threads=4)
        helper.save(state, info)
        try:
            spec = json.loads(launch.read_text(encoding='utf-8'))
            if spec != specification(args.stage, args.seed, args.attempt):
                raise ValueError('full-validation launch changed')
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
        spec = specification(args.stage, args.seed, args.attempt)
        with launch.open('x', encoding='utf-8') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen(['/usr/bin/python3.10', '-I', '-B', str(SELF), '--worker',
                    '--stage', args.stage, '--seed', str(args.seed), '--attempt', str(args.attempt)],
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                    cwd=str(SELF.parent), start_new_session=True)
        result = dict(pid=child.pid, stage=args.stage, seed=args.seed, submitted_unix=time.time(), log=str(log))
        helper.save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
