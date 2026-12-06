#!/usr/bin/env python3
"""Submit one manually selected, immutable regis2 phase under the shared GPU7 lock."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_regis2_validation_20261108'
SELF = ROOT / 'code_dispatch_v1/dispatch.py'
ENV = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
HELPER = BASE / 'work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK = BASE / 'work2_joint_20261106/runs/gpu7.lock'
PROJECTION_DIR = BASE / 'work2_score_calibration_20261108/runs/select_attempt1'
FIXED = {
    'protocol': '014703f4e3237937b1e14c2fbc73610f69ac4be8c8ee69277a781222c6b6fa0d',
    'config': '486971357b5a3620d8d70c171281cbaea5144fcc5575cd2e26b717883b378554',
    'checkpoint': 'abfc4f6a84ee39501bc0ac70044487512f9167525955bd5add4c6984e6bfce65',
    'registration': 'c85537b9fbfd0fb833d46f4cce4705463ea90b7dc3cd9915026129893f776ced',
    'extractor': '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
    'builder': '6773fd9687cbfb0eb25a02c00b74f9f39839cdf8595d3f01e79436be82f83c37',
    'cache_worker': '6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
    'random_core': '6ee81b589a8abd71f1f407694c5f8a6b6081777dbbc450ad2cd24df7df3d1336',
    'calibration_core': 'c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44',
    'calibration_worker': '1a7b7d971a1d54f277f416879cf77da0ec71de1953b4afcd2ab3ded57e26a9e7',
    'reference_plan': 'ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23',
    'projection_seal': '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da',
    'projection_models': '8eda46ba94e2b5c54fb741814c727f601e0c0b31f6937d3842061a77fbf86077',
}
BUDGETS = {'support-smoke': (300, 330), 'support-full': (7200, 7230),
           'select': (600, 630), 'smoke': (300, 330), 'full': (10800, 10830),
           'evaluate': (600, 630)}
SEEDS = (20261106, 20261107)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None,
            'expected lowercase SHA-256')
    return value


def bind(path, expected):
    require(sha(path) == digest(expected), 'SHA mismatch: ' + str(path))


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        value = json.load(stream)
    require(isinstance(value, dict), 'expected JSON object: ' + str(path))
    return value


def root_file(path):
    path = Path(path)
    require(path.is_absolute() and not path.is_symlink(), 'expected an absolute non-symlink file')
    path = path.resolve()
    require(ROOT.resolve() in path.parents and path.is_file(), 'file must be inside the experiment root')
    return path


def name_of(stage, seed, attempt):
    return '{}_seed{}_attempt{}'.format(stage.replace('-', '_'), seed, attempt)


def helper_module():
    bind(HELPER, HELPER_SHA)
    spec = importlib.util.spec_from_file_location('_regis2_owned_cleanup', str(HELPER))
    require(spec is not None and spec.loader is not None, 'cannot load owned cleanup helper')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bind(HELPER, HELPER_SHA)
    return module


def fixed_paths():
    return {
        'protocol': ROOT / 'protocol_v1.md',
        'config': ROOT / 'source_v1/cfg_regis2.py',
        'checkpoint': Path('/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis2_20260828/model/regis2_model_last.pth'),
        'registration': Path('/datasets/public/ScanNet200/sc200_regis_5_20.txt'),
        'extractor': BASE / 'work2_joint_20261106/code/feature_io.py',
        'builder': BASE / 'work2_joint_20261106/code/build_memory.py',
        'cache_worker': BASE / 'work2_frozen_cache_20261108/code_v1/run.py',
        'random_core': BASE / 'work2_random_discriminant_20261108/code_v1/operators.py',
        'calibration_core': BASE / 'work2_score_calibration_20261108/code_v1/operators.py',
        'calibration_worker': BASE / 'work2_score_calibration_20261108/code_v1/run.py',
        'reference_plan': BASE / 'work2_score_full_20261108/plans_v1/scene_plan.json',
        'plan': ROOT / 'plans_v1/scene_plan.json',
    }


def sealed_dir(value, stage):
    require(isinstance(value, str), 'sealed directory must be an absolute path')
    path = Path(value)
    require(path.is_absolute() and not path.is_symlink(), 'sealed directory must not be a symlink')
    path = path.resolve()
    require(path.parent == (ROOT / 'runs').resolve()
            and re.fullmatch(re.escape(stage) + r'_seed20261106_attempt[1-9][0-9]*', path.name)
            and path.is_dir(), 'unexpected sealed {} directory'.format(stage))
    return path


def check_seal(path, filename, expected, stage, expected_inputs):
    expected = digest(expected)
    seal_path = path / filename
    require(not seal_path.is_symlink(), 'seal must not be a symlink')
    bind(seal_path, expected)
    seal = read_json(seal_path)
    summary = read_json(path / 'summary.json')
    require(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
            and seal.get('stage') == stage and seal.get('query_labels_read') is False,
            'invalid sealed stage identity')
    inputs = seal.get('inputs')
    require(isinstance(inputs, dict) and all(inputs.get(k) == v for k, v in expected_inputs.items()),
            'sealed stage input identity changed')
    require(summary.get('status') == 'completed' and summary.get('stage') == stage
            and summary.get('completed') is True and summary.get('engineering_passed') is True
            and summary.get('query_labels_read') is False
            and summary.get(filename.replace('.json', '_sha256')) == expected,
            'completed sealed stage required')
    if stage == 'full':
        require(seal.get('same_pass') is True, 'support same-pass identity missing')
    if stage == 'select':
        require(seal.get('seed') == SEEDS[0] and summary.get('seed') == SEEDS[0], 'selection seed mismatch')
    bind(seal_path, expected)


def specification(stage, seed, attempt, manifest_path, binding_path=None):
    require(stage in BUDGETS and seed in SEEDS and type(attempt) is int and attempt >= 1, 'invalid phase')
    require(stage == 'full' or seed == SEEDS[0], 'seed 20261107 is only allowed for full')
    require(stage != 'evaluate', 'evaluate is not available until its CLI and bindings are frozen')
    is_support = stage.startswith('support-')
    require((binding_path is None) if is_support else (binding_path is not None),
            'binding is forbidden for support and required for selection/query')
    manifest_path = root_file(manifest_path)
    manifest = read_json(manifest_path)
    manifest_sha = sha(manifest_path)
    require(manifest.get('schema_version') == 1 and manifest.get('protocol_sha256') == FIXED['protocol'],
            'invalid code manifest or protocol identity')
    bind(SELF, manifest.get('dispatcher_sha256'))
    paths = fixed_paths()
    for key in ('protocol', 'config', 'checkpoint', 'registration', 'extractor', 'cache_worker'):
        bind(paths[key], FIXED[key])
    support_worker = ROOT / 'code_support_v1/build_support.py'
    support_worker_sha = digest(manifest.get('support_worker_sha256'))
    bind(support_worker, support_worker_sha)
    out = ROOT / 'runs' / name_of(stage, seed, attempt)
    binding_sha = None
    if is_support:
        for key in ('builder', 'reference_plan'):
            bind(paths[key], FIXED[key])
        worker, worker_sha = support_worker, support_worker_sha
        values = {key: str(paths[key]) for key in
                  ('config', 'checkpoint', 'registration', 'extractor', 'builder', 'cache_worker', 'protocol')}
        values.update(stage=stage.split('-', 1)[1], worker_sha256=worker_sha, out_dir=str(out))
    else:
        worker = ROOT / 'code_v1/run.py'
        worker_sha, plan_sha = digest(manifest.get('worker_sha256')), digest(manifest.get('plan_sha256'))
        bind(worker, worker_sha)
        bind(paths['plan'], plan_sha)
        for key in ('calibration_worker', 'random_core', 'calibration_core'):
            bind(paths[key], FIXED[key])
        bind(PROJECTION_DIR / 'selection_seal.json', FIXED['projection_seal'])
        bind(PROJECTION_DIR / 'models.npz', FIXED['projection_models'])
        binding_path = root_file(binding_path)
        binding = read_json(binding_path)
        binding_sha = sha(binding_path)
        expected = dict(manifest_sha256=manifest_sha, protocol_sha256=FIXED['protocol'],
                        worker_sha256=worker_sha, plan_sha256=plan_sha)
        require(binding.get('schema_version') == 1 and all(binding.get(k) == v for k, v in expected.items()),
                'phase binding does not match immutable manifest')
        support_dir = sealed_dir(binding.get('support_dir'), 'support_full')
        support_sha = digest(binding.get('support_seal_sha256'))
        support_inputs = {key: FIXED[key] for key in
                          ('protocol', 'config', 'checkpoint', 'registration', 'extractor', 'builder', 'cache_worker')}
        support_inputs['worker'] = support_worker_sha
        check_seal(support_dir, 'support_seal.json', support_sha, 'full', support_inputs)
        values = {key: str(paths[key]) for key in ('plan', 'protocol', 'extractor', 'config', 'checkpoint',
                  'calibration_worker', 'cache_worker', 'random_core', 'calibration_core')}
        values.update(stage=stage, seed=seed, worker_sha256=worker_sha, support_dir=str(support_dir),
                      support_seal_sha256=support_sha, projection_reference_dir=str(PROJECTION_DIR), out_dir=str(out))
        if stage != 'select':
            selection_dir = sealed_dir(binding.get('selection_dir'), 'select')
            selection_sha = digest(binding.get('selection_seal_sha256'))
            check_seal(selection_dir, 'selection_seal.json', selection_sha, 'select',
                       dict(plan=plan_sha, protocol=FIXED['protocol'], worker=worker_sha, support_seal=support_sha))
            values.update(selection_dir=str(selection_dir), selection_seal_sha256=selection_sha)
        else:
            require(binding.get('selection_dir') is None and binding.get('selection_seal_sha256') is None,
                    'selection cannot bind a future selection')
    argv = [ENV, '-I', '-B', str(worker)]
    for key, value in values.items():
        argv.extend(['--' + key.replace('_', '-'), str(value)])
    inner, outer = BUDGETS[stage]
    return dict(stage=stage, seed=seed, attempt=attempt, argv=argv, manifest_path=str(manifest_path),
                manifest_sha256=manifest_sha, binding_path=str(binding_path) if binding_path else None,
                binding_sha256=binding_sha, dispatcher_sha256=manifest['dispatcher_sha256'],
                worker_sha256=worker_sha, protocol_sha256=FIXED['protocol'], physical_gpu=7, cpu_threads=4,
                wall_seconds=inner, outer_wall_seconds=outer, automatic_next_stage=False)


class ShutdownRequested(Exception):
    pass


def run_owned(spec, info, state_path, helper):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4', PYTHONUNBUFFERED='1')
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


def write_fresh(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def main(argv=None):
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=tuple(BUDGETS))
    parser.add_argument('--seed', type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--manifest', default=str(ROOT / 'code_manifest.json'))
    parser.add_argument('--binding')
    parser.add_argument('--worker-token', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    require(args.attempt >= 1 and (args.stage == 'full' or args.seed == SEEDS[0]), 'invalid seed or attempt')
    require(args.stage != 'evaluate', 'evaluate is not available until its CLI and bindings are frozen')
    jobs = ROOT / 'jobs'
    name = name_of(args.stage, args.seed, args.attempt)
    state, launch, log, submitted = [jobs / (name + suffix) for suffix in
                                    ('.json', '.launch.json', '.log', '.submitted.json')]
    if args.worker_token is not None:
        payload = read_json(launch)
        require(secrets.compare_digest(str(payload.get('token', '')), args.worker_token), 'invalid worker token')
        spec = payload['spec']
        info = dict(status='running', stage=args.stage, seed=args.seed, attempt=args.attempt, pid=os.getpid(),
                    started_unix=time.time(), cpu_threads=4, physical_gpu=7, log=str(log))
        write_fresh(state, info)
        def interrupted(signum, _frame):
            raise ShutdownRequested('signal {}'.format(signum))
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, interrupted)
        try:
            helper = helper_module()
            with GPU_LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                actual = specification(args.stage, args.seed, args.attempt, spec['manifest_path'], spec['binding_path'])
                require(spec == actual, 'frozen launch identity changed')
                rc, status = run_owned(spec, info, state, helper)
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = type(error).__name__ + ': ' + str(error)
        info.update(status=status, returncode=rc, elapsed_seconds=time.time() - info['started_unix'],
                    finished_unix=time.time())
        temporary = state.with_suffix('.tmp')
        temporary.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(str(temporary), str(state))
        print(json.dumps(info, ensure_ascii=False), flush=True)
        return rc
    with (jobs / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        require(not any(path.exists() for path in (state, launch, log, submitted, ROOT / 'runs' / name)),
                'existing attempt retained')
        try:
            helper_module()
            spec = specification(args.stage, args.seed, args.attempt, args.manifest, args.binding)
        except Exception as error:
            write_fresh(state, dict(status='failed', stage=args.stage, seed=args.seed, attempt=args.attempt,
                                    finished_unix=time.time(), returncode=1,
                                    error=type(error).__name__ + ': ' + str(error)))
            raise
        token = secrets.token_hex(32)
        write_fresh(launch, dict(spec=spec, token=token))
        try:
            with log.open('xb') as stream:
                child = subprocess.Popen([ENV, '-I', '-B', str(SELF), '--stage', args.stage, '--seed', str(args.seed),
                                          '--attempt', str(args.attempt), '--worker-token', token],
                                         stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                         cwd=str(SELF.parent), start_new_session=True)
            result = dict(pid=child.pid, stage=args.stage, seed=args.seed, attempt=args.attempt,
                          submitted_unix=time.time(), log=str(log), launch=str(launch))
            write_fresh(submitted, result)
        except Exception as error:
            if not state.exists():
                write_fresh(state, dict(status='failed', stage=args.stage, seed=args.seed, attempt=args.attempt,
                                        finished_unix=time.time(), returncode=1,
                                        error=type(error).__name__ + ': ' + str(error)))
            raise
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
