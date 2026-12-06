#!/usr/bin/env python3
"""Manually dispatch exactly one immutable registration 3/4/5 validation stage."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import signal
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_regis345_validation_20261108'
SELF = ROOT / 'code_dispatch_gpu1_v1/dispatch_gpu1.py'
SUPERVISOR = ROOT / 'supervision_gpu1_v1/supervise_gpu1.py'
LEDGER = ROOT / 'source_v1/source_ledger.json'
PROTOCOL = ROOT / 'protocol_v1.md'
SUPPORT_WORKER = ROOT / 'gpu1_code_support_v1/build_support.py'
RUN_WORKER = ROOT / 'gpu1_code_v1/run.py'
EVALUATOR = ROOT / 'gpu1_code_evaluate_v1/evaluate.py'
ENV = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
GPU_LOCK = BASE / 'work2_joint_20261106/runs/gpu1.lock'
HELPER = BASE / 'work2_native_semantics_20261107/code/dispatch_smoke.py'
PROJECTION = BASE / 'work2_score_calibration_20261108/runs/select_attempt1'
REFERENCE_EVALUATOR = BASE / 'work2_norm_entropy_20261107/code_evaluate_v1/evaluate.py'
FIXED = {
    'helper': '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff',
    'extractor': '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
    'builder': '6773fd9687cbfb0eb25a02c00b74f9f39839cdf8595d3f01e79436be82f83c37',
    'cache_worker': '72eb42a258fea277c58a41d2e72cc412672353e0e0e1828161e254aa6b4425d7',
    'random_core': '6ee81b589a8abd71f1f407694c5f8a6b6081777dbbc450ad2cd24df7df3d1336',
    'calibration_core': 'c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44',
    'calibration_worker': '1a7b7d971a1d54f277f416879cf77da0ec71de1953b4afcd2ab3ded57e26a9e7',
    'reference_plan': 'ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23',
    'projection_seal': '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da',
    'projection_models': '8eda46ba94e2b5c54fb741814c727f601e0c0b31f6937d3842061a77fbf86077',
    'reference_evaluator': '9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db',
}
BUDGETS = {'support-smoke': (300, 330), 'support-full': (7200, 7230),
           'select': (600, 630), 'smoke': (300, 330), 'full': (10800, 10830), 'evaluate': (600, 630)}
REGISTRATIONS = (3, 4, 5)
SEEDS = (20261106, 20261107)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def valid_digest(value):
    need(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None,
         'expected lowercase SHA-256')
    return value


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(part)
    return result.hexdigest()


def bind(path, expected):
    need(sha(path) == valid_digest(expected), 'SHA mismatch: ' + str(path))


def read_json(path):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            need(key not in value, 'duplicate JSON key: ' + key)
            value[key] = item
        return value
    with Path(path).open(encoding='utf-8') as stream:
        result = json.load(stream, object_pairs_hook=unique,
                           parse_constant=lambda x: (_ for _ in ()).throw(ValueError('invalid JSON number')))
    need(isinstance(result, dict), 'JSON object required: ' + str(path))
    return result


def helper_module():
    bind(HELPER, FIXED['helper'])
    spec = importlib.util.spec_from_file_location('_regis345_cleanup', str(HELPER))
    need(spec is not None and spec.loader is not None, 'cleanup helper import failed')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bind(HELPER, FIXED['helper'])
    return module


def input_paths():
    return dict(extractor=BASE / 'work2_joint_20261106/code/feature_io.py',
                builder=BASE / 'work2_joint_20261106/code/build_memory.py',
                cache_worker=ROOT / 'gpu1_runtime_v1/cache_runtime.py',
                random_core=BASE / 'work2_random_discriminant_20261108/code_v1/operators.py',
                calibration_core=BASE / 'work2_score_calibration_20261108/code_v1/operators.py',
                calibration_worker=BASE / 'work2_score_calibration_20261108/code_v1/run.py',
                reference_plan=BASE / 'work2_score_full_20261108/plans_v1/scene_plan.json')


def name_of(regis, stage, seed, attempt):
    if stage == 'evaluate':
        return 'regis{}_evaluate_attempt{}'.format(regis, attempt)
    return 'regis{}_{}_seed{}_attempt{}'.format(regis, stage.replace('-', '_'), seed, attempt)


def plan_file(path, regis, kind):
    path = Path(path)
    need(path.is_absolute() and not path.is_symlink() and path.parent == ROOT / 'plans_v1',
         'absolute non-symlink file in plans_v1 required')
    pattern = (r'regis{}_code_manifest(?:_[A-Za-z0-9]+)*_v[1-9][0-9]*\.json'.format(regis)
               if kind == 'manifest' else r'regis{}_binding_[A-Za-z0-9_]+\.json'.format(regis))
    need(re.fullmatch(pattern, path.name) is not None and path.is_file(), 'unexpected {} path'.format(kind))
    return path


def source_identity(regis, expected, protocol_sha):
    bind(LEDGER, expected)
    ledger = read_json(LEDGER)
    bind(LEDGER, expected)
    need(ledger.get('schema_version') == 1 and ledger.get('dataset') == 'ScanNet200'
         and ledger.get('source_root') == '/duqifei/duqifei/fewshot/HOP3D'
         and ledger.get('data_root') == '/datasets/public/ScanNet200'
         and ledger.get('protocol_sha256') == protocol_sha
         and set(ledger.get('registrations', {})) == {'3', '4', '5'}, 'source ledger identity')
    for number in REGISTRATIONS:
        row = ledger['registrations'][str(number)]
        need(isinstance(row, dict) and type(row.get('regis')) is int and row['regis'] == number
             and type(row.get('shot')) is int and row['shot'] == 5
             and type(row.get('registration_seed')) is int and row['registration_seed'] == number * 10
             and type(row.get('model_state_tensor_count')) is int and row['model_state_tensor_count'] > 0,
             'source ledger registration identity')
        for key in ('config_sha256', 'checkpoint_sha256', 'registration_sha256', 'model_state_sha256'):
            valid_digest(row.get(key))
        for key in ('config_path', 'original_config_path', 'checkpoint_path', 'registration_path'):
            need(isinstance(row.get(key), str) and PurePosixPath(row[key]).is_absolute(), 'source path identity')
        need(Path(row['config_path']) == ROOT / 'source_v1' / ('cfg_regis{}.py'.format(number)),
             'unexpected controlled config path')
    return ledger['registrations'][str(regis)]


def sealed_dir(value, regis, stage, seed):
    need(isinstance(value, str), 'sealed directory required')
    path = Path(value)
    need(path.is_absolute() and not path.is_symlink(), 'sealed directory must be absolute and not a symlink')
    path = path.resolve()
    prefix = 'regis{}_{}_seed{}_attempt'.format(regis, stage.replace('-', '_'), seed)
    need(path.is_dir() and path.parent == (ROOT / 'runs').resolve()
         and re.fullmatch(re.escape(prefix) + r'[1-9][0-9]*', path.name), 'unexpected sealed run directory')
    return path


def check_stage(path, filename, expected, stage, inputs, seed=None):
    expected = valid_digest(expected)
    seal_path, summary_path = path / filename, path / 'summary.json'
    need(not seal_path.is_symlink() and not summary_path.is_symlink(), 'metadata must not be a symlink')
    bind(seal_path, expected)
    seal, summary = read_json(seal_path), read_json(summary_path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == stage
         and seal.get('query_labels_read') is False, 'seal stage identity')
    actual = seal.get('inputs')
    need(isinstance(actual, dict) and all(actual.get(key) == value for key, value in inputs.items()),
         'seal input identity')
    need(summary.get('status') == 'completed' and summary.get('completed') is True
         and summary.get('engineering_passed') is True and summary.get('stage') == stage
         and summary.get('query_labels_read') is False
         and summary.get(filename.replace('.json', '_sha256')) == expected, 'stage summary identity')
    if seed is not None:
        need(seal.get('seed') == seed and summary.get('seed') == seed, 'stage seed identity')
    if filename == 'support_seal.json':
        need(seal.get('same_pass') is True, 'support same-pass identity')
    job = read_json(ROOT / 'jobs' / (path.name + '.json'))
    need(job.get('status') == 'completed' and job.get('returncode') == 0, 'preceding job not completed')
    bind(seal_path, expected)


def specification(regis, stage, seed, attempt, manifest_path, binding_path=None):
    need(regis in REGISTRATIONS and stage in BUDGETS and seed in SEEDS and type(attempt) is int and attempt > 0,
         'invalid registration, stage, seed or attempt')
    need(stage == 'full' or seed == SEEDS[0], 'seed 20261107 is only for full')
    is_support = stage.startswith('support-')
    need((binding_path is None) if is_support else (binding_path is not None), 'invalid phase binding usage')
    manifest_path = plan_file(manifest_path, regis, 'manifest')
    manifest_sha = sha(manifest_path)
    manifest = read_json(manifest_path)
    bind(manifest_path, manifest_sha)
    ledger_sha = valid_digest(manifest.get('source_ledger_sha256'))
    protocol_sha = valid_digest(manifest.get('protocol_sha256'))
    need(manifest.get('schema_version') == 1 and manifest.get('regis') == regis, 'manifest registration identity')
    for path, expected in ((SELF, manifest.get('dispatcher_sha256')), (SUPERVISOR, manifest.get('supervisor_sha256')),
                           (PROTOCOL, protocol_sha), (SUPPORT_WORKER, manifest.get('support_worker_sha256'))):
        bind(path, expected)
    row = source_identity(regis, ledger_sha, protocol_sha)
    for key in ('config', 'checkpoint', 'registration'):
        bind(row[key + '_path'], row[key + '_sha256'])
    paths = input_paths()
    for key in ('extractor', 'cache_worker'):
        bind(paths[key], FIXED[key])
    support_sha = valid_digest(manifest.get('support_worker_sha256'))
    common = dict(regis=regis, source_ledger=str(LEDGER), source_ledger_sha256=ledger_sha,
                  protocol=str(PROTOCOL), out_dir=str(ROOT / 'runs' / name_of(regis, stage, seed, attempt)))
    binding_sha = None
    if is_support:
        for key in ('builder', 'reference_plan'):
            bind(paths[key], FIXED[key])
        worker, worker_sha = SUPPORT_WORKER, support_sha
        values = dict(common, stage=stage.split('-', 1)[1], worker_sha256=worker_sha,
                      config=row['config_path'], checkpoint=row['checkpoint_path'], registration=row['registration_path'],
                      extractor=str(paths['extractor']), builder=str(paths['builder']), cache_worker=str(paths['cache_worker']))
    else:
        binding_path = plan_file(binding_path, regis, 'binding')
        binding_sha = sha(binding_path)
        phase = read_json(binding_path)
        bind(binding_path, binding_sha)
        worker_sha = valid_digest(manifest.get('worker_sha256'))
        plan_sha = valid_digest(manifest.get('plan_sha256'))
        plan_path = ROOT / 'plans_v1' / ('regis{}_scene_plan.json'.format(regis))
        bind(RUN_WORKER, worker_sha)
        bind(plan_path, plan_sha)
        expected = dict(regis=regis, manifest_sha256=manifest_sha, source_ledger_sha256=ledger_sha,
                        protocol_sha256=protocol_sha, plan_sha256=plan_sha, worker_sha256=worker_sha,
                        support_worker_sha256=support_sha)
        need(phase.get('schema_version') == 1 and all(phase.get(k) == v for k, v in expected.items()),
             'phase binding identity mismatch')
        support = sealed_dir(phase.get('support_dir'), regis, 'support-full', SEEDS[0])
        support_seal = valid_digest(phase.get('support_seal_sha256'))
        support_inputs = dict(regis=regis, source_ledger=ledger_sha, worker=support_sha, protocol=protocol_sha,
                              config=row['config_sha256'], checkpoint=row['checkpoint_sha256'],
                              registration=row['registration_sha256'])
        check_stage(support, 'support_seal.json', support_seal, 'full', support_inputs)
        selected = dict(regis=regis, source_ledger=ledger_sha, plan=plan_sha, protocol=protocol_sha,
                        worker=worker_sha, support_seal=support_seal)
        selection = selection_seal = None
        if stage != 'select':
            selection = sealed_dir(phase.get('selection_dir'), regis, 'select', SEEDS[0])
            selection_seal = valid_digest(phase.get('selection_seal_sha256'))
            check_stage(selection, 'selection_seal.json', selection_seal, 'select', selected, SEEDS[0])
        else:
            need(phase.get('selection_dir') is None and phase.get('selection_seal_sha256') is None,
                 'selection phase cannot bind future selection')
        if stage == 'evaluate':
            evaluator_sha = valid_digest(manifest.get('evaluator_sha256'))
            need(phase.get('evaluator_sha256') == evaluator_sha, 'evaluator binding identity')
            bind(EVALUATOR, evaluator_sha)
            bind(REFERENCE_EVALUATOR, FIXED['reference_evaluator'])
            prediction_inputs = dict(selected, selection_seal=selection_seal)
            seed06 = sealed_dir(phase.get('seed06_dir'), regis, 'full', SEEDS[0])
            seed07 = sealed_dir(phase.get('seed07_dir'), regis, 'full', SEEDS[1])
            seed06_sha = valid_digest(phase.get('seed06_seal_sha256'))
            seed07_sha = valid_digest(phase.get('seed07_seal_sha256'))
            check_stage(seed06, 'prediction_seal.json', seed06_sha, 'full', prediction_inputs, SEEDS[0])
            check_stage(seed07, 'prediction_seal.json', seed07_sha, 'full', prediction_inputs, SEEDS[1])
            worker = EVALUATOR
            values = dict(common, plan=str(plan_path), plan_sha256=plan_sha, worker_sha256=evaluator_sha,
                          support_worker_sha256=support_sha, prediction_worker=str(RUN_WORKER),
                          prediction_worker_sha256=worker_sha, reference_evaluator=str(REFERENCE_EVALUATOR),
                          support_dir=str(support), support_seal_sha256=support_seal,
                          selection_dir=str(selection), selection_seal_sha256=selection_seal,
                          seed06_dir=str(seed06), seed06_seal_sha256=seed06_sha,
                          seed07_dir=str(seed07), seed07_seal_sha256=seed07_sha)
            worker_sha = evaluator_sha
        else:
            for key in ('random_core', 'calibration_core', 'calibration_worker'):
                bind(paths[key], FIXED[key])
            bind(PROJECTION / 'selection_seal.json', FIXED['projection_seal'])
            bind(PROJECTION / 'models.npz', FIXED['projection_models'])
            worker = RUN_WORKER
            values = dict(common, stage=stage, seed=seed, plan=str(plan_path), plan_sha256=plan_sha,
                          worker_sha256=worker_sha, support_dir=str(support), support_seal_sha256=support_seal,
                          extractor=str(paths['extractor']), config=row['config_path'], checkpoint=row['checkpoint_path'],
                          calibration_worker=str(paths['calibration_worker']), cache_worker=str(paths['cache_worker']),
                          random_core=str(paths['random_core']), calibration_core=str(paths['calibration_core']),
                          projection_reference_dir=str(PROJECTION))
            if stage != 'select':
                values.update(selection_dir=str(selection), selection_seal_sha256=selection_seal)
    argv = [ENV, '-I', '-B', str(worker)]
    for key, value in values.items():
        argv.extend(['--' + key.replace('_', '-'), str(value)])
    bind(manifest_path, manifest_sha)
    if binding_path is not None:
        bind(binding_path, binding_sha)
    inner, outer = BUDGETS[stage]
    return dict(stage=stage, regis=regis, seed=seed, attempt=attempt, argv=argv,
                manifest_path=str(manifest_path), manifest_sha256=manifest_sha,
                binding_path=str(binding_path) if binding_path is not None else None, binding_sha256=binding_sha,
                source_ledger_sha256=ledger_sha, protocol_sha256=protocol_sha, worker_sha256=worker_sha,
                device='cpu' if stage == 'evaluate' else 'gpu1', cpu_threads=4,
                wall_seconds=inner, outer_wall_seconds=outer, automatic_next_stage=False)


def completed_evaluation(spec):
    output = ROOT / 'runs' / name_of(spec['regis'], spec['stage'], spec['seed'], spec['attempt'])
    summary_path, seal_path = output / 'summary.json', output / 'evaluation_seal.json'
    need(not summary_path.is_symlink() and not seal_path.is_symlink(), 'evaluation metadata symlink')
    summary = read_json(summary_path)
    seal_sha = valid_digest(summary.get('evaluation_seal_sha256'))
    bind(seal_path, seal_sha)
    seal = read_json(seal_path)
    values = {spec['argv'][index][2:].replace('-', '_'): spec['argv'][index + 1]
              for index in range(4, len(spec['argv']), 2)}
    seeds = {'20261106': values['seed06_seal_sha256'], '20261107': values['seed07_seal_sha256']}
    inputs = seal.get('inputs')
    stage = 'regis{}_full_inference_rng2'.format(spec['regis'])
    need(summary.get('status') == 'completed' and summary.get('completed') is True
         and summary.get('engineering_passed') is True and summary.get('evaluation_performed') is True
         and summary.get('stage') == stage and summary.get('regis') == spec['regis']
         and summary.get('prediction_seal_sha256') == seeds
         and summary.get('support_seal_sha256') == values['support_seal_sha256']
         and summary.get('selection_seal_sha256') == values['selection_seal_sha256']
         and seal.get('status') == 'sealed' and seal.get('schema_version') == 1
         and seal.get('stage') == stage and seal.get('regis') == spec['regis']
         and isinstance(inputs, dict) and inputs.get('prediction_seal_sha256') == seeds
         and inputs.get('support_seal_sha256') == values['support_seal_sha256']
         and inputs.get('selection_seal_sha256') == values['selection_seal_sha256']
         and inputs.get('evaluator_sha256') == spec['worker_sha256'], 'evaluation terminal identity')
    bind(seal_path, seal_sha)
    return seal_sha


class ShutdownRequested(Exception):
    pass


def run_owned(spec, info, state_path, helper):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='' if spec['stage'] == 'evaluate' else '1', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4',
               PYTHONUNBUFFERED='1')
    child = None
    try:
        child = subprocess.Popen(spec['argv'], env=env, cwd=str(SELF.parent), start_new_session=True)
        info['child_pid'] = child.pid
        helper.save(state_path, info)
        try:
            rc = child.wait(timeout=spec['outer_wall_seconds'])
            if rc:
                return rc, 'failed'
            if spec['stage'] == 'evaluate':
                info['evaluation_seal_sha256'] = completed_evaluation(spec)
            return 0, 'completed'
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
    parser.add_argument('--regis', required=True, type=int, choices=REGISTRATIONS)
    parser.add_argument('--stage', required=True, choices=tuple(BUDGETS))
    parser.add_argument('--seed', type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--binding')
    parser.add_argument('--worker-token', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    need(args.attempt > 0 and (args.stage == 'full' or args.seed == SEEDS[0]), 'invalid seed or attempt')
    jobs = ROOT / 'jobs'
    name = name_of(args.regis, args.stage, args.seed, args.attempt)
    state, launch, log, submitted = [jobs / (name + suffix) for suffix in
                                    ('.json', '.launch.json', '.log', '.submitted.json')]
    if args.worker_token is not None:
        payload = read_json(launch)
        need(secrets.compare_digest(str(payload.get('token', '')), args.worker_token), 'invalid worker token')
        spec = payload['spec']
        info = dict(status='running', regis=args.regis, stage=args.stage, seed=args.seed, attempt=args.attempt,
                    pid=os.getpid(), started_unix=time.time(), device=spec['device'], cpu_threads=4, log=str(log))
        write_fresh(state, info)
        started = time.monotonic()
        def interrupted(signum, _frame):
            raise ShutdownRequested('signal {}'.format(signum))
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, interrupted)
        try:
            helper = helper_module()
            actual = specification(args.regis, args.stage, args.seed, args.attempt, args.manifest, args.binding)
            need(actual == spec, 'frozen launch identity changed')
            if args.stage == 'evaluate':
                rc, status = run_owned(spec, info, state, helper)
            else:
                with GPU_LOCK.open('a') as lock:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    rc, status = run_owned(spec, info, state, helper)
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = type(error).__name__ + ': ' + str(error)
        info.update(status=status, returncode=rc, elapsed_seconds=time.monotonic() - started, finished_unix=time.time())
        temp = state.with_suffix('.tmp')
        temp.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(str(temp), str(state))
        print(json.dumps(info, ensure_ascii=False), flush=True)
        return rc
    with (jobs / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        need(not any(path.exists() for path in (state, launch, log, submitted, ROOT / 'runs' / name)),
             'existing attempt retained')
        try:
            helper_module()
            spec = specification(args.regis, args.stage, args.seed, args.attempt, args.manifest, args.binding)
        except Exception as error:
            write_fresh(state, dict(status='failed', regis=args.regis, stage=args.stage, seed=args.seed,
                                    attempt=args.attempt, returncode=1, finished_unix=time.time(),
                                    error=type(error).__name__ + ': ' + str(error)))
            raise
        token = secrets.token_hex(32)
        write_fresh(launch, dict(spec=spec, token=token))
        command = [ENV, '-I', '-B', str(SELF), '--regis', str(args.regis), '--stage', args.stage,
                   '--seed', str(args.seed), '--attempt', str(args.attempt), '--manifest', str(args.manifest),
                   '--worker-token', token]
        if args.binding is not None:
            command.extend(['--binding', str(args.binding)])
        try:
            with log.open('xb') as stream:
                child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                         cwd=str(SELF.parent), start_new_session=True)
            result = dict(pid=child.pid, regis=args.regis, stage=args.stage, seed=args.seed, attempt=args.attempt,
                          submitted_unix=time.time(), log=str(log), launch=str(launch))
            write_fresh(submitted, result)
        except Exception as error:
            if not state.exists():
                write_fresh(state, dict(status='failed', regis=args.regis, stage=args.stage, seed=args.seed,
                                        attempt=args.attempt, returncode=1, finished_unix=time.time(),
                                        error=type(error).__name__ + ': ' + str(error)))
            raise
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
