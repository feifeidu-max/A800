#!/usr/bin/env python3
"""Manual, externally bound per-registration validation dispatcher."""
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
from types import SimpleNamespace

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_feature_preprocess_registered_20261108'
SELF = ROOT / 'code_dispatch_v1/dispatch.py'
SUPERVISOR = ROOT / 'supervision_v1/supervise.py'
HELPER = BASE / 'work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA256 = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
PROTOCOL_SHA256 = 'bee39dff1942105462abc2fb1b6d83e036cd549d0a99948a0139fa52a39d72c8'
GPU_BY_REGIS = {2: 1, 3: 7, 4: 1, 5: 7}
BUDGETS = {'select': (600, 630), 'smoke': (600, 630), 'full': (10800, 10830), 'evaluate': (600, 630)}
ENV = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
PROTOCOL = ROOT / 'protocol_v1.md'
LEDGER = ROOT / 'plans_v1/source_ledger.json'
MANIFEST = ROOT / 'plans_v1/code_manifest_v1.json'
CODE = ROOT / 'code_v1'
SELECT_FILES = {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}
EVAL_FILES = {'evaluation.json', 'confusion.npz', 'input_identity.json', 'cost.json', 'results_summary.json'}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    need(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None, 'invalid SHA-256')
    return value


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bind(path, expected):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and sha(path) == digest(expected), 'SHA mismatch: ' + str(path))


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            need(key not in result, 'duplicate JSON key: ' + key)
            result[key] = value
        return result
    with Path(path).open(encoding='utf-8') as stream:
        value = json.load(stream, object_pairs_hook=unique,
                          parse_constant=lambda x: (_ for _ in ()).throw(ValueError('invalid JSON number')))
    need(isinstance(value, dict), 'JSON object required')
    return value


def gpu_lock(regis):
    need(type(regis) is int and regis in GPU_BY_REGIS, 'invalid registration')
    return BASE / 'work2_joint_20261106/runs' / ('gpu{}.lock'.format(GPU_BY_REGIS[regis]))


def helper_module():
    bind(HELPER, HELPER_SHA256)
    spec = importlib.util.spec_from_file_location('_registered_owned_cleanup', str(HELPER))
    need(spec is not None and spec.loader is not None, 'cleanup helper import')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bind(HELPER, HELPER_SHA256)
    return module


def child_environment(stage, regis):
    need(stage in BUDGETS and type(regis) is int and regis in GPU_BY_REGIS, 'invalid stage or registration')
    env = os.environ.copy()
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',
               CUDA_VISIBLE_DEVICES='' if stage in ('select', 'evaluate') else str(GPU_BY_REGIS[regis]),
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4',
               PYTHONUNBUFFERED='1')
    return env


def write_fresh(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def name_of(regis, stage, seed, attempt):
    need(type(regis) is int and regis in GPU_BY_REGIS and stage in BUDGETS
         and type(attempt) is int and attempt > 0, 'invalid stage identity')
    if stage in ('smoke', 'full'):
        need(type(seed) is int and seed in (20261106, 20261107)
             and (stage != 'smoke' or seed == 20261106), 'invalid seed')
        return 'regis{}_{}_seed{}_attempt{}'.format(regis, stage, seed, attempt)
    need(seed is None, 'CPU stage must not specify seed')
    return 'regis{}_{}_attempt{}'.format(regis, stage, attempt)


def plan_file(value):
    path = Path(value)
    need(path.is_absolute() and path.parent == ROOT / 'plans_v1' and path.suffix == '.json'
         and path.is_file() and not path.is_symlink() and path.resolve().parent == (ROOT / 'plans_v1').resolve(),
         'absolute plans_v1 JSON required')
    return path


def sealed_dir(value, regis, stage, seed):
    need(isinstance(value, str), 'run directory required')
    path = Path(value)
    prefix = name_of(regis, stage, seed, 1)[:-1]
    need(path.is_absolute() and path.is_dir() and not path.is_symlink()
         and path.parent == ROOT / 'runs' and path.resolve().parent == (ROOT / 'runs').resolve()
         and re.fullmatch(re.escape(prefix) + r'[1-9][0-9]*', path.name), 'invalid bound run directory')
    return path


def load_common(expected):
    path = CODE / 'common.py'
    bind(path, expected)
    spec = importlib.util.spec_from_file_location('_registered_common', str(path))
    need(spec is not None and spec.loader is not None, 'common import')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bind(path, expected)
    return module


def manifest_info(path, expected):
    path = plan_file(path)
    need(path == MANIFEST, 'fixed manifest required')
    bind(path, expected)
    manifest = read_json(path)
    required = {'schema_version', 'common_sha256', 'select_worker_sha256', 'full_worker_sha256',
                'evaluator_sha256', 'runtime_sha256', 'dispatcher_sha256', 'supervisor_sha256',
                'protocol_sha256', 'ledger_sha256'}
    need(set(manifest) == required and type(manifest['schema_version']) is int and manifest['schema_version'] == 1
         and manifest['protocol_sha256'] == PROTOCOL_SHA256, 'manifest schema')
    paths = ((SELF, 'dispatcher_sha256'), (SUPERVISOR, 'supervisor_sha256'), (PROTOCOL, 'protocol_sha256'),
             (LEDGER, 'ledger_sha256'), (CODE / 'common.py', 'common_sha256'),
             (CODE / 'select.py', 'select_worker_sha256'), (CODE / 'full.py', 'full_worker_sha256'),
             (CODE / 'evaluate.py', 'evaluator_sha256'), (CODE / 'runtime.py', 'runtime_sha256'))
    for filename, key in paths:
        bind(filename, manifest[key])
    bind(path, expected)
    return manifest


def binding_fields(stage, seed):
    fields = []
    if stage != 'select':
        fields.append(('selection', 'select', None))
    if stage == 'full':
        fields.append(('smoke', 'smoke', 20261106))
        if seed == 20261107:
            fields.append(('first', 'full', 20261106))
    if stage == 'evaluate':
        fields.extend((('first', 'full', 20261106), ('second', 'full', 20261107)))
    return fields


def read_binding(regis, stage, seed, manifest_sha, path, expected):
    fields = binding_fields(stage, seed)
    if not fields:
        need(path is None and expected is None, 'selection has no binding')
        return {}
    need(path is not None and expected is not None, 'external binding required')
    path = plan_file(path)
    bind(path, expected)
    obj = read_json(path)
    required = {'schema_version', 'manifest_sha256', 'regis'}
    for label, _, _ in fields:
        required.update((label + '_dir', label + '_seal_sha256'))
    need(set(obj) == required and type(obj.get('schema_version')) is int and obj['schema_version'] == 1
         and type(obj.get('regis')) is int and obj['regis'] == regis and obj['manifest_sha256'] == manifest_sha,
         'binding schema')
    for label, previous_stage, previous_seed in fields:
        sealed_dir(obj[label + '_dir'], regis, previous_stage, previous_seed)
        digest(obj[label + '_seal_sha256'])
    bind(path, expected)
    return obj


def worker_argv(regis, stage, seed, attempt, manifest_path, manifest_sha, phase):
    target = CODE / ('select.py' if stage == 'select' else 'evaluate.py' if stage == 'evaluate' else 'full.py')
    values = dict(regis=regis, manifest=str(manifest_path), manifest_sha256=manifest_sha,
                  out_dir=str(ROOT / 'runs' / name_of(regis, stage, seed, attempt)))
    if stage in ('smoke', 'full'):
        values.update(stage=stage, seed=seed, selection_dir=phase['selection_dir'],
                      selection_seal_sha256=phase['selection_seal_sha256'])
    elif stage == 'evaluate':
        for label in ('selection', 'first', 'second'):
            for suffix in ('dir', 'seal_sha256'):
                key = label + '_' + suffix
                values[key] = phase[key]
    argv = [ENV, '-I', '-B', str(target)]
    for key, value in values.items():
        argv.extend(['--' + key.replace('_', '-'), str(value)])
    return argv


def verify_stage(common, ctx, out, stage, seed, expected, inputs, selection_sha=None, binding=None, require_job=False):
    filename = 'selection_seal.json' if stage == 'select' else 'evaluation_seal.json' if stage == 'evaluate' else 'prediction_seal.json'
    key = filename.replace('.json', '_sha256')
    seal_stage = 'feature_preprocess_registered_rng2' if stage == 'evaluate' else stage
    members = SELECT_FILES if stage == 'select' else EVAL_FILES if stage == 'evaluate' else None
    if stage == 'select' and require_job:
        sealpath = common.safe_path(out, filename)
        bind(sealpath, expected)
        seal = read_json(sealpath)
        need(type(seal.get('schema_version')) is int and seal['schema_version'] == 1
             and seal.get('status') == 'sealed' and seal.get('stage') == 'select'
             and type(seal.get('regis')) is int and seal['regis'] == ctx['regis']
             and seal.get('inputs') == inputs and isinstance(seal.get('files'), dict)
             and set(seal['files']) == SELECT_FILES, 'selection seal identity')
        digest(seal['files']['support_oof.npz'])
        common.rebind_seal(out, filename, expected, seal, skip=('support_oof.npz',))
    else:
        seal = common.verify_seal(out, filename, expected, stage=seal_stage, regis=ctx['regis'],
                                  inputs=inputs, member_names=members)
    summary = read_json(out / 'summary.json')
    need(summary.get('status') == 'completed' and summary.get('completed') is True
         and summary.get('engineering_passed') is True and summary.get('automatic_next_stage') is False
         and type(summary.get('regis')) is int and summary['regis'] == ctx['regis']
         and summary.get('stage') == seal_stage and summary.get(key) == expected, 'summary identity')
    if stage == 'select':
        need(seal.get('query_labels_read') is False and summary.get('query_labels_read') is False
             and summary.get('source_model_forward_executed') is False
             and type(summary.get('fit_count')) is int and summary['fit_count'] >= 0
             and type(summary.get('temperature_fit_count')) is int and summary['temperature_fit_count'] == 6
             and type(summary.get('source_model_update_count')) is int and summary['source_model_update_count'] == 0,
             'selection summary identity')
    elif stage in ('smoke', 'full'):
        plan, rows = common.load_plan(ctx)
        scenes = seal.get('scenes')
        records, files = seal.get('scene_predictions'), seal.get('files')
        count = 1 if stage == 'smoke' else 312
        planned = {row['scene']: row for row in rows}
        need(seal.get('query_labels_read') is False and seal.get('evaluation_performed') is False
             and seal.get('no_full_probability_saved') is True and seal.get('formal_eligible') is False
             and seal.get('seed') == seed
             and seal.get('selection_seal') == selection_sha and seal.get('branches') == list(common.BRANCHES)
             and isinstance(scenes, list) and len(scenes) == len(set(scenes)) == count
             and (scenes == [row['scene'] for row in rows] if stage == 'full' else scenes[0] in planned)
             and isinstance(records, list) and len(records) == count, 'prediction seal identity')
        expected_files = {'input_identity.json', 'runtime.json', 'cost.json'}
        for scene, row in zip(scenes, records):
            paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                         checks='checks_' + scene + '.json')
            need(isinstance(row, dict) and row.get('scene') == scene and row.get('points') == planned[scene]['points']
                 and row.get('paths') == paths and isinstance(row.get('sha256'), dict)
                 and set(row['sha256']) == set(paths)
                 and all(files.get(name) == row['sha256'][k] for k, name in paths.items()), 'prediction records')
            expected_files.update(paths.values())
        need(set(files) == expected_files and summary.get('seed') == seed and summary.get('scene_count') == count
             and summary.get('query_labels_read') is False and summary.get('evaluation_performed') is False
             and summary.get('source_model_forward_executed') is True
             and summary.get('physical_gpu') == GPU_BY_REGIS[ctx['regis']], 'prediction summary identity')
        for key0 in ('fit_count', 'temperature_fit_count', 'source_model_update_count'):
            need(type(summary.get(key0)) is int and summary[key0] == 0, 'prediction count: ' + key0)
    else:
        need(summary.get('query_labels_read') is True and summary.get('evaluation_performed') is True,
             'evaluation summary identity')
        for label, key0 in (('selection', 'selection_seal_sha256'), ('first', 'first_prediction_seal_sha256'),
                            ('second', 'second_prediction_seal_sha256')):
            need(seal.get(key0) == binding[label + '_seal_sha256'], 'evaluation seal pointer')
    if require_job:
        job = read_json(ROOT / 'jobs' / (out.name + '.json'))
        need(job.get('status') == 'completed' and type(job.get('returncode')) is int and job['returncode'] == 0
             and job.get('regis') == ctx['regis'] and job.get('stage') == stage and job.get('seed') == seed
             and job.get(key) == expected, 'previous job identity')
    common.rebind_seal(out, filename, expected, seal,
                       skip=('support_oof.npz',) if stage == 'select' and require_job else ())
    return seal


def specification(regis, stage, seed, attempt, manifest_path, manifest_sha, binding_path=None, binding_sha=None):
    name = name_of(regis, stage, seed, attempt)
    manifest = manifest_info(manifest_path, manifest_sha)
    phase = read_binding(regis, stage, seed, manifest_sha, binding_path, binding_sha)
    common = load_common(manifest['common_sha256'])
    args = SimpleNamespace(regis=regis, manifest=str(manifest_path), manifest_sha256=manifest_sha,
                           out_dir=str(ROOT / 'runs' / name))
    role = 'full' if stage in ('smoke', 'full') else stage
    ctx = common.load_context(args, role)
    selection_seal = None
    pred_inputs = None
    if phase:
        selection_seal = verify_stage(common, ctx, Path(phase['selection_dir']), 'select', None,
                                      phase['selection_seal_sha256'], common.base_inputs(ctx, 'select'),
                                      require_job=True)
        pred_inputs = common.prediction_inputs(ctx, phase['selection_seal_sha256'], selection_seal)
        for label, prev_stage, prev_seed in binding_fields(stage, seed):
            if label == 'selection':
                continue
            verify_stage(common, ctx, Path(phase[label + '_dir']), prev_stage, prev_seed,
                         phase[label + '_seal_sha256'], pred_inputs, phase['selection_seal_sha256'], require_job=True)
    if binding_path is not None:
        bind(binding_path, binding_sha)
    common.rebind_context(ctx)
    bind(manifest_path, manifest_sha)
    return dict(regis=regis, stage=stage, seed=seed, attempt=attempt,
                argv=worker_argv(regis, stage, seed, attempt, manifest_path, manifest_sha, phase),
                inputs=pred_inputs if role == 'full' else common.base_inputs(ctx, role), binding=phase,
                manifest_path=str(manifest_path), manifest_sha256=manifest_sha,
                binding_path=str(binding_path) if binding_path is not None else None, binding_sha256=binding_sha,
                device='cpu' if stage in ('select', 'evaluate') else 'gpu{}'.format(GPU_BY_REGIS[regis]),
                cpu_threads=4, wall_seconds=BUDGETS[stage][0], outer_wall_seconds=BUDGETS[stage][1],
                automatic_next_stage=False)


def completed_stage(spec):
    manifest = manifest_info(spec['manifest_path'], spec['manifest_sha256'])
    common = load_common(manifest['common_sha256'])
    out = ROOT / 'runs' / name_of(spec['regis'], spec['stage'], spec['seed'], spec['attempt'])
    args = SimpleNamespace(regis=spec['regis'], manifest=spec['manifest_path'],
                           manifest_sha256=spec['manifest_sha256'], out_dir=str(out))
    role = 'full' if spec['stage'] in ('smoke', 'full') else spec['stage']
    ctx = common.load_context(args, role)
    filename = 'selection_seal.json' if role == 'select' else 'evaluation_seal.json' if role == 'evaluate' else 'prediction_seal.json'
    key = filename.replace('.json', '_sha256')
    value = digest(read_json(out / 'summary.json').get(key))
    verify_stage(common, ctx, out, spec['stage'], spec['seed'], value, spec['inputs'],
                 spec['binding'].get('selection_seal_sha256'), spec['binding'])
    common.rebind_context(ctx)
    return key, value


class ShutdownRequested(Exception):
    pass


def run_owned(spec, info, state_path, helper):
    child = None
    try:
        child = subprocess.Popen(spec['argv'], env=child_environment(spec['stage'], spec['regis']),
                                 cwd=str(SELF.parent), start_new_session=True)
        info['child_pid'] = child.pid
        helper.save(state_path, info)
        try:
            rc = child.wait(timeout=spec['outer_wall_seconds'])
        except subprocess.TimeoutExpired:
            return 124, 'budget_exhausted'
        helper.stop_owned_child(child)
        child = None
        if rc:
            return rc, 'failed'
        actual = specification(spec['regis'], spec['stage'], spec['seed'], spec['attempt'],
                               spec['manifest_path'], spec['manifest_sha256'],
                               spec['binding_path'], spec['binding_sha256'])
        need(actual == spec, 'frozen inputs changed during stage')
        key, value = completed_stage(spec)
        info[key] = value
        return 0, 'completed'
    finally:
        if child is not None:
            helper.stop_owned_child(child)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regis', type=int, choices=(2, 3, 4, 5), required=True)
    parser.add_argument('--stage', choices=tuple(BUDGETS), required=True)
    parser.add_argument('--seed', type=int, choices=(20261106, 20261107))
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--binding')
    parser.add_argument('--binding-sha256')
    parser.add_argument('--worker-token', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    name = name_of(args.regis, args.stage, args.seed, args.attempt)
    import fcntl
    jobs = ROOT / 'jobs'
    for directory in (jobs, ROOT / 'runs', ROOT / 'logs'):
        directory.mkdir(parents=True, exist_ok=True)
    state, launch, submitted = [jobs / (name + suffix) for suffix in ('.json', '.launch.json', '.submitted.json')]
    log = ROOT / 'logs' / (name + '.log')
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
            actual = specification(args.regis, args.stage, args.seed, args.attempt, args.manifest,
                                   args.manifest_sha256, args.binding, args.binding_sha256)
            need(actual == spec, 'frozen launch identity changed')
            if args.stage in ('smoke', 'full'):
                with gpu_lock(args.regis).open('a') as lock:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    rc, status = run_owned(spec, info, state, helper)
            else:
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
            spec = specification(args.regis, args.stage, args.seed, args.attempt, args.manifest,
                                 args.manifest_sha256, args.binding, args.binding_sha256)
        except Exception as error:
            write_fresh(state, dict(status='failed', regis=args.regis, stage=args.stage, seed=args.seed,
                                   attempt=args.attempt, returncode=1, finished_unix=time.time(),
                                   error=type(error).__name__ + ': ' + str(error)))
            raise
        token = secrets.token_hex(32)
        write_fresh(launch, dict(spec=spec, token=token))
        command = [ENV, '-I', '-B', str(SELF), '--regis', str(args.regis), '--stage', args.stage,
                   '--attempt', str(args.attempt), '--manifest', args.manifest, '--manifest-sha256',
                   args.manifest_sha256, '--worker-token', token]
        if args.seed is not None:
            command.extend(['--seed', str(args.seed)])
        if args.binding is not None:
            command.extend(['--binding', args.binding, '--binding-sha256', args.binding_sha256])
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
