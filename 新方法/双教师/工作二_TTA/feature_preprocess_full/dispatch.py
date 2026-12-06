#!/usr/bin/env python3
"""Dispatch a single externally bound fixed-feature validation stage."""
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
ROOT = BASE / 'work2_feature_preprocess_full_20261108'
SELF = ROOT / 'code_dispatch_v1/dispatch.py'
SUPERVISOR = ROOT / 'supervision_v1/supervise.py'
WORKER = ROOT / 'code_v1/run.py'
EVALUATOR = ROOT / 'code_evaluate_v1/evaluate.py'
PROTOCOL = ROOT / 'protocol_v1.md'
PLAN = ROOT / 'plans_v1/scene_plan.json'
CORE = BASE / 'work2_feature_preprocess_20261108/code_v1/operators.py'
ADAPTER = BASE / 'work2_feature_preprocess_20261108/code_v1/run.py'
SELECTION = BASE / 'work2_feature_preprocess_20261108/runs/select_attempt1'
FULL_REFERENCE = BASE / 'work2_score_full_20261108/code_v1/run.py'
CACHE = BASE / 'work2_frozen_cache_20261108/code_v1/run.py'
RUNTIME = BASE / 'work2_regis345_validation_20261108/gpu1_runtime_v1/cache_runtime.py'
REFERENCE_EVALUATOR = BASE / 'work2_norm_entropy_20261107/code_evaluate_v1/evaluate.py'
EXTRACTOR = BASE / 'work2_joint_20261106/code/feature_io.py'
CONFIG = BASE / 'work2/cfg_regis1.py'
CHECKPOINT = Path('/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth')
HELPER = BASE / 'work2_native_semantics_20261107/code/dispatch_smoke.py'
GPU_LOCK = BASE / 'work2_joint_20261106/runs/gpu1.lock'
ENV = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
FIXED = dict(
    protocol='39f19d777e1dd8da2797193c56196e26e1683cacf1216510e87f41d110330be2',
    plan='ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23',
    core='19c9cbe3a2b6140ecbbf2de1d03009cc2dbab8a9218ea7c3ed86f278c7456b39',
    adapter_worker='38761951d0d88af698c7a83178b9a51d4526611f5a7239677b1cd2c052e042ea',
    selection_seal='9c0de884c63a433cba0a17ccee0bedb8fbdc6e69c1d178153f38f802fd35dcfa',
    selection_json='8ef9141f5c85adb4ada9e7cd6628f8f2e3af42108761ed758819733050d7af27',
    models='dbd132c56b22894031089ca4a49857e07acea952ddac83a0b063072319c10ee9',
    full_reference='dc5a446d9a3485c8dba7fa1db3c7402aacd26ddf87b0a01391411a133b481ae9',
    cache_worker='6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
    runtime_worker='72eb42a258fea277c58a41d2e72cc412672353e0e0e1828161e254aa6b4425d7',
    extractor='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
    config='4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2',
    checkpoint='9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65',
    reference_evaluator='9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db',
    helper='9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff')
BUDGETS = {'smoke': (600, 630), 'full': (10800, 10830), 'evaluate': (600, 630)}
BRANCHES = ['source', 'zero_update', 'original_linear', 'l2_linear', 'cl2_linear', 'support_selected']
EVAL_STAGE = 'feature_preprocess_full_inference_rng2'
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
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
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


def plan_file(value):
    path = Path(value)
    need(path.is_absolute() and path.parent == ROOT / 'plans_v1' and path.suffix == '.json'
         and path.is_file() and not path.is_symlink() and path.resolve().parent == (ROOT / 'plans_v1').resolve(),
         'absolute plans_v1 JSON required')
    return path


def name_of(stage, seed, attempt):
    return '{}_seed{}_attempt{}'.format(stage, seed, attempt)


def sealed_dir(value, stage, seed):
    need(isinstance(value, str), 'run directory required')
    path = Path(value)
    need(path.is_absolute() and path.is_dir() and not path.is_symlink()
         and path.parent == ROOT / 'runs' and path.resolve().parent == (ROOT / 'runs').resolve()
         and re.fullmatch(re.escape(stage + '_seed' + str(seed) + '_attempt') + r'[1-9][0-9]*', path.name),
         'invalid bound run directory')
    return path


def verify_files(directory, files, expected):
    need(isinstance(files, dict) and set(files) == expected, 'sealed member inventory mismatch')
    for name, value in files.items():
        need(Path(name).name == name, 'invalid member path')
        bind(directory / name, value)


def selection_inputs():
    sealpath = SELECTION / 'selection_seal.json'
    bind(sealpath, FIXED['selection_seal'])
    seal = read_json(sealpath)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('stage') == 'select' and seal.get('query_labels_read') is False, 'selection identity')
    files, inputs = seal.get('files'), seal.get('inputs')
    need(isinstance(inputs, dict) and inputs, 'selection input identity')
    need(isinstance(files, dict) and set(files) == SELECT_FILES
         and files.get('selection.json') == FIXED['selection_json']
         and files.get('models.npz') == FIXED['models'], 'selection inventory identity')
    for name in SELECT_FILES - {'support_oof.npz'}:
        bind(SELECTION / name, files[name])
    digest(files['support_oof.npz'])
    bind(sealpath, FIXED['selection_seal'])
    return files, inputs


def expected_inputs(manifest, selection):
    return dict(plan=FIXED['plan'], protocol=FIXED['protocol'], worker=manifest['worker_sha256'],
                extractor=FIXED['extractor'], config=FIXED['config'], checkpoint=FIXED['checkpoint'],
                full_reference=FIXED['full_reference'], cache_worker=FIXED['cache_worker'],
                runtime_worker=FIXED['runtime_worker'], adapter_worker=FIXED['adapter_worker'],
                core=FIXED['core'], selection_seal=FIXED['selection_seal'],
                selection_files=selection[0], selection_inputs=selection[1])


def counts(obj, forward=False):
    for key in ('fit_count', 'temperature_fit_count'):
        need(type(obj.get(key)) is int and obj[key] == 0, 'nonzero or missing ' + key)
    if forward:
        need(obj.get('source_model_forward_executed') is True, 'actual source forward required')


def prediction(path, stage, seed, expected, inputs, require_job):
    seal_path = path / 'prediction_seal.json'
    bind(seal_path, expected)
    seal = read_json(seal_path)
    summary = read_json(path / 'summary.json')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('stage') == stage and seal.get('seed') == seed and seal.get('inputs') == inputs
         and seal.get('query_labels_read') is False and seal.get('evaluation_performed') is False
         and seal.get('formal_eligible') is False and seal.get('no_full_probability_saved') is True
         and seal.get('selection_seal') == FIXED['selection_seal'] and seal.get('branches') == BRANCHES,
         'prediction seal identity')
    scenes = seal.get('scenes')
    rows = seal.get('scene_predictions')
    count = 1 if stage == 'smoke' else 312
    need(isinstance(scenes, list) and len(scenes) == count and len(set(scenes)) == count
         and all(isinstance(s, str) and re.fullmatch(r'scene[0-9]{4}_[0-9]{2}', s) for s in scenes)
         and (stage != 'smoke' or scenes == ['scene0081_00'])
         and isinstance(rows, list) and len(rows) == count, 'prediction scene inventory')
    plan_scenes = [row['scene'] for row in read_json(PLAN)['scenes']]
    need(scenes == (['scene0081_00'] if stage == 'smoke' else plan_scenes), 'plan scenes mismatch')
    expected_files = {'input_identity.json', 'runtime.json', 'cost.json'}
    for scene, row in zip(scenes, rows):
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     checks='checks_' + scene + '.json')
        need(isinstance(row, dict) and row.get('scene') == scene and type(row.get('points')) is int
             and row['points'] > 0 and row.get('paths') == paths and isinstance(row.get('sha256'), dict)
             and set(row['sha256']) == set(paths)
             and all(seal.get('files', {}).get(v) == row['sha256'][k] for k, v in paths.items()),
             'prediction row binding')
        expected_files.update(paths.values())
    verify_files(path, seal.get('files'), expected_files)
    for scene in scenes:
        checks = read_json(path / ('checks_' + scene + '.json'))
        adapter = checks.get('adapter_checks')
        need(checks.get('source_model_forward_executed') is True and checks.get('query_labels_read') is False
             and isinstance(adapter, dict) and adapter.get('source_model_forward_executed') is False,
             'source extraction or adapter forward identity')
    identity = read_json(path / 'input_identity.json')
    need(identity.get('inputs') == inputs and identity.get('inference_seed') == seed
         and identity.get('query_labels_read') is False and identity.get('physical_gpu') == 1, 'prediction identity')
    cost = read_json(path / 'cost.json')
    counts(summary, True)
    counts(cost, True)
    need(summary.get('status') == 'completed' and summary.get('completed') is True
         and summary.get('engineering_passed') is True and summary.get('stage') == stage
         and summary.get('seed') == seed and summary.get('query_labels_read') is False
         and summary.get('prediction_seal_sha256') == expected, 'prediction summary identity')
    if require_job:
        job = read_json(ROOT / 'jobs' / (path.name + '.json'))
        need(job.get('status') == 'completed' and job.get('returncode') == 0
             and job.get('prediction_seal_sha256') == expected, 'prediction job identity')
    bind(seal_path, expected)
    return seal


def specification(stage, seed, attempt, manifest_path, manifest_sha, binding_path=None, binding_sha=None):
    need(stage in BUDGETS and seed in (20261106, 20261107) and type(attempt) is int and attempt > 0,
         'invalid stage, seed or attempt')
    need(stage != 'smoke' or seed == 20261106, 'smoke seed must be 20261106')
    need((binding_path is None and binding_sha is None) if stage == 'smoke'
         else (binding_path is not None and binding_sha is not None), 'invalid binding usage')
    manifest_path = plan_file(manifest_path)
    need(manifest_path.name == 'code_manifest_v1.json', 'fixed manifest path required')
    bind(manifest_path, manifest_sha)
    manifest = read_json(manifest_path)
    need(manifest.get('schema_version') == 1 and manifest.get('protocol_sha256') == FIXED['protocol']
         and manifest.get('plan_sha256') == FIXED['plan'] and manifest.get('core_sha256') == FIXED['core'],
         'manifest fixed identity')
    for path, value in ((SELF, manifest.get('dispatcher_sha256')), (SUPERVISOR, manifest.get('supervisor_sha256')),
                        (WORKER, manifest.get('worker_sha256')), (EVALUATOR, manifest.get('evaluator_sha256')),
                        (CORE, FIXED['core']), (ADAPTER, FIXED['adapter_worker']), (PLAN, FIXED['plan']),
                        (PROTOCOL, FIXED['protocol']), (FULL_REFERENCE, FIXED['full_reference']),
                        (CACHE, FIXED['cache_worker']), (RUNTIME, FIXED['runtime_worker']),
                        (EXTRACTOR, FIXED['extractor']), (CONFIG, FIXED['config']),
                        (CHECKPOINT, FIXED['checkpoint']), (REFERENCE_EVALUATOR, FIXED['reference_evaluator'])):
        bind(path, value)
    selection = selection_inputs()
    inputs = expected_inputs(manifest, selection)
    phase = {}
    if stage != 'smoke':
        binding_path = plan_file(binding_path)
        bind(binding_path, binding_sha)
        phase = read_json(binding_path)
        required = {'schema_version', 'manifest_sha256'}
        if stage == 'full':
            required |= {'smoke_dir', 'smoke_seal_sha256'}
            if seed == 20261107:
                required |= {'first_dir', 'first_seal_sha256'}
        else:
            required |= {'first_dir', 'first_seal_sha256', 'second_dir', 'second_seal_sha256'}
        need(set(phase) == required and phase.get('schema_version') == 1
             and phase.get('manifest_sha256') == manifest_sha, 'binding schema or manifest mismatch')
        if stage == 'full':
            smoke = sealed_dir(phase['smoke_dir'], 'smoke', 20261106)
            prediction(smoke, 'smoke', 20261106, phase['smoke_seal_sha256'], inputs, True)
        if stage == 'evaluate' or seed == 20261107:
            first = sealed_dir(phase['first_dir'], 'full', 20261106)
            prediction(first, 'full', 20261106, phase['first_seal_sha256'], inputs, True)
        if stage == 'evaluate':
            second = sealed_dir(phase['second_dir'], 'full', 20261107)
            prediction(second, 'full', 20261107, phase['second_seal_sha256'], inputs, True)
        bind(binding_path, binding_sha)
    output = ROOT / 'runs' / name_of(stage, seed, attempt)
    if stage == 'evaluate':
        target = EVALUATOR
        values = dict(first_dir=phase['first_dir'], first_seal_sha256=phase['first_seal_sha256'],
                      second_dir=phase['second_dir'], second_seal_sha256=phase['second_seal_sha256'],
                      selection_dir=str(SELECTION), plan=str(PLAN), protocol=str(PROTOCOL),
                      prediction_worker=str(WORKER), prediction_worker_sha256=manifest['worker_sha256'],
                      reference_evaluator=str(REFERENCE_EVALUATOR), worker_sha256=manifest['evaluator_sha256'],
                      out_dir=str(output))
    else:
        target = WORKER
        values = dict(stage=stage, seed=seed, plan=str(PLAN), protocol=str(PROTOCOL),
                      worker_sha256=manifest['worker_sha256'], extractor=str(EXTRACTOR), config=str(CONFIG),
                      checkpoint=str(CHECKPOINT), full_reference=str(FULL_REFERENCE), cache_worker=str(CACHE),
                      runtime_worker=str(RUNTIME), adapter_worker=str(ADAPTER), core=str(CORE),
                      selection_dir=str(SELECTION), out_dir=str(output))
    argv = [ENV, '-I', '-B', str(target)]
    for key, value in values.items():
        argv.extend(['--' + key.replace('_', '-'), str(value)])
    bind(manifest_path, manifest_sha)
    return dict(stage=stage, seed=seed, attempt=attempt, argv=argv, inputs=inputs, binding=phase,
                manifest_path=str(manifest_path), manifest_sha256=manifest_sha,
                binding_path=str(binding_path) if binding_path else None, binding_sha256=binding_sha,
                evaluator_sha256=manifest['evaluator_sha256'],
                device='cpu' if stage == 'evaluate' else 'gpu1', cpu_threads=4,
                wall_seconds=BUDGETS[stage][0], outer_wall_seconds=BUDGETS[stage][1], automatic_next_stage=False)


def completed_stage(spec):
    stage, seed = spec['stage'], spec['seed']
    out = ROOT / 'runs' / name_of(stage, seed, spec['attempt'])
    filename = 'evaluation_seal.json' if stage == 'evaluate' else 'prediction_seal.json'
    key = filename.replace('.json', '_sha256')
    summary = read_json(out / 'summary.json')
    value = digest(summary.get(key))
    if stage != 'evaluate':
        prediction(out, stage, seed, value, spec['inputs'], False)
        return key, value
    bind(out / filename, value)
    seal = read_json(out / filename)
    need(summary.get('status') == 'completed' and summary.get('completed') is True
         and summary.get('engineering_passed') is True and summary.get('stage') == EVAL_STAGE
         and summary.get('evaluation_performed') is True and summary.get('query_labels_read') is True
         and seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('stage') == EVAL_STAGE, 'evaluation terminal identity')
    verify_files(out, seal.get('files'), EVAL_FILES)
    cost = read_json(out / 'cost.json')
    counts(cost)
    need(type(cost.get('model_forward_count')) is int and cost['model_forward_count'] == 0,
         'evaluation model forward count')
    phase = spec['binding']
    first = prediction(Path(phase['first_dir']), 'full', 20261106, phase['first_seal_sha256'], spec['inputs'], True)
    second = prediction(Path(phase['second_dir']), 'full', 20261107, phase['second_seal_sha256'], spec['inputs'], True)
    need(first['inputs'] == second['inputs'], 'prediction inputs mismatch')
    identity = read_json(out / 'input_identity.json')
    required = dict(protocol_sha256=FIXED['protocol'], plan_sha256=FIXED['plan'],
                    selection_seal_sha256=FIXED['selection_seal'],
                    first_prediction_seal_sha256=phase['first_seal_sha256'],
                    second_prediction_seal_sha256=phase['second_seal_sha256'],
                    prediction_worker_sha256=spec['inputs']['worker'], evaluator_sha256=spec['evaluator_sha256'],
                    reference_evaluator_sha256=FIXED['reference_evaluator'], prediction_inputs=spec['inputs'])
    need(all(identity.get(k) == v for k, v in required.items()), 'evaluation input identity')
    need(all(seal.get(k) == required[k] for k in ('selection_seal_sha256', 'first_prediction_seal_sha256',
                                                  'second_prediction_seal_sha256')), 'evaluation seal pointers')
    bind(out / filename, value)
    return key, value


def helper_module():
    bind(HELPER, FIXED['helper'])
    spec = importlib.util.spec_from_file_location('_full_cleanup', str(HELPER))
    need(spec is not None and spec.loader is not None, 'cleanup helper import')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bind(HELPER, FIXED['helper'])
    return module


class ShutdownRequested(Exception):
    pass


def run_owned(spec, info, state_path, helper):
    env = os.environ.copy()
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='' if spec['stage'] == 'evaluate' else '1',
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
            actual = specification(spec['stage'], spec['seed'], spec['attempt'], spec['manifest_path'],
                                   spec['manifest_sha256'], spec['binding_path'], spec['binding_sha256'])
            need(actual == spec, 'frozen inputs changed during stage')
            key, value = completed_stage(spec)
            info[key] = value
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=tuple(BUDGETS))
    parser.add_argument('--seed', type=int, choices=(20261106, 20261107))
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--binding')
    parser.add_argument('--binding-sha256')
    parser.add_argument('--worker-token', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.seed is None:
        if args.stage != 'evaluate':
            parser.error('--seed is required for predictions')
        args.seed = 20261106
    need(args.attempt > 0, 'positive attempt required')
    import fcntl
    jobs = ROOT / 'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    (ROOT / 'runs').mkdir(parents=True, exist_ok=True)
    (ROOT / 'logs').mkdir(parents=True, exist_ok=True)
    name = name_of(args.stage, args.seed, args.attempt)
    state, launch, submitted = [jobs / (name + suffix) for suffix in ('.json', '.launch.json', '.submitted.json')]
    log = ROOT / 'logs' / (name + '.log')
    if args.worker_token is not None:
        payload = read_json(launch)
        need(secrets.compare_digest(str(payload.get('token', '')), args.worker_token), 'invalid worker token')
        spec = payload['spec']
        info = dict(status='running', stage=args.stage, seed=args.seed, attempt=args.attempt, pid=os.getpid(),
                    started_unix=time.time(), device=spec['device'], cpu_threads=4, log=str(log))
        write_fresh(state, info)
        started = time.monotonic()
        def interrupted(signum, _frame):
            raise ShutdownRequested('signal {}'.format(signum))
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, interrupted)
        try:
            helper = helper_module()
            actual = specification(args.stage, args.seed, args.attempt, args.manifest, args.manifest_sha256,
                                   args.binding, args.binding_sha256)
            need(actual == spec, 'frozen launch identity changed')
            if args.stage != 'evaluate':
                with GPU_LOCK.open('a') as lock:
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
            spec = specification(args.stage, args.seed, args.attempt, args.manifest, args.manifest_sha256,
                                 args.binding, args.binding_sha256)
        except Exception as error:
            write_fresh(state, dict(status='failed', stage=args.stage, seed=args.seed, attempt=args.attempt,
                                    returncode=1, finished_unix=time.time(), error=type(error).__name__ + ': ' + str(error)))
            raise
        token = secrets.token_hex(32)
        write_fresh(launch, dict(spec=spec, token=token))
        command = [ENV, '-I', '-B', str(SELF), '--stage', args.stage, '--seed', str(args.seed),
                   '--attempt', str(args.attempt), '--manifest', args.manifest, '--manifest-sha256', args.manifest_sha256,
                   '--worker-token', token]
        if args.binding is not None:
            command.extend(['--binding', args.binding, '--binding-sha256', args.binding_sha256])
        try:
            with log.open('xb') as stream:
                child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                         cwd=str(SELF.parent), start_new_session=True)
            result = dict(pid=child.pid, stage=args.stage, seed=args.seed, attempt=args.attempt,
                          submitted_unix=time.time(), log=str(log), launch=str(launch))
            write_fresh(submitted, result)
        except Exception as error:
            if not state.exists():
                write_fresh(state, dict(status='failed', stage=args.stage, seed=args.seed, attempt=args.attempt,
                                        returncode=1, finished_unix=time.time(), error=type(error).__name__ + ': ' + str(error)))
            raise
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
