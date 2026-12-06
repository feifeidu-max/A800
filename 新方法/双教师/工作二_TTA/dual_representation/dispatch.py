#!/usr/bin/env python3
"""Manually dispatch one externally bound dual-representation stage."""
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
ROOT = BASE / 'work2_dual_representation_20261108'
SELF = ROOT / 'code_dispatch_v1/dispatch.py'
SUPERVISOR = ROOT / 'supervision_v1/supervise.py'
WORKER = ROOT / 'code_v1/run.py'
CORE = ROOT / 'code_v1/operators.py'
EVALUATOR = ROOT / 'code_evaluate_v1/evaluate.py'
PROTOCOL = ROOT / 'protocol_v1.md'
CACHE_WORKER = BASE / 'work2_frozen_cache_20261108/code_v1/run.py'
REFERENCE_EVALUATOR = BASE / 'work2_norm_entropy_20261107/code_evaluate_v1/evaluate.py'
HELPER = BASE / 'work2_native_semantics_20261107/code/dispatch_smoke.py'
GPU_LOCK = BASE / 'work2_joint_20261106/runs/gpu7.lock'
OLD_SELECTION = BASE / 'work2_score_calibration_20261108/runs/select_attempt1'
ENV = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
FIXED = dict(protocol='37b10b669b9881b621f331f6f866c7f6183e8e99c49bd8738edd3c9843b25ae6',
             core='dafe5145874ba9a5eddcb1ee330e5b0d087eecdc68bb2bae32919e31bf5a7f00',
             helper='9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff',
             cache_worker='6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
             reference_evaluator='9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db',
             old_selection='0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da')
CACHES = {
    'dev12': (BASE / 'work2_practical_adaptation_20261107/runs/cache_attempt1',
              '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'),
    'dev24': (BASE / 'work2_sparse_confirmation_20261107/runs/cache_attempt1',
              'd11e1005fdc1243b9a9bfaba1f5a0c0e626786601b1de6f7089c86efcb946683'),
}
BUDGETS = {'select': (120, 150), 'smoke': (120, 150), 'dev12': (600, 630),
           'dev24': (1200, 1230), 'evaluate12': (300, 330), 'evaluate24': (300, 330)}
GPU_STAGES = ('smoke', 'dev12', 'dev24')


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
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
    need(sha(path) == digest(expected), 'SHA mismatch: ' + str(path))


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            need(key not in result, 'duplicate JSON key: ' + key)
            result[key] = value
        return result
    with Path(path).open(encoding='utf-8') as stream:
        data = json.load(stream, object_pairs_hook=unique,
                         parse_constant=lambda value: (_ for _ in ()).throw(ValueError('invalid JSON number')))
    need(isinstance(data, dict), 'JSON object required: ' + str(path))
    return data


def helper_module():
    bind(HELPER, FIXED['helper'])
    spec = importlib.util.spec_from_file_location('_dual_rep_cleanup', str(HELPER))
    need(spec is not None and spec.loader is not None, 'cleanup helper import failed')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bind(HELPER, FIXED['helper'])
    return module


def name_of(stage, attempt):
    return '{}_attempt{}'.format(stage, attempt)


def plan_file(value):
    path = Path(value)
    need(path.is_absolute() and not path.is_symlink() and path.parent == ROOT / 'plans_v1'
         and path.is_file() and path.suffix == '.json', 'absolute non-symlink plans_v1 JSON required')
    return path


def sealed_dir(value, stage):
    need(isinstance(value, str), 'sealed directory required')
    path = Path(value)
    need(path.is_absolute() and not path.is_symlink() and path.is_dir()
         and path.resolve().parent == (ROOT / 'runs').resolve()
         and re.fullmatch(re.escape(stage) + r'_attempt[1-9][0-9]*', path.name),
         'unexpected sealed run directory')
    return path


def check_stage(path, stage, filename, expected, inputs):
    seal_path, summary_path = path / filename, path / 'summary.json'
    need(not seal_path.is_symlink() and not summary_path.is_symlink(), 'metadata must not be a symlink')
    bind(seal_path, expected)
    seal, summary = read_json(seal_path), read_json(summary_path)
    actual = seal.get('inputs')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == stage
         and seal.get('query_labels_read') is False and isinstance(actual, dict)
         and all(actual.get(key) == value for key, value in inputs.items()), 'preceding seal identity')
    if stage != 'select':
        need(seal.get('selection_seal') == inputs['selection_seal']
             and seal.get('no_full_probability_saved') is True
             and seal.get('evaluation_performed') is False, 'prediction seal identity')
    key = filename.replace('.json', '_sha256')
    need(summary.get('status') == 'completed' and summary.get('completed') is True
         and summary.get('engineering_passed') is True and summary.get('stage') == stage
         and summary.get('query_labels_read') is False and summary.get(key) == expected,
         'preceding summary identity')
    job = read_json(ROOT / 'jobs' / (path.name + '.json'))
    need(job.get('status') == 'completed' and job.get('returncode') == 0
         and job.get(key) == expected, 'preceding job not completed or seal differs')
    bind(seal_path, expected)


def specification(stage, attempt, manifest_path, manifest_sha, binding_path=None, binding_sha=None):
    need(stage in BUDGETS and type(attempt) is int and attempt > 0, 'invalid stage or attempt')
    need((binding_path is None and binding_sha is None) if stage == 'select'
         else (binding_path is not None and binding_sha is not None), 'invalid binding usage')
    manifest_path = plan_file(manifest_path)
    bind(manifest_path, manifest_sha)
    manifest = read_json(manifest_path)
    bind(manifest_path, manifest_sha)
    need(manifest.get('schema_version') == 1, 'manifest schema')
    need(manifest.get('protocol_sha256') == FIXED['protocol'] and manifest.get('core_sha256') == FIXED['core'],
         'fixed protocol or core identity')
    worker_sha = digest(manifest.get('worker_sha256'))
    evaluator_sha = digest(manifest.get('evaluator_sha256'))
    for path, expected in ((SELF, manifest.get('dispatcher_sha256')), (SUPERVISOR, manifest.get('supervisor_sha256')),
                           (WORKER, worker_sha), (EVALUATOR, evaluator_sha), (CORE, FIXED['core']),
                           (PROTOCOL, FIXED['protocol']), (CACHE_WORKER, FIXED['cache_worker']),
                           (REFERENCE_EVALUATOR, FIXED['reference_evaluator']),
                           (OLD_SELECTION / 'selection_seal.json', FIXED['old_selection'])):
        bind(path, expected)
    inputs = dict(core=FIXED['core'], protocol=FIXED['protocol'], worker=worker_sha,
                  cache_worker=FIXED['cache_worker'], old_selection_seal=FIXED['old_selection'])
    selection = selection_sha = None
    if stage != 'select':
        binding_path = plan_file(binding_path)
        bind(binding_path, binding_sha)
        phase = read_json(binding_path)
        bind(binding_path, binding_sha)
        need(phase.get('schema_version') == 1 and phase.get('manifest_sha256') == manifest_sha,
             'phase binding manifest identity')
        selection = sealed_dir(phase.get('selection_dir'), 'select')
        selection_sha = digest(phase.get('selection_seal_sha256'))
        check_stage(selection, 'select', 'selection_seal.json', selection_sha, inputs)
    out = ROOT / 'runs' / name_of(stage, attempt)
    values = dict(stage=stage, core=str(CORE), core_sha256=FIXED['core'], protocol=str(PROTOCOL),
                  protocol_sha256=FIXED['protocol'], worker_sha256=worker_sha,
                  old_selection_dir=str(OLD_SELECTION), old_selection_seal_sha256=FIXED['old_selection'],
                  cache_worker=str(CACHE_WORKER), out_dir=str(out))
    target = WORKER
    if stage in GPU_STAGES:
        cache, cache_sha = CACHES['dev12' if stage == 'smoke' else stage]
        bind(cache / 'cache_seal.json', cache_sha)
        values.update(selection_dir=str(selection), selection_seal_sha256=selection_sha,
                      cache_root=str(cache), cache_seal_sha256=cache_sha)
    elif stage.startswith('evaluate'):
        prediction_stage = 'dev' + stage[-2:]
        prediction = sealed_dir(phase.get('prediction_dir'), prediction_stage)
        prediction_sha = digest(phase.get('prediction_seal_sha256'))
        cache_sha = CACHES[prediction_stage][1]
        check_stage(prediction, prediction_stage, 'prediction_seal.json', prediction_sha,
                    dict(inputs, selection_seal=selection_sha, cache_seal=cache_sha))
        target = EVALUATOR
        values = dict(stage=prediction_stage, prediction_dir=str(prediction), prediction_seal_sha256=prediction_sha,
                      selection_dir=str(selection), selection_seal_sha256=selection_sha,
                      prediction_worker=str(WORKER), prediction_worker_sha256=worker_sha,
                      protocol=str(PROTOCOL), protocol_sha256=FIXED['protocol'],
                      reference_evaluator=str(REFERENCE_EVALUATOR), worker_sha256=evaluator_sha, out_dir=str(out))
    argv = [ENV, '-I', '-B', str(target)]
    for key, value in values.items():
        argv.extend(['--' + key.replace('_', '-'), str(value)])
    bind(manifest_path, manifest_sha)
    if binding_path is not None:
        bind(binding_path, binding_sha)
    inner, outer = BUDGETS[stage]
    return dict(stage=stage, attempt=attempt, argv=argv, manifest_path=str(manifest_path),
                manifest_sha256=manifest_sha, binding_path=str(binding_path) if binding_path else None,
                binding_sha256=binding_sha, worker_sha256=evaluator_sha if stage.startswith('evaluate') else worker_sha,
                device='gpu7' if stage in GPU_STAGES else 'cpu', cpu_threads=4,
                wall_seconds=inner, outer_wall_seconds=outer, automatic_next_stage=False)


def completed_stage(spec):
    stage = spec['stage']
    output = ROOT / 'runs' / name_of(stage, spec['attempt'])
    filename = ('evaluation_seal.json' if stage.startswith('evaluate') else
                'selection_seal.json' if stage == 'select' else 'prediction_seal.json')
    summary_path, seal_path = output / 'summary.json', output / filename
    need(not summary_path.is_symlink() and not seal_path.is_symlink(), 'terminal metadata symlink')
    summary = read_json(summary_path)
    key = filename.replace('.json', '_sha256')
    expected = digest(summary.get(key))
    bind(seal_path, expected)
    seal = read_json(seal_path)
    expected_stage = 'dual_representation_dev' + stage[-2:] if stage.startswith('evaluate') else stage
    need(summary.get('status') == 'completed' and summary.get('completed') is True
         and summary.get('engineering_passed') is True and summary.get('stage') == expected_stage
         and seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('stage') == expected_stage, 'terminal seal identity')
    if stage.startswith('evaluate'):
        values = {spec['argv'][i][2:].replace('-', '_'): spec['argv'][i + 1]
                  for i in range(4, len(spec['argv']), 2)}
        identity_path = output / 'input_identity.json'
        files = seal.get('files')
        need(isinstance(files, dict) and not identity_path.is_symlink(), 'evaluation identity inventory')
        identity_sha = digest(files.get('input_identity.json'))
        bind(identity_path, identity_sha)
        actual = read_json(identity_path)
        prediction_seal_path = Path(values['prediction_dir']) / 'prediction_seal.json'
        bind(prediction_seal_path, values['prediction_seal_sha256'])
        prediction_inputs = read_json(prediction_seal_path).get('inputs')
        need(isinstance(prediction_inputs, dict) and actual.get('prediction_inputs') == prediction_inputs,
             'evaluation prediction inputs identity')
        need(seal.get('prediction_seal_sha256') == values['prediction_seal_sha256']
             and seal.get('selection_seal_sha256') == values['selection_seal_sha256']
             and summary.get('evaluation_performed') is True and summary.get('query_labels_read') is True
             and all(actual.get(k) == v for k, v in dict(
                 prediction_seal_sha256=values['prediction_seal_sha256'],
                 selection_seal_sha256=values['selection_seal_sha256'], protocol_sha256=FIXED['protocol'],
                 prediction_worker_sha256=values['prediction_worker_sha256'], evaluator_sha256=spec['worker_sha256'],
                 reference_evaluator_sha256=FIXED['reference_evaluator'],
                 cache_seal_sha256=CACHES['dev' + stage[-2:]][1]).items()), 'evaluation inputs identity')
        bind(identity_path, identity_sha)
        bind(prediction_seal_path, values['prediction_seal_sha256'])
    else:
        need(summary.get('query_labels_read') is False and seal.get('query_labels_read') is False,
             'selection or prediction used query labels')
    bind(seal_path, expected)
    return key, expected


class ShutdownRequested(Exception):
    pass


def run_owned(spec, info, state_path, helper):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='7' if spec['stage'] in GPU_STAGES else '', OMP_NUM_THREADS='4',
               MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    child = None
    try:
        child = subprocess.Popen(spec['argv'], env=env, cwd=str(SELF.parent), start_new_session=True)
        info['child_pid'] = child.pid
        helper.save(state_path, info)
        try:
            rc = child.wait(timeout=spec['outer_wall_seconds'])
            if rc:
                return rc, 'failed'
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
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--binding')
    parser.add_argument('--binding-sha256')
    parser.add_argument('--worker-token', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    need(args.attempt > 0, 'positive attempt required')
    import fcntl
    jobs = ROOT / 'jobs'
    name = name_of(args.stage, args.attempt)
    state, launch, log, submitted = [jobs / (name + suffix) for suffix in
                                    ('.json', '.launch.json', '.log', '.submitted.json')]
    if args.worker_token is not None:
        payload = read_json(launch)
        need(secrets.compare_digest(str(payload.get('token', '')), args.worker_token), 'invalid worker token')
        spec = payload['spec']
        info = dict(status='running', stage=args.stage, attempt=args.attempt, pid=os.getpid(),
                    started_unix=time.time(), device=spec['device'], cpu_threads=4, log=str(log))
        write_fresh(state, info)
        started = time.monotonic()
        def interrupted(signum, _frame):
            raise ShutdownRequested('signal {}'.format(signum))
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, interrupted)
        try:
            helper = helper_module()
            actual = specification(args.stage, args.attempt, args.manifest, args.manifest_sha256,
                                   args.binding, args.binding_sha256)
            need(actual == spec, 'frozen launch identity changed')
            if args.stage in GPU_STAGES:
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
            spec = specification(args.stage, args.attempt, args.manifest, args.manifest_sha256,
                                 args.binding, args.binding_sha256)
        except Exception as error:
            write_fresh(state, dict(status='failed', stage=args.stage, attempt=args.attempt, returncode=1,
                                    finished_unix=time.time(), error=type(error).__name__ + ': ' + str(error)))
            raise
        token = secrets.token_hex(32)
        write_fresh(launch, dict(spec=spec, token=token))
        command = [ENV, '-I', '-B', str(SELF), '--stage', args.stage, '--attempt', str(args.attempt),
                   '--manifest', str(args.manifest), '--manifest-sha256', args.manifest_sha256,
                   '--worker-token', token]
        if args.binding is not None:
            command.extend(['--binding', str(args.binding), '--binding-sha256', str(args.binding_sha256)])
        try:
            with log.open('xb') as stream:
                child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                         cwd=str(SELF.parent), start_new_session=True)
            result = dict(pid=child.pid, stage=args.stage, attempt=args.attempt, submitted_unix=time.time(),
                          log=str(log), launch=str(launch))
            write_fresh(submitted, result)
        except Exception as error:
            if not state.exists():
                write_fresh(state, dict(status='failed', stage=args.stage, attempt=args.attempt, returncode=1,
                                        finished_unix=time.time(), error=type(error).__name__ + ': ' + str(error)))
            raise
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
