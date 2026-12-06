#!/usr/bin/env python3
"""Manually submit one externally bound regis2 CPU evaluation."""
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
SELF = ROOT / 'code_eval_dispatch_v1/eval_dispatch.py'
SUPERVISOR = ROOT / 'supervision_eval_v1/eval_supervise.py'
EVALUATOR = ROOT / 'code_evaluate_v1/evaluate.py'
PREDICTION_WORKER = ROOT / 'code_v1/run.py'
PLAN = ROOT / 'plans_v1/scene_plan.json'
PROTOCOL = ROOT / 'protocol_v1.md'
REFERENCE = BASE / 'work2_norm_entropy_20261107/code_evaluate_v1/evaluate.py'
HELPER = BASE / 'work2_native_semantics_20261107/code/dispatch_smoke.py'
ENV = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
PROTOCOL_SHA = '014703f4e3237937b1e14c2fbc73610f69ac4be8c8ee69277a781222c6b6fa0d'
PLAN_SHA = '056ba3010b6755ace9be20628493c75c316bd2b0f274bd57a02bc20376cc334d'
EVALUATOR_SHA = '2db9366deb9de9b2afd1e703c3b2a9caf770fee74064dbf2cf6043d9840970f5'
PREDICTION_WORKER_SHA = '6731dc125da576763bb05ff4e31352b6c6b3ba7a839739935346f6f6e6583816'
REFERENCE_SHA = '9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db'
SEAL_STAGE = 'regis2_full_inference_rng2'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None,
            'explicit lowercase SHA-256 required')
    return value


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bind(path, expected):
    require(sha(path) == digest(expected), 'SHA mismatch: ' + str(path))


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'duplicate JSON key: ' + key)
            result[key] = value
        return result
    with Path(path).open(encoding='utf-8') as stream:
        value = json.load(stream, object_pairs_hook=unique,
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError('invalid JSON number')))
    require(isinstance(value, dict), 'JSON object required: ' + str(path))
    return value


def helper_module():
    bind(HELPER, HELPER_SHA)
    spec = importlib.util.spec_from_file_location('_regis2_evaluation_cleanup', str(HELPER))
    require(spec is not None and spec.loader is not None, 'cannot load owned cleanup helper')
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    bind(HELPER, HELPER_SHA)
    return helper


def run_directory(value, prefix):
    require(isinstance(value, str), 'absolute run directory required')
    path = Path(value)
    require(path.is_absolute() and not path.is_symlink(), 'run directory must be absolute and not a symlink')
    path = path.resolve()
    require(path.is_dir() and path.parent == (ROOT / 'runs').resolve()
            and re.fullmatch(re.escape(prefix) + r'_attempt[1-9][0-9]*', path.name),
            'unexpected sealed run directory: ' + str(path))
    return path


def check_stage(path, filename, expected, stage, inputs, seed=None):
    seal_path, summary_path = path / filename, path / 'summary.json'
    require(not seal_path.is_symlink() and not summary_path.is_symlink(), 'sealed metadata cannot be a symlink')
    bind(seal_path, expected)
    seal, summary = read_json(seal_path), read_json(summary_path)
    require(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
            and seal.get('stage') == stage and seal.get('query_labels_read') is False,
            'sealed stage identity mismatch: ' + str(path))
    actual = seal.get('inputs')
    require(isinstance(actual, dict) and all(actual.get(key) == value for key, value in inputs.items()),
            'sealed inputs mismatch: ' + str(path))
    require(summary.get('status') == 'completed' and summary.get('stage') == stage
            and summary.get('completed') is True and summary.get('engineering_passed') is True
            and summary.get('query_labels_read') is False
            and summary.get(filename.replace('.json', '_sha256')) == expected,
            'sealed stage is not completed: ' + str(path))
    if seed is not None:
        require(seal.get('seed') == seed and summary.get('seed') == seed, 'sealed seed mismatch')
    if filename == 'support_seal.json':
        require(seal.get('same_pass') is True, 'support same-pass identity missing')
    bind(seal_path, expected)


def specification(attempt, binding_path, binding_sha256, manifest_path):
    require(type(attempt) is int and attempt > 0, 'positive attempt required')
    binding_sha256 = digest(binding_sha256)
    binding_path, manifest_path = Path(binding_path), Path(manifest_path)
    require(binding_path.is_absolute() and not binding_path.is_symlink()
            and binding_path == ROOT / 'plans_v1' / ('binding_evaluation_attempt{}.json'.format(attempt)),
            'binding must be the fixed fresh attempt path')
    require(manifest_path.is_absolute() and not manifest_path.is_symlink()
            and manifest_path == ROOT / 'code_manifest_evaluate_v1.json', 'unexpected evaluation manifest path')
    bind(binding_path, binding_sha256)
    binding = read_json(binding_path)
    bind(binding_path, binding_sha256)
    manifest_sha = digest(binding.get('manifest_sha256'))
    bind(manifest_path, manifest_sha)
    manifest = read_json(manifest_path)
    bind(manifest_path, manifest_sha)
    expected = dict(protocol_sha256=PROTOCOL_SHA, plan_sha256=PLAN_SHA,
                    evaluator_sha256=EVALUATOR_SHA, prediction_worker_sha256=PREDICTION_WORKER_SHA)
    require(manifest.get('schema_version') == 1 and all(manifest.get(k) == v for k, v in expected.items()),
            'evaluation manifest identity mismatch')
    require(binding.get('schema_version') == 1 and binding.get('protocol_sha256') == PROTOCOL_SHA
            and binding.get('plan_sha256') == PLAN_SHA and binding.get('worker_sha256') == EVALUATOR_SHA
            and binding.get('prediction_worker_sha256') == PREDICTION_WORKER_SHA,
            'evaluation binding identity mismatch')
    for path, expected_sha in ((SELF, manifest.get('evaldispatcher_sha256')),
                               (SUPERVISOR, manifest.get('evalsupervisor_sha256')),
                               (EVALUATOR, EVALUATOR_SHA), (PREDICTION_WORKER, PREDICTION_WORKER_SHA),
                               (PLAN, PLAN_SHA), (PROTOCOL, PROTOCOL_SHA), (REFERENCE, REFERENCE_SHA)):
        bind(path, expected_sha)
    support = run_directory(binding.get('support_dir'), 'support_full_seed20261106')
    selection = run_directory(binding.get('selection_dir'), 'select_seed20261106')
    seed06 = run_directory(binding.get('seed06_dir'), 'full_seed20261106')
    seed07 = run_directory(binding.get('seed07_dir'), 'full_seed20261107')
    support_sha = digest(binding.get('support_seal_sha256'))
    selection_sha = digest(binding.get('selection_seal_sha256'))
    seed06_sha = digest(binding.get('seed06_seal_sha256'))
    seed07_sha = digest(binding.get('seed07_seal_sha256'))
    check_stage(support, 'support_seal.json', support_sha, 'full', dict(protocol=PROTOCOL_SHA))
    select_inputs = dict(plan=PLAN_SHA, protocol=PROTOCOL_SHA, worker=PREDICTION_WORKER_SHA,
                         support_seal=support_sha)
    check_stage(selection, 'selection_seal.json', selection_sha, 'select', select_inputs, 20261106)
    pred_inputs = dict(select_inputs, selection_seal=selection_sha)
    check_stage(seed06, 'prediction_seal.json', seed06_sha, 'full', pred_inputs, 20261106)
    check_stage(seed07, 'prediction_seal.json', seed07_sha, 'full', pred_inputs, 20261107)
    values = dict(seed06_dir=seed06, seed07_dir=seed07, seed06_seal_sha256=seed06_sha,
                  seed07_seal_sha256=seed07_sha, support_dir=support, support_seal_sha256=support_sha,
                  selection_dir=selection, selection_seal_sha256=selection_sha,
                  prediction_worker=PREDICTION_WORKER, prediction_worker_sha256=PREDICTION_WORKER_SHA,
                  plan=PLAN, protocol=PROTOCOL, reference_evaluator=REFERENCE, worker_sha256=EVALUATOR_SHA,
                  out_dir=ROOT / 'runs' / ('evaluate_attempt{}'.format(attempt)))
    argv = [ENV, '-I', '-B', str(EVALUATOR)]
    for key, value in values.items():
        argv.extend(['--' + key.replace('_', '-'), str(value)])
    bind(binding_path, binding_sha256)
    bind(manifest_path, manifest_sha)
    return dict(stage='evaluate', attempt=attempt, argv=argv, binding_path=str(binding_path),
                binding_sha256=binding_sha256, manifest_path=str(manifest_path), manifest_sha256=manifest_sha,
                evaluator_sha256=EVALUATOR_SHA, prediction_worker_sha256=PREDICTION_WORKER_SHA,
                dispatcher_sha256=manifest['evaldispatcher_sha256'], supervisor_sha256=manifest['evalsupervisor_sha256'],
                support_seal_sha256=support_sha, selection_seal_sha256=selection_sha,
                seed06_seal_sha256=seed06_sha, seed07_seal_sha256=seed07_sha,
                device='cpu', cpu_threads=4, wall_seconds=600, outer_wall_seconds=630, automatic_next_stage=False)


def completed_evaluation(spec):
    out = ROOT / 'runs' / ('evaluate_attempt{}'.format(spec['attempt']))
    summary_path, seal_path = out / 'summary.json', out / 'evaluation_seal.json'
    require(not summary_path.is_symlink() and not seal_path.is_symlink(), 'evaluation metadata cannot be a symlink')
    summary = read_json(summary_path)
    seal_sha = digest(summary.get('evaluation_seal_sha256'))
    bind(seal_path, seal_sha)
    seal = read_json(seal_path)
    inputs = seal.get('inputs', {})
    seeds = {'20261106': spec['seed06_seal_sha256'], '20261107': spec['seed07_seal_sha256']}
    require(summary.get('status') == 'completed' and summary.get('completed') is True
            and summary.get('engineering_passed') is True and summary.get('evaluation_performed') is True
            and summary.get('stage') == SEAL_STAGE and summary.get('prediction_seal_sha256') == seeds
            and summary.get('support_seal_sha256') == spec['support_seal_sha256']
            and summary.get('selection_seal_sha256') == spec['selection_seal_sha256']
            and seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == SEAL_STAGE
            and isinstance(inputs, dict) and inputs.get('prediction_seal_sha256') == seeds
            and inputs.get('support_seal_sha256') == spec['support_seal_sha256']
            and inputs.get('selection_seal_sha256') == spec['selection_seal_sha256']
            and inputs.get('evaluator_sha256') == EVALUATOR_SHA, 'evaluation seal or summary mismatch')
    bind(seal_path, seal_sha)
    return seal_sha


class ShutdownRequested(Exception):
    pass


def run_owned(spec, info, state_path, helper):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    child = None
    try:
        child = subprocess.Popen(spec['argv'], env=env, cwd=str(SELF.parent), start_new_session=True)
        info['child_pid'] = child.pid
        helper.save(state_path, info)
        try:
            rc = child.wait(timeout=spec['outer_wall_seconds'])
            if rc:
                return rc, 'failed'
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
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--binding', required=True)
    parser.add_argument('--binding-sha256', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--worker-token', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    require(args.attempt > 0, 'positive attempt required')
    jobs, name = ROOT / 'jobs', 'evaluate_attempt{}'.format(args.attempt)
    state, launch, log, submitted = [jobs / (name + suffix) for suffix in
                                    ('.json', '.launch.json', '.log', '.submitted.json')]
    if args.worker_token is not None:
        payload = read_json(launch)
        require(secrets.compare_digest(str(payload.get('token', '')), args.worker_token), 'invalid worker token')
        spec = payload['spec']
        info = dict(status='running', stage='evaluate', attempt=args.attempt, pid=os.getpid(),
                    started_unix=time.time(), device='cpu', cpu_threads=4, log=str(log))
        write_fresh(state, info)
        started = time.monotonic()
        def interrupted(signum, _frame):
            raise ShutdownRequested('signal {}'.format(signum))
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, interrupted)
        try:
            helper = helper_module()
            actual = specification(args.attempt, args.binding, args.binding_sha256, args.manifest)
            require(actual == spec, 'frozen evaluation launch changed')
            rc, status = run_owned(spec, info, state, helper)
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = type(error).__name__ + ': ' + str(error)
        info.update(status=status, returncode=rc, elapsed_seconds=time.monotonic() - started, finished_unix=time.time())
        temporary = state.with_suffix('.tmp')
        temporary.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(str(temporary), str(state))
        print(json.dumps(info, ensure_ascii=False), flush=True)
        return rc
    with (jobs / 'eval_dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        require(not any(path.exists() for path in (state, launch, log, submitted, ROOT / 'runs' / name)),
                'existing evaluation attempt retained')
        try:
            helper_module()
            spec = specification(args.attempt, args.binding, args.binding_sha256, args.manifest)
        except Exception as error:
            write_fresh(state, dict(status='failed', stage='evaluate', attempt=args.attempt, returncode=1,
                                    finished_unix=time.time(), error=type(error).__name__ + ': ' + str(error)))
            raise
        token = secrets.token_hex(32)
        write_fresh(launch, dict(spec=spec, token=token))
        try:
            with log.open('xb') as stream:
                child = subprocess.Popen([ENV, '-I', '-B', str(SELF), '--attempt', str(args.attempt),
                    '--binding', str(args.binding), '--binding-sha256', args.binding_sha256,
                    '--manifest', str(args.manifest), '--worker-token', token], stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT, cwd=str(SELF.parent), start_new_session=True)
            result = dict(pid=child.pid, stage='evaluate', attempt=args.attempt, submitted_unix=time.time(),
                          log=str(log), launch=str(launch), binding_sha256=args.binding_sha256)
            write_fresh(submitted, result)
        except Exception as error:
            if not state.exists():
                write_fresh(state, dict(status='failed', stage='evaluate', attempt=args.attempt, returncode=1,
                                        finished_unix=time.time(), error=type(error).__name__ + ': ' + str(error)))
            raise
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
