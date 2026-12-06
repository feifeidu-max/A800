#!/usr/bin/env python3
"""Dispatch one externally bound, manually selected GPU7 cost stage."""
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
ROOT = BASE / 'work2_feature_preprocess_cost_20261108'
SELF = ROOT / 'code_dispatch_v1/dispatch.py'
SUPERVISOR = ROOT / 'supervision_v1/supervise.py'
WORKER = ROOT / 'code_v1/run.py'
PROTOCOL = ROOT / 'protocol_v1.md'
PLAN = ROOT / 'plans_v1/scene_plan.json'
FEE = BASE / 'work2_score_cost_v2_20261108/code_v1/run.py'
FULL_REFERENCE = BASE / 'work2_score_full_20261108/code_v1/run.py'
FULL_WORKER = BASE / 'work2_feature_preprocess_full_20261108/code_v1/run.py'
ADAPTER = BASE / 'work2_feature_preprocess_20261108/code_v1/run.py'
CORE = BASE / 'work2_feature_preprocess_20261108/code_v1/operators.py'
CACHE = BASE / 'work2_frozen_cache_20261108/code_v1/run.py'
EXTRACTOR = BASE / 'work2_joint_20261106/code/feature_io.py'
CONFIG = BASE / 'work2/cfg_regis1.py'
CHECKPOINT = Path('/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth')
SELECTION = BASE / 'work2_feature_preprocess_20261108/runs/select_attempt1'
REFERENCE = BASE / 'work2_feature_preprocess_full_20261108/runs/full_seed20261106_attempt1'
HELPER = BASE / 'work2_native_semantics_20261107/code/dispatch_smoke.py'
GPU_LOCK = BASE / 'work2_joint_20261106/runs/gpu7.lock'
ENV = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
SEED = 20261106
ARMS = ('source_with_features', 'raw', 'cl2')
ORDER = [(1, ARMS[0]), (1, ARMS[1]), (1, ARMS[2]), (2, ARMS[2]), (2, ARMS[1]), (2, ARMS[0])]
SCENES = [('scene0552_01', 91978), ('scene0088_01', 145650), ('scene0549_01', 200947)]
BRANCHES = ['source', 'zero_update', 'original_linear', 'l2_linear', 'cl2_linear', 'support_selected']
BRANCH = dict(source_with_features='source', raw='original_linear', cl2='support_selected')
FIXED = dict(
    plan='ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23',
    protocol='9c7b6901d7753eecbb70e4a97b0770d26a65629a8efe7f1770a5fcf6a86d50f9',
    fee_reference='5c59abffa34994f8e3be3b2fcaa3320321afb3adf93eb7cc62335e359b790f67',
    full_reference='dc5a446d9a3485c8dba7fa1db3c7402aacd26ddf87b0a01391411a133b481ae9',
    full_worker='4f0ea92fa9cb7fa044d98a933529ed9ccac5e3a089e9c6fb43585c984d15b66f',
    adapter_worker='38761951d0d88af698c7a83178b9a51d4526611f5a7239677b1cd2c052e042ea',
    core='19c9cbe3a2b6140ecbbf2de1d03009cc2dbab8a9218ea7c3ed86f278c7456b39',
    cache_worker='6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
    extractor='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
    config='4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2',
    checkpoint='9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65',
    selection_seal='9c0de884c63a433cba0a17ccee0bedb8fbdc6e69c1d178153f38f802fd35dcfa',
    selection_json='8ef9141f5c85adb4ada9e7cd6628f8f2e3af42108761ed758819733050d7af27',
    models='dbd132c56b22894031089ca4a49857e07acea952ddac83a0b063072319c10ee9',
    reference_prediction='f8fa7fb9642b21a702251ee0e99ba51879292ddc73108c82f55af3abd686c3ee',
    helper='9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff')
SELECT_FILES = {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}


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
        obj = json.load(stream, object_pairs_hook=unique,
                        parse_constant=lambda x: (_ for _ in ()).throw(ValueError('invalid JSON number')))
    need(isinstance(obj, dict), 'JSON object required')
    return obj


def plan_file(value):
    path = Path(value)
    need(path.is_absolute() and path.parent == ROOT / 'plans_v1' and path.suffix == '.json'
         and path.is_file() and not path.is_symlink() and path.resolve().parent == (ROOT / 'plans_v1').resolve(),
         'absolute plans_v1 JSON required')
    return path


def name_of(round_index, arm, attempt):
    return 'cost_round{}_{}_attempt{}'.format(round_index, arm, attempt)


def member_paths(scene):
    return dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                checks='checks_' + scene + '.json')


def selection_inputs():
    path = SELECTION / 'selection_seal.json'
    bind(path, FIXED['selection_seal'])
    seal = read_json(path)
    files, inputs = seal.get('files'), seal.get('inputs')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'select'
         and seal.get('query_labels_read') is False and isinstance(inputs, dict) and inputs
         and isinstance(files, dict) and set(files) == SELECT_FILES
         and files.get('selection.json') == FIXED['selection_json'] and files.get('models.npz') == FIXED['models'],
         'selection identity')
    for name in SELECT_FILES:
        if name == 'support_oof.npz':
            digest(files[name])
        else:
            bind(SELECTION / name, files[name])
    bind(path, FIXED['selection_seal'])
    return files, inputs


def verify_reference(selection):
    path = REFERENCE / 'prediction_seal.json'
    bind(path, FIXED['reference_prediction'])
    seal = read_json(path)
    inputs, rows, files, scenes = (seal.get(k) for k in ('inputs', 'scene_predictions', 'files', 'scenes'))
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'full'
         and seal.get('seed') == SEED and seal.get('branches') == BRANCHES
         and seal.get('selection_seal') == FIXED['selection_seal'] and seal.get('query_labels_read') is False
         and seal.get('evaluation_performed') is False and seal.get('no_full_probability_saved') is True
         and isinstance(inputs, dict) and isinstance(files, dict) and len(files) == 939
         and isinstance(scenes, list) and len(scenes) == 312 and len(set(scenes)) == 312
         and isinstance(rows, list) and len(rows) == 312, 'reference identity')
    required = dict(plan=FIXED['plan'], worker=FIXED['full_worker'], full_reference=FIXED['full_reference'],
                    adapter_worker=FIXED['adapter_worker'], core=FIXED['core'], cache_worker=FIXED['cache_worker'],
                    extractor=FIXED['extractor'], config=FIXED['config'], checkpoint=FIXED['checkpoint'],
                    selection_seal=FIXED['selection_seal'], selection_files=selection[0], selection_inputs=selection[1])
    need(all(inputs.get(k) == v for k, v in required.items()), 'reference input identity')
    planned = read_json(PLAN).get('scenes')
    need(isinstance(planned, list) and len(planned) == 312 and
         [r.get('scene') for r in planned] == scenes and [r.get('scene') for r in rows] == scenes,
         'reference scene inventory')
    need(all(type(row.get('points')) is int and row['points'] > 0 for row in planned), 'invalid plan points')
    ordered = sorted(planned, key=lambda row: (row['points'], row['scene']))
    need([(ordered[index]['scene'], ordered[index]['points']) for index in (77, 155, 233)] == SCENES,
         'reference quantile scenes')
    planned_by_scene = {row['scene']: row for row in planned}
    records_by_scene = {row['scene']: row for row in rows}
    for scene, points in SCENES:
        row, source = records_by_scene[scene], planned_by_scene[scene]
        paths = member_paths(scene)
        need(source.get('scene') == scene and source.get('points') == points and row.get('points') == points
             and row.get('paths') == paths and isinstance(row.get('sha256'), dict)
             and set(row['sha256']) == set(paths), 'reference scene identity')
        for key, name in paths.items():
            need(files.get(name) == row['sha256'][key], 'reference row hash mismatch')
            bind(REFERENCE / name, files[name])
    for name in ('input_identity.json', 'runtime.json', 'cost.json'):
        bind(REFERENCE / name, files.get(name))
    bind(path, FIXED['reference_prediction'])


def expected_inputs(manifest, selection):
    keys = ('plan', 'protocol', 'fee_reference', 'full_reference', 'full_worker', 'adapter_worker', 'core',
            'cache_worker', 'extractor', 'config', 'checkpoint', 'selection_seal', 'reference_prediction')
    result = {key: FIXED[key] for key in keys}
    result.update(worker=manifest['worker_sha256'], selection_files=selection[0], selection_inputs=selection[1])
    return result


def verify_cost(out, arm, round_index, expected, inputs, require_job):
    sealpath = out / 'cost_seal.json'
    bind(sealpath, expected)
    seal, summary = read_json(sealpath), read_json(out / 'summary.json')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('arm') == arm and seal.get('round') == round_index and seal.get('seed') == SEED
         and seal.get('inputs') == inputs and seal.get('query_labels_read') is False
         and seal.get('full_probability_saved') is False, 'cost seal identity')
    files, rows = seal.get('files'), seal.get('scene_records')
    names = {'input_identity.json', 'runtime.json', 'cost.json'}
    for scene, _ in SCENES:
        names.update(member_paths(scene).values())
    need(isinstance(files, dict) and set(files) == names and isinstance(rows, list) and len(rows) == 3,
         'cost inventory')
    for row, (scene, points) in zip(rows, SCENES):
        paths = member_paths(scene)
        need(isinstance(row, dict) and row.get('scene') == scene and row.get('points') == points
             and row.get('paths') == paths and isinstance(row.get('sha256'), dict)
             and set(row['sha256']) == set(paths)
             and all(files[name] == row['sha256'][key] for key, name in paths.items()), 'cost scene identity')
    for name, value in files.items():
        bind(out / name, value)
    for scene, _ in SCENES:
        checks = read_json(out / member_paths(scene)['checks'])
        need(checks.get('reference_prediction_exact') is True and checks.get('reference_probability_sha_exact') is True
             and checks.get('source_model_forward_executed') is True and checks.get('query_labels_read') is False,
             'reference comparison gate')
    need(summary.get('status') == 'completed' and summary.get('completed') is True
         and summary.get('engineering_passed') is True and summary.get('arm') == arm
         and summary.get('round') == round_index and summary.get('seed') == SEED
         and summary.get('scene_count') == 3 and summary.get('source_model_forward_executed') is True
         and summary.get('query_labels_read') is False and summary.get('automatic_next_stage') is False
         and summary.get('cost_seal_sha256') == expected, 'cost summary identity')
    for key in ('fit_count', 'temperature_fit_count', 'source_model_update_count'):
        need(type(summary.get(key)) is int and summary[key] == 0, 'cost summary ' + key)
    if require_job:
        job = read_json(ROOT / 'jobs' / (out.name + '.json'))
        need(job.get('status') == 'completed' and type(job.get('returncode')) is int and job['returncode'] == 0
             and job.get('arm') == arm and job.get('round') == round_index
             and job.get('cost_seal_sha256') == expected, 'previous job identity')
    bind(sealpath, expected)


def specification(round_index, arm, attempt, manifest_path, manifest_sha, binding_path=None, binding_sha=None):
    need((round_index, arm) in ORDER and type(attempt) is int and attempt > 0, 'invalid stage')
    position = ORDER.index((round_index, arm))
    need((binding_path is None and binding_sha is None) if position == 0 else
         (binding_path is not None and binding_sha is not None), 'binding required only after first stage')
    manifest_path = plan_file(manifest_path)
    need(manifest_path == ROOT / 'plans_v1/code_manifest_v1.json', 'fixed manifest required')
    bind(manifest_path, manifest_sha)
    manifest = read_json(manifest_path)
    required = {'schema_version', 'worker_sha256', 'dispatcher_sha256', 'supervisor_sha256', 'protocol_sha256'}
    need(required <= set(manifest) <= required | {'core_sha256', 'plan_sha256'}
         and type(manifest.get('schema_version')) is int and manifest['schema_version'] == 1
         and manifest['protocol_sha256'] == FIXED['protocol']
         and manifest.get('core_sha256', FIXED['core']) == FIXED['core']
         and manifest.get('plan_sha256', FIXED['plan']) == FIXED['plan'], 'manifest schema')
    paths = dict(plan=PLAN, protocol=PROTOCOL, fee_reference=FEE, full_reference=FULL_REFERENCE,
                 full_worker=FULL_WORKER, adapter_worker=ADAPTER, core=CORE, cache_worker=CACHE,
                 extractor=EXTRACTOR, config=CONFIG, checkpoint=CHECKPOINT)
    for key, path in paths.items():
        bind(path, FIXED[key])
    for path, key in ((SELF, 'dispatcher_sha256'), (SUPERVISOR, 'supervisor_sha256'), (WORKER, 'worker_sha256')):
        bind(path, manifest[key])
    selection = selection_inputs()
    verify_reference(selection)
    inputs = expected_inputs(manifest, selection)
    phase = {}
    if position:
        binding_path = plan_file(binding_path)
        bind(binding_path, binding_sha)
        phase = read_json(binding_path)
        need(set(phase) == {'schema_version', 'manifest_sha256', 'previous_dir', 'previous_seal_sha256'}
             and type(phase['schema_version']) is int and phase['schema_version'] == 1
             and phase['manifest_sha256'] == manifest_sha and isinstance(phase['previous_dir'], str), 'binding schema')
        previous = Path(phase['previous_dir'])
        prev_round, prev_arm = ORDER[position - 1]
        pattern = re.escape(name_of(prev_round, prev_arm, 1)[:-1]) + r'[1-9][0-9]*'
        need(previous.is_absolute() and previous.parent == ROOT / 'runs' and previous.is_dir()
             and not previous.is_symlink() and previous.resolve().parent == (ROOT / 'runs').resolve()
             and re.fullmatch(pattern, previous.name), 'invalid predecessor directory')
        verify_cost(previous, prev_arm, prev_round, phase['previous_seal_sha256'], inputs, True)
        bind(binding_path, binding_sha)
    values = dict(arm=arm, round=round_index, plan=str(PLAN), protocol=str(PROTOCOL),
                  worker_sha256=manifest['worker_sha256'], fee_reference=str(FEE), full_reference=str(FULL_REFERENCE),
                  full_worker=str(FULL_WORKER), adapter_worker=str(ADAPTER), core=str(CORE), cache_worker=str(CACHE),
                  extractor=str(EXTRACTOR), config=str(CONFIG), checkpoint=str(CHECKPOINT), selection_dir=str(SELECTION),
                  reference_prediction_dir=str(REFERENCE), out_dir=str(ROOT / 'runs' / name_of(round_index, arm, attempt)))
    argv = [ENV, '-I', '-B', str(WORKER)]
    for key, value in values.items():
        argv.extend(['--' + key.replace('_', '-'), str(value)])
    bind(manifest_path, manifest_sha)
    return dict(arm=arm, round=round_index, attempt=attempt, argv=argv, inputs=inputs, binding=phase,
                manifest_path=str(manifest_path), manifest_sha256=manifest_sha,
                binding_path=str(binding_path) if binding_path else None, binding_sha256=binding_sha,
                physical_gpu=7, cpu_threads=4, wall_seconds=1800, outer_wall_seconds=1830,
                automatic_next_stage=False)


def helper_module():
    bind(HELPER, FIXED['helper'])
    spec = importlib.util.spec_from_file_location('_cost_owned_cleanup', str(HELPER))
    need(spec is not None and spec.loader is not None, 'cleanup helper import')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bind(HELPER, FIXED['helper'])
    return module


class ShutdownRequested(Exception):
    pass


def run_owned(spec, info, state, helper):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='7', CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='4',
               MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    child = None
    try:
        child = subprocess.Popen(spec['argv'], env=env, cwd=str(SELF.parent), start_new_session=True)
        info['child_pid'] = child.pid
        helper.save(state, info)
        try:
            rc = child.wait(timeout=spec['outer_wall_seconds'])
            status = 'completed' if rc == 0 else 'failed'
        except subprocess.TimeoutExpired:
            rc, status = 124, 'budget_exhausted'
        finally:
            helper.stop_owned_child(child)
            child = None
        actual = specification(spec['round'], spec['arm'], spec['attempt'], spec['manifest_path'],
                               spec['manifest_sha256'], spec['binding_path'], spec['binding_sha256'])
        need(actual == spec, 'frozen inputs changed during stage')
        if rc:
            return rc, status
        out = ROOT / 'runs' / name_of(spec['round'], spec['arm'], spec['attempt'])
        value = digest(read_json(out / 'summary.json').get('cost_seal_sha256'))
        verify_cost(out, spec['arm'], spec['round'], value, spec['inputs'], False)
        info['cost_seal_sha256'] = value
        return 0, 'completed'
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
    parser.add_argument('--arm', required=True, choices=ARMS)
    parser.add_argument('--round', required=True, type=int, choices=(1, 2))
    parser.add_argument('--attempt', required=True, type=int)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--binding')
    parser.add_argument('--binding-sha256')
    parser.add_argument('--worker-token', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    need(args.attempt > 0, 'positive attempt required')
    import fcntl
    jobs = ROOT / 'jobs'
    for directory in (jobs, ROOT / 'runs', ROOT / 'logs', ROOT / 'plans_v1'):
        directory.mkdir(parents=True, exist_ok=True)
    name = name_of(args.round, args.arm, args.attempt)
    state, launch, submitted = [jobs / (name + s) for s in ('.json', '.launch.json', '.submitted.json')]
    log = ROOT / 'logs' / (name + '.log')
    if args.worker_token is not None:
        payload = read_json(launch)
        need(secrets.compare_digest(str(payload.get('token', '')), args.worker_token), 'invalid worker token')
        spec = payload['spec']
        info = dict(status='running', arm=args.arm, round=args.round, attempt=args.attempt, pid=os.getpid(),
                    started_unix=time.time(), physical_gpu=7, cpu_threads=4, log=str(log))
        write_fresh(state, info)
        started = time.monotonic()
        def interrupted(signum, _frame):
            raise ShutdownRequested('signal {}'.format(signum))
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, interrupted)
        try:
            helper = helper_module()
            with GPU_LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                actual = specification(args.round, args.arm, args.attempt, args.manifest, args.manifest_sha256,
                                       args.binding, args.binding_sha256)
                need(actual == spec, 'frozen launch identity changed')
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
        need(not any(p.exists() for p in (state, launch, submitted, log, ROOT / 'runs' / name)),
             'existing attempt retained')
        try:
            helper_module()
            spec = specification(args.round, args.arm, args.attempt, args.manifest, args.manifest_sha256,
                                 args.binding, args.binding_sha256)
        except Exception as error:
            write_fresh(state, dict(status='failed', arm=args.arm, round=args.round, attempt=args.attempt,
                                    returncode=1, finished_unix=time.time(), error=type(error).__name__ + ': ' + str(error)))
            raise
        token = secrets.token_hex(32)
        write_fresh(launch, dict(spec=spec, token=token))
        command = [ENV, '-I', '-B', str(SELF), '--arm', args.arm, '--round', str(args.round),
                   '--attempt', str(args.attempt), '--manifest', args.manifest, '--manifest-sha256', args.manifest_sha256,
                   '--worker-token', token]
        if args.binding is not None:
            command.extend(['--binding', args.binding, '--binding-sha256', args.binding_sha256])
        try:
            with log.open('xb') as stream:
                child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                         cwd=str(SELF.parent), start_new_session=True)
            result = dict(pid=child.pid, arm=args.arm, round=args.round, attempt=args.attempt,
                          submitted_unix=time.time(), log=str(log), launch=str(launch))
            write_fresh(submitted, result)
        except Exception as error:
            if not state.exists():
                write_fresh(state, dict(status='failed', arm=args.arm, round=args.round, attempt=args.attempt,
                                        returncode=1, finished_unix=time.time(), error=type(error).__name__ + ': ' + str(error)))
            raise
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
