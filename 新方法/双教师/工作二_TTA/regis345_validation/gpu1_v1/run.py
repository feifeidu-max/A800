#!/usr/bin/env python3
"""Registration 3/4/5 support selection and sealed fixed-model inference."""
import time

_ENTRY = time.monotonic()
import _thread
import argparse
from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import sys
import threading
import traceback

sys.dont_write_bytecode = True
import numpy as np

EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
RANDOM_CORE_SHA = '6ee81b589a8abd71f1f407694c5f8a6b6081777dbbc450ad2cd24df7df3d1336'
CALIBRATION_CORE_SHA = 'c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44'
CALIBRATION_WORKER_SHA = '1a7b7d971a1d54f277f416879cf77da0ec71de1953b4afcd2ab3ded57e26a9e7'
CACHE_WORKER_SHA = '72eb42a258fea277c58a41d2e72cc412672353e0e0e1828161e254aa6b4425d7'
PROJECTION_SEAL_SHA = '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da'
PROJECTION_MODELS_SHA = '8eda46ba94e2b5c54fb741814c727f601e0c0b31f6937d3842061a77fbf86077'
PROJECTION_SHA = 'be58672fc21461f4a7b5f2d01cf5b2dded8f64eee745acf5fe53a040a799c777'
BRANCHES = ('source', 'zero_update', 'linear', 'random_linear', 'random_relu')
VARIANTS = BRANCHES[2:]
RIDGES = ((.01, 'l0p01'), (.1, 'l0p1'), (1., 'l1'))
SEEDS = (20261106, 20261107)
BUDGETS = {'select': (600, 630), 'smoke': (300, 330), 'full': (10800, 10830)}
CLASSES, DIM, WIDTH, BATCH = 57, 256, 512, 1024
SMOKE_SCENE = 'scene0081_00'
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'selection_seal.json', 'prediction_seal.json',
           'timeout.json', 'failure_cost.json'}


def need(value, message):
    if not bool(value): raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''): digest.update(block)
    return digest.hexdigest()


def bind(path, digest):
    need(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest) is not None, 'invalid SHA-256')
    need(sha(path) == digest, 'SHA mismatch: ' + str(path))


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def source_identity(ledger_path, expected, regis):
    need(type(regis) is int and regis in (3, 4, 5), 'registration must be 3, 4 or 5')
    bind(ledger_path, expected); ledger = read_json(ledger_path); bind(ledger_path, expected)
    need(ledger.get('schema_version') == 1 and ledger.get('dataset') == 'ScanNet200'
         and ledger.get('data_root') == '/datasets/public/ScanNet200'
         and ledger.get('source_root') == '/duqifei/duqifei/fewshot/HOP3D'
         and valid_digest(ledger.get('protocol_sha256')) and set(ledger.get('registrations', {})) == {'3', '4', '5'},
         'source ledger identity')
    for number in (3, 4, 5):
        row = ledger['registrations'][str(number)]
        need(isinstance(row, dict) and type(row.get('regis')) is int and row['regis'] == number
             and type(row.get('shot')) is int and row['shot'] == 5
             and type(row.get('registration_seed')) is int and row['registration_seed'] == 10 * number
             and type(row.get('model_state_tensor_count')) is int and row['model_state_tensor_count'] > 0
             and all(valid_digest(row.get(key)) for key in ('config_sha256', 'checkpoint_sha256',
                     'model_state_sha256', 'registration_sha256'))
             and all(isinstance(row.get(key), str) and PurePosixPath(row[key]).is_absolute()
                     for key in ('config_path', 'original_config_path', 'checkpoint_path', 'registration_path')),
             'source ledger registration identity')
    identity = dict(ledger['registrations'][str(regis)])
    identity.update(source_ledger_sha256=expected, protocol_sha256=ledger['protocol_sha256'],
                    data_root=ledger['data_root'], source_root=ledger['source_root'])
    return identity


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream: return json.load(stream)


def write_json(path, value, replace=False):
    path = Path(path); target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('w' if replace else 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace: os.replace(target, path)


def write_npz(path, values):
    need(all(isinstance(v, np.ndarray) and v.dtype.kind != 'O' for v in values.values()), 'unsafe NPZ arrays')
    with Path(path).open('xb') as stream:
        np.savez(stream, **values); stream.flush(); os.fsync(stream.fileno())


def module_at(path, expected, name):
    bind(path, expected); spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'cannot import verified module')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); bind(path, expected)
    return module


def load_cores(random_path, calibration_path):
    name = 'RANDOM_DISCRIMINANT_CORE_PATH'
    previous = os.environ.get(name)
    target = Path(random_path).resolve()
    need(previous is None or Path(previous).resolve() == target, 'random core override mismatch')
    os.environ[name] = str(target)
    try:
        random_core = module_at(target, RANDOM_CORE_SHA, '_regis345_random_core')
        calibration_core = module_at(calibration_path, CALIBRATION_CORE_SHA, '_regis345_calibration_core')
        bind(target, RANDOM_CORE_SHA)
        return random_core, calibration_core
    finally:
        if previous is None: os.environ.pop(name, None)
        else: os.environ[name] = previous


def overlaps(left, right):
    a, b = Path(left).resolve(), Path(right).resolve()
    return a == b or a in b.parents or b in a.parents


def probability_gate(p, n):
    need(isinstance(p, np.ndarray) and p.shape == (n, CLASSES) and p.dtype in (np.float32, np.float64)
         and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
         and np.allclose(p.sum(axis=1, dtype=np.float64), 1., atol=1e-5, rtol=0), 'invalid probabilities')


def support_arrays(source, bank, manifest):
    need(set(source) == {'row_index', 'scene', 'point_id', 'coord', 'feat', 'prob'}
         and set(bank) == {'scene', 'point_id', 'coord', 'feat', 'label', 'patch'}, 'support array inventory')
    for key in ('scene', 'point_id', 'coord', 'feat'):
        a, b = source[key], bank[key]
        need(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), 'support row identity: ' + key)
    ids, scenes, feat, coord, labels = (source['point_id'], source['scene'], source['feat'], source['coord'], bank['label'])
    n = len(ids)
    need(n > 0 and source['row_index'].dtype == np.int64
         and np.array_equal(source['row_index'], np.arange(n, dtype=np.int64))
         and scenes.dtype.kind == 'U' and scenes.shape == ids.shape == (n,) and ids.dtype == np.int64
         and np.all(ids >= 0) and len(set(zip(scenes.tolist(), ids.tolist()))) == n
         and all(re.fullmatch(r'scene\d{4}_\d{2}', str(s)) for s in scenes), 'support raw axes')
    need(feat.dtype == np.float32 and feat.shape == (n, DIM) and np.isfinite(feat).all()
         and np.all(np.linalg.norm(feat.astype(np.float64), axis=1) > 0)
         and coord.dtype == np.float32 and coord.shape == (n, 3) and np.isfinite(coord).all()
         and labels.dtype == np.int32 and labels.shape == (n,) and np.array_equal(np.unique(labels), np.arange(CLASSES))
         and bank['patch'].dtype == np.int32 and bank['patch'].shape == (n,), 'support feature/label schema')
    probability_gate(source['prob'], n)
    need(source['prob'].dtype == np.float32 and np.all(source['prob'][np.arange(n), labels] > 0),
         'support target probability')
    allowed = manifest['allowed_labels_by_scene']
    need(set(allowed) == set(scenes.tolist()), 'support authorization inventory')
    for scene in np.unique(scenes):
        need(set(map(int, labels[scenes == scene])).issubset(set(allowed[str(scene)])), 'unauthorized support label')
    rooms = np.asarray([str(scene)[:9] for scene in scenes])
    counts = np.asarray([len(np.unique(rooms[labels == cls])) for cls in range(CLASSES)], dtype=np.int64)
    need(np.all(counts >= 2), 'each support class needs two physical rooms')
    return labels.astype(np.int64, copy=True), rooms, counts


def load_projection(root, ref, check):
    path = ref.safe_path(root, 'selection_seal.json'); bind(path, PROJECTION_SEAL_SHA); seal = read_json(path)
    need(seal.get('status') == 'sealed' and seal.get('stage') == 'select'
         and seal['files'].get('models.npz') == PROJECTION_MODELS_SHA, 'projection reference identity')
    model_path = ref.safe_path(root, 'models.npz'); check(); bind(model_path, PROJECTION_MODELS_SHA)
    with np.load(model_path, allow_pickle=False) as data:
        W = data['W'].copy()
    need(W.dtype == np.float64 and W.shape == (DIM, WIDTH) and np.isfinite(W).all()
         and hashlib.sha256(np.ascontiguousarray(W).tobytes()).hexdigest() == PROJECTION_SHA, 'projection byte identity')
    bind(model_path, PROJECTION_MODELS_SHA); bind(path, PROJECTION_SEAL_SHA)
    return W


def _state_array(state):
    result = state['coefficients'].detach().cpu().numpy().astype(np.float64, copy=True)
    need(np.isfinite(result).all() and math.isfinite(float(state['lambda'])) and float(state['lambda']) > 0
         and math.isfinite(float(state['residual'])) and 0 <= float(state['residual']) <= 1e-8,
         'fitted ridge model/residual')
    return result


def run_selection(source, labels, rooms, W, random_core, calibration_core, terminal, device='cuda:0'):
    n = len(labels); support = random_core.prepare_support(source['feat'], labels, rooms, W)
    weights = np.asarray(random_core.training_weights(labels, rooms))
    need(weights.dtype == np.float64 and weights.shape == (n,) and np.isfinite(weights).all()
         and np.all(weights > 0) and abs(float(weights.sum(dtype=np.float64))-1.) <= 1e-12, 'support evaluation weights')
    oof = {key: source[key].copy() for key in ('row_index', 'scene', 'point_id')}
    oof.update(room=rooms.copy(), label=labels.copy(), weight=weights.copy(), source_prob=source['prob'].copy())
    selected = {}; models = {'W': W.copy()}; physical_rooms = np.unique(rooms)
    for index, variant in enumerate(VARIANTS):
        scores = {ridge: np.full((n, CLASSES), np.nan, dtype=np.float64) for ridge, _ in RIDGES}
        target = random_core._device(device)
        with random_core.torch.no_grad():
            transformed, _ = random_core._prepare_tensors(support, variant, target)
            for room in physical_rooms:
                terminal.check(); held = np.flatnonzero(rooms == room); keep = rooms != room
                need(len(held) and len(held) < n, 'invalid held physical room')
                tick = time.perf_counter()
                gram, rhs, trace, _ = random_core._systems(transformed, labels, rooms, keep)
                if target.type == 'cuda': random_core.torch.cuda.synchronize(target)
                system_seconds = time.perf_counter()-tick
                solutions = {}
                for ridge, _ in RIDGES:
                    terminal.check(); start = time.perf_counter()
                    coefficients, penalty, residual = random_core._solve(gram, rhs, trace, ridge)
                    if target.type == 'cuda': random_core.torch.cuda.synchronize(target)
                    terminal.fit_count += 1
                    terminal.cost.setdefault('solve_events', []).append(dict(variant=variant, room=room.item(),
                        lambda_rel=ridge, actual_lambda=penalty, residual=residual, traincount=int(keep.sum()),
                        held_count=len(held), system_seconds=system_seconds, seconds=time.perf_counter()-start))
                    solutions[ridge] = coefficients
                for offset in range(0, len(held), BATCH):
                    indices = held[offset:offset+BATCH]
                    x = transformed.index_select(0, random_core.torch.as_tensor(
                        indices, dtype=random_core.torch.long, device=target))
                    for ridge, _ in RIDGES:
                        scores[ridge][indices] = (x @ solutions[ridge]).cpu().numpy()
                terminal.progress('select', index, len(VARIANTS), branch=variant, scene=room.item())
        need(all(value.dtype == np.float64 and value.shape == (n, CLASSES) and np.isfinite(value).all()
                 for value in scores.values()), 'OOF score schema')
        def on_temperature(event):
            terminal.temperature_fit_count += 1
            terminal.cost.setdefault('temperature_events', []).append(dict(variant=variant, **event)); terminal.check()
        row = calibration_core.calibrate_select(source['prob'], scores, labels, rooms, on_temperature=on_temperature)
        chosen_probability = row.pop('oof_prob'); probability_gate(chosen_probability, n)
        need(len(row['grid']) == 13 and row['temperature_fit_count'] == 3, 'calibration grid schema')
        if row['alpha'] == 0.:
            need(chosen_probability.dtype == source['prob'].dtype
                 and chosen_probability.tobytes() == source['prob'].tobytes(), 'alpha-zero OOF changed source')
        need(abs(float(calibration_core.nll(chosen_probability, labels, weights))-row['selected_nll']) <= 1e-8,
             'chosen OOF NLL mismatch')
        for ridge, suffix in RIDGES: oof[variant + '_score_' + suffix] = scores[ridge]
        oof[variant + '_prob'] = np.asarray(chosen_probability, dtype=np.float64)
        selected[variant] = row
    need(terminal.temperature_fit_count == 9, 'temperature fit count')
    for variant in VARIANTS:
        chosen = selected[variant]
        if chosen['alpha'] == 0.:
            models[variant + '_B'] = np.empty((0, CLASSES), dtype=np.float64)
            models[variant + '_fitted'] = np.asarray(False)
            models[variant + '_lambda_abs'] = np.asarray(0., dtype=np.float64)
            models[variant + '_residual'] = np.asarray(0., dtype=np.float64)
        else:
            terminal.check(); state = random_core.fit(support, variant, chosen['lambda_rel'], device=device)
            terminal.fit_count += 1; models[variant + '_B'] = _state_array(state)
            models[variant + '_fitted'] = np.asarray(True)
            models[variant + '_lambda_abs'] = np.asarray(state['lambda'], dtype=np.float64)
            models[variant + '_residual'] = np.asarray(state['residual'], dtype=np.float64)
    terminal.check(); zero = random_core.fit(support, 'random_relu', 1., device=device); terminal.fit_count += 1
    models['zero_B'] = _state_array(zero); models['zero_lambda_abs'] = np.asarray(zero['lambda'], dtype=np.float64)
    models['zero_residual'] = np.asarray(zero['residual'], dtype=np.float64)
    terminal.cost.update(oof_ridge_solve_count=len(terminal.cost.get('solve_events', [])),
                         final_model_count=sum(bool(models[v + '_fitted']) for v in VARIANTS) + 1,
                         closed_form_solve_count=terminal.fit_count, temperature_fit_count=terminal.temperature_fit_count)
    return dict(variants=selected, any_nonzero=any(selected[v]['alpha'] != 0. for v in VARIANTS),
                projection_sha256=PROJECTION_SHA, source_model_saw_support=True,
                selection_is_unbiased_evaluation=False, query_labels_read=False), oof, models


SUPPORT_FILES = {'control_memory.npz', 'source_support.npz', 'manifest.json', 'input_identity.json', 'runtime.json', 'cost.json'}
SELECTION_FILES = {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}
INDEX_SHA = 'b95f473c29c62839a87c899faa19953d9d51c8e9b98c684a2909c4b18a809a28'
GEOMETRY_REFERENCE_SHA = 'ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23'


class Terminal:
    def __init__(self, out, stage, seed, regis, started=None):
        self.out, self.stage, self.seed, self.regis = Path(out), stage, seed, regis
        self.started = time.monotonic() if started is None else started
        self.inner, self.outer = BUDGETS[stage]
        self.expired, self.finished, self.lock = threading.Event(), threading.Event(), threading.RLock()
        self.cost = dict(inner_budget_seconds=self.inner, outer_budget_seconds=self.outer, scenes=[])
        self.runtime, self.secondary = {}, []
        self.completed_scenes = self.forward_attempted = self.forward_completed = 0
        self.fit_count = self.temperature_fit_count = 0
        self.source_forward_executed = False

    def check(self):
        if self.expired.is_set() or time.monotonic()-self.started >= self.inner:
            self.expired.set(); raise TimeoutError('regis345 inner wall budget exhausted')

    def progress(self, phase, index=None, total=None, scene=None, branch=None, fragment_index=None):
        with self.lock:
            self.check()
            value = dict(status='running', stage=self.stage, seed=self.seed, regis=self.regis, phase=phase, index=index, total=total,
                scene=scene, branch=branch, fragment_index=fragment_index, fit_count=self.fit_count,
                temperature_fit_count=self.temperature_fit_count, source_forward_fragment_calls=self.forward_completed,
                elapsed_seconds=time.monotonic()-self.started, query_labels_read=False)
            write_json(self.out/'progress.json', value, replace=True)
            print('[REGIS345]', self.regis, self.stage, self.seed, phase, index, '/', total, scene or '', branch or '', flush=True)

    def expire(self):
        if self.finished.is_set(): return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            try:
                write_json(self.out/'timeout.json', dict(status='timeout', stage=self.stage, seed=self.seed, regis=self.regis,
                    elapsed_seconds=time.monotonic()-self.started, cleanup_incomplete=True))
            finally:
                os._exit(2)


@contextmanager
def preserve_runtime(torch, terminal, device='cuda:0'):
    cuda = device.startswith('cuda')
    if cuda: torch.cuda.init()
    rng = dict(python=random.getstate(), numpy=copy.deepcopy(np.random.get_state()),
               cpu=torch.get_rng_state().clone(), cuda=torch.cuda.get_rng_state(0).clone() if cuda else None)
    backend = dict(threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
        dtype=torch.get_default_dtype(), matmul=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32, cudnn_enabled=torch.backends.cudnn.enabled,
        cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        warn_only=torch.is_deterministic_algorithms_warn_only_enabled(), precision=torch.get_float32_matmul_precision())
    try:
        yield
    finally:
        errors = []
        try:
            random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['cpu'])
            if cuda: torch.cuda.set_rng_state(rng['cuda'], 0)
        except BaseException as error: errors.append('RNG: '+repr(error))
        try:
            torch.set_num_threads(backend['threads']); torch.set_float32_matmul_precision(backend['precision'])
            torch.backends.cuda.matmul.allow_tf32 = backend['matmul']; torch.backends.cudnn.allow_tf32 = backend['cudnn_tf32']
            torch.backends.cudnn.enabled = backend['cudnn_enabled']; torch.backends.cudnn.benchmark = backend['cudnn_benchmark']
            torch.backends.cudnn.deterministic = backend['cudnn_deterministic']
            torch.use_deterministic_algorithms(backend['deterministic'], warn_only=backend['warn_only'])
            if torch.get_default_dtype() != backend['dtype']: torch.set_default_dtype(backend['dtype'])
            need(torch.get_num_interop_threads() == backend['interop'], 'interop thread count changed')
        except BaseException as error: errors.append('backend: '+repr(error))
        terminal.secondary.extend(errors)
        if errors and sys.exc_info()[0] is None: raise RuntimeError('; '.join(errors))


def support_identity(root, expected, identity, ref, check, load_points):
    path = ref.safe_path(root, 'support_seal.json'); bind(path, expected); seal = read_json(path)
    inputs, files = seal['inputs'], seal['files']
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'full'
         and seal.get('query_labels_read') is False and seal.get('same_pass') is True and set(files) == SUPPORT_FILES
         and inputs.get('config') == identity['config_sha256']
         and inputs.get('checkpoint') == identity['checkpoint_sha256']
         and inputs.get('registration') == identity['registration_sha256']
         and inputs.get('extractor') == EXTRACTOR_SHA and inputs.get('cache_worker') == CACHE_WORKER_SHA
         and inputs.get('reference_plan') == GEOMETRY_REFERENCE_SHA
         and inputs.get('source_ledger') == identity['source_ledger_sha256']
         and type(inputs.get('regis')) is int and inputs['regis'] == identity['regis']
         and inputs.get('protocol') == identity['protocol_sha256'], 'support seal identity')
    members = files if load_points else SUPPORT_FILES - {'control_memory.npz', 'source_support.npz'}
    for name in members:
        check(); bind(ref.safe_path(root, name), files[name])
    manifest = read_json(ref.safe_path(root, 'manifest.json'))
    record = read_json(ref.safe_path(root, 'input_identity.json'))
    summary = read_json(ref.safe_path(root, 'summary.json'))
    need(manifest.get('status') == 'completed' and manifest.get('stage') == 'full'
         and manifest.get('regis') == identity['regis'] and manifest.get('shot') == 5 and manifest.get('seed') == SEEDS[0]
         and manifest.get('num_classes') == CLASSES and manifest.get('num_base') == 12
         and manifest.get('source_config_sha256') == identity['config_sha256']
         and manifest.get('source_checkpoint_sha256') == identity['checkpoint_sha256']
         and manifest.get('registration_sha256') == identity['registration_sha256']
         and manifest.get('source_model_state_sha256') == identity['model_state_sha256']
         and manifest.get('same_pass') is True and manifest.get('query_gt_used') is False
         and manifest.get('reference_validation_plan_sha256') == GEOMETRY_REFERENCE_SHA
         and manifest.get('train_validation_physical_room_overlap') == []
         and manifest.get('support_validation_physical_room_overlap') == []
         and record.get('inputs') == inputs and record.get('model_state_sha256') == identity['model_state_sha256']
         and record.get('regis') == identity['regis'] and record.get('shot') == 5 and record.get('seed') == SEEDS[0]
         and record.get('support_labels_authorized') is True and record.get('query_labels_read') is False
         and record.get('same_pass') is True and record.get('source_model_update_count') == 0
         and summary.get('completed') is True and summary.get('engineering_passed') is True
         and summary.get('stage') == 'full' and summary.get('regis') == identity['regis']
         and summary.get('support_seal_sha256') == expected,
         'support manifest/summary identity')
    if not load_points:
        bind(path, expected); return seal
    source = ref.checked_npz(ref.safe_path(root, 'source_support.npz'), files['source_support.npz'])
    bank = ref.checked_npz(ref.safe_path(root, 'control_memory.npz'), files['control_memory.npz'])
    labels, rooms, counts = support_arrays(source, bank, manifest)
    need(manifest.get('control_nodes') == len(labels)
         and manifest.get('physical_room_counts_by_class') == {str(i): int(counts[i]) for i in range(CLASSES)},
         'support manifest counts')
    bind(path, expected)
    return source, labels, rooms, counts, seal


def validate_models(selection, models, cal):
    need(selection.get('projection_sha256') == PROJECTION_SHA and selection.get('query_labels_read') is False
         and selection.get('source_model_saw_support') is True
         and selection.get('selection_is_unbiased_evaluation') is False, 'selection metadata')
    need(selection.get('any_nonzero') == cal.validate_selection(selection['variants']), 'selection decision')
    keys = {'W', 'zero_B', 'zero_lambda_abs', 'zero_residual'}
    for variant in VARIANTS:
        keys.update(variant + suffix for suffix in ('_B', '_fitted', '_lambda_abs', '_residual'))
    need(set(models) == keys, 'model inventory')
    W = models['W']
    need(W.dtype == np.float64 and W.shape == (DIM, WIDTH) and np.isfinite(W).all()
         and hashlib.sha256(np.ascontiguousarray(W).tobytes()).hexdigest() == PROJECTION_SHA, 'model projection')
    for name in ('zero',) + VARIANTS:
        B = models[name+'_B']; fitted = True if name == 'zero' else selection['variants'][name]['alpha'] != 0.
        if name != 'zero':
            flag = models[name+'_fitted']
            need(flag.shape == () and flag.dtype == np.bool_ and bool(flag) == fitted, 'model fit flag')
        width = DIM if name == 'linear' else WIDTH
        need(B.dtype == np.float64 and B.shape == ((width if fitted else 0), CLASSES) and np.isfinite(B).all(), 'model B')
        penalty, residual = models[name+'_lambda_abs'], models[name+'_residual']
        need(penalty.shape == residual.shape == () and penalty.dtype == residual.dtype == np.float64
             and np.isfinite(penalty) and np.isfinite(residual)
             and ((float(penalty) > 0 and 0 <= float(residual) <= 1e-8) if fitted
                  else (float(penalty) == 0 and float(residual) == 0)), 'model fit diagnostics')


def selection_seal(root, expected, expected_inputs, ref, cal, check):
    path = ref.safe_path(root, 'selection_seal.json'); bind(path, expected); seal = read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'select'
         and seal.get('seed') == SEEDS[0] and seal.get('query_labels_read') is False
         and seal.get('inputs') == expected_inputs and set(seal['files']) == SELECTION_FILES, 'selection seal identity')
    # The support OOF archive contains labels and is not opened during query inference.
    for name in SELECTION_FILES - {'support_oof.npz'}:
        check(); bind(ref.safe_path(root, name), seal['files'][name])
    summary = read_json(ref.safe_path(root, 'summary.json'))
    need(summary.get('completed') is True and summary.get('engineering_passed') is True
         and summary.get('stage') == 'select' and summary.get('regis') == expected_inputs['regis']
         and summary.get('source_ledger_sha256') == expected_inputs['source_ledger']
         and summary.get('plan_sha256') == expected_inputs['plan']
         and summary.get('selection_seal_sha256') == expected,
         'selection summary identity')
    selection = read_json(ref.safe_path(root, 'selection.json'))
    models = ref.checked_npz(ref.safe_path(root, 'models.npz'), seal['files']['models.npz'])
    validate_models(selection, models, cal); bind(path, expected)
    return selection, models, seal


def validate_plan(plan, identity):
    need(plan.get('schema_version') == 1 and plan.get('partition') == 'full_validation_fixed'
         and plan.get('split') == 'val' and plan.get('source_seeds') == list(SEEDS)
         and plan.get('official_index_sha256') == INDEX_SHA and plan.get('official_scene_count') == 312
         and plan.get('num_classes') == CLASSES and plan.get('num_base') == 12
         and plan.get('checkpoint_sha256') == identity['checkpoint_sha256']
         and plan.get('config_sha256') == identity['config_sha256']
         and plan.get('model_state_sha256') == identity['model_state_sha256']
         and plan.get('model_state_tensor_count') == identity['model_state_tensor_count']
         and plan.get('registration_sha256') == identity['registration_sha256']
         and plan.get('regis') == identity['regis'] and plan.get('registration') == identity['regis']
         and plan.get('shot') == 5 and plan.get('main_candidate') == 'linear'
         and plan.get('protocol_sha256') == identity['protocol_sha256']
         and plan.get('source_ledger_sha256') == identity['source_ledger_sha256']
         and plan.get('allowed_support_split') == 'train' and plan.get('train_validation_physical_room_overlap') == []
         and plan.get('support_physical_room_overlap') == [] and plan.get('historical_validation_exposure') is True
         and plan.get('blind_test') is False
         and plan.get('extractor_sha256') == EXTRACTOR_SHA and plan.get('geometry_reference_plan_sha256') == GEOMETRY_REFERENCE_SHA
         and plan.get('labels_read') is False and plan.get('selection_used_labels') is False
         and plan.get('selection_used_predictions') is False and plan.get('data_root') == identity['data_root'],
         'regis345 query plan identity')
    rows = plan['scenes']; need(isinstance(rows, list) and len(rows) == 312, 'query scene count')
    names = [row['scene'] for row in rows]
    need(names == sorted(names) and len(set(names)) == 312 and SMOKE_SCENE in names
         and all(re.fullmatch(r'scene\d{4}_\d{2}', name) for name in names), 'query scene inventory')
    train_rooms = plan['train_physical_rooms']
    need(isinstance(train_rooms, list) and len(train_rooms) == len(set(train_rooms))
         and all(re.fullmatch(r'scene\d{4}', room) for room in train_rooms)
         and not set(train_rooms) & {name[:9] for name in names}, 'train/query physical room identity')
    data_root = PurePosixPath(plan['data_root']); need(data_root.is_absolute(), 'query data root')
    for row in rows:
        scene, n = row['scene'], row['points']
        need(row['physical_room'] == scene[:9] and type(n) is int and n > 0
             and set(row['geometry']) == {'coord', 'color', 'normal'}, 'query scene axes')
        for kind, item in row['geometry'].items():
            need(item['path'] == str(data_root/'val'/scene/(kind+'.npy')) and item['shape'] == [n, 3]
                 and item['dtype'] in ('float32', 'float64', 'uint8') and type(item['bytes']) is int and item['bytes'] > 0
                 and isinstance(item['sha256'], str) and re.fullmatch(r'[0-9a-f]{64}', item['sha256']),
                 'query geometry identity')
    return rows


def verify_geometry(row, check):
    result = {}
    for kind in ('coord', 'color', 'normal'):
        check(); item = row['geometry'][kind]; path = Path(item['path'])
        need(path.is_file() and not path.is_symlink() and path.stat().st_size == item['bytes'], 'geometry file identity')
        bind(path, item['sha256']); result[kind] = item['sha256']
    return result


def validate_extraction(extracted, scene, seed, io):
    need(set(extracted) == {'point_id', 'coord', 'feat', 'prob', 'timings', 'checks'}, 'extractor return schema')
    ids = extracted['point_id']; n = len(ids)
    need(n > 0 and ids.dtype == np.int64 and np.array_equal(ids, np.arange(n, dtype=np.int64)), 'raw point axis')
    need(extracted['coord'].dtype == np.float32 and extracted['coord'].shape == (n, 3)
         and np.isfinite(extracted['coord']).all() and extracted['feat'].dtype == np.float32
         and extracted['feat'].shape == (n, DIM), 'raw coordinate/feature axes')
    checks, timing = extracted['checks'], extracted['timings']
    need(checks['query_gt_loaded'] is False and checks['same_forward'] is True and checks['amp'] is False
         and checks['point_id_is_raw_row'] is True and checks['raw_points'] == n
         and checks['scene_seed'] == io.stable_seed(seed, 'val', scene) and checks['min_point_visits'] >= 1
         and checks['max_point_visits'] >= checks['min_point_visits'] and checks['original_mapping'] in ('identity', 'inverse')
         and timing['fragments'] > 0, 'source extractor checks')
    return {key: extracted[key] for key in ('point_id', 'coord', 'feat', 'prob')}


def probability_hashes(probs):
    need(sys.byteorder == 'little' and isinstance(probs, np.ndarray) and probs.dtype == np.float32
         and probs.ndim == 3 and probs.shape[0] == len(BRANCHES) and probs.shape[2] == CLASSES
         and probs.flags.c_contiguous, 'expected little-endian C-contiguous FP32 branch probabilities')
    return {branch: hashlib.sha256(memoryview(probs[index]).cast('B')).hexdigest()
            for index, branch in enumerate(BRANCHES)}


def predict_and_save(out, scene, extracted, geometry, selection, models, cal, op, torch, terminal, device):
    query = {key: extracted[key] for key in ('point_id', 'coord', 'feat', 'prob')}
    started = time.perf_counter(); probs, pred, checks, costs = cal.predict_scene(
        scene, query, selection, models, op, torch, terminal, device)
    n = len(query['point_id'])
    need(probs.shape == (len(BRANCHES), n, CLASSES) and probs.dtype == np.float32
         and pred.shape == (len(BRANCHES), n) and pred.dtype == np.uint8
         and all(np.array_equal(pred[i], probs[i].argmax(1)) for i in range(len(BRANCHES))), 'prediction axes')
    hashes = probability_hashes(probs)
    info = dict(algorithm='sha256', dtype='float32', byte_order='little', order='C', shape=[n, CLASSES],
                branches=list(BRANCHES), scope='each branch raw probability bytes')
    checks = dict(adapter_checks=checks, source_extraction=extracted['checks'], probability_sha256=hashes,
        probability_hash_format=info, geometry_sha256=geometry, full_probability_saved=False,
        source_model_forward_executed=terminal.source_forward_executed, source_forward_scope='source extraction pipeline',
        adapter_forward_scope='fixed adapter only; no source model forward', query_labels_read=False)
    paths = dict(prediction='predictions_'+scene+'.npz', sample='sample_'+scene+'.npz', checks='checks_'+scene+'.json')
    tick = time.perf_counter(); terminal.check()
    write_npz(out/paths['prediction'], dict(scene=np.asarray(scene), point_id=query['point_id'].copy(),
                                             pred=pred, branches=np.asarray(BRANCHES)))
    write_npz(out/paths['sample'], dict(scene=np.asarray(scene), point_id=query['point_id'][:16].copy(),
                                         prob=probs[:, :16].copy(), branches=np.asarray(BRANCHES)))
    write_json(out/paths['checks'], checks)
    costs['save_seconds'] = time.perf_counter()-tick; costs['prediction_wall_seconds'] = time.perf_counter()-started
    terminal.check()
    return dict(scene=scene, points=n, paths=paths, sha256={key: sha(out/path) for key, path in paths.items()},
                invalid_feature_count=checks['adapter_checks']['invalid_feature_count']), costs


def scene_loop(out, rows, extractor, io, seed, selection, models, cal, op, torch, terminal, identity, device='cuda:0'):
    records = []
    for index, row in enumerate(rows):
        started = time.perf_counter(); scene = row['scene']
        attempted_before, completed_before = terminal.forward_attempted, terminal.forward_completed
        terminal.cost['active_scene'] = dict(scene=scene, status='running')
        try:
            terminal.progress('scene', index, len(rows), scene=scene)
            tick = time.perf_counter(); geometry = verify_geometry(row, terminal.check)
            geometry_before = time.perf_counter()-tick
            before = extractor.sha256_model(); need(before == identity['model_state_sha256'], 'source model SHA before scene')
            need(not extractor.model.training and not any(p.requires_grad for p in extractor.model.parameters()),
                 'source model must remain frozen/eval')
            def before_forward(_module, _inputs):
                terminal.check(); terminal.forward_attempted += 1; terminal.source_forward_executed = True
                terminal.cost['active_scene']['source_forward_attempted'] = terminal.forward_attempted-attempted_before
            def after_forward(_module, _inputs, _output):
                terminal.forward_completed += 1
                terminal.cost['active_scene']['source_forward_fragment_calls'] = terminal.forward_completed-completed_before
                terminal.progress('fragment', index, len(rows), scene=scene,
                                  fragment_index=terminal.forward_completed-completed_before)
            pre = extractor.model.register_forward_pre_hook(before_forward)
            post = extractor.model.register_forward_hook(after_forward)
            try:
                tick = time.perf_counter(); extracted = extractor.extract_scene(scene, split='val')
                extraction_wall = time.perf_counter()-tick
            finally:
                pre.remove(); post.remove(); after = extractor.sha256_model()
                if after != before or after != identity['model_state_sha256']:
                    terminal.secondary.append('source model changed during scene '+scene)
                    if sys.exc_info()[0] is None: raise ValueError('source model SHA after scene')
            query = validate_extraction(extracted, scene, seed, io)
            need(len(query['point_id']) == row['points'], 'extraction point count differs from plan')
            tick = time.perf_counter(); need(verify_geometry(row, terminal.check) == geometry, 'geometry changed during extraction')
            geometry_after = time.perf_counter()-tick
            fragments = terminal.forward_completed-completed_before
            need(fragments == extracted['timings']['fragments'] and fragments > 0, 'actual source fragment count mismatch')
            record, cost = predict_and_save(out, scene, extracted, geometry, selection, models, cal, op, torch, terminal, device)
            cost.update(scene=scene, extraction_wall_seconds=extraction_wall, extractor_timings=extracted['timings'],
                geometry_verify_before_seconds=geometry_before, geometry_verify_after_seconds=geometry_after,
                source_forward_fragment_calls=fragments, source_model_state_before=before, source_model_state_after=after,
                scene_wall_seconds=time.perf_counter()-started)
            terminal.cost['scenes'].append(cost); terminal.completed_scenes += 1
            terminal.cost.pop('active_scene', None); records.append(record)
            terminal.progress('scene_predictions', index+1, len(rows), scene=scene)
            del query, extracted
        except BaseException as error:
            terminal.cost.setdefault('active_scene', dict(scene=scene)).update(status='failed', error=repr(error),
                source_forward_attempted=terminal.forward_attempted-attempted_before,
                source_forward_fragment_calls=terminal.forward_completed-completed_before)
            raise
    return records


def verify_output(out, stage, seed, inputs, expected_scenes, ref, cal):
    name = 'selection_seal.json' if stage == 'select' else 'prediction_seal.json'
    seal = read_json(ref.safe_path(out, name))
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == stage
         and seal.get('seed') == seed and seal.get('inputs') == inputs and seal.get('query_labels_read') is False,
         'output seal identity')
    files = seal['files']
    need({p.name for p in out.iterdir() if p.is_file() and p.name not in MUTABLE} == set(files), 'output inventory')
    for member, digest in files.items(): bind(ref.safe_path(out, member), digest)
    if stage == 'select':
        need(set(files) == SELECTION_FILES, 'selection file inventory')
        selection = read_json(ref.safe_path(out, 'selection.json'))
        models = ref.checked_npz(ref.safe_path(out, 'models.npz'), files['models.npz'])
        validate_models(selection, models, cal)
    else:
        rows = seal['scene_predictions']
        need(tuple(seal['branches']) == BRANCHES and seal.get('evaluation_performed') is False
             and seal.get('no_full_probability_saved') is True and [r['scene'] for r in rows] == expected_scenes,
             'prediction output identity')
        expected_files = {'input_identity.json', 'runtime.json', 'cost.json'}
        for row in rows:
            need(set(row['paths']) == {'prediction', 'sample', 'checks'} and set(row['sha256']) == set(row['paths'])
                 and all(files[path] == row['sha256'][key] for key, path in row['paths'].items()), 'scene artifact binding')
            expected_files.update(row['paths'].values())
            with np.load(str(ref.safe_path(out, row['paths']['prediction'])), allow_pickle=False) as data:
                need(set(data.files) == {'scene', 'point_id', 'pred', 'branches'} and str(data['scene']) == row['scene']
                     and tuple(data['branches']) == BRANCHES and data['pred'].dtype == np.uint8
                     and data['pred'].shape == (len(BRANCHES), row['points']) and np.all(data['pred'] < CLASSES)
                     and np.array_equal(data['point_id'], np.arange(row['points'], dtype=np.int64)), 'prediction output axes')
            with np.load(str(ref.safe_path(out, row['paths']['sample'])), allow_pickle=False) as data:
                need(set(data.files) == {'scene', 'point_id', 'prob', 'branches'} and str(data['scene']) == row['scene']
                     and tuple(data['branches']) == BRANCHES and data['prob'].dtype == np.float32
                     and data['prob'].shape == (len(BRANCHES), min(16, row['points']), CLASSES)
                     and np.array_equal(data['point_id'], np.arange(min(16, row['points']), dtype=np.int64)), 'sample axes')
            checks = read_json(ref.safe_path(out, row['paths']['checks']))
            need(checks.get('full_probability_saved') is False and checks.get('query_labels_read') is False
                 and checks.get('source_model_forward_executed') is True
                 and set(checks['probability_sha256']) == set(BRANCHES)
                 and all(re.fullmatch(r'[0-9a-f]{64}', value) for value in checks['probability_sha256'].values()),
                 'scene checks')
        need(set(files) == expected_files, 'prediction file inventory')
    return seal


def execute(args, terminal):
    check, out = terminal.check, terminal.out
    need(args.seed == SEEDS[0] if args.stage in ('select', 'smoke') else args.seed in SEEDS,
         'invalid seed for phase')
    need((args.selection_dir is None and args.selection_seal_sha256 is None) if args.stage == 'select'
         else (args.selection_dir is not None and args.selection_seal_sha256 is not None),
         'selection directory and seal only required for query')
    for value in (args.source_ledger_sha256, args.plan_sha256, args.worker_sha256, args.support_seal_sha256):
        need(valid_digest(value), 'invalid external phase SHA-256')
    if args.selection_seal_sha256 is not None:
        need(valid_digest(args.selection_seal_sha256), 'invalid selection seal SHA-256')
    identity = source_identity(args.source_ledger, args.source_ledger_sha256, args.regis)
    need(Path(args.config).resolve() == Path(identity['config_path']).resolve()
         and Path(args.checkpoint).resolve() == Path(identity['checkpoint_path']).resolve(), 'CLI source paths differ from ledger')
    paths = dict(plan=Path(args.plan), protocol=Path(args.protocol), worker=Path(__file__),
        source_ledger=Path(args.source_ledger), extractor=Path(args.extractor),
        config=Path(args.config), checkpoint=Path(args.checkpoint), registration=Path(identity['registration_path']),
        calibration_worker=Path(args.calibration_worker), cache_worker=Path(args.cache_worker),
        random_core=Path(args.random_core), calibration_core=Path(args.calibration_core))
    inputs = dict(plan=args.plan_sha256, protocol=identity['protocol_sha256'], worker=args.worker_sha256,
        source_ledger=args.source_ledger_sha256, regis=args.regis, extractor=EXTRACTOR_SHA,
        config=identity['config_sha256'], checkpoint=identity['checkpoint_sha256'],
        calibration_worker=CALIBRATION_WORKER_SHA, cache_worker=CACHE_WORKER_SHA,
        random_core=RANDOM_CORE_SHA, calibration_core=CALIBRATION_CORE_SHA, support_seal=args.support_seal_sha256,
        projection_reference_seal=PROJECTION_SEAL_SHA, projection_reference_models=PROJECTION_MODELS_SHA,
        source_model_state=identity['model_state_sha256'], registration=identity['registration_sha256'])
    for key, path in paths.items():
        check(); bind(path, inputs[key]); need(not overlaps(out, path), 'output overlaps immutable input')
    for path in (args.support_dir, args.projection_reference_dir, args.selection_dir):
        if path is not None: need(not overlaps(out, path), 'output overlaps sealed input')
    ref = module_at(paths['cache_worker'], CACHE_WORKER_SHA, '_regis345_cache')
    cal = module_at(paths['calibration_worker'], CALIBRATION_WORKER_SHA, '_regis345_calibration_worker')
    plan = read_json(paths['plan']); rows = validate_plan(plan, identity)
    need(not overlaps(out, plan['data_root']), 'output overlaps raw data')
    selected_rows = rows if args.stage == 'full' else [row for row in rows if row['scene'] == SMOKE_SCENE]
    expected_scenes = [] if args.stage == 'select' else [row['scene'] for row in selected_rows]
    support_data = support_identity(args.support_dir, args.support_seal_sha256, identity, ref, check,
                                    args.stage == 'select')
    import torch
    terminal.torch = torch
    with preserve_runtime(torch, terminal):
        with ref.runtime_scope(torch, terminal):
            random_core, calibration_core = load_cores(paths['random_core'], paths['calibration_core'])
            if args.stage == 'select':
                source, labels, rooms, counts, _ = support_data
                need(set(rooms.tolist()).issubset(set(plan['train_physical_rooms']))
                     and not set(rooms.tolist()) & {row['physical_room'] for row in rows},
                     'support not in train or overlaps query physical rooms')
                W = load_projection(args.projection_reference_dir, ref, check)
                terminal.runtime.update(computation='FP64 whole-room OOF ridge and continuous temperature selection',
                                        source_model_forward_executed=False, source_forward_executed=False)
                selection, oof, models = run_selection(source, labels, rooms, W, random_core, calibration_core, terminal)
                validate_models(selection, models, cal)
                need(terminal.fit_count == 9*len(np.unique(rooms))+1+sum(bool(models[v+'_fitted']) for v in VARIANTS),
                     'closed-form fit count')
                write_json(out/'selection.json', selection); write_npz(out/'support_oof.npz', oof)
                write_npz(out/'models.npz', models)
                write_json(out/'input_identity.json', dict(inputs=inputs, source_model_state_sha256=identity['model_state_sha256'],
                    regis=args.regis, shot=5, seed=SEEDS[0], support_labels_authorized=True, query_labels_read=False,
                    support_nodes=len(labels), physical_rooms=len(np.unique(rooms)),
                    support_room_counts_by_class=counts.tolist(), support_query_room_overlap=0,
                    source_model_saw_support=True, source_model_update_count=0))
                result = dict(support_nodes=len(labels), physical_rooms=len(np.unique(rooms)), scene_count=0,
                              support_seal_sha256=args.support_seal_sha256)
            else:
                selection, models, selection_record = selection_seal(args.selection_dir, args.selection_seal_sha256,
                                                                      inputs, ref, cal, check)
                inputs = dict(inputs, selection_seal=args.selection_seal_sha256)
                io = module_at(paths['extractor'], EXTRACTOR_SHA, '_regis345_extractor')
                tick = time.perf_counter()
                extractor = io.FrozenExtractor(str(paths['config']), str(paths['checkpoint']), device='cuda:0', seed=args.seed)
                need(extractor.regis == identity['regis'] and extractor.shot == 5 and extractor.seed == args.seed
                     and extractor.num_classes == CLASSES and extractor.num_base == 12
                     and extractor.support_manifest['sha256'] == identity['registration_sha256']
                     and Path(extractor.support_manifest['path']).resolve() == paths['registration'].resolve()
                     and Path(extractor.root).resolve() == Path(identity['source_root']).resolve()
                     and Path(extractor.data_root).resolve() == Path(plan['data_root']).resolve(), 'source extractor identity')
                need(not overlaps(out, extractor.data_root), 'output overlaps raw dataset')
                extractor._ensure_model()
                need(extractor.sha256_model() == identity['model_state_sha256']
                     and len(extractor.model.state_dict()) == identity['model_state_tensor_count'], 'source model state')
                need(not extractor.model.training and not any(p.requires_grad for p in extractor.model.parameters()),
                     'source model must remain frozen/eval')
                terminal.cost['model_load_and_hash_seconds'] = time.perf_counter()-tick
                terminal.runtime.update(computation='FP32 frozen source extraction; FP64 fixed ridge and calibrated fusion',
                                        inference_seed=args.seed, source_model_forward_executed=False,
                                        source_forward_executed=False)
                write_json(out/'input_identity.json', dict(inputs=inputs, inference_seed=args.seed,
                    source_model_state_sha256=identity['model_state_sha256'], regis=args.regis, shot=5, source_model_saw_support=True,
                    support_point_labels_read=False, support_registration_metadata_read=True, query_labels_read=False,
                    shared_source_extraction_for_all_branches=True, historical_validation_exposure=True, blind_test=False))
                records = scene_loop(out, selected_rows, extractor, io, args.seed, selection, models, cal,
                                     calibration_core, torch, terminal, identity)
                need(extractor.sha256_model() == identity['model_state_sha256'], 'source model changed')
                result = dict(scene_count=len(records), support_seal_sha256=args.support_seal_sha256,
                              selection_seal_sha256=args.selection_seal_sha256)
    need(not terminal.secondary, 'runtime restoration failed: '+'; '.join(terminal.secondary))
    terminal.runtime.update(source_forward_executed=terminal.source_forward_executed,
                            source_model_forward_executed=terminal.source_forward_executed)
    write_json(out/'runtime.json', terminal.runtime)
    for key, path in paths.items(): check(); bind(path, inputs[key])
    support_identity(args.support_dir, args.support_seal_sha256, identity, ref, check, False)
    if args.stage == 'select':
        for name, digest in support_data[-1]['files'].items(): check(); bind(ref.safe_path(args.support_dir, name), digest)
        bind(ref.safe_path(args.projection_reference_dir, 'selection_seal.json'), PROJECTION_SEAL_SHA)
        bind(ref.safe_path(args.projection_reference_dir, 'models.npz'), PROJECTION_MODELS_SHA)
    else:
        bind(ref.safe_path(args.selection_dir, 'selection_seal.json'), args.selection_seal_sha256)
        for name in SELECTION_FILES - {'support_oof.npz'}:
            check(); bind(ref.safe_path(args.selection_dir, name), selection_record['files'][name])
    terminal.cost.update(elapsed_before_seal_seconds=time.monotonic()-terminal.started,
        fit_count=terminal.fit_count, closed_form_solve_count=terminal.fit_count,
        temperature_fit_count=terminal.temperature_fit_count, source_model_update_count=0,
        source_model_forward_executed=terminal.source_forward_executed, source_forward_attempted=terminal.forward_attempted,
        source_forward_fragment_calls=terminal.forward_completed, query_labels_read=False, batch_size=BATCH,
        amp=False, tf32=False, full_probability_saved=False)
    write_json(out/'cost.json', terminal.cost)
    files = sorted(path.name for path in out.iterdir() if path.is_file() and path.name not in MUTABLE)
    seal = dict(schema_version=1, status='sealed', stage=args.stage, seed=args.seed, inputs=inputs,
                files={name: sha(out/name) for name in files}, query_labels_read=False)
    if args.stage != 'select':
        seal.update(branches=list(BRANCHES), scene_predictions=records, evaluation_performed=False,
                    formal_eligible=False, no_full_probability_saved=True)
    name = 'selection_seal.json' if args.stage == 'select' else 'prediction_seal.json'
    write_json(out/name, seal); verify_output(out, args.stage, args.seed, inputs, expected_scenes, ref, cal)
    result['selection_seal_sha256' if args.stage == 'select' else 'prediction_seal_sha256'] = sha(out/name)
    return result, inputs, expected_scenes, ref, cal


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', required=True, choices=('select', 'smoke', 'full'))
    ap.add_argument('--seed', type=int, choices=SEEDS, default=SEEDS[0])
    ap.add_argument('--regis', type=int, choices=(3, 4, 5), required=True)
    for key in ('source-ledger', 'source-ledger-sha256', 'plan-sha256', 'support-dir', 'support-seal-sha256',
                'plan', 'protocol', 'worker-sha256', 'extractor',
                'config', 'checkpoint', 'calibration-worker', 'cache-worker', 'random-core', 'calibration-core',
                'projection-reference-dir', 'out-dir'):
        ap.add_argument('--'+key, required=True)
    ap.add_argument('--selection-dir'); ap.add_argument('--selection-seal-sha256')
    return ap


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required'); out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, args.stage, args.seed, args.regis, started=_ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, terminal.inner-(time.monotonic()-terminal.started)), terminal.expire)
    timer.daemon = True; timer.start(); result, inputs, scenes, ref, cal, error = {}, {}, [], None, None, None
    try:
        terminal.check(); result, inputs, scenes, ref, cal = execute(args, terminal); terminal.check()
        verify_output(out, args.stage, args.seed, inputs, scenes, ref, cal)
    except BaseException as problem:
        error = TimeoutError('regis345 inner wall budget exhausted') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem: error.__traceback__ = problem.__traceback__
        try:
            terminal.cost.update(partial=True, elapsed_seconds=time.monotonic()-terminal.started,
                fit_count=terminal.fit_count, temperature_fit_count=terminal.temperature_fit_count,
                source_model_forward_executed=terminal.source_forward_executed,
                source_forward_attempted=terminal.forward_attempted, source_forward_fragment_calls=terminal.forward_completed)
            write_json(out/'failure_cost.json', terminal.cost)
        except BaseException as secondary: terminal.secondary.append('failure cost: '+repr(secondary))
    finally:
        timer.cancel(); ok = error is None and not terminal.secondary
        summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
            completed=ok, stage=args.stage, seed=args.seed, regis=args.regis, engineering_passed=ok,
            source_ledger_sha256=args.source_ledger_sha256, plan_sha256=args.plan_sha256,
            support_seal_sha256=args.support_seal_sha256, fit_count=terminal.fit_count,
            closed_form_solve_count=terminal.fit_count, temperature_fit_count=terminal.temperature_fit_count,
            source_model_forward_executed=terminal.source_forward_executed, source_model_update_count=0,
            source_forward_attempted=terminal.forward_attempted, source_forward_fragment_calls=terminal.forward_completed,
            scene_count=result.get('scene_count', terminal.completed_scenes), query_labels_read=False,
            evaluation_performed=False, formal_eligible=False, automatic_next_stage=False,
            elapsed_seconds=time.monotonic()-terminal.started, secondary_errors=terminal.secondary)
        if args.selection_seal_sha256 is not None: summary['selection_seal_sha256'] = args.selection_seal_sha256
        if error is not None:
            summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        try:
            for name in ('summary.json', 'run.json', 'progress.json'): write_json(out/name, summary, replace=True)
        finally:
            terminal.finished.set()
    return 0 if ok else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
