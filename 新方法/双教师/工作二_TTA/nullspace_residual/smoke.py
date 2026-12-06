#!/usr/bin/env python3
"""N16-A single-fold engineering worker. Dispatch owns allocation and real launch."""
import time
_ENTRY = time.monotonic()
import argparse
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import traceback
from types import ModuleType
import zipfile
import numpy as np

sys.dont_write_bytecode = True
ROWS, SCANS, ROOMS, CLASSES, BASE, DIM, WIDTH = 7135, 237, 191, 57, 12, 256, 16
INNER, SEEDS = 180, (42, 43)
BRANCHES = ('unconstrained', 'random_null', 'base_KL', 'base_null')
SOURCE_SHA = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
HEAD_SHA = 'eb792525afa0d023934130c2527707392c77f45579bb2ab2b477b14381d63944'
HEAD_BYTES = 1111152
EXCLUDED = {'summary.json', 'run.json', 'progress.json', 'prediction_seal.json'}
LIMITATIONS = [
    'The fixed source backbone and support-conditioned head already saw the complete support set.',
    'This fold isolates the additional residual only; it is not unseen-room generalization of the full pipeline.',
    'Seeds 42/43 randomize residual features, not source inference; formal two-source-seed evaluation has not run.',
    'Mean-feature readout is not per-visit adaptation or backbone adaptation.',
    'ZIP skips can decompress uninterpreted held bytes; held label values are never interpreted here.',
    'Output freedom differs across projections; engineering completion is not effectiveness evidence.',
]


def need(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        result = {key: data[key] for key in data.files}
    need(all(value.dtype.kind != 'O' for value in result.values()), 'object array forbidden')
    return result


def array(value):
    if hasattr(value, 'detach'):
        return value.detach().cpu().contiguous().numpy()
    return np.asarray(value)


def pack_tree(value):
    """Lossless CPU tree in a no-pickle NPZ; schema also describes scalar types."""
    arrays = {}
    def visit(item):
        if isinstance(item, dict):
            need(all(isinstance(k, str) for k in item), 'state dictionary keys must be strings')
            return {'dict': {key: visit(item[key]) for key in sorted(item)}}
        if isinstance(item, (list, tuple)):
            return {'tuple' if isinstance(item, tuple) else 'list': [visit(x) for x in item]}
        if item is None:
            return {'none': True}
        v = array(item)
        need(v.dtype.kind in 'biufcUS' and (v.dtype.kind not in 'fc' or np.isfinite(v).all()), 'nonfinite/object state')
        key = 'array_%04d' % len(arrays)
        arrays[key] = v.copy()
        return {'array': key, 'scalar': not isinstance(item, (np.ndarray, np.generic)) and not hasattr(item, 'detach')}
    structure = visit(value)
    arrays['_structure_json'] = np.asarray(json.dumps(structure, sort_keys=True, allow_nan=False))
    return arrays


def unpack_tree(arrays):
    def visit(node):
        if 'dict' in node:
            return {key: visit(v) for key, v in node['dict'].items()}
        for kind in ('list', 'tuple'):
            if kind in node:
                items = [visit(v) for v in node[kind]]
                return tuple(items) if kind == 'tuple' else items
        if 'none' in node:
            return None
        value = arrays[node['array']].copy()
        return value.item() if node['scalar'] else value
    return visit(json.loads(str(arrays['_structure_json'])))


def fingerprint(value):
    if not isinstance(value, (dict, list, tuple, np.ndarray, np.generic, str, int, float, bool, type(None))) and not hasattr(value, 'detach'):
        value = vars(value)
    digest = hashlib.sha256()
    for key, v in sorted(pack_tree(value).items()):
        digest.update(key.encode()); digest.update(v.dtype.str.encode())
        digest.update(str(v.shape).encode()); digest.update(v.tobytes())
    return digest.hexdigest()


def compact(value):
    if isinstance(value, dict):
        return {str(k): compact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) > 12:
            return dict(length=len(value), first=[compact(v) for v in value[:2]], last=[compact(v) for v in value[-2:]])
        return [compact(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    v = array(value)
    if v.size <= 12:
        return v.tolist()
    return dict(shape=list(v.shape), dtype=str(v.dtype), first=v.reshape(-1)[:3].tolist(), last=v.reshape(-1)[-3:].tolist())


def write_file(path, value, arrays=False, replace=False):
    path = Path(path)
    if arrays:
        need(all(isinstance(v, np.ndarray) and v.dtype.kind != 'O' for v in value.values()), 'NPZ arrays only; no pickle')
    target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('xb' if arrays else 'x', **({} if arrays else {'encoding': 'utf-8'})) as stream:
        if arrays:
            np.savez(stream, **value)
        else:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
        stream.flush(); os.fsync(stream.fileno())
    if replace:
        os.replace(target, path)


class Terminal:
    def __init__(self, out, budget=INNER, started=None):
        self.out, self.budget = Path(out), budget
        self.started = time.monotonic() if started is None else started
        self.lock, self.expired = threading.RLock(), threading.Event()
        self.finished, self.secondary, self.cost = False, [], {}

    def check(self):
        need(not self.finished, 'terminal already finished')
        if self.expired.is_set() or time.monotonic() - self.started >= self.budget:
            raise TimeoutError('N16-A inner180 budget exhausted')

    def put(self, name, value, arrays=False, cleanup=False):
        with self.lock:
            need(Path(name).name == name and name not in EXCLUDED, 'immutable artifact name')
            if not cleanup:
                self.check()
            write_file(self.out / name, value, arrays)

    def progress(self, phase, index=0):
        with self.lock:
            self.check()
            write_file(self.out / 'progress.json', dict(status='running', phase=phase, index=index, total=8), replace=True)

    def expire(self, interrupt=None):
        # Request the normal finally path. The dispatcher's 210s limit handles a stuck CUDA call.
        with self.lock:
            if self.finished:
                return
            self.expired.set()
        if interrupt is None:
            import _thread
            interrupt = _thread.interrupt_main
        interrupt()

    def finish(self, result, error=None):
        with self.lock:
            if self.finished:
                return False
            if error is None:
                try:
                    self.check()
                    need(result.get('decision') == 'engineering_only' and result.get('fit_count') == 8,
                         'incomplete engineering result')
                    verify_seal(self.out)
                except BaseException as problem:
                    error = problem
            ok = error is None and not self.secondary
            record = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                          completed=ok, decision='engineering_only' if ok else 'stop', engineering_passed=ok,
                          automatic_next_stage=False, method_success=False, formal_eligible=False,
                          held_labels_interpreted=False, held_evaluation=False, query_labels_read=False,
                          unlock_locked_validation=False, elapsed_seconds=time.monotonic() - self.started,
                          secondary_errors=self.secondary.copy(), limitations=LIMITATIONS)
            if error is not None:
                record['primary_error'] = dict(type=type(error).__name__, message=str(error),
                    traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
            failures = []
            for name in ('summary.json', 'run.json', 'progress.json'):
                try:
                    write_file(self.out / name, record, replace=True)
                except BaseException as problem:
                    failures.append(name + ': ' + repr(problem))
            if failures:
                self.secondary.extend(failures)
                record.update(status='failed', completed=False, decision='stop', engineering_passed=False,
                              secondary_errors=self.secondary.copy())
                for name in ('summary.json', 'run.json', 'progress.json'):
                    try:
                        write_file(self.out / name, record, replace=True)
                    except BaseException as problem:
                        print('terminal write failure: ' + repr(problem), file=sys.stderr, flush=True)
            self.finished = True
            return bool(record['completed'])


def verify_seal(out):
    out = Path(out)
    receipt = json.loads((out / 'prediction_seal.json').read_text(encoding='utf-8'))
    need(receipt['status'] == 'sealed' and receipt['fit_count'] == 8 and not receipt['held_labels_interpreted'], 'prediction seal metadata')
    need(set(receipt['files']).isdisjoint(EXCLUDED), 'mutable files in prediction seal')
    for name, digest in receipt['files'].items():
        need(Path(name).name == name and not (out / name).is_symlink(), 'unsafe sealed path')
        need(sha(out / name) == digest, 'sealed artifact changed: ' + name)
    actual = {p.name for p in out.iterdir() if p.name not in EXCLUDED}
    need(actual == set(receipt['files']), 'unsealed artifact present')
    return receipt


def bind_inputs(paths, expected):
    actual = {key: sha(path) for key, path in paths.items()}
    need(actual == expected, 'frozen input/code/protocol SHA mismatch')
    return actual


def validate_source(source, bank, meta):
    need(set(source) == {'row_index', 'scene', 'point_id', 'coord', 'feat', 'prob'}, 'label-free source fields')
    n = len(source['scene'])
    need(n == ROWS and source['row_index'].dtype == np.int64 and
         np.array_equal(source['row_index'], np.arange(n)), 'source row order')
    for key in ('scene', 'point_id', 'coord', 'feat'):
        a, b = source[key], bank[key]
        need(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), 'source/bank byte identity: ' + key)
    scene, ids, q, p0 = (source[k] for k in ('scene', 'point_id', 'feat', 'prob'))
    need(scene.shape == ids.shape == (n,) and scene.dtype.kind == 'U' and ids.dtype == np.int64 and
         np.all(ids >= 0) and len(set(zip(scene.tolist(), ids.tolist()))) == n, 'unique original point identities')
    need(all(re.fullmatch(r'scene\d{4}_\d{2}', str(s)) for s in scene) and len(np.unique(scene)) == SCANS,
         'source scan inventory')
    need(source['coord'].shape == (n, 3) and source['coord'].dtype == np.float32 and
         np.isfinite(source['coord']).all() and q.shape == (n, DIM) and q.dtype == np.float32 and
         np.isfinite(q).all(), 'source feature/coordinate schema')
    need(p0.dtype == np.float32 and p0.shape == (n, CLASSES) and np.isfinite(p0).all() and
         np.all((p0 >= 0) & (p0 <= 1)) and np.allclose(p0.sum(1), 1, atol=1e-5, rtol=0), 'source p0; no normalization permitted')
    need(meta['control_memory_sha256'] == BANK_SHA and meta['control_nodes'] == n and
         meta['num_classes'] == CLASSES and meta['num_base'] == BASE and
         set(meta['allowed_labels_by_scene']) == set(scene.tolist()), 'authorized manifest')


def select_fold(source):
    rooms = np.asarray([str(scene)[:9] for scene in source['scene']])
    unique, counts = np.unique(rooms, return_counts=True)
    need(len(unique) == ROOMS, 'physical room inventory')
    chosen = min(zip(counts.tolist(), unique.tolist()))[1]
    heldmask = rooms == chosen
    return dict(row_index=source['row_index'].copy(), scene=source['scene'].copy(),
                point_id=source['point_id'].copy(), coord=source['coord'].copy(), room=rooms,
                train_mask=~heldmask, held_mask=heldmask, train_row=np.flatnonzero(~heldmask),
                held_row=np.flatnonzero(heldmask), held_room=np.asarray(chosen),
                room_inventory=unique, room_point_count=counts.astype(np.int64),
                parity_row=np.lexsort((source['row_index'], source['point_id'], source['scene']))[:16])


def labels_at(bank, mask):
    """Interpret only train-mask rows; ZIP skipping can decompress other bytes."""
    need(isinstance(mask, np.ndarray) and mask.dtype == bool and mask.ndim == 1 and mask.any(), 'train label mask')
    selected = np.flatnonzero(mask)
    with zipfile.ZipFile(bank) as archive, archive.open('label.npy') as stream:
        version = np.lib.format.read_magic(stream)
        need(version in ((1, 0), (2, 0)), 'label NPY version')
        header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = header(stream)
        need(shape == mask.shape and not fortran and dtype.kind in 'iu', 'label NPY schema')
        start = stream.tell(); result = np.empty(len(selected), np.int64)
        bounds = np.r_[0, np.flatnonzero(np.diff(selected) != 1) + 1, len(selected)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if a == b:
                continue
            stream.seek(start + int(selected[a]) * dtype.itemsize)
            raw = stream.read(int(b - a) * dtype.itemsize)
            need(len(raw) == (b - a) * dtype.itemsize, 'truncated train labels')
            result[a:b] = np.frombuffer(raw, dtype=dtype)
    need(np.all((result >= 0) & (result < CLASSES)), 'train label range/ignore forbidden')
    return result


def train_metadata(source, split, labels, meta):
    rows = split['train_row']; scene, rooms = source['scene'][rows], split['room'][rows]
    need(labels.shape == rows.shape and labels.dtype == np.int64, 'train label alignment')
    for name in np.unique(scene):
        need(set(map(int, labels[scene == name])).issubset(set(meta['allowed_labels_by_scene'][str(name)])), 'unauthorized train label')
    count = np.bincount(labels, minlength=CLASSES)
    need(np.all(count > 0), 'class missing from training complement')
    need(np.all(source['prob'][rows, labels] > 0), 'zero p0 at legal training target; fixed formula must fail')
    room_count = np.asarray([len(np.unique(rooms[labels == c])) for c in range(CLASSES)], np.int64)
    weights = np.empty(len(rows), np.float64); class_room_points = np.empty(len(rows), np.int64)
    for c in range(CLASSES):
        for room in np.unique(rooms[labels == c]):
            selected = (labels == c) & (rooms == room); total = int(selected.sum())
            weights[selected] = 1. / (CLASSES * int(room_count[c]) * total)
            class_room_points[selected] = total
    need(np.allclose(np.bincount(labels, weights=weights, minlength=CLASSES), 1. / CLASSES, atol=1e-14, rtol=0), 'class-room weights')
    return dict(train_row=rows.copy(), train_label=labels.copy(), train_scene=scene.copy(), train_room=rooms.copy(),
                class_point_count=count, class_room_count=room_count, class_room_point_count=class_room_points, weight=weights)


def prepare(args, terminal):
    paths = {key: Path(getattr(args, key)).resolve() for key in
             ('source_cache', 'bank', 'bank_manifest', 'head_state', 'operators', 'protocol')}
    paths['worker'] = Path(__file__).resolve()
    expected = dict(source_cache=SOURCE_SHA, bank=BANK_SHA, bank_manifest=MANIFEST_SHA, head_state=HEAD_SHA,
                    operators=args.operators_sha256, protocol=args.protocol_sha256 or sha(paths['protocol']),
                    worker=args.worker_sha256 or sha(paths['worker']))
    need(all(re.fullmatch('[0-9a-f]{64}', v) for v in expected.values()), 'full SHA256 bindings required')
    bind_inputs(paths, expected)
    need(paths['head_state'].stat().st_size == HEAD_BYTES, 'frozen small head asset byte count')
    source, head = load_npz(paths['source_cache']), load_npz(paths['head_state'])
    meta = json.loads(paths['bank_manifest'].read_text(encoding='utf-8'))
    with np.load(paths['bank'], allow_pickle=False) as bank:
        need(set(bank.files) == {'scene', 'point_id', 'coord', 'feat', 'label', 'patch'}, 'frozen bank schema')
        identity = {key: bank[key] for key in ('scene', 'point_id', 'coord', 'feat')}
    validate_source(source, identity, meta); split = select_fold(source)
    terminal.put('inputs.npz', source, True)
    terminal.put('head_state.npz', head, True)
    terminal.put('split_identity.npz', split, True)
    terminal.put('input_identity.json', dict(inputs=expected, paths={k: str(v) for k, v in paths.items()},
        source_bank_byte_identity=['scene', 'point_id', 'coord', 'feat'], p0_normalized_by_worker=False,
        residual_feature_seeds=list(SEEDS), source_inference_seed=meta.get('seed'), formal_two_source_seeds=False,
        limitations=LIMITATIONS))
    terminal.put('split_seal.json', dict(status='sealed', labels_interpreted=False, inputs=expected,
        held_room=str(split['held_room']), selection='fewest identity points per physical room; lexical room tie',
        train_rows=len(split['train_row']), held_rows=len(split['held_row']),
        files={name: sha(terminal.out / name) for name in ('inputs.npz', 'head_state.npz', 'split_identity.npz', 'input_identity.json')}))
    # The first scalar label interpretation occurs only after durable full identity/split sealing.
    terminal.check(); need(sha(paths['bank']) == BANK_SHA, 'bank changed before train label access')
    labels = labels_at(paths['bank'], split['train_mask'])
    training = train_metadata(source, split, labels, meta)
    terminal.put('training_inputs.npz', training, True)
    return dict(source=source, head_arrays=head, split=split, training=training, paths=paths, inputs=expected)


def rng_capture(torch, cuda=True):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch_cpu=torch.get_rng_state().clone(),
                torch_cuda=torch.cuda.get_rng_state(0).clone() if cuda else None)


def rng_restore(torch, state, cuda=True):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch_cpu'])
    if cuda:
        torch.cuda.set_rng_state(state['torch_cuda'], 0)


def seed_rng(torch, seed, cuda=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed(seed)


def backend_capture(torch):
    return dict(threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                dtype=torch.get_default_dtype(), matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32, cudnn_enabled=torch.backends.cudnn.enabled,
                cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
                deterministic=torch.are_deterministic_algorithms_enabled(),
                deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled())


def backend_restore(torch, state):
    torch.set_num_threads(state['threads']); torch.set_default_dtype(state['dtype'])
    torch.backends.cuda.matmul.allow_tf32 = state['matmul_tf32']
    for key, attr in (('cudnn_tf32', 'allow_tf32'), ('cudnn_enabled', 'enabled'),
                      ('cudnn_benchmark', 'benchmark'), ('cudnn_deterministic', 'deterministic')):
        setattr(torch.backends.cudnn, attr, state[key])
    torch.use_deterministic_algorithms(state['deterministic'], warn_only=state['deterministic_warn_only'])
    # Inter-op cannot safely be set after work starts; never call set_num_interop_threads.
    need(backend_capture(torch) == state, 'backend/intra restoration or interop preservation failed')


@contextlib.contextmanager
def runtime_scope(torch, terminal, device='cuda:0'):
    cuda = device.startswith('cuda'); before, initial, primary = backend_capture(torch), None, None
    try:
        if cuda:
            need(os.environ.get('CUDA_VISIBLE_DEVICES') == '7' and torch.cuda.is_available() and
                 torch.cuda.device_count() == 1, 'one visible physical GPU7 required')
            need(all(os.environ.get(k) == '4' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')), 'dispatch CPU4 environment required')
            torch.cuda.set_device(0); torch.cuda.init(); torch.cuda.reset_peak_memory_stats(0)
        initial = rng_capture(torch, cuda)
        terminal.put('rng_before.npz', pack_tree(initial), True)
        torch.set_num_threads(4); torch.set_default_dtype(torch.float64)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        terminal.put('runtime.json', dict(torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
            device=device, physical_gpu=7 if cuda else None, dtype='float64', tf32=False, cpu_threads=4,
            interop_threads=before['interop_threads'], inner_wall_seconds=INNER,
            fixed_steps=200, residual_feature_seeds=list(SEEDS), formal_two_source_seeds=False,
            backend_before={k: str(v) if k == 'dtype' else v for k, v in before.items()}))
        yield
    except BaseException as problem:
        primary = problem
        raise
    finally:
        cleanup_errors = []
        if cuda:
            try:
                terminal.cost.update(peak_allocated_bytes=int(torch.cuda.max_memory_allocated(0)),
                                     peak_reserved_bytes=int(torch.cuda.max_memory_reserved(0)))
            except BaseException as problem:
                cleanup_errors.append(('memory', problem))
        for name in ('rng', 'backend'):
            try:
                if name == 'rng' and initial is not None:
                    rng_restore(torch, initial, cuda); restored = rng_capture(torch, cuda)
                    need(fingerprint(initial) == fingerprint(restored), 'RNG restoration failed')
                    terminal.put('rng_restored.npz', pack_tree(restored), True, cleanup=True)
                if name == 'backend':
                    backend_restore(torch, before)
                    terminal.put('restoration.json', dict(rng_restored=initial is not None, backend_restored=True,
                        intra_threads_restored=True, interop_threads_unchanged=True), cleanup=True)
            except BaseException as problem:
                cleanup_errors.append((name, problem))
        terminal.secondary.extend(name + ': ' + repr(problem) for name, problem in cleanup_errors)
        if cleanup_errors and primary is None:
            raise cleanup_errors[0][1]


def frozen_module(path, expected):
    raw = Path(path).read_bytes()
    need(hashlib.sha256(raw).hexdigest() == expected, 'operators changed before import')
    module = ModuleType('_n16_frozen_operators'); module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    return module


def normalized_prototypes(raw):
    result = []
    for name, n in (('base_proto', BASE), ('novel_proto', CLASSES - BASE)):
        v = np.array(raw[name], dtype=np.float64, copy=True)
        need(v.shape == (n, DIM) and np.isfinite(v).all(), 'raw prototype layout')
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        need(np.all(norms > 0), 'zero prototype')
        result.append(v / norms)
    return result


def direct_logits(q, raw):
    """Independent uncompressed MLP on each actual class vector, only <=16 rows."""
    q = np.asarray(q, np.float64); need(len(q) <= 16, 'direct MLP parity subset limit')
    b, v = normalized_prototypes(raw)
    scalars = (q @ b.T, (q - (q @ b.T) @ b) @ v.T); output = []
    for p, t, prefix in zip((b, v), scalars, ('classifier', 'classifier_n')):
        x = t[:, :, None] * p[None, :, :]
        for index in (0, 2, 4):
            weight = np.asarray(raw[prefix + '.' + str(index) + '.weight'], np.float64)
            need(np.isfinite(weight).all() and prefix + '.' + str(index) + '.bias' not in raw, 'bias-free finite original MLP')
            x = x @ weight.T
            if index != 4:
                x = np.maximum(x, 0.)
        need(x.shape == (len(q), len(p), 1), 'direct raw MLP output shape')
        output.append(x[:, :, 0])
    return np.concatenate(output, axis=1)


def logits_numpy(op, q, head):
    value = array(op.head_logits(q, head, direct=False))
    need(value.dtype == np.float64 and value.shape == (len(q), CLASSES) and np.isfinite(value).all(), 'finite float64 ray logits')
    return value


def parity_gate(op, q, head, raw):
    direct, ray = direct_logits(q, raw), logits_numpy(op, q, head)
    error = np.abs(direct - ray)
    need(np.all(error <= 1e-10 + 1e-10 * np.abs(direct)), 'independent MLP/two-ray parity failed')
    return dict(q=np.asarray(q, np.float64), direct=direct, ray=ray), dict(max_absolute=float(error.max(initial=0)), atol=1e-10, rtol=1e-10, passed=True)


def state_gate(result, branch, seed, raw):
    need(isinstance(result, dict) and all(k in result for k in ('state', 'scaler', 'featuremap', 'projection', 'trace', 'diagnostics')), 'fit result API')
    pack_tree(result)  # Reject every nonfinite diagnostic, parameter or object before saving.
    need(result['diagnostics'].get('updates') == 200 and len(result['trace']) == 201 and
         [int(item['step']) for item in result['trace']] == list(range(201)), 'fixed 200-update trace required')
    state = result['state']
    need(all(k in state for k in ('A', 'mu', 's', 'U', 'P', 'branch', 'seed')), 'complete recomputable state required')
    for key, shape in (('A', (WIDTH, DIM)), ('mu', (DIM,)), ('U', (DIM, WIDTH)), ('P', (DIM, DIM))):
        value = array(state[key])
        need(value.dtype == np.float64 and value.shape == shape and np.isfinite(value).all(), 'float64 state shape: ' + key)
    s, p = array(state['s']), array(state['P'])
    need(s.dtype == np.float64 and s.size == 1 and np.isfinite(s).all() and float(s.reshape(-1)[0]) > 0, 'positive float64 shared scale')
    need(str(state['branch']) == branch and int(state['seed']) == seed, 'fit arm identity')
    b = normalized_prototypes(raw)[0]
    singular = np.linalg.svd(b, compute_uv=False); rank = int((singular > singular[0] * 1e-10).sum())
    symmetry = float(np.max(np.abs(p - p.T))); idempotence = float(np.max(np.abs(p @ p - p)))
    protected = float(np.max(np.abs(b @ p)))
    need(symmetry <= 1e-10 and idempotence <= 1e-10, 'projector symmetry/idempotence')
    output_rank = int(round(float(np.trace(p))))
    need(output_rank == DIM - rank if branch in ('base_null', 'random_null') else output_rank == DIM, 'same-rank protection control')
    if branch == 'base_null':
        need(protected <= 1e-10, 'B orthogonality hard gate')
    if branch in ('unconstrained', 'base_KL'):
        need(np.array_equal(p, np.eye(DIM)), 'unconstrained/KL P must be identity')
    generator = np.random.Generator(np.random.PCG64(seed))
    u, r = np.linalg.qr(generator.standard_normal((DIM, WIDTH)), mode='reduced')
    u *= np.where(np.diag(r) < 0, -1., 1.)
    need(np.allclose(state['U'], u, atol=1e-14, rtol=1e-14), 'fixed PCG64 signed-QR feature map')
    return dict(symmetry_linf=symmetry, idempotence_linf=idempotence, B_orthogonality_linf=protected,
                base_rank=rank, output_rank=output_rank, effective_output_parameters=WIDTH * output_rank)


def prediction_gate(op, source, state, head, baseline):
    before, head_before = fingerprint(state), fingerprint(head)
    prediction = op.predict(source['feat'], source['prob'], state, head)
    need(fingerprint(state) == before and fingerprint(head) == head_before, 'predict mutated head/state')
    need(isinstance(prediction, dict) and 'prob' in prediction and 'delta' in prediction, 'predict API')
    prob, delta = array(prediction['prob']), array(prediction['delta'])
    need(prob.shape == source['prob'].shape and np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1)), 'finite predictions')
    need(delta.shape == source['feat'].shape and delta.dtype == np.float64 and np.isfinite(delta).all(), 'float64 finite residual')
    q = source['feat'].astype(np.float64)
    expected_delta = float(array(state['s']).reshape(-1)[0]) * (np.tanh(((q - state['mu']) / state['s']) @ state['U']) @ state['A'] @ state['P'])
    need(np.allclose(delta, expected_delta, atol=1e-11, rtol=1e-11), 'saved state/residual recomputation failed')
    final_logits = logits_numpy(op, q + delta, head)
    drift = float(np.max(np.abs(final_logits[:, :BASE] - baseline[:, :BASE])))
    if 'base_logit_drift_max' in prediction:
        need(np.isfinite(prediction['base_logit_drift_max']) and np.isclose(float(prediction['base_logit_drift_max']), drift, atol=1e-10, rtol=1e-10), 'reported raw drift mismatch')
    if not np.any(state['A']):
        need(prob.dtype == source['prob'].dtype and prob.tobytes() == source['prob'].tobytes() and not np.any(delta), 'zero-anchor exact dtype/bytes')
    else:
        need(prob.dtype == np.float64 and np.allclose(prob.sum(1), 1., atol=1e-12, rtol=0), 'normalized float64 output')
        with np.errstate(divide='ignore'):
            logp = np.log(source['prob'].astype(np.float64)) + final_logits - baseline
        weight = np.exp(logp - logp.max(1, keepdims=True)); expected = weight / weight.sum(1, keepdims=True)
        need(np.allclose(prob, expected, atol=1e-12, rtol=1e-10), 'fixed anchored readout formula')
    need(np.all(prob[source['prob'] == 0] == 0), 'p0 zero support changed')
    if str(state['branch']) == 'base_null':
        need(drift <= 1e-9, 'base_null final raw-base drift >1e-9')
    need(fingerprint(state) == before and fingerprint(head) == head_before, 'ray readout mutated head/state')
    return prob, delta, drift


def sync(torch, device):
    if device.startswith('cuda'):
        torch.cuda.synchronize(0)


def run_fits(data, terminal, op, torch, device='cuda:0'):
    source, split, training, raw = (data[k] for k in ('source', 'split', 'training', 'head_arrays'))
    raw_before = fingerprint(raw); head = op.prepare_head(raw, device=device); head_before = fingerprint(head)
    need(fingerprint(raw) == raw_before, 'prepare_head mutated raw head asset')
    initial_parity, initial_gate = parity_gate(op, source['feat'][split['parity_row']], head, raw)
    terminal.put('parity_initial.npz', initial_parity, True)
    baseline = logits_numpy(op, source['feat'], head)
    qtrain, ptrain = source['feat'][split['train_row']], source['prob'][split['train_row']]
    train_identity = fingerprint((qtrain, ptrain, training))
    records, shared = [], {}
    for seed in SEEDS:
        seed_rng(torch, seed, device.startswith('cuda')); start_rng = rng_capture(torch, device.startswith('cuda'))
        terminal.put('rng_seed%d_start.npz' % seed, pack_tree(start_rng), True)
        for branch in BRANCHES:
            terminal.check(); rng_restore(torch, start_rng, device.startswith('cuda'))
            need(fingerprint(rng_capture(torch, device.startswith('cuda'))) == fingerprint(start_rng), 'same-seed fit RNG start')
            tag = '%d_%s' % (seed, branch); sync(torch, device); tick = time.perf_counter()
            result = op.fit_one(qtrain, ptrain, training['train_label'], training['train_room'], head, branch, seed, device=device)
            sync(torch, device); fit_seconds = time.perf_counter() - tick
            terminal.cost.setdefault('fits', []).append(dict(seed=seed, branch=branch, fit_seconds=fit_seconds))
            terminal.check(); need(fingerprint(head) == head_before and fingerprint(raw) == raw_before, 'fit mutated prepared/raw frozen head')
            need(fingerprint((qtrain, ptrain, training)) == train_identity, 'fit mutated training inputs')
            gate = state_gate(result, branch, seed, raw); state = result['state']
            shared_now = fingerprint({k: state[k] for k in ('mu', 's', 'U')})
            if seed in shared:
                need(shared[seed] == shared_now, 'branches must share scaler/feature map')
            shared[seed] = shared_now
            terminal.put('state_' + tag + '.npz', pack_tree(result), True)
            terminal.put('trace_' + tag + '.json', dict(seed=seed, branch=branch, trace=compact(result['trace']), diagnostics=compact(result['diagnostics']),
                full_trace_in='state_' + tag + '.npz', fit_seconds=fit_seconds))
            before = fingerprint(state); zero = copy.deepcopy(state); zero['A'] = np.zeros_like(state['A'])
            tick = time.perf_counter()
            zero_prob, _, _ = prediction_gate(op, source, zero, head, baseline)
            need(zero_prob.dtype == source['prob'].dtype and zero_prob.tobytes() == source['prob'].tobytes(), 'zero-anchor bytes')
            prob, delta, drift = prediction_gate(op, source, state, head, baseline)
            need(fingerprint(state) == before, 'state changed after zero/final prediction')
            parity, parity_result = parity_gate(op, source['feat'][split['parity_row']].astype(np.float64) + delta[split['parity_row']], head, raw)
            need(fingerprint(head) == head_before and fingerprint(raw) == raw_before, 'parity mutated frozen head')
            terminal.put('parity_' + tag + '.npz', parity, True)
            held = split['held_row']
            terminal.put('predictions_' + tag + '.npz', dict(row_index=held.copy(), scene=source['scene'][held].copy(),
                point_id=source['point_id'][held].copy(), coord=source['coord'][held].copy(),
                p0=source['prob'][held].copy(), prob=prob[held].copy(), delta=delta[held].copy(),
                branch=np.asarray(branch), seed=np.asarray(seed, np.int64)), True)
            sync(torch, device); prediction_seconds = time.perf_counter() - tick
            record = dict(seed=seed, branch=branch, projector=gate, zero_anchor_exact=True, finite=True,
                          raw_base_drift_max=drift, mlp_ray_parity=parity_result, fit_seconds=fit_seconds,
                          prediction_gate_io_seconds=prediction_seconds, rng_start_sha256=fingerprint(start_rng),
                          rng_after_sha256=fingerprint(rng_capture(torch, device.startswith('cuda'))))
            terminal.put('gates_' + tag + '.json', record); records.append(record)
            terminal.progress('sealed_arm_prediction', len(records))
    need(len(records) == 8, 'all eight finite fitted branches required')
    terminal.put('gates.json', dict(initial_mlp_ray_parity=initial_gate, arms=records, frozen_head_unchanged=True,
                                  finite_all_eight=True, source_p0_unchanged=True))
    return records


def gpu_statistics():
    result = subprocess.run(['nvidia-smi', '--id=7', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
                             '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True, timeout=3)
    return dict(columns=['index', 'uuid', 'memory_used_MiB', 'memory_total_MiB', 'utilization_percent'],
                csv=result.stdout.strip(), captured_unix=time.time())


def execute(args, terminal):
    started = time.perf_counter(); data, primary = None, None
    try:
        tick = time.perf_counter(); data = prepare(args, terminal)
        terminal.cost['input_bind_split_train_label_seconds'] = time.perf_counter() - tick
        terminal.check(); tick = time.perf_counter()
        import torch
        op = frozen_module(data['paths']['operators'], data['inputs']['operators'])
        terminal.cost['torch_operator_import_seconds'] = time.perf_counter() - tick
        with runtime_scope(torch, terminal):
            terminal.put('gpu_before.json', gpu_statistics())
            records = run_fits(data, terminal, op, torch)
            terminal.put('gpu_after.json', gpu_statistics())
        terminal.check(); bind_inputs(data['paths'], data['inputs'])
        terminal.cost.update(fit_total_seconds=sum(r['fit_seconds'] for r in records),
            elapsed_before_prediction_seal_seconds=time.monotonic() - terminal.started,
            worker_execute_seconds=time.perf_counter() - started, completed_fits=len(records),
            cost_scope='small frozen assets and cached support fit/readout; not end-to-end scene deployment')
        terminal.put('cost.json', terminal.cost)
        files = sorted(p.name for p in terminal.out.iterdir() if p.name not in EXCLUDED)
        need(all((terminal.out / n).is_file() and not (terminal.out / n).is_symlink() for n in files), 'seal files only')
        terminal.put('seal_inventory.json', dict(files=files + ['seal_inventory.json']))
        files.append('seal_inventory.json')
        terminal.check()
        write_file(terminal.out / 'prediction_seal.json', dict(status='sealed', inputs=data['inputs'], fit_count=8,
            train_label_rows=len(data['split']['train_row']), held_rows=len(data['split']['held_row']),
            held_labels_interpreted=False, held_evaluation=False, files={name: sha(terminal.out / name) for name in sorted(files)},
            prediction_before_evaluation=True, residual_feature_seeds=list(SEEDS), formal_two_source_seeds=False))
        verify_seal(terminal.out)
        return dict(decision='engineering_only', fit_count=8, held_room=str(data['split']['held_room']),
            prediction_seal_sha256=sha(terminal.out / 'prediction_seal.json'),
            train_rows=len(data['split']['train_row']), held_rows=len(data['split']['held_row']))
    except BaseException as problem:
        primary = problem
        raise
    finally:
        if primary is not None:
            try:
                terminal.cost.update(elapsed_seconds=time.monotonic() - terminal.started, partial=True)
                terminal.put('failure_cost.json', terminal.cost, cleanup=True)
            except BaseException as problem:
                terminal.secondary.append('failure cost: ' + repr(problem))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source-cache', 'bank', 'bank-manifest', 'head-state', 'operators', 'operators-sha256', 'out-dir'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--protocol', default=str(Path(__file__).with_name('protocol.md')))
    p.add_argument('--protocol-sha256')
    p.add_argument('--worker-sha256')
    return p


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir).resolve()
    need(not out.exists(), 'fresh output directory required; prior attempts are retained')
    out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, started=_ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, INNER - (time.monotonic() - terminal.started)), terminal.expire)
    timer.daemon = True; timer.start(); result, error = {}, None
    try:
        terminal.check(); result = execute(args, terminal); terminal.check()
    except BaseException as problem:
        if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set():
            error = TimeoutError('N16-A inner180 budget exhausted')
            error.__traceback__ = problem.__traceback__
        else:
            error = problem
    finally:
        timer.cancel(); completed = terminal.finish(result, error)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
