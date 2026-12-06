#!/usr/bin/env python3
"""N17-A one-fold reconstruction engineering worker; dispatch owns real launch."""
import time
_ENTRY = time.monotonic()
import argparse
import contextlib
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
ROWS, SCANS, ROOMS, CLASSES, DIM, INNER = 7135, 237, 191, 57, 256, 180
BRANCHES = ('source', 'class_mean', 'shared', 'pooled', 'raw_FRN', 'room_mean',
            'room_average', 'room_best', 'shuffled_room', 'room_worst')
SOURCE_SHA = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
EXCLUDED = {'summary.json', 'run.json', 'progress.json', 'snapshot_seal.json'}
LIMITATIONS = [
    'The frozen source backbone and support-conditioned head already saw the complete support set.',
    'Room holdout isolates this new readout only, not the full pipeline or source training.',
    'Features are means of unnormalized visit features; source probabilities aggregate per-visit original-head softmax.',
    'This is a mean-feature support diagnostic, not per-visit adaptation or end-to-end scene deployment.',
    'A class with one training room cannot test independent multi-room joint evidence; such classes are retained.',
    'ZIP skips can decompress uninterpreted held bytes; held label values are never interpreted by this worker.',
    'This deterministic engineering run is not formal two-inference-seed evidence or method effectiveness evidence.',
]


def need(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def array(value):
    return value.detach().cpu().contiguous().numpy() if hasattr(value, 'detach') else np.asarray(value)


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        result = {key: data[key] for key in data.files}
    need(all(value.dtype.kind != 'O' for value in result.values()), 'object arrays forbidden')
    return result


def pack_tree(value):
    """Complete, lossless tree in ordinary NPZ arrays plus a JSON schema; no pickle."""
    arrays = {}
    def visit(item):
        if isinstance(item, dict):
            need(all(isinstance(k, str) for k in item), 'string dictionary keys required')
            return {'dict': {k: visit(item[k]) for k in sorted(item)}}
        if isinstance(item, (tuple, list)):
            return {'tuple' if isinstance(item, tuple) else 'list': [visit(x) for x in item]}
        if item is None:
            return {'none': True}
        v = array(item)
        need(v.dtype.kind in 'biufcUS' and (v.dtype.kind not in 'fc' or np.isfinite(v).all()), 'nonfinite/object state')
        name = 'array_%05d' % len(arrays); arrays[name] = v
        return {'array': name, 'scalar': not isinstance(item, (np.ndarray, np.generic)) and not hasattr(item, 'detach')}
    structure = visit(value)
    arrays['_structure_json'] = np.asarray(json.dumps(structure, sort_keys=True, allow_nan=False))
    return arrays


def unpack_tree(values):
    def visit(node):
        if 'dict' in node:
            return {k: visit(v) for k, v in node['dict'].items()}
        for kind in ('tuple', 'list'):
            if kind in node:
                items = [visit(v) for v in node[kind]]
                return tuple(items) if kind == 'tuple' else items
        if 'none' in node:
            return None
        v = values[node['array']].copy()
        return v.item() if node['scalar'] else v
    return visit(json.loads(str(values['_structure_json'])))


def fingerprint(value):
    digest = hashlib.sha256()
    for key, v in sorted(pack_tree(value).items()):
        digest.update(key.encode()); digest.update(v.dtype.str.encode())
        digest.update(str(v.shape).encode()); digest.update(v.tobytes())
    return digest.hexdigest()


def write_file(path, value, arrays=False, replace=False):
    path = Path(path); target = path.with_name(path.name + '.tmp') if replace else path
    if arrays:
        need(all(isinstance(v, np.ndarray) and v.dtype.kind != 'O' for v in value.values()), 'no-pickle NPZ arrays required')
    with target.open('xb' if arrays else 'x', **({} if arrays else {'encoding': 'utf-8'})) as stream:
        if arrays:
            np.savez(stream, **value)
        else:
            json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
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
            raise TimeoutError('N17-A inner180 budget exhausted')

    def put(self, name, value, arrays=False, cleanup=False):
        with self.lock:
            need(Path(name).name == name and name not in EXCLUDED, 'immutable artifact name')
            if not cleanup:
                self.check()
            write_file(self.out / name, value, arrays)

    def progress(self, phase, index=0):
        with self.lock:
            self.check()
            write_file(self.out / 'progress.json', dict(status='running', phase=phase, index=index, total=4), replace=True)

    def expire(self, interrupt=None):
        # Request normal finally cleanup; dispatch's outer210 handles an uninterruptible CUDA call.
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
                    need(result.get('decision') == 'engineering_only' and result.get('branch_count') == 10, 'incomplete engineering result')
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
                        print('secondary terminal write: ' + repr(problem), file=sys.stderr, flush=True)
            self.finished = True
            return bool(record['completed'])


def verify_seal(out):
    out = Path(out); receipt = json.loads((out / 'snapshot_seal.json').read_text(encoding='utf-8'))
    need(receipt['status'] == 'sealed' and receipt['branch_count'] == 10 and not receipt['held_labels_interpreted'], 'snapshot seal metadata')
    need(set(receipt['files']).isdisjoint(EXCLUDED), 'mutable files included in immutable snapshot')
    for name, digest in receipt['files'].items():
        need(Path(name).name == name and not (out / name).is_symlink(), 'unsafe sealed file')
        need(sha(out / name) == digest, 'sealed artifact changed: ' + name)
    need({p.name for p in out.iterdir() if p.name not in EXCLUDED} == set(receipt['files']), 'unsealed artifact present')
    return receipt


def bind_inputs(paths, expected):
    actual = {key: sha(path) for key, path in paths.items()}
    need(actual == expected, 'frozen input/code/protocol SHA mismatch')
    return actual


def validate_source(source, bank, meta):
    need(set(source) == {'row_index', 'scene', 'point_id', 'coord', 'feat', 'prob'}, 'label-free source fields')
    n = len(source['scene'])
    need(n == ROWS and source['row_index'].dtype == np.int64 and np.array_equal(source['row_index'], np.arange(n)), 'source row order')
    for key in ('scene', 'point_id', 'coord', 'feat'):
        a, b = source[key], bank[key]
        need(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), 'source/bank byte identity: ' + key)
    scene, ids, q, p0 = (source[k] for k in ('scene', 'point_id', 'feat', 'prob'))
    need(scene.shape == ids.shape == (n,) and scene.dtype.kind == 'U' and ids.dtype == np.int64 and
         np.all(ids >= 0) and len(set(zip(scene.tolist(), ids.tolist()))) == n, 'unique point identity')
    need(all(re.fullmatch(r'scene\d{4}_\d{2}', str(s)) for s in scene) and len(np.unique(scene)) == SCANS, 'scan inventory')
    need(source['coord'].shape == (n, 3) and source['coord'].dtype == np.float32 and np.isfinite(source['coord']).all() and
         q.shape == (n, DIM) and q.dtype == np.float32 and np.isfinite(q).all(), 'finite coordinate/features')
    need(p0.dtype == np.float32 and p0.shape == (n, CLASSES) and np.isfinite(p0).all() and
         np.all((p0 >= 0) & (p0 <= 1)) and np.allclose(p0.sum(1), 1., atol=1e-5, rtol=0), 'p0 schema; do not normalize')
    need(meta['control_memory_sha256'] == BANK_SHA and meta['control_nodes'] == n and meta['num_classes'] == CLASSES and
         meta['num_base'] == 12 and set(meta['allowed_labels_by_scene']) == set(scene.tolist()), 'authorized manifest')


def select_fold(source):
    rooms = np.asarray([str(s)[:9] for s in source['scene']]); unique, count = np.unique(rooms, return_counts=True)
    need(len(unique) == ROOMS, 'physical-room inventory')
    chosen = min(zip(count.tolist(), unique.tolist()))[1]; held = rooms == chosen
    return dict(row_index=source['row_index'].copy(), scene=source['scene'].copy(), point_id=source['point_id'].copy(),
        coord=source['coord'].copy(), room=rooms, train_mask=~held, held_mask=held,
        train_row=np.flatnonzero(~held), held_row=np.flatnonzero(held), held_room=np.asarray(chosen),
        room_inventory=unique, room_point_count=count.astype(np.int64))


def labels_at(bank, mask):
    """Interpret selected train scalars only; ZIP seeks may decompress held bytes."""
    need(isinstance(mask, np.ndarray) and mask.dtype == bool and mask.ndim == 1 and mask.any(), 'training label mask')
    selected = np.flatnonzero(mask)
    with zipfile.ZipFile(bank) as archive, archive.open('label.npy') as stream:
        version = np.lib.format.read_magic(stream); need(version in ((1, 0), (2, 0)), 'label NPY version')
        header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = header(stream)
        need(shape == mask.shape and not fortran and dtype.kind in 'iu', 'label NPY schema')
        start = stream.tell(); labels = np.empty(len(selected), np.int64)
        bounds = np.r_[0, np.flatnonzero(np.diff(selected) != 1) + 1, len(selected)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if a == b:
                continue
            stream.seek(start + int(selected[a]) * dtype.itemsize); raw = stream.read(int(b - a) * dtype.itemsize)
            need(len(raw) == (b - a) * dtype.itemsize, 'truncated train labels')
            labels[a:b] = np.frombuffer(raw, dtype=dtype)
    need(np.all((labels >= 0) & (labels < CLASSES)), 'training label range/ignore forbidden')
    return labels


def training_identity(source, split, labels, meta):
    rows = split['train_row']; scene, rooms = source['scene'][rows], split['room'][rows]
    need(labels.dtype == np.int64 and labels.shape == rows.shape, 'train label identity')
    for name in np.unique(scene):
        need(set(map(int, labels[scene == name])).issubset(set(meta['allowed_labels_by_scene'][str(name)])), 'unauthorized training label')
    counts = np.bincount(labels, minlength=CLASSES); need(np.all(counts > 0), 'missing training class')
    group_class, group_room, group_count, real_rows, shuffled_rows, offsets = [], [], [], [], [], [0]
    room_count = np.empty(CLASSES, np.int64); weight = np.empty(len(rows), np.float64)
    true_group, shuffled_group = np.empty(len(rows), np.int64), np.empty(len(rows), np.int64)
    for c in range(CLASSES):
        selected = np.flatnonzero(labels == c)
        selected = selected[np.argsort(rows[selected], kind='stable')]
        names = np.unique(rooms[selected]); room_count[c] = len(names)
        shuffled = np.random.Generator(np.random.PCG64(20261107 + c)).permutation(selected)
        cursor = 0
        for name in names:
            local = selected[rooms[selected] == name]; size = len(local); group = len(group_class)
            fake = shuffled[cursor:cursor + size]; cursor += size
            group_class.append(c); group_room.append(str(name)); group_count.append(size)
            real_rows.extend(rows[local].tolist()); shuffled_rows.extend(rows[fake].tolist()); offsets.append(offsets[-1] + size)
            true_group[local] = group; shuffled_group[fake] = group
            weight[local] = 1. / (CLASSES * len(names) * size)
    need(np.allclose(np.bincount(labels, weights=weight, minlength=CLASSES), 1. / CLASSES, atol=1e-14, rtol=0), 'class-room equal mass')
    need(np.array_equal(np.sort(real_rows), rows) and np.array_equal(np.sort(shuffled_rows), rows), 'group row coverage')
    return dict(train_row=rows.copy(), train_label=labels.copy(), train_scene=scene.copy(), train_room=rooms.copy(),
        class_point_count=counts, class_room_count=room_count, point_weight=weight,
        true_group_index=true_group, shuffled_group_index=shuffled_group, group_class=np.asarray(group_class, np.int64),
        group_room=np.asarray(group_room), group_count=np.asarray(group_count, np.int64),
        group_offsets=np.asarray(offsets, np.int64), true_group_rows=np.asarray(real_rows, np.int64),
        shuffled_group_rows=np.asarray(shuffled_rows, np.int64))


def prepare(args, terminal):
    paths = {key: Path(getattr(args, key)).resolve() for key in ('source_cache', 'bank', 'bank_manifest', 'operators', 'protocol')}
    paths['worker'] = Path(__file__).resolve()
    expected = dict(source_cache=SOURCE_SHA, bank=BANK_SHA, bank_manifest=MANIFEST_SHA,
        operators=args.operators_sha256, protocol=args.protocol_sha256, worker=args.worker_sha256)
    need(all(isinstance(v, str) and re.fullmatch('[0-9a-f]{64}', v) for v in expected.values()), 'full SHA bindings required')
    bind_inputs(paths, expected); source = load_npz(paths['source_cache'])
    meta = json.loads(paths['bank_manifest'].read_text(encoding='utf-8'))
    with np.load(paths['bank'], allow_pickle=False) as bank:
        need(set(bank.files) == {'scene', 'point_id', 'coord', 'feat', 'label', 'patch'}, 'bank schema')
        identity = {key: bank[key] for key in ('scene', 'point_id', 'coord', 'feat')}
    validate_source(source, identity, meta); split = select_fold(source)
    terminal.put('inputs.npz', source, True); terminal.put('split_identity.npz', split, True)
    terminal.put('input_identity.json', dict(inputs=expected, paths={k: str(v) for k, v in paths.items()},
        source_bank_byte_identity=['scene', 'point_id', 'coord', 'feat'], source_p0_normalized=False,
        branch=list(BRANCHES), deterministic=True, formal_two_inference_seeds=False, limitations=LIMITATIONS))
    terminal.put('split_seal.json', dict(status='sealed', labels_interpreted=False, inputs=expected,
        held_room=str(split['held_room']), train_rows=len(split['train_row']), held_rows=len(split['held_row']),
        rule='minimum point count per physical room; lexical room tie; exact train complement',
        files={name: sha(terminal.out / name) for name in ('inputs.npz', 'split_identity.npz', 'input_identity.json')}))
    terminal.check(); need(sha(paths['bank']) == BANK_SHA, 'bank changed before training-label interpretation')
    labels = labels_at(paths['bank'], split['train_mask'])
    training = training_identity(source, split, labels, meta)
    terminal.put('training_inputs.npz', training, True)
    return dict(source=source, split=split, training=training, paths=paths, inputs=expected)


def rng_capture(torch, cuda=True):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch_cpu=torch.get_rng_state().clone(),
                torch_cuda=torch.cuda.get_rng_state(0).clone() if cuda else None)


def rng_restore(torch, value, cuda=True):
    random.setstate(value['python']); np.random.set_state(value['numpy']); torch.set_rng_state(value['torch_cpu'])
    if cuda:
        torch.cuda.set_rng_state(value['torch_cuda'], 0)


def backend_capture(torch):
    return dict(threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        dtype=torch.get_default_dtype(), matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32, cudnn_enabled=torch.backends.cudnn.enabled,
        cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
        deterministic=torch.are_deterministic_algorithms_enabled(), warn_only=torch.is_deterministic_algorithms_warn_only_enabled())


def backend_restore(torch, value):
    torch.set_num_threads(value['threads']); torch.set_default_dtype(value['dtype'])
    torch.backends.cuda.matmul.allow_tf32 = value['matmul_tf32']
    for key, attr in (('cudnn_tf32', 'allow_tf32'), ('cudnn_enabled', 'enabled'), ('cudnn_benchmark', 'benchmark'), ('cudnn_deterministic', 'deterministic')):
        setattr(torch.backends.cudnn, attr, value[key])
    torch.use_deterministic_algorithms(value['deterministic'], warn_only=value['warn_only'])
    need(backend_capture(torch) == value, 'backend/intra restoration or interop preservation failed')


@contextlib.contextmanager
def runtime_scope(torch, terminal, device='cuda:0'):
    cuda = device.startswith('cuda'); backend, initial, primary = backend_capture(torch), None, None
    try:
        if cuda:
            need(os.environ.get('CUDA_VISIBLE_DEVICES') == '7' and torch.cuda.is_available() and torch.cuda.device_count() == 1,
                 'physical GPU7 must be the only visible device')
            need(all(os.environ.get(k) == '4' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')), 'CPU4 dispatch environment')
            torch.cuda.set_device(0); torch.cuda.init(); torch.cuda.reset_peak_memory_stats(0)
        initial = rng_capture(torch, cuda); terminal.put('rng_before.npz', pack_tree(initial), True)
        torch.set_num_threads(4); torch.set_default_dtype(torch.float64)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        terminal.put('runtime.json', dict(torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
            device=device, physical_gpu=7 if cuda else None, dtype='float64', tf32=False, cpu_threads=4,
            interop_threads=backend['interop_threads'], inner_wall_seconds=180, outer_wall_seconds=210,
            no_sgd=True, deterministic=True, source_p0_normalized=False))
        yield
    except BaseException as problem:
        primary = problem
        raise
    finally:
        errors = []
        if cuda:
            try:
                terminal.cost.update(peak_allocated_bytes=int(torch.cuda.max_memory_allocated(0)), peak_reserved_bytes=int(torch.cuda.max_memory_reserved(0)))
            except BaseException as problem:
                errors.append(('memory', problem))
        for name in ('rng', 'backend'):
            try:
                if name == 'rng' and initial is not None:
                    rng_restore(torch, initial, cuda); restored = rng_capture(torch, cuda)
                    need(fingerprint(initial) == fingerprint(restored), 'RNG restoration failed')
                    terminal.put('rng_restored.npz', pack_tree(restored), True, cleanup=True)
                if name == 'backend':
                    backend_restore(torch, backend)
                    terminal.put('restoration.json', dict(rng_restored=initial is not None, backend_restored=True,
                        intra_threads_restored=True, interop_threads_unchanged=True), cleanup=True)
            except BaseException as problem:
                errors.append((name, problem))
        terminal.secondary.extend(name + ': ' + repr(problem) for name, problem in errors)
        if errors and primary is None:
            raise errors[0][1]


def frozen_module(path, expected):
    raw = Path(path).read_bytes(); need(hashlib.sha256(raw).hexdigest() == expected, 'operators changed before import')
    module = ModuleType('_n17_frozen_operators'); module.__file__ = str(path); sys.modules[module.__name__] = module
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    return module


def sync(torch, device):
    if device.startswith('cuda'):
        torch.cuda.synchronize(0)


def direct_ridge_gate(query, mu, covariance, tau, eig_error=None):
    """A real first-room positive-definite ridge solve, at most 16 unlabeled queries."""
    q, mu, c = np.asarray(query, np.float64)[:16], np.asarray(mu, np.float64), np.asarray(covariance, np.float64)
    need(q.ndim == 2 and q.shape[1] == DIM and 1 <= len(q) <= 16 and mu.shape == (DIM,) and c.shape == (DIM, DIM), 'ridge test layout')
    need(np.isfinite(q).all() and np.isfinite(c).all() and np.isfinite(mu).all() and np.isfinite(tau) and tau > 0, 'ridge finite/tau')
    symmetry = float(np.abs(c - c.T).max()); need(symmetry <= 1e-10 * max(1., float(np.abs(c).max())), 'ridge covariance symmetry')
    values, vectors = np.linalg.eigh(c); scale = max(float(np.max(np.abs(values))), np.finfo(np.float64).tiny)
    negative = max(0., -float(values.min()))
    need(negative / scale <= 1e-10, 'PSD beyond permitted rounding; no jitter allowed')
    values = np.maximum(values, 0.); regularized = c + tau * np.eye(DIM)
    np.linalg.cholesky(regularized)
    delta = q - mu
    residual = tau * np.linalg.solve(regularized, delta.T).T
    direct = np.sum(residual * residual, axis=1)
    spectral = np.sum(((delta @ vectors) * (tau / (values + tau))) ** 2, axis=1)
    need(np.all(np.abs(direct - spectral) <= 1e-10 + 1e-10 * np.abs(direct)), 'direct ridge/eigen reconstruction mismatch')
    if eig_error is not None:
        actual = np.asarray(eig_error, np.float64)
        need(actual.shape == spectral.shape and np.all(np.abs(actual - direct) <= 1e-10 + 1e-10 * np.abs(direct)), 'operator/direct ridge mismatch')
    solve_error = float(np.max(np.abs(residual @ regularized - tau * delta)))
    need(solve_error <= 1e-10 + 1e-10 * float(np.max(np.abs(tau * delta))), 'inverse solve residual')
    return dict(query=q, mean=mu, covariance=c, tau=np.asarray(tau), direct_error=direct, eig_error=spectral,
                eigenvalues=values, max_negative_eigenvalue=np.asarray(negative)), dict(passed=True,
                max_absolute=float(np.max(np.abs(direct - spectral))), solve_residual_max=solve_error,
                maximum_negative_eigenvalue=negative, relative_negative=negative / scale, jitter=0.)


def statistics_gate(stats, training):
    """Check the exact train rows, class-room weights and fixed real/shuffled groups."""
    pack_tree(stats)
    tau = float(array(stats['tau']).reshape(-1)[0]); need(np.isfinite(tau) and tau > 0, 'tau positive/finite; no jitter')
    need(np.array_equal(array(stats['train_rows']), training['train_row']), 'stats train row identity')
    for key, expected in (('class_room_count', training['class_room_count']), ('class_count', training['class_point_count'])):
        need(np.array_equal(array(stats[key]), expected), 'statistics counts: ' + key)
    need(np.allclose(array(stats['point_weight']), training['point_weight'], atol=1e-15, rtol=0), 'statistics class-room equal weights')
    for prefix, rowkey in (('real', 'true_group_rows'), ('shuffle', 'shuffled_group_rows')):
        for suffix, expected in (('class', training['group_class']), ('room', training['group_room']),
                                 ('count', training['group_count']), ('row_offsets', training['group_offsets']),
                                 ('rows', training[rowkey])):
            need(np.array_equal(array(stats[prefix + '_' + suffix]), expected), 'statistics group identity: ' + prefix + '_' + suffix)
    expected_tau = float(np.trace(array(stats['shared_cov'])) / DIM)
    need(np.isclose(tau, expected_tau, atol=1e-14, rtol=1e-12), 'tau must be training shared covariance trace/D')
    return tau


def model_gate(models, stats, training):
    statistics_gate(models, training)
    need(tuple(map(str, models['branches'])) == BRANCHES[1:], 'fixed nine score branches')
    values, vectors = array(models['eigval']), array(models['eigvec'])
    need(values.dtype == vectors.dtype == np.float64 and values.ndim == 2 and values.shape[1] == DIM and
         vectors.shape == (len(values), DIM, DIM) and np.all(values >= 0), 'nonnegative float64 model eigensystem')
    for name in ('maximum_psd_negative_relative', 'maximum_symmetry_relative'):
        need(float(array(models[name])) <= 1e-10, 'PSD numerical tolerance: ' + name)
    for name in ('real_mean', 'real_cov', 'shuffle_mean', 'shuffle_cov', 'class_mean', 'class_cov', 'shared_cov', 'rawmoment'):
        need(np.array_equal(array(models[name]), array(stats[name])), 'model/statistic identity: ' + name)


def first_room(stats, training):
    return array(stats['real_mean'])[0], array(stats['real_cov'])[0]


def prediction_gate(prediction, scores, p0, tau):
    need(scores.dtype == np.float64 and scores.shape == (9, len(p0), CLASSES) and np.isfinite(scores).all(), 'nine finite float64 scores')
    need(isinstance(prediction, dict), 'prediction dictionary required')
    probabilities = array(prediction['prob'])
    need(probabilities.dtype == np.float64 and probabilities.shape == (10, len(p0), CLASSES) and np.isfinite(probabilities).all() and
         np.all((probabilities >= 0) & (probabilities <= 1)), 'ten finite float64 probability branches')
    need(probabilities[0].tobytes() == p0.astype(np.float64).tobytes(), 'source branch values changed')
    source_copy = array(prediction['source_prob'])
    need(source_copy.dtype == p0.dtype and source_copy.shape == p0.shape and source_copy.tobytes() == p0.tobytes(), 'source branch exact dtype/bytes')
    need(tuple(map(str, prediction['branches'])) == BRANCHES, 'fixed probability branch order')
    need(np.allclose(probabilities[1:].sum(2), 1., atol=1e-12, rtol=0), 'non-source probability row sums')
    need(np.all(probabilities[:, p0 == 0] == 0), 'zero p0 support changed')
    with np.errstate(divide='ignore'):
        logp = np.log(p0.astype(np.float64))[None] + scores
    weights = np.exp(logp - logp.max(2, keepdims=True)); expected = weights / weights.sum(2, keepdims=True)
    need(np.allclose(probabilities[1:], expected, atol=1e-12, rtol=1e-10), 'fixed reconstruction/source fusion mismatch')
    need(np.array_equal(array(prediction['score']), scores), 'score/predict mismatch')
    errors, pure = array(prediction['error']), array(prediction['pure_prob'])
    need(errors.dtype == np.float64 and errors.shape == scores.shape and np.isfinite(errors).all() and np.all(errors >= 0), 'finite reconstruction errors')
    need(np.allclose(scores, -errors / (DIM * tau), atol=1e-12, rtol=1e-12), 'fixed error/Dtau scores')
    need(pure.dtype == np.float64 and pure.shape == scores.shape and np.isfinite(pure).all() and np.allclose(pure.sum(2), 1., atol=1e-12, rtol=0), 'pure reconstruction diagnostic probabilities')
    return source_copy.copy(), probabilities


def compute(data, terminal, op, torch, device='cuda:0'):
    source, split, training = (data[k] for k in ('source', 'split', 'training'))
    train = split['train_row']; held = split['held_row']
    tick = time.perf_counter()
    stats = op.prepare_stats(source['feat'][train], training['train_label'], training['train_room'], train.copy())
    terminal.cost['stats_seconds'] = time.perf_counter() - tick
    terminal.check(); tau = statistics_gate(stats, training)
    terminal.put('stats.npz', pack_tree(stats), True); stats_before = fingerprint(stats)
    terminal.progress('training_statistics_saved', 1)
    sync(torch, device); tick = time.perf_counter(); models = op.fit_models(stats, device=device); sync(torch, device)
    terminal.cost['fit_models_seconds'] = time.perf_counter() - tick
    terminal.check(); need(fingerprint(stats) == stats_before, 'fit_models mutated training statistics')
    model_gate(models, stats, training)
    terminal.put('models.npz', pack_tree(models), True); model_before = fingerprint(models)
    terminal.progress('models_saved', 2)
    # Identity-sorted query subset is label-free and contains at most sixteen held rows.
    query_order = np.lexsort((held, source['point_id'][held], source['scene'][held])); parity_rows = held[query_order[:16]]
    mu, covariance = first_room(stats, training)
    index = int(array(models['real_index'])[0]); q = source['feat'][parity_rows].astype(np.float64)
    eigenvalues, eigenvectors = array(models['eigval'])[index], array(models['eigvec'])[index]
    eig_error = np.sum((((q - mu) @ eigenvectors) * (tau / (eigenvalues + tau))) ** 2, axis=1)
    ridge_arrays, ridge_gate = direct_ridge_gate(q, mu, covariance, tau, eig_error)
    ridge_arrays['model_eig_error'] = eig_error; ridge_arrays['model_index'] = np.asarray(index, np.int64)
    ridge_arrays['row_index'] = parity_rows.copy(); terminal.put('ridge_parity.npz', ridge_arrays, True)
    sync(torch, device); tick = time.perf_counter()
    scores = array(op.score(source['feat'][held], models))
    prediction = op.predict(source['feat'][held], source['prob'][held], models)
    sync(torch, device); terminal.cost['prediction_seconds'] = time.perf_counter() - tick
    terminal.check(); source_copy, probabilities = prediction_gate(prediction, scores, source['prob'][held], tau)
    need(fingerprint(models) == model_before and fingerprint(stats) == stats_before, 'score/predict mutated saved statistics/models')
    terminal.put('predictions.npz', dict(branch=np.asarray(BRANCHES), row_index=held.copy(), scene=source['scene'][held].copy(),
        point_id=source['point_id'][held].copy(), coord=source['coord'][held].copy(), source_prob=source_copy,
        prob=probabilities.copy(), score=np.concatenate((np.zeros((1, len(held), CLASSES), np.float64), scores), axis=0)), True)
    terminal.put('errors.npz', dict(error=array(prediction['error']).copy(), pure_prob=array(prediction['pure_prob']).copy()), True)
    terminal.put('gates.json', dict(finite_all_ten=True, source_exact=True, source_storage='predictions.npz/source_prob preserves original dtype and bytes',
        zero_p0_preserved=True, no_jitter=True, tau=tau, direct_ridge=ridge_gate,
        group_count=len(training['group_count']), class_point_count=training['class_point_count'].tolist(),
        class_room_count=training['class_room_count'].tolist(), singleton_training_classes=np.flatnonzero(training['class_room_count'] == 1).tolist(),
        true_shuffled_group_count_and_sizes_equal=True, held_labels_interpreted=False, held_evaluation=False))
    terminal.progress('all_ten_predictions_saved', 3)
    return dict(tau=tau, held_room=str(split['held_room']), train_rows=len(train), held_rows=len(held), branch_count=10)


def gpu_statistics():
    result = subprocess.run(['nvidia-smi', '--id=7', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
        '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True, timeout=3)
    return dict(columns=['index', 'uuid', 'memory_used_MiB', 'memory_total_MiB', 'utilization_percent'],
                csv=result.stdout.strip(), captured_unix=time.time())


def execute(args, terminal):
    data, primary = None, None
    try:
        tick = time.perf_counter(); data = prepare(args, terminal)
        terminal.cost['bind_split_train_labels_seconds'] = time.perf_counter() - tick
        terminal.check(); tick = time.perf_counter()
        import torch
        op = frozen_module(data['paths']['operators'], data['inputs']['operators'])
        terminal.cost['torch_operators_import_seconds'] = time.perf_counter() - tick
        with runtime_scope(torch, terminal):
            terminal.put('gpu_before.json', gpu_statistics())
            result = compute(data, terminal, op, torch)
            terminal.put('gpu_after.json', gpu_statistics())
        terminal.check(); bind_inputs(data['paths'], data['inputs'])
        terminal.cost.update(elapsed_before_seal_seconds=time.monotonic() - terminal.started,
            stage_total_seconds=time.monotonic() - terminal.started,
            estimated_191fold_compute_seconds=ROOMS * sum(terminal.cost[k] for k in ('stats_seconds', 'fit_models_seconds', 'prediction_seconds')),
            estimate_limitations='linear compute-only projection from the identity-selected single fold; not full B runtime or scene deployment',
            cost_scope='cached support statistics, eigensystems and held readout only; not full scene deployment')
        terminal.put('cost.json', terminal.cost)
        files = sorted(p.name for p in terminal.out.iterdir() if p.name not in EXCLUDED)
        need(all((terminal.out / n).is_file() and not (terminal.out / n).is_symlink() for n in files), 'seal files only')
        terminal.check(); write_file(terminal.out / 'snapshot_seal.json', dict(status='sealed', inputs=data['inputs'],
            branch_count=10, train_label_rows=result['train_rows'], held_rows=result['held_rows'], held_labels_interpreted=False,
            held_evaluation=False, predictions_before_evaluation=True, files={n: sha(terminal.out / n) for n in files}))
        verify_seal(terminal.out)
        result.update(decision='engineering_only', snapshot_seal_sha256=sha(terminal.out / 'snapshot_seal.json'))
        return result
    except BaseException as problem:
        primary = problem
        raise
    finally:
        if primary is not None:
            try:
                terminal.cost.update(partial=True, elapsed_seconds=time.monotonic() - terminal.started)
                terminal.put('failure_cost.json', terminal.cost, cleanup=True)
            except BaseException as problem:
                terminal.secondary.append('failure cost: ' + repr(problem))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source-cache', 'bank', 'bank-manifest', 'operators', 'operators-sha256', 'protocol',
                'protocol-sha256', 'worker-sha256', 'out-dir'):
        p.add_argument('--' + key, required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir).resolve()
    need(not out.exists(), 'fresh output directory required; previous attempts retained')
    out.mkdir(parents=True, exist_ok=False); terminal = Terminal(out, started=_ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, INNER - (time.monotonic() - terminal.started)), terminal.expire)
    timer.daemon = True; timer.start(); result, error = {}, None
    try:
        terminal.check(); result = execute(args, terminal); terminal.check()
    except BaseException as problem:
        if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set():
            error = TimeoutError('N17-A inner180 budget exhausted'); error.__traceback__ = problem.__traceback__
        else:
            error = problem
    finally:
        timer.cancel(); completed = terminal.finish(result, error)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
