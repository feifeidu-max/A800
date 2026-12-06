#!/usr/bin/env python3
"""N18-A fixed one-fold conditional-set engineering worker; no evaluation or dispatch."""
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
ROWS, SCANS, ROOMS, CLASSES, DIM, WIDTH, INNER, UPDATES = 7135, 237, 191, 57, 256, 16, 180, 256
SEEDS = (42, 43)
BRANCHES = ('relation_main', 'label_blind', 'relation_shuffle', 'pair_only')
SOURCE_SHA = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
EXCLUDED = {'summary.json', 'run.json', 'progress.json', 'snapshot_seal.json'}
LIMITATIONS = [
    'The frozen source backbone and support-conditioned head already saw the complete support set.',
    'Room holdout isolates this additional conditional module, not unseen support for the full source pipeline.',
    'Features are unnormalized per-visit means; source p0 aggregates the original per-visit head softmax.',
    'Outer-training normalization may contain inner-query-room unlabeled features; context tokens exclude the entire query room.',
    'Singleton-room classes remain context and outer-held predictions, but may not be supervised inner-query targets.',
    'ZIP skipping can decompress uninterpreted held bytes; held label values are never interpreted by this worker.',
    'Seeds 42/43 initialize the conditional module; they are not two formal source-inference seeds.',
    'Blind/pair branches retain nominal parameters although beta is inactive; effective dimensions differ.',
    'Engineering output response is descriptive, not accuracy or effectiveness evidence; repeated support screening can bias selection.',
    'Cached-support fitting costs are not end-to-end scene deployment costs.',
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
    """Lossless ordinary NPZ arrays plus JSON structure; never pickle a state."""
    arrays = {}
    def visit(item):
        if isinstance(item, dict):
            need(all(isinstance(k, str) for k in item), 'string state dictionary keys required')
            return {'dict': {k: visit(item[k]) for k in sorted(item)}}
        if isinstance(item, (tuple, list)):
            return {'tuple' if isinstance(item, tuple) else 'list': [visit(v) for v in item]}
        if item is None:
            return {'none': True}
        v = array(item)
        need(v.dtype.kind in 'biufcUS' and (v.dtype.kind not in 'fc' or np.isfinite(v).all()), 'nonfinite/object state')
        key = 'array_%05d' % len(arrays); arrays[key] = v
        return {'array': key, 'scalar': not isinstance(item, (np.ndarray, np.generic)) and not hasattr(item, 'detach')}
    structure = visit(value)
    arrays['_structure_json'] = np.asarray(json.dumps(structure, sort_keys=True, allow_nan=False))
    return arrays


def unpack_tree(values):
    def visit(node):
        if 'dict' in node:
            return {k: visit(v) for k, v in node['dict'].items()}
        for kind in ('tuple', 'list'):
            if kind in node:
                values = [visit(v) for v in node[kind]]
                return tuple(values) if kind == 'tuple' else values
        if 'none' in node:
            return None
        v = arrays[node['array']].copy()
        return v.item() if node['scalar'] else v
    arrays = values
    return visit(json.loads(str(values['_structure_json'])))


def fingerprint(value):
    digest = hashlib.sha256()
    for key, v in sorted(pack_tree(value).items()):
        digest.update(key.encode()); digest.update(v.dtype.str.encode())
        digest.update(str(v.shape).encode()); digest.update(v.tobytes())
    return digest.hexdigest()


def compact(value):
    if isinstance(value, dict):
        return {str(k): compact(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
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
    path = Path(path); target = path.with_name(path.name + '.tmp') if replace else path
    if arrays:
        need(all(isinstance(v, np.ndarray) and v.dtype.kind != 'O' for v in value.values()), 'NPZ arrays only; no pickle')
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
            raise TimeoutError('N18-A inner180 budget exhausted')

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
        # The normal finally path restores state. Dispatch outer210 handles uninterruptible CUDA work.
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
                    need(result.get('decision') == 'engineering_only' and result.get('fit_count') == 8, 'incomplete engineering result')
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
                record.update(status='failed', completed=False, decision='stop', engineering_passed=False, secondary_errors=self.secondary.copy())
                for name in ('summary.json', 'run.json', 'progress.json'):
                    try:
                        write_file(self.out / name, record, replace=True)
                    except BaseException as problem:
                        print('terminal secondary write: ' + repr(problem), file=sys.stderr, flush=True)
            self.finished = True
            return bool(record['completed'])


def verify_seal(out):
    out = Path(out); receipt = json.loads((out / 'snapshot_seal.json').read_text(encoding='utf-8'))
    need(receipt['status'] == 'sealed' and receipt['fit_count'] == 8 and not receipt['held_labels_interpreted'], 'snapshot seal metadata')
    need(set(receipt['files']).isdisjoint(EXCLUDED), 'mutable files in immutable snapshot')
    for name, digest in receipt['files'].items():
        need(Path(name).name == name and not (out / name).is_symlink(), 'unsafe sealed path')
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
    need(scene.shape == ids.shape == (n,) and scene.dtype.kind == 'U' and ids.dtype == np.int64 and np.all(ids >= 0) and
         len(set(zip(scene.tolist(), ids.tolist()))) == n, 'unique original point identity')
    need(all(re.fullmatch(r'scene\d{4}_\d{2}', str(s)) for s in scene) and len(np.unique(scene)) == SCANS, 'scan inventory')
    need(source['coord'].shape == (n, 3) and source['coord'].dtype == np.float32 and np.isfinite(source['coord']).all() and
         q.shape == (n, DIM) and q.dtype == np.float32 and np.isfinite(q).all(), 'finite source coordinate/features')
    need(p0.dtype == np.float32 and p0.shape == (n, CLASSES) and np.isfinite(p0).all() and np.all((p0 >= 0) & (p0 <= 1)) and
         np.allclose(p0.sum(1), 1., atol=1e-5, rtol=0), 'source p0; no normalization')
    need(meta['control_memory_sha256'] == BANK_SHA and meta['control_nodes'] == n and meta['num_classes'] == CLASSES and
         meta['num_base'] == 12 and set(meta['allowed_labels_by_scene']) == set(scene.tolist()), 'authorized manifest')


def select_fold(source):
    rooms = np.asarray([str(scene)[:9] for scene in source['scene']]); unique, counts = np.unique(rooms, return_counts=True)
    need(len(unique) == ROOMS, 'physical room inventory')
    chosen = min(zip(counts.tolist(), unique.tolist()))[1]; held = rooms == chosen
    return dict(row_index=source['row_index'].copy(), scene=source['scene'].copy(), point_id=source['point_id'].copy(),
        coord=source['coord'].copy(), room=rooms, train_mask=~held, held_mask=held, train_row=np.flatnonzero(~held),
        held_row=np.flatnonzero(held), held_room=np.asarray(chosen), room_inventory=unique, room_point_count=counts.astype(np.int64))


def labels_at(bank, mask):
    """Interpret only train-mask values; ZIP skipping can decompress held bytes."""
    need(isinstance(mask, np.ndarray) and mask.dtype == bool and mask.ndim == 1 and mask.any(), 'training label mask')
    selected = np.flatnonzero(mask)
    with zipfile.ZipFile(bank) as archive, archive.open('label.npy') as stream:
        version = np.lib.format.read_magic(stream); need(version in ((1, 0), (2, 0)), 'label NPY version')
        header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = header(stream)
        need(shape == mask.shape and not fortran and dtype.kind in 'iu', 'label NPY schema')
        start = stream.tell(); result = np.empty(len(selected), np.int64)
        bounds = np.r_[0, np.flatnonzero(np.diff(selected) != 1) + 1, len(selected)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if a == b:
                continue
            stream.seek(start + int(selected[a]) * dtype.itemsize); raw = stream.read(int(b - a) * dtype.itemsize)
            need(len(raw) == (b - a) * dtype.itemsize, 'truncated training labels')
            result[a:b] = np.frombuffer(raw, dtype=dtype)
    need(np.all((result >= 0) & (result < CLASSES)), 'train label range/ignore forbidden')
    return result


def episode_identity(source, split, labels, meta):
    rows = split['train_row']; rooms = split['room'][rows]; scene = source['scene'][rows]
    need(labels.dtype == np.int64 and labels.shape == rows.shape, 'train label alignment')
    for name in np.unique(scene):
        need(set(map(int, labels[scene == name])).issubset(set(meta['allowed_labels_by_scene'][str(name)])), 'unauthorized training label')
    class_count = np.bincount(labels, minlength=CLASSES); need(np.all(class_count > 0), 'class missing in training complement')
    unique = np.unique(rooms); room_classes = [np.unique(labels[rooms == room]) for room in unique]
    class_rooms = np.asarray([len(np.unique(rooms[labels == c])) for c in range(CLASSES)], np.int64)
    eligible = np.asarray([room for room, classes in zip(unique, room_classes) if np.all(class_rooms[classes] > 1)], dtype=unique.dtype)
    excluded = unique[~np.isin(unique, eligible)]; need(len(eligible) > 0, 'no legal whole-room inner-query episode')
    query_mask = np.isin(rooms, eligible); supervised = np.unique(labels[query_mask]); ke = len(supervised)
    target_rooms = np.asarray([len(np.unique(rooms[query_mask & (labels == c)])) for c in range(CLASSES)], np.int64)
    weight = np.zeros(len(rows), np.float64)
    records = []
    for room in unique:
        for c in np.unique(labels[rooms == room]):
            local = np.flatnonzero((rooms == room) & (labels == c)); local = local[np.argsort(rows[local], kind='stable')]
            records.append((str(room), int(rows[local[0]]), int(c), local))
            if room in eligible:
                weight[local] = 1. / (ke * int(target_rooms[c]) * len(local))
    records.sort(key=lambda item: (item[0], item[1]))
    token_room = np.asarray([r[0] for r in records]); token_label = np.asarray([r[2] for r in records], np.int64)
    token_rows = np.concatenate([rows[r[3]] for r in records]); token_count = np.asarray([len(r[3]) for r in records], np.int64)
    token_offsets = np.r_[0, np.cumsum(token_count)]
    token_feat = np.asarray([source['feat'][rows[r[3]]].astype(np.float64).mean(0) for r in records])
    query_rows, context_token, query_offsets, context_offsets = [], [], [0], [0]
    for room in eligible:
        query = rows[rooms == room]; context = np.flatnonzero(token_room != room)
        need(np.array_equal(np.unique(token_label[context]), np.arange(CLASSES)), 'inner context must contain all57 classes')
        query_rows.extend(query.tolist()); context_token.extend(context.tolist())
        query_offsets.append(len(query_rows)); context_offsets.append(len(context_token))
    mass = np.bincount(labels, weights=weight, minlength=CLASSES)
    need(abs(float(weight.sum()) - 1.) <= 1e-12 and np.allclose(mass[supervised], 1. / ke, atol=1e-14, rtol=0), 'episode class-room-point weight mass')
    need(np.all(source['prob'][rows[query_mask], labels[query_mask]] > 0), 'zero p0 at legal supervised target')
    return dict(train_row=rows.copy(), train_label=labels.copy(), train_room=rooms.copy(), class_point_count=class_count,
        class_room_count=class_rooms, outer_train_rooms=unique, eligible_rooms=eligible, excluded_rooms=excluded,
        supervised_classes=supervised, supervised_class_room_count=target_rooms, query_point_weight=weight,
        token_room=token_room, token_label=token_label, token_feat=token_feat,
        token_count=token_count, token_member_rows=token_rows, token_member_offsets=token_offsets,
        episode_query_rows=np.asarray(query_rows, np.int64), episode_query_offsets=np.asarray(query_offsets, np.int64),
        episode_context_token=np.asarray(context_token, np.int64), episode_context_offsets=np.asarray(context_offsets, np.int64))


def schedule_for(rooms, seed):
    generator = np.random.Generator(np.random.PCG64(seed)); result = []
    while len(result) < UPDATES:
        result.extend(generator.permutation(rooms).tolist())
    return np.asarray(result[:UPDATES], dtype=rooms.dtype)


def prepare(args, terminal):
    paths = {key: Path(getattr(args, key)).resolve() for key in ('source_cache', 'bank', 'bank_manifest', 'operators', 'protocol')}
    paths['worker'] = Path(__file__).resolve()
    expected = dict(source_cache=SOURCE_SHA, bank=BANK_SHA, bank_manifest=MANIFEST_SHA,
        operators=args.operators_sha256, protocol=args.protocol_sha256, worker=args.worker_sha256)
    need(all(isinstance(v, str) and re.fullmatch('[0-9a-f]{64}', v) for v in expected.values()), 'full SHA bindings required')
    bind_inputs(paths, expected); source = load_npz(paths['source_cache'])
    meta = json.loads(paths['bank_manifest'].read_text(encoding='utf-8'))
    with np.load(paths['bank'], allow_pickle=False) as bank:
        need(set(bank.files) == {'scene', 'point_id', 'coord', 'feat', 'label', 'patch'}, 'frozen bank schema')
        identity = {key: bank[key] for key in ('scene', 'point_id', 'coord', 'feat')}
    validate_source(source, identity, meta); split = select_fold(source)
    terminal.put('inputs.npz', source, True); terminal.put('split_identity.npz', split, True)
    terminal.put('input_identity.json', dict(inputs=expected, paths={k: str(v) for k, v in paths.items()}, source_p0_normalized=False,
        module_seeds=list(SEEDS), formal_two_source_seeds=False, source_bank_byte_identity=['scene', 'point_id', 'coord', 'feat'], limitations=LIMITATIONS))
    terminal.put('split_seal.json', dict(status='sealed', labels_interpreted=False, inputs=expected,
        held_room=str(split['held_room']), train_rows=len(split['train_row']), held_rows=len(split['held_row']),
        rule='minimum identity point count per physical room; lexical room tie; exact train complement',
        files={n: sha(terminal.out / n) for n in ('inputs.npz', 'split_identity.npz', 'input_identity.json')}))
    terminal.check(); need(sha(paths['bank']) == BANK_SHA, 'bank changed before train label interpretation')
    labels = labels_at(paths['bank'], split['train_mask']); training = episode_identity(source, split, labels, meta)
    terminal.put('episode_identity.npz', training, True)
    return dict(source=source, split=split, training=training, paths=paths, inputs=expected)


def rng_capture(torch, cuda=True):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch_cpu=torch.get_rng_state().clone(),
                torch_cuda=torch.cuda.get_rng_state(0).clone() if cuda else None)


def rng_restore(torch, value, cuda=True):
    random.setstate(value['python']); np.random.set_state(value['numpy']); torch.set_rng_state(value['torch_cpu'])
    if cuda:
        torch.cuda.set_rng_state(value['torch_cuda'], 0)


def seed_rng(torch, seed, cuda=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed(seed)


def backend_capture(torch):
    return dict(threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(), dtype=torch.get_default_dtype(),
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
        cudnn_enabled=torch.backends.cudnn.enabled, cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic, deterministic=torch.are_deterministic_algorithms_enabled(),
        warn_only=torch.is_deterministic_algorithms_warn_only_enabled())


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
            need(os.environ.get('CUDA_VISIBLE_DEVICES') == '7' and torch.cuda.is_available() and torch.cuda.device_count() == 1, 'only physical GPU7 visible')
            need(all(os.environ.get(k) == '4' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')), 'CPU4 dispatch environment')
            torch.cuda.set_device(0); torch.cuda.init(); torch.cuda.reset_peak_memory_stats(0)
        initial = rng_capture(torch, cuda); terminal.put('rng_before.npz', pack_tree(initial), True)
        torch.set_num_threads(4); torch.set_default_dtype(torch.float64)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        terminal.put('runtime.json', dict(torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
            device=device, physical_gpu=7 if cuda else None, dtype='float64', tf32=False, cpu_threads=4,
            interop_threads=backend['interop_threads'], inner_wall_seconds=180, outer_wall_seconds=210,
            updates=UPDATES, module_seeds=list(SEEDS), formal_two_source_seeds=False))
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
    module = ModuleType('_n18_frozen_operators'); module.__file__ = str(path); sys.modules[module.__name__] = module
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    return module


def sync(torch, device):
    if device.startswith('cuda'):
        torch.cuda.synchronize(0)


def fold_gate(fold, training):
    pack_tree(fold)
    for key, expected in (('row', training['train_row']), ('label', training['train_label']),
                          ('room', training['train_room']), ('token_label', training['token_label']),
                          ('token_room', training['token_room']), ('token_member_rows', training['token_member_rows']),
                          ('token_member_offsets', training['token_member_offsets']), ('room_names', training['outer_train_rooms']),
                          ('query_offsets', training['episode_query_offsets']), ('context_token_offsets', training['episode_context_offsets']),
                          ('context_token_index', training['episode_context_token']), ('eligible_classes', training['supervised_classes'])):
        need(np.array_equal(array(fold[key]), expected), 'fold/episode identity: ' + key)
    eligible_index = np.flatnonzero(np.isin(training['outer_train_rooms'], training['eligible_rooms']))
    need(np.array_equal(array(fold['eligible_room_index']), eligible_index), 'eligible whole-room identity')
    query_rows = training['train_row'][array(fold['query_index'])]
    need(np.array_equal(query_rows, training['episode_query_rows']), 'episode query rows')
    need(np.allclose(array(fold['token_mean']), training['token_feat'], atol=1e-12, rtol=1e-12), 'token mean features')
    need(np.allclose(array(fold['query_weight']), training['query_point_weight'], atol=1e-15, rtol=0), 'inner query weights')
    need(float(array(fold['s'])) > 0 and np.isfinite(array(fold['s'])).all(), 'positive training shared scale')


def state_gate(result, branch, seed, training):
    need(isinstance(result, dict) and all(k in result for k in ('state', 'trace', 'diagnostics', 'episode_schedule')), 'fit result API')
    pack_tree(result)
    need(result['diagnostics']['updates'] == UPDATES and len(result['trace']) == UPDATES + 1 and
         [int(item['step']) for item in result['trace']] == list(range(UPDATES + 1)), '256 updates and step0..256 trace')
    state = result['state']
    need(str(state['branch']) == branch and int(state['seed']) == seed, 'fit arm identity')
    for key, shape in (('E', (DIM, WIDTH)), ('WQ', (WIDTH, WIDTH)), ('WK', (WIDTH, WIDTH)), ('WV', (WIDTH, WIDTH))):
        v = array(state[key]); need(v.shape == shape and v.dtype == np.float64 and np.isfinite(v).all(), 'finite float64 parameter: ' + key)
    for key in ('alpha', 'beta'):
        v = array(state[key]); need(v.size == 1 and v.dtype == np.float64 and np.isfinite(v).all(), 'finite float64 scalar: ' + key)
    need(result['diagnostics'].get('nominal_parameters') == 4866, 'fixed nominal parameter count')
    need(float(result['trace'][0]['alpha']) == 0. and float(result['trace'][0]['beta']) == float(np.log(2.)), 'fixed zero-alpha/log2-beta initialization')
    need(np.array_equal(array(result['diagnostics']['eligible_classes']), training['supervised_classes']), 'eligible supervised class identity')
    ordinal = np.flatnonzero(np.isin(training['outer_train_rooms'], training['eligible_rooms']))
    expected_schedule = schedule_for(ordinal, seed)
    need(np.array_equal(array(result['episode_schedule']), expected_schedule), 'fixed shared episode room-ordinal schedule')
    need([int(item['room_ordinal']) for item in result['trace']] == np.r_[expected_schedule, expected_schedule[-1]].tolist(), 'trace episode room-ordinal identity')
    for key, expected in (('token_label', training['token_label']), ('token_room', training['token_room']),
                          ('token_member_rows', training['token_member_rows']), ('token_member_offsets', training['token_member_offsets'])):
        need(np.array_equal(array(state[key]), expected), 'state token identity: ' + key)
    return state


def prediction_gate(op, feat, p0, state):
    before = fingerprint(state); prediction = op.predict(feat, p0, state)
    need(fingerprint(state) == before, 'predict mutated saved state')
    pack_tree(prediction); prob, score = array(prediction['prob']), array(prediction['score'])
    need(prob.shape == score.shape == p0.shape and score.dtype == np.float64 and np.isfinite(score).all() and
         np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1)), 'finite prediction schema')
    need(np.all(prob[p0 == 0] == 0), 'p0 zero support changed')
    if float(array(state['alpha'])) == 0.:
        need(prob.dtype == p0.dtype and prob.tobytes() == p0.tobytes(), 'alpha0 exact source dtype/bytes')
    else:
        need(prob.dtype == np.float64 and np.allclose(prob.sum(1), 1., atol=1e-12, rtol=0), 'float64 probability row sum')
        with np.errstate(divide='ignore'):
            logp = np.log(p0.astype(np.float64)) + float(array(state['alpha'])) * score
        weight = np.exp(logp - logp.max(1, keepdims=True)); expected = weight / weight.sum(1, keepdims=True)
        need(np.allclose(prob, expected, atol=1e-12, rtol=1e-10), 'fixed alpha score source fusion')
    original = array(prediction['source_prob'])
    need(original.dtype == p0.dtype and original.shape == p0.shape and original.tobytes() == p0.tobytes(), 'reported source copy exact')
    source64 = array(prediction['source64'])
    need(source64.dtype == np.float64 and source64.shape == p0.shape and source64.tobytes() == p0.astype(np.float64).tobytes(), 'lossless source float64 cast')
    return prob, score


def close_prediction(actual, expected, message):
    need(actual.shape == expected.shape and np.isfinite(actual).all() and
         np.all(np.abs(actual - expected) <= 1e-10 + 1e-10 * np.abs(expected)), message)
    return float(np.max(np.abs(actual - expected), initial=0))


def structural_gates(op, feat, p0, state, fold, training):
    q, p = feat[:16], p0[:16]; full, fullscore = prediction_gate(op, q, p, state)
    errors = {}
    for chunk in (1, 7, 8):
        pieces = [prediction_gate(op, q[i:i + chunk], p[i:i + chunk], state) for i in range(0, len(q), chunk)]
        actual, score = np.concatenate([v[0] for v in pieces]), np.concatenate([v[1] for v in pieces])
        errors['chunk%d' % chunk] = close_prediction(actual, full, 'query batching changed prediction')
        close_prediction(score, fullscore, 'query batching changed class scores')
    reverse, reverse_score = prediction_gate(op, q[::-1].copy(), p[::-1].copy(), state)
    errors['reverse'] = close_prediction(reverse[::-1], full, 'reverse query order changed prediction')
    close_prediction(reverse_score[::-1], fullscore, 'reverse query order changed class score')
    generator = np.random.Generator(np.random.PCG64(20261118)); order = generator.permutation(CLASSES)
    inverse = np.argsort(order)
    permuted = copy.deepcopy(state); permuted['token_label'] = inverse[array(state['token_label'])]
    moved, moved_score = prediction_gate(op, q, p[:, order].copy(), permuted)
    errors['class_permutation'] = close_prediction(moved, full[:, order], 'joint label/p0 class permutation failed')
    close_prediction(moved_score, fullscore[:, order], 'class score permutation failed')
    # Rebuild only train-side metadata with relabeled classes; token order/membership must stay unchanged.
    relabeled_fold = op.prepare_fold(array(fold['feat']), array(fold['p0'])[:, order].copy(),
        inverse[array(fold['label'])], array(fold['room']), array(fold['row']))
    for key in ('token_mean', 'token_room', 'token_member_rows', 'token_member_offsets', 'token_min_row'):
        need(np.array_equal(array(relabeled_fold[key]), array(fold[key])), 'token order depends on numeric class ID: ' + key)
    need(np.array_equal(array(relabeled_fold['token_label']), inverse[array(fold['token_label'])]), 'support token labels did not permute')
    return dict(passed=True, max_absolute=errors, atol=1e-10, rtol=1e-10,
        response_interpretation='structural checks only; no accuracy, class-ID argmax tie breaking or effectiveness claim')


def run_fits(data, terminal, op, torch, device='cuda:0'):
    source, split, training = (data[k] for k in ('source', 'split', 'training')); train, held = split['train_row'], split['held_row']
    tick = time.perf_counter()
    fold = op.prepare_fold(source['feat'][train], source['prob'][train], training['train_label'], training['train_room'], train.copy())
    terminal.cost['prepare_fold_seconds'] = time.perf_counter() - tick
    fold_gate(fold, training); terminal.put('fold_data.npz', pack_tree(fold), True); fold_before = fingerprint(fold)
    records = []
    for seed in SEEDS:
        seed_rng(torch, seed, device.startswith('cuda')); start = rng_capture(torch, device.startswith('cuda'))
        terminal.put('rng_seed%d_start.npz' % seed, pack_tree(start), True)
        for branch in BRANCHES:
            terminal.check(); rng_restore(torch, start, device.startswith('cuda'))
            need(fingerprint(rng_capture(torch, device.startswith('cuda'))) == fingerprint(start), 'same-seed fit RNG start')
            sync(torch, device); tick = time.perf_counter()
            result = op.fit_one(fold, branch, seed, device=device)
            sync(torch, device); fit_seconds = time.perf_counter() - tick
            terminal.cost.setdefault('arms', []).append(dict(seed=seed, branch=branch, training_seconds=fit_seconds))
            terminal.check(); need(fingerprint(fold) == fold_before, 'fit mutated frozen outer-fold data')
            state = state_gate(result, branch, seed, training); tag = '%d_%s' % (seed, branch)
            terminal.put('state_' + tag + '.npz', pack_tree(result), True)
            terminal.put('trace_' + tag + '.json', dict(branch=branch, seed=seed, trace=compact(result['trace']),
                diagnostics=compact(result['diagnostics']), full_trace_in='state_' + tag + '.npz'))
            terminal.put('schedule_' + tag + '.npz', dict(room=array(result['episode_schedule']).copy()), True)
            tick = time.perf_counter(); zero = copy.deepcopy(state); zero['alpha'] = np.asarray(0., np.float64)
            zero_prob, _ = prediction_gate(op, source['feat'][held], source['prob'][held], zero)
            need(zero_prob.astype(np.float64).tobytes() == source['prob'][held].astype(np.float64).tobytes(), 'alpha0 lossless float64 cast')
            prob, score = prediction_gate(op, source['feat'][held], source['prob'][held], state)
            structural = structural_gates(op, source['feat'][held], source['prob'][held], state, fold, training) if branch == 'relation_main' else None
            terminal.put('predictions_' + tag + '.npz', dict(row_index=held.copy(), scene=source['scene'][held].copy(),
                point_id=source['point_id'][held].copy(), coord=source['coord'][held].copy(), source_prob=source['prob'][held].copy(),
                prob=prob.astype(np.float64), score=score.copy(), branch=np.asarray(branch), seed=np.asarray(seed, np.int64)), True)
            sync(torch, device); prediction_seconds = time.perf_counter() - tick
            terminal.cost['arms'][-1]['prediction_seconds'] = prediction_seconds
            record = dict(seed=seed, branch=branch, finite=True, alpha0_source_exact=True, updates=UPDATES,
                schedule_shared_and_fixed=True, structural=structural, training_seconds=fit_seconds,
                prediction_seconds=prediction_seconds, state_unchanged=True)
            terminal.put('gates_' + tag + '.json', record); records.append(record)
            terminal.progress('arm_predictions_saved', len(records))
    need(len(records) == 8 and fingerprint(fold) == fold_before, 'all eight finite fits and unchanged fold required')
    terminal.put('gates.json', dict(finite_all_eight=True, arms=records, nominal_parameters=4866,
        episode_weight_sum=float(training['query_point_weight'].sum()), supervised_classes=training['supervised_classes'].tolist(),
        excluded_query_rooms=training['excluded_rooms'].tolist(), held_labels_interpreted=False, held_evaluation=False))
    return records


def gpu_statistics():
    result = subprocess.run(['nvidia-smi', '--id=7', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
        '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True, timeout=3)
    return dict(columns=['index', 'uuid', 'memory_used_MiB', 'memory_total_MiB', 'utilization_percent'],
                csv=result.stdout.strip(), captured_unix=time.time())


def execute(args, terminal):
    primary = None
    try:
        tick = time.perf_counter(); data = prepare(args, terminal)
        terminal.cost['bind_split_train_labels_seconds'] = time.perf_counter() - tick
        terminal.check(); tick = time.perf_counter()
        import torch
        op = frozen_module(data['paths']['operators'], data['inputs']['operators'])
        terminal.cost['torch_operators_import_seconds'] = time.perf_counter() - tick
        with runtime_scope(torch, terminal):
            terminal.put('gpu_before.json', gpu_statistics()); records = run_fits(data, terminal, op, torch)
            terminal.put('gpu_after.json', gpu_statistics())
        terminal.check(); bind_inputs(data['paths'], data['inputs'])
        terminal.cost.update(fit_total_seconds=sum(v['training_seconds'] for v in records),
            total_fit_seconds=sum(v['training_seconds'] for v in records),
            predict_total_seconds=sum(v['prediction_seconds'] for v in records),
            total_prediction_seconds=sum(v['prediction_seconds'] for v in records), elapsed_before_seal_seconds=time.monotonic() - terminal.started,
            stage_total_seconds=time.monotonic() - terminal.started,
            estimated_191fold_compute_seconds=ROOMS * (terminal.cost['prepare_fold_seconds'] + sum(v['training_seconds'] + v['prediction_seconds'] for v in records)),
            estimate_limitations='linear compute estimate from the identity-selected single fold, not full B or full scene deployment cost')
        terminal.put('cost.json', terminal.cost)
        files = sorted(p.name for p in terminal.out.iterdir() if p.name not in EXCLUDED)
        need(all((terminal.out / n).is_file() and not (terminal.out / n).is_symlink() for n in files), 'immutable seal files only')
        terminal.check(); write_file(terminal.out / 'snapshot_seal.json', dict(status='sealed', inputs=data['inputs'], fit_count=8,
            train_label_rows=len(data['split']['train_row']), held_rows=len(data['split']['held_row']), held_labels_interpreted=False,
            held_evaluation=False, predictions_before_evaluation=True, files={n: sha(terminal.out / n) for n in files}))
        verify_seal(terminal.out)
        return dict(decision='engineering_only', fit_count=8, held_room=str(data['split']['held_room']),
            train_rows=len(data['split']['train_row']), held_rows=len(data['split']['held_row']),
            snapshot_seal_sha256=sha(terminal.out / 'snapshot_seal.json'))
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
    for key in ('source-cache', 'bank', 'bank-manifest', 'operators', 'operators-sha256', 'protocol', 'protocol-sha256', 'worker-sha256', 'out-dir'):
        p.add_argument('--' + key, required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir).resolve()
    need(not out.exists(), 'fresh output required; prior attempts retained')
    out.mkdir(parents=True, exist_ok=False); terminal = Terminal(out, started=_ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, INNER - (time.monotonic() - terminal.started)), terminal.expire)
    timer.daemon = True; timer.start(); result, error = {}, None
    try:
        terminal.check(); result = execute(args, terminal); terminal.check()
    except BaseException as problem:
        if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set():
            error = TimeoutError('N18-A inner180 budget exhausted'); error.__traceback__ = problem.__traceback__
        else:
            error = problem
    finally:
        timer.cancel(); completed = terminal.finish(result, error)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
