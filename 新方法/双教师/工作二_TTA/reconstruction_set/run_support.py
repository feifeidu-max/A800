#!/usr/bin/env python3
"""N17-B: 191 room complements, complete prediction seal, then support evaluation."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import random
import sys
import threading
import time
import traceback
import zipfile

_ENTRY = time.monotonic()
import numpy as np

sys.dont_write_bytecode = True
BRANCHES = ('source', 'class_mean', 'shared', 'pooled', 'raw_FRN', 'room_mean',
            'room_average', 'room_best', 'shuffled_room', 'room_worst',
            'N16_unconstrained_seed42', 'N16_unconstrained_seed43')
FIXED = dict(source_cache='3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920',
             bank='0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
             bank_manifest='ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
             control_predictions='6e3ccd036c6d160a81a200a5aa2b35a7373cf695009788718b955e8a1fdacc1f')
BUDGET, OUTER_BUDGET, N, C, D, FOLDS = 1800, 1830, 7135, 57, 256, 191
THREAD_ENV = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')


def need(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def write(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(jsonable(data), stream, indent=2, allow_nan=False)
    os.replace(temporary, path)


def save(path, data):
    with Path(path).open('xb') as stream:
        np.savez(stream, **data)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def module(path, expected, name):
    need(sha(path) == expected, 'module SHA changed: ' + name)
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def safe_path(root, relative):
    need(isinstance(relative, str) and relative and '\\' not in relative and ':' not in relative,
         'unsafe seal path')
    parts = PurePosixPath(relative)
    need(not parts.is_absolute() and '..' not in parts.parts and parts.parts
         and str(parts) == relative, 'unsafe seal path')
    path = Path(root)
    for part in parts.parts:
        path = path / part
        need(not path.is_symlink(), 'unsafe seal symlink')
    return path


def check_seal(root, name):
    receipt = read(safe_path(root, name))
    need(receipt.get('status') == 'sealed' and isinstance(receipt.get('files'), dict)
         and receipt['files'], 'not sealed: ' + name)
    for relative, digest in receipt['files'].items():
        path = safe_path(root, relative)
        need(path.is_file() and sha(path) == digest, 'sealed file changed: ' + relative)
    return receipt


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


class ArrayStore:
    """Lossless disk deduplication only; no cross-fold numerical/statistical cache."""
    def __init__(self, root):
        self.root, self.objects = Path(root), {}
        (self.root / 'objects').mkdir(exist_ok=False)

    def put(self, value):
        array = np.ascontiguousarray(value)
        digest = array_sha(array)
        identity = hashlib.sha256((array.dtype.str + json.dumps(list(array.shape)) + digest).encode()).hexdigest()
        if identity not in self.objects:
            relative = 'objects/' + identity + '.npy'
            path = self.root / relative
            with path.open('xb') as stream:
                np.lib.format.write_array(stream, array, allow_pickle=False)
            self.objects[identity] = dict(path=relative, sha256=sha(path), array_sha256=digest,
                                          dtype=array.dtype.str, shape=list(array.shape))
        return dict(self.objects[identity])

    def bundle(self, directory, name, data):
        """Every square matrix slice is addressed separately, including 256x256 slices."""
        directory = Path(directory)
        small, records = {}, {}
        relative_small = (directory / (name + '_small.npz')).relative_to(self.root).as_posix()
        for key, value in data.items():
            array = np.asarray(value)
            need(array.dtype.kind in 'biufUS', 'non-flat model array: ' + key)
            if array.dtype.kind == 'f':
                need(array.dtype == np.float64 and np.isfinite(array).all(), 'float64 model array: ' + key)
            record = dict(dtype=array.dtype.str, shape=list(array.shape))
            if array.ndim == 3 and array.shape[1] == array.shape[2]:
                record.update(layout='axis0', axis=0, objects=[self.put(a) for a in array])
            elif array.ndim == 2 and array.shape[0] == array.shape[1]:
                record.update(layout='single', object=self.put(array))
            else:
                small[key] = array
                record.update(layout='npz', path=relative_small, key=key, array_sha256=array_sha(array))
            records[key] = record
        save(self.root / relative_small, small)
        receipt = directory / (name + '_ref.json')
        write(receipt, dict(format='n17_matrix_slices_v1', arrays=records,
                            small_file=dict(path=relative_small, sha256=sha(self.root / relative_small))))
        return receipt


def load_bundle(root, relative):
    """Audit/rebuild API; no pickle and no references outside the sealed output root."""
    receipt = read(safe_path(root, relative))
    need(receipt.get('format') == 'n17_matrix_slices_v1', 'model reference format')
    small_file = receipt['small_file']
    path = safe_path(root, small_file['path'])
    need(sha(path) == small_file['sha256'], 'small model file changed')
    with np.load(path, allow_pickle=False) as archive:
        small = {key: archive[key] for key in archive.files}
    def object_array(record):
        path = safe_path(root, record['path'])
        need(sha(path) == record['sha256'], 'matrix object changed')
        value = np.load(path, allow_pickle=False)
        need(value.dtype.str == record['dtype'] and list(value.shape) == record['shape']
             and array_sha(value) == record['array_sha256'], 'matrix object identity')
        return value
    result = {}
    for key, record in receipt['arrays'].items():
        if record['layout'] == 'axis0':
            need(record.get('axis') == 0, 'model matrix axis')
            value = np.stack([object_array(item) for item in record['objects']])
        elif record['layout'] == 'single':
            value = object_array(record['object'])
        else:
            need(record['layout'] == 'npz' and record['path'] == small_file['path'], 'model array reference')
            value = small[record['key']]
            need(array_sha(value) == record['array_sha256'], 'small array identity')
        need(value.dtype.str == record['dtype'] and list(value.shape) == record['shape'], 'model array schema')
        result[key] = value
    return result


def labels_at(path, mask):
    """Interpret selected integer values only; ZIP seeking may decompress other bytes."""
    mask = np.asarray(mask)
    need(mask.dtype == bool and mask.shape == (N,), 'label selection schema')
    rows = np.flatnonzero(mask)
    with zipfile.ZipFile(path) as archive, archive.open('label.npy') as stream:
        version = np.lib.format.read_magic(stream)
        need(version in ((1, 0), (2, 0)), 'NPY label version')
        header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = header(stream)
        need(shape == mask.shape and not fortran and dtype.kind in 'iu', 'label array schema')
        start = stream.tell()
        values = np.empty(len(rows), np.int64)
        cuts = np.r_[0, np.flatnonzero(np.diff(rows) != 1) + 1, len(rows)]
        for left, right in zip(cuts[:-1], cuts[1:]):
            if left == right:
                continue
            stream.seek(start + int(rows[left]) * dtype.itemsize)
            raw = stream.read(int(right - left) * dtype.itemsize)
            need(len(raw) == int(right - left) * dtype.itemsize, 'truncated label values')
            values[left:right] = np.frombuffer(raw, dtype=dtype)
    need(np.all((values >= 0) & (values < C)), 'invalid authorized label')
    return values


def authorize(labels, scenes, meta):
    need(labels.shape == scenes.shape, 'training authorization axes')
    for scene in np.unique(scenes):
        need(set(map(int, labels[scenes == scene])).issubset(
            set(meta['allowed_labels_by_scene'][str(scene)])), 'unauthorized training label')


def expected_identity(args):
    return dict(FIXED, operators=args.operators_sha256, evaluator=args.evaluator_sha256,
                protocol=args.protocol_sha256, worker=args.worker_sha256)


def verify_baseline(args):
    """A engineering seal must pass before any B asset/label array is loaded."""
    base, expected = Path(args.baseline_dir), expected_identity(args)
    need(sha(base / 'summary.json') == args.baseline_summary_sha256
         and sha(base / 'snapshot_seal.json') == args.baseline_seal_sha256, 'A baseline SHA mismatch')
    summary = read(base / 'summary.json')
    need(summary.get('completed') is True and summary.get('engineering_passed') is True
         and summary.get('method_success') is False and summary.get('decision') == 'engineering_only'
         and summary.get('branch_count') == 10 and summary.get('held_labels_interpreted') is False,
         'A did not pass sealed engineering')
    seal = check_seal(base, 'snapshot_seal.json')
    need(seal.get('held_labels_interpreted') is False and seal.get('branch_count') == 10,
         'A held labels were interpreted or branches missing')
    need(summary.get('snapshot_seal_sha256') == args.baseline_seal_sha256, 'A summary/seal identity mismatch')
    for key in ('source_cache', 'bank', 'bank_manifest', 'operators', 'protocol'):
        need(seal.get('inputs', {}).get(key) == expected[key], 'A/B input mismatch: ' + key)
    need('cost.json' in seal['files'], 'A cost is not sealed')
    cost = read(base / 'cost.json')
    names = ('stats_seconds', 'fit_models_seconds', 'prediction_seconds')
    need(all(key in cost for key in names), 'A sealed timing fields missing')
    seconds = [float(cost[key]) for key in names]
    held = summary.get('held_rows')
    need(all(np.isfinite(v) and v >= 0 for v in seconds) and isinstance(held, int) and 0 < held < N,
         'A sealed timing schema')
    projected = FOLDS * (seconds[0] + seconds[1]) + seconds[2] * N / held
    need(projected <= BUDGET, 'A projection exceeds fixed1800 budget; stop without deleting controls or folds')
    return dict(summary_sha256=args.baseline_summary_sha256, seal_sha256=args.baseline_seal_sha256,
                A_held_rows=held, A_cost=cost, projected_compute_seconds=projected,
                projection_scope='191 stats/eigensolves plus held readout scaled to 7135 rows; excludes B I/O',
                inner_seconds=BUDGET, outer_seconds=OUTER_BUDGET)


def bind(args):
    paths = {name: Path(getattr(args, name)) for name in FIXED}
    paths.update(operators=Path(args.operators), evaluator=Path(args.evaluator), protocol=Path(args.protocol),
                 worker=Path(__file__))
    identity = expected_identity(args)
    need({name: sha(path) for name, path in paths.items()} == identity, 'input/code identity mismatch')
    with np.load(args.source_cache, allow_pickle=False) as archive:
        need(set(archive.files) == {'row_index', 'scene', 'point_id', 'coord', 'feat', 'prob'}, 'source fields')
        source = {key: archive[key] for key in archive.files}
    meta = read(args.bank_manifest)
    need(source['row_index'].dtype.kind in 'iu' and np.array_equal(source['row_index'], np.arange(N))
         and source['feat'].shape == (N, D) and source['prob'].shape == (N, C), 'source axes')
    need(source['feat'].dtype == source['prob'].dtype == np.float32
         and np.isfinite(source['feat']).all() and np.isfinite(source['prob']).all(), 'source dtype/finite')
    need(np.all(source['prob'] >= 0) and np.max(np.abs(source['prob'].astype(np.float64).sum(1) - 1)) <= 1e-5,
         'source original p0')
    need(source['scene'].shape == source['point_id'].shape == (N,) and source['scene'].dtype.kind in 'US'
         and source['point_id'].dtype.kind in 'iu' and source['coord'].shape == (N, 3)
         and np.isfinite(source['coord']).all(), 'source point identity')
    need(len(set(zip(map(str, source['scene']), map(int, source['point_id'])))) == N, 'nonunique support point')
    with np.load(args.bank, allow_pickle=False) as bank:
        for key in ('scene', 'point_id', 'coord', 'feat'):
            value = bank[key]
            need(value.dtype == source[key].dtype and value.shape == source[key].shape
                 and value.tobytes() == source[key].tobytes(), 'source/bank mismatch: ' + key)
    room = np.asarray([str(scene)[:9] for scene in source['scene']])
    need(len(np.unique(room)) == FOLDS and len(np.unique(source['scene'])) == 237, 'support room/scene inventory')
    need(meta['control_memory_sha256'] == FIXED['bank'] and meta['control_nodes'] == N
         and meta['num_classes'] == C and meta['num_base'] == 12, 'authorization manifest')
    need(set(meta['allowed_labels_by_scene']) == set(map(str, source['scene'])), 'authorization scene inventory')
    return source, room, meta, paths, identity


def control_predictions(path, source, room):
    """Read only N16 pred/prob and identity fields, never any label/evaluation field."""
    keys = ('prob', 'pred', 'branches', 'residual_feature_seed', 'row_index', 'scene', 'point_id', 'coord',
            'room', 'fold_id', 'fold_room', 'coverage')
    with np.load(path, allow_pickle=False) as archive:
        need(set(keys).issubset(archive.files), 'N16 control identity fields missing')
        data = {key: archive[key] for key in keys}
    for key in ('row_index', 'scene', 'point_id', 'coord'):
        need(data[key].dtype == source[key].dtype and data[key].shape == source[key].shape
             and data[key].tobytes() == source[key].tobytes(), 'N16 identity mismatch: ' + key)
    rooms, fold_id = np.unique(room, return_inverse=True)
    need(np.array_equal(data['room'], room) and np.array_equal(data['fold_room'], rooms)
         and np.array_equal(data['fold_id'], fold_id) and np.array_equal(data['coverage'], np.ones(len(room))),
         'N16 rooms/folds/coverage mismatch')
    need(np.array_equal(data['residual_feature_seed'], [42, 43])
         and tuple(data['branches']) == ('source', 'unconstrained', 'random_null', 'base_KL', 'base_null'),
         'N16 control branches/seeds')
    prob, pred = data['prob'], data['pred']
    need(prob.dtype == np.float64 and prob.shape == (2, 5, len(room), C)
         and np.isfinite(prob).all() and np.all(prob >= 0)
         and np.max(np.abs(prob.sum(3) - 1)) <= 1e-5, 'N16 control probability schema')
    need(pred.dtype.kind in 'iu' and pred.shape == prob.shape[:-1] and np.array_equal(pred, prob.argmax(3)),
         'N16 control prediction schema')
    original = source['prob'].astype(np.float64)
    need(all(prob[index, 0].tobytes() == original.tobytes() for index in range(2)), 'N16 original p0 mismatch')
    return prob[:, 1].copy()


def prepare_fold(bank, out, source, room, held_room, fold, meta):
    mask = room != held_room
    train, held = np.flatnonzero(mask), np.flatnonzero(~mask)
    need(len(train) and len(held) and not np.intersect1d(train, held).size, 'invalid room split')
    directory = Path(out) / 'folds' / ('fold%03d' % fold)
    directory.mkdir(parents=True, exist_ok=False)
    save(directory / 'split.npz', dict(train_row=train, held_row=held, held_room=np.asarray(held_room),
                                     train_room=room[train], held_scene=source['scene'][held],
                                     held_point_id=source['point_id'][held], fold_id=np.asarray(fold)))
    write(directory / 'split_seal.json', dict(status='sealed', training_labels_interpreted=False,
                                             held_labels_interpreted=False, physical_room=str(held_room),
                                             bank_sha256=FIXED['bank'], source_sha256=FIXED['source_cache'],
                                             files={'split.npz': sha(directory / 'split.npz')}))
    check_seal(directory, 'split_seal.json')
    labels = labels_at(bank, mask)
    authorize(labels, source['scene'][train], meta)
    need(np.array_equal(np.unique(labels), np.arange(C)), 'missing class in training complement')
    return directory, train, held, labels


def check_groups(stats, train, room, labels):
    need(np.array_equal(stats['train_rows'], train), 'training row identity changed')
    need(np.isfinite(stats['tau']) and float(stats['tau']) > 0, 'training tau invalid')
    lookup = {int(row): index for index, row in enumerate(train)}
    for prefix in ('real', 'shuffle'):
        rows, offsets, counts = stats[prefix + '_rows'], stats[prefix + '_row_offsets'], stats[prefix + '_count']
        need(np.array_equal(np.sort(rows), train) and np.array_equal(offsets, np.r_[0, np.cumsum(counts)])
             and np.all(counts > 0), 'group membership does not cover training complement')
        need(len(counts) == len(stats[prefix + '_class']) == len(stats[prefix + '_room']), 'group axes')
        for index, count in enumerate(counts):
            members = rows[int(offsets[index]):int(offsets[index + 1])]
            local = np.asarray([lookup[int(row)] for row in members])
            cls = int(stats[prefix + '_class'][index])
            need(np.all(labels[local] == cls), 'group contains another class')
            if prefix == 'real':
                need(np.all(room[members] == stats['real_room'][index]), 'group contains another physical room')
                expected = 1. / (C * int(stats['class_room_count'][cls]) * int(count))
                need(np.allclose(stats['point_weight'][local], expected, rtol=1e-12, atol=0), 'training room weight')
    for key in ('count', 'class', 'room', 'row_offsets'):
        need(np.array_equal(stats['real_' + key], stats['shuffle_' + key]), 'shuffle changed group resources')
    need(np.array_equal(stats['class_count'], np.bincount(labels, minlength=C)), 'class count changed')
    expected = np.array([len(np.unique(room[train][labels == cls])) for cls in range(C)])
    need(np.array_equal(stats['class_room_count'], expected), 'class room count changed')


def check_prediction(prediction, p0, tau):
    count = len(p0)
    need(tuple(prediction['branches']) == BRANCHES[:10], 'reconstruction branch inventory')
    for key, shape in (('prob', (10, count, C)), ('score', (9, count, C)),
                       ('error', (9, count, C)), ('pure_prob', (9, count, C))):
        value = prediction[key]
        need(isinstance(value, np.ndarray) and value.dtype == np.float64 and value.shape == shape
             and np.isfinite(value).all(), 'held ' + key + ' schema')
    prob, score, error, pure = (prediction[key] for key in ('prob', 'score', 'error', 'pure_prob'))
    need(np.all(prob >= 0) and np.all(error >= 0) and np.all(pure >= 0), 'negative probability/error')
    need(prob[0].tobytes() == p0.astype(np.float64).tobytes(), 'source float64 promotion changed')
    need(prediction['source_prob'].dtype == p0.dtype and prediction['source_prob'].tobytes() == p0.tobytes(),
         'source original byte copy changed')
    need(np.max(np.abs(prob[1:].sum(2) - 1)) <= 1e-10 and np.max(np.abs(pure.sum(2) - 1)) <= 1e-10,
         'held probability row sums')
    need(np.all(prob[1:, p0 == 0] == 0), 'source zero support changed')
    need(np.allclose(score, -error / (D * float(tau)), rtol=1e-12, atol=1e-12), 'score/error scale mismatch')
    logp0 = np.full(p0.shape, -np.inf, np.float64)
    selected = p0 > 0
    logp0[selected] = np.log(p0[selected].astype(np.float64))
    logp = logp0[None] + score
    weight = np.exp(logp - logp.max(2, keepdims=True))
    expected = weight / weight.sum(2, keepdims=True)
    need(np.allclose(prob[1:], expected, rtol=1e-10, atol=1e-12), 'source fusion formula mismatch')


class Terminal:
    def __init__(self, out, started=None):
        self.out, self.started = Path(out), time.monotonic() if started is None else started
        self.lock, self.finished, self.secondary = threading.RLock(), False, []
        self.expired = threading.Event()

    def check(self):
        if self.expired.is_set() or time.monotonic() - self.started >= BUDGET:
            raise TimeoutError('N17-B fixed1800 budget exceeded')

    def progress(self, completed, room, phase):
        self.check()
        with self.lock:
            if not self.finished:
                write(self.out / 'progress.json', dict(status='running', phase=phase, index=completed, total=FOLDS,
                                                       physical_room=str(room), elapsed_seconds=time.monotonic() - self.started))

    def finish(self, result, error=None):
        with self.lock:
            if self.finished:
                return
            record = dict(result, status='timeout' if isinstance(error, TimeoutError) else 'failed' if error else 'completed',
                          completed=error is None, engineering_passed=error is None, method_success=False,
                          formal_eligible=False, automatic_next_stage=False, unlock_locked_validation=False,
                          elapsed_seconds=time.monotonic() - self.started, secondary_errors=self.secondary)
            if error is not None:
                record.update(decision='stop', primary_error=dict(type=type(error).__name__, message=str(error),
                              traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__))))
            for name in ('summary.json', 'run.json', 'progress.json'):
                write(self.out / name, record)
            self.finished = True

    def expire(self):
        with self.lock:
            if self.finished:
                return
            self.expired.set()
        import _thread
        _thread.interrupt_main()


@contextmanager
def runtime_scope(torch, terminal):
    """Limit visible GPU/CPU and restore RNG, backend, intra-op state, never inter-op."""
    from threadpoolctl import threadpool_limits
    need(os.environ.get('CUDA_VISIBLE_DEVICES') == '7' and torch.cuda.is_available()
         and torch.cuda.device_count() == 1, 'GPU7 only')
    torch.cuda.init()
    torch.cuda.set_device(0)
    state = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state(0),
             torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.get_num_threads(), torch.get_default_dtype())
    environment = {key: os.environ.get(key) for key in THREAD_ENV}
    try:
        for key in THREAD_ENV:
            os.environ[key] = '4'
        torch.set_num_threads(4)
        torch.set_default_dtype(torch.float64)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats(0)
        with threadpool_limits(limits=4):
            yield
    finally:
        primary, restore_errors = sys.exc_info()[1], []
        actions = (lambda: random.setstate(state[0]), lambda: np.random.set_state(state[1]),
                   lambda: torch.set_rng_state(state[2]), lambda: torch.cuda.set_rng_state(state[3], 0),
                   lambda: setattr(torch.backends.cuda.matmul, 'allow_tf32', state[4]),
                   lambda: setattr(torch.backends.cudnn, 'allow_tf32', state[5]),
                   lambda: torch.set_num_threads(state[6]), lambda: torch.set_default_dtype(state[7]))
        for action in actions:
            try:
                action()
            except BaseException as problem:
                restore_errors.append(type(problem).__name__ + ': ' + str(problem))
        for key, value in environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        try:
            npstate = np.random.get_state()
            need(random.getstate() == state[0] and npstate[0] == state[1][0]
                 and np.array_equal(npstate[1], state[1][1]) and npstate[2:] == state[1][2:]
                 and torch.equal(torch.get_rng_state(), state[2]) and torch.equal(torch.cuda.get_rng_state(0), state[3]),
                 'RNG restore failed')
            need(torch.backends.cuda.matmul.allow_tf32 == state[4] and torch.backends.cudnn.allow_tf32 == state[5]
                 and torch.get_num_threads() == state[6] and torch.get_default_dtype() == state[7], 'backend restore failed')
        except BaseException as problem:
            restore_errors.append(type(problem).__name__ + ': ' + str(problem))
        terminal.secondary.extend(restore_errors)
        if restore_errors and primary is None:
            raise RuntimeError('runtime restore failed: ' + '; '.join(restore_errors))


def run_folds(args, out, terminal, source, room, meta, op, controls, torch):
    rooms, fold_ids = np.unique(room, return_inverse=True)
    probability = np.full((12, N, C), np.nan, np.float64)
    probability[0], probability[10:] = source['prob'], controls
    scores = np.full((9, N, C), np.nan, np.float64)
    errors, pure = np.empty_like(scores), np.empty_like(scores)
    coverage, records = np.zeros(N, np.int64), []
    store = ArrayStore(out)
    for fold, held_room in enumerate(rooms):
        terminal.progress(fold, held_room, 'split_then_training_labels')
        fold_started = time.perf_counter()
        directory, train, held, labels = prepare_fold(args.bank, out, source, room, held_room, fold, meta)
        terminal.progress(fold, held_room, 'prepare_stats')
        started = time.perf_counter()
        stats = op.prepare_stats(source['feat'][train].astype(np.float64), labels, room[train], train)
        stats_seconds = time.perf_counter() - started
        check_groups(stats, train, room, labels)
        terminal.check()
        tick = time.perf_counter()
        store.bundle(directory, 'stats', stats)
        save_seconds = time.perf_counter() - tick
        terminal.progress(fold, held_room, 'fit_models')
        tick = time.perf_counter()
        models = op.fit_models(stats, device='cuda:0')
        torch.cuda.synchronize(0)
        fit_seconds = time.perf_counter() - tick
        terminal.check()
        tick = time.perf_counter()
        store.bundle(directory, 'models', models)
        save_seconds += time.perf_counter() - tick
        terminal.progress(fold, held_room, 'held_prediction')
        tick = time.perf_counter()
        prediction = op.predict(source['feat'][held].astype(np.float64), source['prob'][held], models)
        torch.cuda.synchronize(0)
        prediction_seconds = time.perf_counter() - tick
        check_prediction(prediction, source['prob'][held], stats['tau'])
        probability[1:10, held] = prediction['prob'][1:]
        scores[:, held], errors[:, held], pure[:, held] = prediction['score'], prediction['error'], prediction['pure_prob']
        coverage[held] += 1
        tick = time.perf_counter()
        save(directory / 'held_prediction.npz', dict(row=held, prob=prediction['prob'],
             pred=prediction['prob'].argmax(2).astype(np.int64), score=prediction['score'], error=prediction['error'],
             pure_prob=prediction['pure_prob'], source_prob=prediction['source_prob'], branches=prediction['branches']))
        receipt = dict(fold=fold, physical_room=str(held_room), train_rows=len(train), held_rows=len(held),
                       stats_seconds=stats_seconds, fit_models_seconds=fit_seconds, prediction_seconds=prediction_seconds,
                       tau=float(stats['tau']), class_point_count=stats['class_count'], class_room_count=stats['class_room_count'],
                       base_single_training_room_count=int(np.count_nonzero(stats['class_room_count'][:12] == 1)),
                       maximum_psd_negative=float(models['maximum_psd_negative']),
                       maximum_psd_negative_relative=float(models['maximum_psd_negative_relative']),
                       maximum_symmetry_relative=float(models['maximum_symmetry_relative']),
                       source_original_dtype=str(source['prob'].dtype), source_original_bytecopy=True,
                       source_prob64_exact_promotion=True, held_labels_interpreted=False)
        receipt.update(save_seconds=save_seconds + time.perf_counter() - tick,
                       total_seconds=time.perf_counter() - fold_started)
        write(directory / 'cost.json', receipt)
        records.append(receipt)
        terminal.progress(fold + 1, held_room, 'fold_sealed_assets_ready')
        del stats, models, prediction
    need(len(records) == FOLDS and np.all(coverage == 1), 'OOF room/row coverage mismatch')
    need(np.isfinite(probability).all() and np.isfinite(scores).all() and np.isfinite(errors).all()
         and np.isfinite(pure).all(), 'incomplete OOF scores/probabilities')
    need(probability[0].tobytes() == source['prob'].astype(np.float64).tobytes(), 'OOF source changed')
    save(Path(out) / 'predictions.npz', dict(prob=probability, pred=probability.argmax(2).astype(np.int64),
         score=scores, error=errors, pure_prob=pure, branches=np.asarray(BRANCHES), score_branches=np.asarray(BRANCHES[1:10]),
         source_prob=source['prob'], source_original_dtype=np.asarray(str(source['prob'].dtype)),
         control_residual_feature_seed=np.asarray([42, 43]), row_index=source['row_index'], scene=source['scene'],
         point_id=source['point_id'], coord=source['coord'], room=room, fold_id=fold_ids, fold_room=rooms, coverage=coverage))
    write(Path(out) / 'fit_costs.json', records)
    return dict(stats_seconds=float(sum(a['stats_seconds'] for a in records)),
                fit_models_seconds=float(sum(a['fit_models_seconds'] for a in records)),
                prediction_seconds=float(sum(a['prediction_seconds'] for a in records)),
                save_seconds=float(sum(a['save_seconds'] for a in records)), fold_count=len(records), predicted_rows=N,
                unique_matrix_objects=len(store.objects), matrix_object_bytes=int(sum(
                    (Path(out) / value['path']).stat().st_size for value in store.objects.values())),
                matrix_deduplication_only=True, cross_fold_computation_cache=False,
                frozen_CE_controls_refitted=False, frozen_CE_controls_same_compute=False)


def execute(args, out, terminal):
    tick = time.perf_counter()
    baseline = verify_baseline(args)
    terminal.check()
    source, room, meta, paths, identity = bind(args)
    controls = control_predictions(args.control_predictions, source, room)
    write(out / 'input_identity.json', dict(inputs=identity, baseline=baseline,
         source_seen_support=True, full_pipeline_unseen_room=False, deterministic_method=True,
         formal_source_seeds_verified=False, frozen_CE_control_fields_read='pred/prob/identity only'))
    save(out / 'source_identity.npz', dict(row_index=source['row_index'], scene=source['scene'],
         point_id=source['point_id'], coord=source['coord'], room=room, source_prob=source['prob']))
    prepare_seconds = time.perf_counter() - tick
    import torch
    with runtime_scope(torch, terminal):
        op = module(args.operators, args.operators_sha256, '_n17_support_operators')
        evaluator = module(args.evaluator, args.evaluator_sha256, '_n17_support_evaluator')
        need(tuple(evaluator.BRANCHES) == BRANCHES, 'evaluator branch inventory mismatch')
        tick = time.perf_counter()
        costs = run_folds(args, out, terminal, source, room, meta, op, controls, torch)
        costs.update(all_folds_including_output_seconds=time.perf_counter() - tick,
                     peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                     peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
    terminal.check()
    need({name: sha(path) for name, path in paths.items()} == identity, 'input changed during fit')
    need(sha(Path(args.baseline_dir) / 'summary.json') == args.baseline_summary_sha256
         and sha(Path(args.baseline_dir) / 'snapshot_seal.json') == args.baseline_seal_sha256, 'A baseline changed during B')
    costs.update(prepare_seconds=prepare_seconds, elapsed_before_seal_seconds=time.monotonic() - terminal.started,
                 inner_seconds=BUDGET, outer_seconds=OUTER_BUDGET, not_deployment_benchmark=True)
    write(out / 'cost.json', costs)
    files = {path.relative_to(out).as_posix(): sha(path) for path in sorted(out.rglob('*'))
             if path.is_file() and path.name not in ('summary.json', 'run.json', 'progress.json', 'prediction_seal.json')}
    write(out / 'prediction_seal.json', dict(status='sealed', inputs=identity, baseline=baseline,
         predictions_before_full_label_evaluation=True, held_labels_used_for_predictions=False,
         per_fold_training_labels_used=True, all_folds=FOLDS, branches=list(BRANCHES), files=files))
    terminal.check()
    check_seal(out, 'prediction_seal.json')
    with np.load(out / 'predictions.npz', allow_pickle=False) as archive:
        pred, prob = archive['pred'], archive['prob']
        need(pred.shape == (12, N) and prob.shape == (12, N, C)
             and np.array_equal(pred, prob.argmax(2)), 'saved full prediction pack axes')
        need(tuple(archive['branches']) == BRANCHES and np.array_equal(archive['room'], room), 'saved prediction identity')
    del prob
    terminal.check()
    tick = time.perf_counter()
    labels = labels_at(args.bank, np.ones(N, bool))
    authorize(labels, source['scene'], meta)
    evaluation = evaluator.evaluate(labels, room, pred)
    save(out / 'evaluation.npz', dict(label=labels, room=room, pred=pred, row_index=source['row_index']))
    write(out / 'evaluation.json', evaluation)
    write(out / 'evaluation_cost.json', dict(seconds=time.perf_counter() - tick, labels_interpreted_after_prediction_seal=True))
    write(out / 'evaluation_seal.json', dict(status='sealed', prediction_seal_sha256=sha(out / 'prediction_seal.json'),
         files={name: sha(out / name) for name in ('evaluation.npz', 'evaluation.json', 'evaluation_cost.json')}))
    check_seal(out, 'evaluation_seal.json')
    terminal.check()
    return dict(evaluation, prediction_seal_sha256=sha(out / 'prediction_seal.json'),
         evaluation_seal_sha256=sha(out / 'evaluation_seal.json'), labels_evaluated_after_seal=True,
         held_labels_used_for_predictions=False, source_seen_support=True, rng_backend_intra_restored=True,
         limits=['Support room-balanced accuracy, not scene IoU/HM.',
                 'Frozen source and support head have already seen all support points.',
                 'ZIP seeks may decompress uninterpreted held bytes.',
                 'Frozen CE residual feature seeds are controls, not formal source inference seeds.',
                 'Cached-support cost is not an end-to-end deployment benchmark.'], cost=costs)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ('source-cache', 'bank', 'bank-manifest', 'control-predictions', 'operators', 'operators-sha256',
                 'evaluator', 'evaluator-sha256', 'protocol', 'protocol-sha256', 'worker-sha256',
                 'baseline-dir', 'baseline-summary-sha256', 'baseline-seal-sha256', 'out-dir'):
        result.add_argument('--' + name, required=True)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    out = Path(args.out_dir).resolve()
    need(not out.exists(), 'fresh B output required; retain previous attempts')
    out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, started=_ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, BUDGET - (time.monotonic() - terminal.started)), terminal.expire)
    timer.daemon = True
    timer.start()
    result, error = {}, None
    try:
        terminal.check()
        result = execute(args, out, terminal)
        terminal.check()
    except BaseException as problem:
        if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set():
            error = TimeoutError('N17-B fixed1800 budget exceeded')
            error.__traceback__ = problem.__traceback__
        else:
            error = problem
    finally:
        with terminal.lock:
            timer.cancel()
            terminal.finish(result, error)
    return 0 if error is None else 2 if isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
