#!/usr/bin/env python3
"""N18-B: 191 room complements, 1528 fixed fits, seal all predictions, then evaluate."""
import time
_ENTRY = time.monotonic()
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
import traceback
import zipfile
import numpy as np

sys.dont_write_bytecode = True
ARMS = ('relation_main', 'label_blind', 'relation_shuffle', 'pair_only')
BRANCHES = ('source',) + ARMS + ('N16_CE42', 'N16_CE43')
SEEDS = (42, 43)
FIXED = dict(source_cache='3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920',
             bank='0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
             bank_manifest='ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
             control_predictions='6e3ccd036c6d160a81a200a5aa2b35a7373cf695009788718b955e8a1fdacc1f')
BUDGET, OUTER_BUDGET, N, C, D, FOLDS, STEPS = 7200, 7230, 7135, 57, 256, 191, 256
TOKEN_KEYS = ('token_mean', 'token_label', 'token_room', 'token_member_rows',
              'token_member_offsets', 'token_min_row', 'room_names')
SHARED_KEYS = ('mu', 's') + TOKEN_KEYS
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
    arrays = {key: np.asarray(value) for key, value in data.items()}
    need(all(value.dtype.kind in 'biufUS' for value in arrays.values()), 'flat no-pickle NPZ required')
    need(all(np.isfinite(value).all() for value in arrays.values() if value.dtype.kind == 'f'), 'nonfinite saved array')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fingerprint(data, keys=None):
    digest = hashlib.sha256()
    for key in sorted(data if keys is None else keys):
        value = np.asarray(data[key])
        need(value.dtype.kind in 'biufUS', 'flat state required')
        digest.update(key.encode())
        digest.update(value.dtype.str.encode())
        digest.update(json.dumps(list(value.shape)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def module(path, expected, name):
    need(sha(path) == expected, 'module SHA changed: ' + name)
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def safe_path(root, relative):
    need(isinstance(relative, str) and relative and '\\' not in relative and ':' not in relative, 'unsafe seal path')
    parts = PurePosixPath(relative)
    need(not parts.is_absolute() and '..' not in parts.parts and parts.parts and str(parts) == relative, 'unsafe seal path')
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
    """Do not load B training/source/label arrays until the fixed A gate passes."""
    base, expected = Path(args.baseline_dir), expected_identity(args)
    need(sha(base / 'summary.json') == args.baseline_summary_sha256
         and sha(base / 'snapshot_seal.json') == args.baseline_seal_sha256, 'A baseline SHA mismatch')
    summary = read(base / 'summary.json')
    need(summary.get('completed') is True and summary.get('engineering_passed') is True
         and summary.get('method_success') is False and summary.get('decision') == 'engineering_only'
         and summary.get('fit_count') == 8 and summary.get('held_labels_interpreted') is False
         and summary.get('held_evaluation') is False, 'A did not pass no-held-evaluation engineering')
    seal = check_seal(base, 'snapshot_seal.json')
    need(seal.get('fit_count') == 8 and seal.get('held_labels_interpreted') is False
         and seal.get('held_evaluation') is False, 'A snapshot metadata mismatch')
    need(summary.get('snapshot_seal_sha256') == args.baseline_seal_sha256, 'A summary/seal identity mismatch')
    for key in ('source_cache', 'bank', 'bank_manifest', 'operators', 'protocol'):
        need(seal.get('inputs', {}).get(key) == expected[key], 'A/B input mismatch: ' + key)
    need('cost.json' in seal['files'], 'A cost is not sealed')
    cost = read(base / 'cost.json')
    fit_total = float(cost['fit_total_seconds'])
    need(np.isfinite(fit_total) and fit_total > 0, 'A fit total timing schema')
    projected = FOLDS * fit_total
    need(projected <= BUDGET, 'A projection exceeds fixed7200 budget; retain every control/fold')
    return dict(summary_sha256=args.baseline_summary_sha256, seal_sha256=args.baseline_seal_sha256,
                A_cost=cost, projected_fit_seconds=projected, projection_scope='191 times sealed A eight-fit total',
                projection_excludes_B_IO=True, inner_seconds=BUDGET, outer_seconds=OUTER_BUDGET)


def bind(args):
    paths = {name: Path(getattr(args, name)) for name in FIXED}
    paths.update(operators=Path(args.operators), evaluator=Path(args.evaluator), protocol=Path(args.protocol), worker=Path(__file__))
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
    need(np.all(source['prob'] >= 0) and np.max(np.abs(source['prob'].astype(np.float64).sum(1) - 1)) <= 1e-5, 'original source p0')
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
    need(len(np.unique(room)) == FOLDS and len(np.unique(source['scene'])) == 237, 'physical room/scan inventory')
    need(meta['control_memory_sha256'] == FIXED['bank'] and meta['control_nodes'] == N
         and meta['num_classes'] == C and meta['num_base'] == 12, 'authorization manifest')
    need(set(meta['allowed_labels_by_scene']) == set(map(str, source['scene'])), 'authorization scene inventory')
    return source, room, meta, paths, identity


def control_predictions(path, source, room):
    """Read only fixed N16 pred/prob/identity fields; never read evaluation labels."""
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
    need(np.array_equal(data['residual_feature_seed'], SEEDS)
         and tuple(data['branches']) == ('source', 'unconstrained', 'random_null', 'base_KL', 'base_null'),
         'N16 control branches/seeds')
    prob, pred = data['prob'], data['pred']
    need(prob.dtype == np.float64 and prob.shape == (2, 5, len(room), C) and np.isfinite(prob).all()
         and np.all(prob >= 0) and np.max(np.abs(prob.sum(3) - 1)) <= 1e-5, 'N16 probability schema')
    need(pred.dtype.kind in 'iu' and pred.shape == prob.shape[:-1] and np.array_equal(pred, prob.argmax(3)), 'N16 prediction schema')
    original = source['prob'].astype(np.float64)
    need(all(prob[index, 0].tobytes() == original.tobytes() for index in range(2)), 'N16 original p0 mismatch')
    return prob[:, 1].copy()


def prepare_outer(bank, out, source, room, held_room, fold, meta):
    mask = room != held_room
    train, held = np.flatnonzero(mask), np.flatnonzero(~mask)
    need(len(train) and len(held) and not np.intersect1d(train, held).size, 'invalid whole-room split')
    directory = Path(out) / 'folds' / ('fold%03d' % fold)
    directory.mkdir(parents=True, exist_ok=False)
    save(directory / 'split.npz', dict(train_row=train, held_row=held, held_room=np.asarray(held_room),
         train_room=room[train], held_scene=source['scene'][held], held_point_id=source['point_id'][held], fold_id=np.asarray(fold)))
    write(directory / 'split_seal.json', dict(status='sealed', training_labels_interpreted=False,
         held_labels_interpreted=False, physical_room=str(held_room), bank_sha256=FIXED['bank'],
         source_sha256=FIXED['source_cache'], files={'split.npz': sha(directory / 'split.npz')}))
    check_seal(directory, 'split_seal.json')
    labels = labels_at(bank, mask)
    authorize(labels, source['scene'][train], meta)
    need(np.array_equal(np.unique(labels), np.arange(C)), 'missing outer training context class')
    return directory, train, held, labels


def check_prepared(data, feat, p0, labels, rooms, rows):
    """Audit token/episode identity and legal weights, without refitting a core model."""
    for key, original in (('feat', feat), ('p0', p0), ('label', labels), ('room', rooms), ('row', rows)):
        value = np.asarray(data[key])
        expected = np.asarray(original, np.float64) if key == 'feat' else np.asarray(original)
        need(value.dtype == expected.dtype and value.shape == expected.shape and value.tobytes() == expected.tobytes(),
             'prepared training identity changed: ' + key)
    names, token_room, token_label = data['room_names'], data['token_room'], data['token_label']
    need(np.array_equal(names, np.unique(rooms)), 'training room inventory changed')
    need(data['mu'].dtype == np.float64 and data['mu'].shape == (D,) and np.isfinite(data['mu']).all()
         and np.asarray(data['s']).shape == () and np.isfinite(data['s']) and float(data['s']) > 0, 'training scaler schema')
    need(np.allclose(data['mu'], np.asarray(feat, np.float64).mean(0), rtol=1e-12, atol=1e-12), 'outer training scaler mean')
    expected_scale = np.sqrt(np.mean((np.asarray(feat, np.float64) - data['mu']) ** 2))
    need(np.isclose(data['s'], expected_scale, rtol=1e-12, atol=0), 'outer training shared scale')
    members, offsets = data['token_member_rows'], data['token_member_offsets']
    need(len(token_room) == len(token_label) and data['token_mean'].shape == (len(token_room), D)
         and data['token_mean'].dtype == np.float64 and np.isfinite(data['token_mean']).all(), 'token axes/finite')
    need(offsets.shape == (len(token_room) + 1,) and offsets[0] == 0 and offsets[-1] == len(rows)
         and np.all(np.diff(offsets) > 0) and np.array_equal(np.sort(members), np.sort(rows)), 'token member identity')
    lookup = {int(row): index for index, row in enumerate(rows)}
    order, unique_group = [], set()
    for index in range(len(token_room)):
        group = members[int(offsets[index]):int(offsets[index + 1])]
        local = np.asarray([lookup[int(value)] for value in group])
        need(np.all(rooms[local] == token_room[index]) and np.all(labels[local] == token_label[index]), 'token room/class members')
        need(np.array_equal(group, np.sort(group)) and data['token_min_row'][index] == group[0], 'token minimum-row order')
        need(np.allclose(data['token_mean'][index], np.asarray(feat, np.float64)[local].mean(0), rtol=1e-12, atol=1e-12), 'token mean mismatch')
        order.append((str(token_room[index]), int(group[0])))
        unique_group.add((str(token_room[index]), int(token_label[index])))
    need(order == sorted(order) and len(unique_group) == len(token_room), 'token order/group duplicate')
    expected_eligible = np.asarray([index for index, room in enumerate(names)
                                   if np.array_equal(np.unique(labels[rooms != room]), np.arange(C))], np.int64)
    need(len(expected_eligible) > 0 and np.array_equal(data['eligible_room_index'], expected_eligible), 'eligible whole-room set invalid')
    excluded = np.setdiff1d(np.arange(len(names)), expected_eligible)
    need(np.array_equal(data['excluded_room_index'], excluded), 'excluded whole-room inventory changed')
    qi, qo, ci, co = (data[key] for key in ('query_index', 'query_offsets', 'context_token_index', 'context_token_offsets'))
    need(qo.shape == co.shape == (len(expected_eligible) + 1,) and qo[0] == co[0] == 0
         and qo[-1] == len(qi) and co[-1] == len(ci) and np.all(np.diff(qo) > 0) and np.all(np.diff(co) > 0), 'inner episode offsets')
    for slot, ordinal in enumerate(expected_eligible):
        query = qi[int(qo[slot]):int(qo[slot + 1])]
        context = ci[int(co[slot]):int(co[slot + 1])]
        expected_query = np.flatnonzero(rooms == names[ordinal])
        expected_query = expected_query[np.argsort(rows[expected_query], kind='stable')]
        need(np.array_equal(query, expected_query), 'inner query must contain whole room')
        need(np.array_equal(context, np.flatnonzero(token_room != names[ordinal]))
             and np.array_equal(np.unique(token_label[context]), np.arange(C)), 'inner context whole-room exclusion/57 classes')
    supervised = np.isin(rooms, names[expected_eligible])
    eligible_classes = np.unique(labels[supervised])
    need(np.array_equal(data['eligible_classes'], eligible_classes), 'supervised class inventory changed')
    expected_weight = np.zeros(len(labels), np.float64)
    for cls in eligible_classes:
        local = np.flatnonzero(supervised & (labels == cls))
        _, inverse, counts = np.unique(rooms[local], return_inverse=True, return_counts=True)
        expected_weight[local] = 1. / (len(eligible_classes) * len(counts) * counts[inverse])
    need(data['query_weight'].dtype == np.float64 and np.allclose(data['query_weight'], expected_weight, rtol=1e-12, atol=0), 'eligible point weight formula')
    need(abs(float(data['query_weight'].sum()) - 1) <= 1e-12, 'eligible class mass')
    local = np.flatnonzero(supervised)
    need(np.all(p0[local, labels[local]] > 0), 'eligible target p0 must be positive')
    counts = np.asarray([len(np.unique(rooms[labels == cls])) for cls in range(C)])
    need(np.array_equal(data['class_room_count'], counts), 'class-room count mismatch')
    return dict(class_point_count=np.bincount(labels, minlength=C), class_room_count=counts,
                eligible_room_count=len(expected_eligible), excluded_room_count=len(excluded),
                eligible_rooms=names[expected_eligible], excluded_rooms=names[excluded],
                supervised_classes=eligible_classes, supervised_point_count=int(supervised.sum()),
                supervised_class_mass=np.bincount(labels, weights=data['query_weight'], minlength=C),
                context_only_singleton_classes=np.flatnonzero(counts == 1), held_labels_interpreted=False)


def expected_schedule(data, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    schedule = []
    while len(schedule) < STEPS:
        schedule.extend(rng.permutation(data['eligible_room_index']).tolist())
    return np.asarray(schedule[:STEPS], np.int64)


def check_fit(fit, data, branch, seed, shared_identity):
    state, trace, diag = fit['state'], fit['trace'], fit['diagnostics']
    schedule = fit['episode_schedule']
    need(np.array_equal(schedule, expected_schedule(data, seed)), 'seed schedule changed across branches')
    need(fingerprint(state, SHARED_KEYS) == shared_identity, 'shared scaler/token state changed')
    need(str(state['branch']) == branch and int(state['seed']) == seed and str(state['device']) == 'cuda:0', 'fit state identity')
    for key, shape in (('E', (D, 16)), ('WQ', (16, 16)), ('WK', (16, 16)), ('WV', (16, 16)), ('alpha', ()), ('beta', ())):
        value = np.asarray(state[key])
        need(value.dtype == np.float64 and value.shape == shape and np.isfinite(value).all(), 'parameter dtype/finite: ' + key)
    need(len(trace) == STEPS + 1 and diag['updates'] == STEPS and diag['nominal_parameters'] == 4866,
         'exact 256 updates and 257 diagnostic records required')
    need(diag['inactive_beta'] == (branch in ('label_blind', 'pair_only')), 'inactive-beta disclosure')
    for step, record in enumerate(trace):
        ordinal = int(schedule[min(step, STEPS - 1)])
        need(record['step'] == step and record['room_ordinal'] == ordinal
             and record['room'] == str(data['room_names'][ordinal]), 'trace room/update schedule')
        need(all(np.isfinite(record[key]) for key in ('loss', 'ce', 'reg', 'maxgrad', 'grad_norm', 'alpha', 'beta')), 'nonfinite training trace')
    need(trace[0]['alpha'] == 0. and np.isclose(trace[0]['beta'], np.log(2.), rtol=1e-14, atol=0), 'fixed zero-anchor initialization')


def check_prediction(prediction, p0, state):
    count, alpha = len(p0), float(state['alpha'])
    prob, score = prediction['prob'], prediction['score']
    need(score.dtype == np.float64 and score.shape == (count, C) and np.isfinite(score).all(), 'held score schema')
    need(prob.shape == (count, C) and np.isfinite(prob).all() and np.all(prob >= 0), 'held probability schema')
    need(prediction['source_prob'].dtype == p0.dtype and prediction['source_prob'].tobytes() == p0.tobytes(), 'source original byte copy changed')
    need(prediction['source64'].dtype == np.float64 and prediction['source64'].tobytes() == p0.astype(np.float64).tobytes(), 'source promotion changed')
    need(np.all(prob[p0 == 0] == 0) and str(prediction['branch']) == str(state['branch']), 'source support/branch changed')
    if alpha == 0.:
        need(prediction['alpha_zero_copy_exact'] is True and prob.dtype == p0.dtype and prob.tobytes() == p0.tobytes(), 'alpha-zero source copy changed')
    else:
        need(prediction['alpha_zero_copy_exact'] is False and prob.dtype == np.float64
             and np.max(np.abs(prob.sum(1) - 1)) <= 1e-10, 'float64 fused probability row sums')
        log0 = np.full(p0.shape, -np.inf, np.float64)
        selected = p0 > 0
        log0[selected] = np.log(p0[selected].astype(np.float64))
        logp = log0 + alpha * score
        expected = np.exp(logp - logp.max(1, keepdims=True))
        expected /= expected.sum(1, keepdims=True)
        need(np.allclose(prob, expected, rtol=1e-10, atol=1e-12), 'fixed source fusion formula mismatch')


class Terminal:
    def __init__(self, out, started=None):
        self.out, self.started = Path(out), time.monotonic() if started is None else started
        self.lock, self.finished, self.secondary = threading.RLock(), False, []
        self.expired = threading.Event()

    def check(self):
        if self.expired.is_set() or time.monotonic() - self.started >= BUDGET:
            raise TimeoutError('N18-B fixed7200 budget exceeded')

    def progress(self, completed, room, seed=None, branch=None, phase='fit'):
        self.check()
        with self.lock:
            if not self.finished:
                write(self.out / 'progress.json', dict(status='running', phase=phase, index=completed, total=FOLDS * 8,
                     physical_room=str(room), training_seed=seed, branch=branch, fold_total=FOLDS,
                     elapsed_seconds=time.monotonic() - self.started))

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
    """One visible GPU, four CPU threads, float64; restore RNG/backend/intra, never inter-op."""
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
                 and torch.equal(torch.get_rng_state(), state[2]) and torch.equal(torch.cuda.get_rng_state(0), state[3]), 'RNG restore failed')
            need(torch.backends.cuda.matmul.allow_tf32 == state[4] and torch.backends.cudnn.allow_tf32 == state[5]
                 and torch.get_num_threads() == state[6] and torch.get_default_dtype() == state[7], 'backend restore failed')
        except BaseException as problem:
            restore_errors.append(type(problem).__name__ + ': ' + str(problem))
        terminal.secondary.extend(restore_errors)
        if restore_errors and primary is None:
            raise RuntimeError('runtime restore failed: ' + '; '.join(restore_errors))


def run_folds(args, out, terminal, source, room, meta, op, controls, torch):
    rooms, fold_ids = np.unique(room, return_inverse=True)
    probability = np.full((2, 7, N, C), np.nan, np.float64)
    probability[:, 0] = source['prob']
    probability[:, 5:] = controls[None]
    scores = np.full((2, 4, N, C), np.nan, np.float64)
    coverage, records = np.zeros(N, np.int64), []
    completed = 0
    for fold, held_room in enumerate(rooms):
        terminal.progress(completed, held_room, phase='split_then_training_labels')
        fold_started = time.perf_counter()
        directory, train, held, labels = prepare_outer(args.bank, out, source, room, held_room, fold, meta)
        tick = time.perf_counter()
        features, p0 = source['feat'][train].astype(np.float64), source['prob'][train]
        data = op.prepare_fold(features, p0, labels, room[train], train)
        counts = check_prepared(data, features, p0, labels, room[train], train)
        prepared_identity, shared_identity = fingerprint(data), fingerprint(data, SHARED_KEYS)
        prepare_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        save(directory / 'prepared_data.npz', {key: value for key, value in data.items() if key not in ('feat', 'p0')})
        save(directory / 'scaler.npz', dict(mu=data['mu'], s=data['s']))
        save(directory / 'token_identity.npz', {key: data[key] for key in TOKEN_KEYS})
        write(directory / 'training_counts.json', dict(counts, prepared_identity=prepared_identity,
             shared_scaler_token_identity=shared_identity, reconstruction_source_sha256=FIXED['source_cache'],
             prepared_omitted_arrays='feat and p0 are exact source rows identified by row and frozen source SHA'))
        save_seconds = time.perf_counter() - tick
        for si, seed in enumerate(SEEDS):
            for bi, branch in enumerate(ARMS):
                terminal.progress(completed, held_room, seed, branch)
                tick = time.perf_counter()
                fit = op.fit_one(data, branch, seed, device='cuda:0')
                torch.cuda.synchronize(0)
                fit_seconds = time.perf_counter() - tick
                terminal.check()
                need(fingerprint(data) == prepared_identity, 'prepared training data mutated by fit')
                check_fit(fit, data, branch, seed, shared_identity)
                state_identity = fingerprint(fit['state'])
                terminal.progress(completed, held_room, seed, branch, phase='held_prediction')
                tick = time.perf_counter()
                prediction = op.predict(source['feat'][held].astype(np.float64), source['prob'][held], fit['state'])
                torch.cuda.synchronize(0)
                prediction_seconds = time.perf_counter() - tick
                check_prediction(prediction, source['prob'][held], fit['state'])
                need(fingerprint(fit['state']) == state_identity, 'fit state changed during prediction')
                probability[si, bi + 1, held] = prediction['prob']
                scores[si, bi, held] = prediction['score']
                name = 'seed%d_%s' % (seed, branch)
                tick = time.perf_counter()
                save(directory / (name + '_state.npz'), fit['state'])
                save(directory / (name + '_schedule.npz'), dict(room_ordinal=fit['episode_schedule'],
                     room=data['room_names'][fit['episode_schedule']]))
                write(directory / (name + '_trace.json'), fit['trace'])
                write(directory / (name + '_diagnostics.json'), fit['diagnostics'])
                save(directory / (name + '_held.npz'), dict(row=held, prob=prediction['prob'],
                     pred=prediction['prob'].argmax(1).astype(np.int64), score=prediction['score'],
                     source_prob=prediction['source_prob'], source64=prediction['source64'],
                     relation_permutation=prediction['relation_permutation']))
                receipt = dict(fold=fold, physical_room=str(held_room), seed=seed, branch=branch,
                     fit_seconds=fit_seconds, prediction_seconds=prediction_seconds, save_seconds=time.perf_counter() - tick,
                     updates=STEPS, trace_records=STEPS + 1, state_identity=state_identity,
                     shared_scaler_token_identity=shared_identity, held_labels_interpreted=False)
                write(directory / (name + '_cost.json'), receipt)
                records.append(receipt)
                completed += 1
                terminal.progress(completed, held_room, seed, branch, phase='fit_saved')
                del fit, prediction
        coverage[held] += 1
        write(directory / 'cost.json', dict(prepare_seconds=prepare_seconds, save_seconds=save_seconds,
             total_seconds=time.perf_counter() - fold_started, train_rows=len(train), held_rows=len(held),
             fit_count=8, updates_per_fit=STEPS, supervised_classes=counts['supervised_classes']))
        del data, features, p0
    need(completed == FOLDS * 8 and np.all(coverage == 1), 'OOF fit/row coverage mismatch')
    need(np.isfinite(probability).all() and np.isfinite(scores).all(), 'incomplete OOF predictions/scores')
    for si in range(2):
        need(probability[si, 0].tobytes() == source['prob'].astype(np.float64).tobytes(), 'OOF source promotion changed')
        need(probability[si, 5:].tobytes() == controls.tobytes(), 'OOF frozen CE controls changed')
    save(out / 'predictions.npz', dict(prob=probability, pred=probability.argmax(3).astype(np.int64),
         score=scores, branches=np.asarray(BRANCHES), score_branches=np.asarray(ARMS),
         residual_feature_seed=np.asarray(SEEDS), training_seed=np.asarray(SEEDS),
         source_prob=source['prob'], source_original_dtype=np.asarray(str(source['prob'].dtype)),
         control_residual_feature_seed=np.asarray(SEEDS), row_index=source['row_index'], scene=source['scene'],
         point_id=source['point_id'], coord=source['coord'], room=room, fold_id=fold_ids, fold_room=rooms, coverage=coverage))
    write(out / 'fit_costs.json', records)
    return dict(fit_count=completed, fold_count=len(rooms), predicted_rows=N, updates_per_fit=STEPS,
         fit_total_seconds=float(sum(record['fit_seconds'] for record in records)),
         prediction_seconds=float(sum(record['prediction_seconds'] for record in records)),
         arm_save_seconds=float(sum(record['save_seconds'] for record in records)),
         shared_scaler_tokens_verified=True, shared_seed_schedule_verified=True,
         frozen_CE_controls_refitted=False, frozen_CE_controls_same_compute=False)


def execute(args, out, terminal):
    tick = time.perf_counter()
    baseline = verify_baseline(args)
    terminal.check()
    source, room, meta, paths, identity = bind(args)
    controls = control_predictions(args.control_predictions, source, room)
    write(out / 'input_identity.json', dict(inputs=identity, baseline=baseline, source_seen_support=True,
         full_pipeline_unseen_room=False, training_seeds=SEEDS, formal_source_seeds_verified=False,
         frozen_CE_control_fields_read='pred/prob/identity only'))
    save(out / 'source_identity.npz', dict(row_index=source['row_index'], scene=source['scene'],
         point_id=source['point_id'], coord=source['coord'], room=room, source_prob=source['prob']))
    prepare_seconds = time.perf_counter() - tick
    import torch
    with runtime_scope(torch, terminal):
        op = module(args.operators, args.operators_sha256, '_n18_support_operators')
        evaluator = module(args.evaluator, args.evaluator_sha256, '_n18_support_evaluator')
        need(tuple(op.BRANCHES) == ARMS and tuple(evaluator.BRANCHES) == BRANCHES, 'branch inventory mismatch')
        tick = time.perf_counter()
        costs = run_folds(args, out, terminal, source, room, meta, op, controls, torch)
        costs.update(all_folds_including_output_seconds=time.perf_counter() - tick,
                     peak_allocated_bytes=torch.cuda.max_memory_allocated(0), peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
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
         per_fold_training_labels_used=True, all_folds=FOLDS, fit_count=FOLDS * 8, branches=list(BRANCHES), files=files))
    terminal.check()
    check_seal(out, 'prediction_seal.json')
    with np.load(out / 'predictions.npz', allow_pickle=False) as archive:
        pred, prob = archive['pred'], archive['prob']
        need(pred.shape == (2, 7, N) and prob.shape == (2, 7, N, C)
             and np.array_equal(pred, prob.argmax(3)), 'saved full prediction pack axes')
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
         fit_count=costs['fit_count'], fold_count=FOLDS,
         limits=['Support class-within-room accuracy, not scene IoU/HM.',
                 'Frozen source and support head already saw complete support.',
                 'Outer-training scaler includes unlabeled inner-query geometry.',
                 'Singleton-room classes can be context-only; all held classes remain evaluated.',
                 'ZIP seeks may decompress uninterpreted held bytes.',
                 'Training seeds are not formal source inference seeds.',
                 'Repeated support screening and source-seen support limit interpretation.',
                 'Cached-support fit cost is not end-to-end deployment cost.'], cost=costs)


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
            error = TimeoutError('N18-B fixed7200 budget exceeded')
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
