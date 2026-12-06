#!/usr/bin/env python3
"""N21-B: 191 sealed room splits, 1528 fits, then one sealed-label evaluation."""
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
ARMS = ('ce_only', 'triplet_allroom', 'triplet_rowshuffle', 'triplet_crossroom')
BRANCHES, SEEDS = ('source',) + ARMS + ('N16_CE42', 'N16_CE43'), (42, 43)
FIXED = dict(source_cache='3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920',
             bank='0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
             bank_manifest='ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
             head_state='eb792525afa0d023934130c2527707392c77f45579bb2ab2b477b14381d63944',
             reference_operators='193211d75dbbd45574873a5aabdd0ae736188d97e864e69862eb303e9d7da2a3',
             control_predictions='6e3ccd036c6d160a81a200a5aa2b35a7373cf695009788718b955e8a1fdacc1f',
             control_input_identity='a9c6dcb9d637e8c25c3d6d281850a7fae25d7052e28ac1555a673a436e7cb01b')
BUDGET, OUTER_BUDGET, N, C, D, FOLDS, STEPS = 7200, 7230, 7135, 57, 256, 191, 200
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


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, data):
    arrays = {key: np.asarray(value) for key, value in data.items()}
    need(all(v.dtype.kind in 'biufUS' for v in arrays.values()), 'flat no-pickle NPZ required')
    need(all(np.isfinite(v).all() for v in arrays.values() if v.dtype.kind == 'f'), 'nonfinite saved array')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays)


def tree_arrays(data):
    """A typed JSON tree references flat, no-object leaves; also fingerprints prepared heads."""
    arrays = {}
    def visit(value):
        if isinstance(value, dict):
            return dict(kind='dict', items=[[str(k), visit(value[k])] for k in sorted(value)])
        if isinstance(value, (list, tuple)):
            return dict(kind=type(value).__name__, items=[visit(v) for v in value])
        if value is None:
            return dict(kind='none')
        if hasattr(value, 'detach'):
            value = value.detach().cpu().numpy()
        key = 'array_%05d' % len(arrays)
        arrays[key] = np.asarray(value)
        return dict(kind='array', key=key)
    structure = visit(data)
    arrays['_structure_json'] = np.asarray(json.dumps(dict(schema='n21.flat-tree.v1', root=structure), sort_keys=True))
    return arrays


def fingerprint(data):
    digest = hashlib.sha256()
    for key, value in sorted(tree_arrays(data).items()):
        need(value.dtype.kind in 'biufUS', 'no object state allowed')
        digest.update(key.encode()); digest.update(value.dtype.str.encode())
        digest.update(json.dumps(list(value.shape)).encode()); digest.update(value.tobytes())
    return digest.hexdigest()


def module(path, expected, name):
    need(sha(path) == expected, 'module SHA changed: ' + name)
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def check_seal(root, name):
    root = Path(root)
    receipt = read(root / name)
    need(receipt.get('status') == 'sealed' and isinstance(receipt.get('files'), dict) and receipt['files'], 'not sealed')
    for relative, digest in receipt['files'].items():
        need(isinstance(relative, str) and relative and '\\' not in relative and ':' not in relative, 'unsafe seal path')
        parts = PurePosixPath(relative)
        need(not parts.is_absolute() and '..' not in parts.parts and str(parts) == relative, 'unsafe seal path')
        path = root
        for part in parts.parts:
            path /= part
            need(not path.is_symlink(), 'unsafe seal symlink')
        need(path.is_file() and sha(path) == digest, 'sealed file changed: ' + relative)
    return receipt


def labels_at(path, mask):
    """Interpret selected integer labels only; ZIP seeks may decompress other bytes."""
    mask = np.asarray(mask)
    need(mask.dtype == bool and mask.shape == (N,), 'label selection schema')
    rows = np.flatnonzero(mask)
    with zipfile.ZipFile(path) as archive, archive.open('label.npy') as stream:
        version = np.lib.format.read_magic(stream)
        need(version in ((1, 0), (2, 0)), 'NPY label version')
        header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = header(stream)
        need(shape == mask.shape and not fortran and dtype.kind in 'iu', 'label array schema')
        start, values = stream.tell(), np.empty(len(rows), np.int64)
        cuts = np.r_[0, np.flatnonzero(np.diff(rows) != 1) + 1, len(rows)]
        for left, right in zip(cuts[:-1], cuts[1:]):
            if left != right:
                stream.seek(start + int(rows[left]) * dtype.itemsize)
                raw = stream.read(int(right - left) * dtype.itemsize)
                need(len(raw) == int(right - left) * dtype.itemsize, 'truncated label values')
                values[left:right] = np.frombuffer(raw, dtype=dtype)
    need(np.all((values >= 0) & (values < C)), 'invalid authorized label')
    return values


def authorize(labels, scenes, meta):
    need(labels.shape == scenes.shape, 'training authorization axes')
    for scene in np.unique(scenes):
        need(set(map(int, labels[scenes == scene])).issubset(set(meta['allowed_labels_by_scene'][str(scene)])),
             'unauthorized training label')


def expected_identity(args):
    return dict(FIXED, **{name: getattr(args, name + '_sha256') for name in ('operators', 'evaluator', 'protocol', 'worker')})


def verify_baseline(args):
    base, expected = Path(args.baseline_dir), expected_identity(args)
    need(sha(base / 'summary.json') == args.baseline_summary_sha256, 'A baseline summary SHA mismatch')
    names = [name for name in ('snapshot_seal.json', 'prediction_seal.json')
             if (base / name).is_file() and sha(base / name) == args.baseline_seal_sha256]
    need(len(names) == 1, 'A baseline seal SHA mismatch')
    summary, seal = read(base / 'summary.json'), check_seal(base, names[0])
    for record in (summary, seal):
        need(record.get('fit_count') == 8 and record.get('held_labels_interpreted') is False
             and record.get('held_evaluation') is False, 'A must have eight fits and no held evaluation')
    need(summary.get('completed') is True and summary.get('engineering_passed') is True
         and summary.get('method_success') is False and summary.get('decision') == 'engineering_only', 'A did not pass engineering')
    need(summary.get(names[0].replace('.json', '_sha256')) == args.baseline_seal_sha256, 'A summary/seal mismatch')
    for key in ('source_cache', 'bank', 'bank_manifest', 'head_state', 'reference_operators', 'operators', 'protocol'):
        need(seal.get('inputs', {}).get(key) == expected[key], 'A/B input mismatch: ' + key)
    need('cost.json' in seal['files'], 'A cost not sealed')
    fit_total = float(read(base / 'cost.json')['fit_total_seconds'])
    need(np.isfinite(fit_total) and fit_total > 0 and FOLDS * fit_total <= BUDGET, 'A projection exceeds fixed7200 budget')
    return dict(summary_sha256=args.baseline_summary_sha256, seal_sha256=args.baseline_seal_sha256,
                seal_name=names[0], projected_fit_seconds=FOLDS * fit_total, projection_excludes_B_IO=True)


def bind(args):
    paths = {name: Path(getattr(args, name)) for name in FIXED}
    paths.update(operators=Path(args.operators), evaluator=Path(args.evaluator), protocol=Path(args.protocol), worker=Path(__file__))
    identity = expected_identity(args)
    need({name: sha(path) for name, path in paths.items()} == identity, 'input/code identity mismatch')
    old = read(args.control_input_identity)['inputs']
    for key in ('bank', 'bank_manifest', 'source_cache', 'head_state'):
        need(old[key] == identity[key], 'N16 input identity mismatch: ' + key)
    need(old['operators'] == identity['reference_operators'], 'N16 reference operator identity mismatch')
    with np.load(args.source_cache, allow_pickle=False) as archive:
        need(set(archive.files) == {'row_index', 'scene', 'point_id', 'coord', 'feat', 'prob'}, 'source fields')
        source = {key: archive[key] for key in archive.files}
    need(source['row_index'].dtype.kind in 'iu' and np.array_equal(source['row_index'], np.arange(N))
         and source['feat'].shape == (N, D) and source['prob'].shape == (N, C), 'source axes')
    need(source['feat'].dtype == source['prob'].dtype == np.float32
         and all(np.isfinite(source[k]).all() for k in ('feat', 'prob', 'coord')), 'source dtype/finite')
    need(np.all(source['prob'] >= 0) and np.max(np.abs(source['prob'].astype(np.float64).sum(1) - 1)) <= 1e-5, 'source p0')
    need(source['scene'].shape == source['point_id'].shape == (N,) and source['scene'].dtype.kind in 'US'
         and source['point_id'].dtype.kind in 'iu' and source['coord'].shape == (N, 3), 'source point identity')
    need(len(set(zip(map(str, source['scene']), map(int, source['point_id'])))) == N, 'nonunique support point')
    with np.load(args.bank, allow_pickle=False) as bank:
        for key in ('scene', 'point_id', 'coord', 'feat'):
            need(bank[key].dtype == source[key].dtype and bank[key].shape == source[key].shape
                 and bank[key].tobytes() == source[key].tobytes(), 'source/bank mismatch: ' + key)
    room, meta = np.asarray([str(s)[:9] for s in source['scene']]), read(args.bank_manifest)
    need(len(np.unique(room)) == FOLDS and len(np.unique(source['scene'])) == 237, 'physical room/scan inventory')
    need(meta['control_memory_sha256'] == FIXED['bank'] and meta['control_nodes'] == N
         and meta['num_classes'] == C and meta['num_base'] == 12, 'authorization manifest')
    need(set(meta['allowed_labels_by_scene']) == set(map(str, source['scene'])), 'authorization scene inventory')
    return source, room, meta, paths, identity


def control_predictions(path, source, room):
    keys = ('prob', 'pred', 'branches', 'residual_feature_seed', 'row_index', 'scene', 'point_id', 'coord',
            'room', 'fold_id', 'fold_room', 'coverage')
    with np.load(path, allow_pickle=False) as archive:
        need(set(keys).issubset(archive.files), 'N16 identity fields missing')
        data = {key: archive[key] for key in keys}
    for key in ('row_index', 'scene', 'point_id', 'coord'):
        need(data[key].dtype == source[key].dtype and data[key].shape == source[key].shape
             and data[key].tobytes() == source[key].tobytes(), 'N16 identity mismatch: ' + key)
    rooms, fold_ids = np.unique(room, return_inverse=True)
    need(np.array_equal(data['room'], room) and np.array_equal(data['fold_room'], rooms)
         and np.array_equal(data['fold_id'], fold_ids) and np.array_equal(data['coverage'], np.ones(len(room))), 'N16 rooms/folds mismatch')
    need(np.array_equal(data['residual_feature_seed'], SEEDS) and tuple(data['branches']) ==
         ('source', 'unconstrained', 'random_null', 'base_KL', 'base_null'), 'N16 branches/seeds mismatch')
    prob, pred = data['prob'], data['pred']
    need(prob.dtype == np.float64 and prob.shape == (2, 5, len(room), C) and np.isfinite(prob).all()
         and np.all(prob >= 0) and np.max(np.abs(prob.sum(3) - 1)) <= 1e-5, 'N16 probability schema')
    need(pred.dtype.kind in 'iu' and pred.shape == prob.shape[:-1] and np.array_equal(pred, prob.argmax(3)), 'N16 prediction schema')
    need(all(prob[s, 0].tobytes() == source['prob'].astype(np.float64).tobytes() for s in range(2)), 'N16 original p0 mismatch')
    return prob[:, 1].copy()


def prepare_outer(bank, out, source, room, held_room, fold, meta):
    mask = room != held_room
    train, held = np.flatnonzero(mask), np.flatnonzero(~mask)
    need(len(train) and len(held) and not np.intersect1d(train, held).size, 'invalid whole-room split')
    directory = Path(out) / 'folds' / ('fold%03d' % fold)
    directory.mkdir(parents=True, exist_ok=False)
    save(directory / 'split.npz', dict(train_row=train, held_row=held, train_room=room[train], held_room=np.asarray(held_room),
         held_scene=source['scene'][held], held_point_id=source['point_id'][held], fold_id=np.asarray(fold)))
    write(directory / 'split_seal.json', dict(status='sealed', training_labels_interpreted=False,
         held_labels_interpreted=False, files={'split.npz': sha(directory / 'split.npz')}, bank_sha256=FIXED['bank']))
    check_seal(directory, 'split_seal.json')
    labels = labels_at(bank, mask)
    authorize(labels, source['scene'][train], meta)
    need(np.array_equal(np.unique(labels), np.arange(C)), 'missing outer training class')
    return directory, train, held, labels


def check_triplets(data, labels, rooms, rows):
    for key, expected in (('label', labels), ('room', rooms), ('row', rows)):
        need(np.array_equal(data[key], expected), 'triplet training identity: ' + key)
    counts = np.asarray([len(np.unique(rooms[labels == c])) for c in range(C)])
    eligible = np.flatnonzero(counts >= 2)
    anchors = np.flatnonzero(np.isin(labels, eligible))
    need(len(eligible) and np.array_equal(data['eligible_classes'], eligible)
         and np.array_equal(data['excluded_classes'], np.setdiff1d(np.arange(C), eligible)), 'eligible metric classes')
    need(np.array_equal(data['class_room_count'], counts) and np.array_equal(data['anchor_index'], anchors)
         and np.array_equal(data['anchor_row'], rows[anchors]) and np.array_equal(data['anchor_count_by_class'],
             np.bincount(labels[anchors], minlength=C)), 'anchor inventory')
    expected_weight = np.zeros(len(rows), np.float64)
    for c in eligible:
        selected = np.flatnonzero(labels == c)
        _, inverse, sizes = np.unique(rooms[selected], return_inverse=True, return_counts=True)
        expected_weight[selected] = 1. / (len(eligible) * len(sizes) * sizes[inverse])
    weight = np.asarray(data['metric_weight'])
    need(weight.dtype == np.float64 and weight.shape == anchors.shape
         and np.allclose(weight, expected_weight[anchors], rtol=1e-12, atol=0) and abs(weight.sum() - 1) <= 1e-12, 'metric weight formula')
    shuffled = np.random.Generator(np.random.PCG64(20261107)).permutation(labels)
    need(np.array_equal(data['shuffled_label'], shuffled), 'fixed row-label shuffle')
    for branch in ARMS[1:]:
        a, p, n = [np.asarray(data[branch + '_' + kind + '_index']) for kind in ('anchor', 'positive', 'negative')]
        need(all(x.dtype.kind in 'iu' and x.shape == anchors.shape and np.all((x >= 0) & (x < len(rows))) for x in (a, p, n)), 'triplet local index schema')
        need(np.array_equal(a, anchors), 'shared metric anchor changed')
        for kind, local in zip(('anchor', 'positive', 'negative'), (a, p, n)):
            need(np.array_equal(data[branch + '_' + kind + '_row'], rows[local]), 'triplet original bank row')
        y = shuffled if branch == 'triplet_rowshuffle' else labels
        need(np.all(a != p) and np.all(a != n) and np.all(y[a] == y[p]) and np.all(y[a] != y[n]), 'triplet label/self relationship')
        if branch != 'triplet_allroom':
            need(np.all(rooms[a] != rooms[p]) and np.all(rooms[a] != rooms[n]), 'crossroom relationship')
    return dict(eligible_classes=eligible, excluded_classes=data['excluded_classes'], class_room_count=counts,
                class_point_count=np.bincount(labels, minlength=C), anchor_count_by_class=data['anchor_count_by_class'])


def check_fit(fit, branch, seed):
    state, trace, diag = fit['state'], fit['trace'], fit['diagnostics']
    for key, shape in (('A', (16, D)), ('mu', (D,)), ('s', ()), ('U', (D, 16)), ('P', (D, D))):
        value = np.asarray(state[key])
        need(value.dtype == np.float64 and value.shape == shape and np.isfinite(value).all(), 'fit state dtype/finite: ' + key)
    need(np.array_equal(state['P'], np.eye(D)) and float(state['s']) > 0, 'unconstrained P/shared scale')
    need(str(state['branch']) == branch and int(state['seed']) == seed and np.array_equal(state['head_order'], np.arange(C)), 'fit identity')
    need(len(trace) == STEPS + 1 and diag['updates'] == STEPS, 'exact 200 updates and 201 trace records')
    for step, record in enumerate(trace):
        need(record['step'] == step and all(np.isfinite(v) for v in record.values()), 'nonfinite or unordered trace')
    need(trace[0]['a_norm'] == 0., 'zero A initialization')
    need(np.array_equal(fit['scaler']['mu'], state['mu']) and np.array_equal(fit['scaler']['s'], state['s'])
         and np.array_equal(fit['featuremap']['U'], state['U']), 'fit scaler/featuremap identity')
    return fingerprint({k: state[k] for k in ('mu', 's', 'U', 'P', 'head_order')})


def check_prediction(prediction, p0, state):
    prob, diff, delta = [np.asarray(prediction[key]) for key in ('prob', 'logit_difference', 'delta')]
    need(prob.shape == diff.shape == (len(p0), C) and delta.shape == (len(p0), D)
         and diff.dtype == delta.dtype == np.float64 and all(np.isfinite(v).all() for v in (prob, diff, delta)), 'prediction axes/finite')
    need(np.all(prob >= 0) and np.all(prob[p0 == 0] == 0), 'source zero support changed')
    zero = not np.count_nonzero(state['A'])
    need(bool(prediction['zero_anchor_exact']) == zero, 'zero-anchor flag')
    if zero:
        need(prob.dtype == p0.dtype and prob.tobytes() == p0.tobytes() and np.all(delta == 0) and np.all(diff == 0), 'zero A source byte copy')
    else:
        logp = np.full(p0.shape, -np.inf, np.float64)
        positive = p0 > 0
        logp[positive] = np.log(p0[positive].astype(np.float64))
        logp += diff
        expected = np.exp(logp - logp.max(1, keepdims=True)); expected /= expected.sum(1, keepdims=True)
        need(prob.dtype == np.float64 and np.max(np.abs(prob.sum(1) - 1)) <= 1e-10
             and np.allclose(prob, expected, rtol=1e-10, atol=1e-12), 'fixed source fusion formula')


class Terminal:
    def __init__(self, out, started=None):
        self.out, self.started = Path(out), time.monotonic() if started is None else started
        self.lock, self.finished, self.secondary, self.expired = threading.RLock(), False, [], threading.Event()

    def check(self):
        if self.expired.is_set() or time.monotonic() - self.started >= BUDGET:
            raise TimeoutError('N21-B fixed7200 budget exceeded')

    def progress(self, completed, room, seed=None, branch=None, phase='fit'):
        self.check()
        with self.lock:
            if not self.finished:
                write(self.out / 'progress.json', dict(status='running', phase=phase, index=completed, total=FOLDS * 8,
                     physical_room=str(room), residual_feature_seed=seed, branch=branch, elapsed_seconds=time.monotonic() - self.started))

    def finish(self, result, error=None):
        with self.lock:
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
    from threadpoolctl import threadpool_limits
    need(os.environ.get('CUDA_VISIBLE_DEVICES') == '7' and torch.cuda.is_available() and torch.cuda.device_count() == 1, 'GPU7 only')
    torch.cuda.init(); torch.cuda.set_device(0)
    state = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state(0),
             torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.get_num_threads(), torch.get_default_dtype())
    environment = {key: os.environ.get(key) for key in THREAD_ENV}
    try:
        for key in THREAD_ENV:
            os.environ[key] = '4'
        torch.set_num_threads(4); torch.set_default_dtype(torch.float64)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats(0)
        with threadpool_limits(limits=4):
            yield
    finally:
        primary, errors = sys.exc_info()[1], []
        actions = (lambda: random.setstate(state[0]), lambda: np.random.set_state(state[1]), lambda: torch.set_rng_state(state[2]),
                   lambda: torch.cuda.set_rng_state(state[3], 0), lambda: setattr(torch.backends.cuda.matmul, 'allow_tf32', state[4]),
                   lambda: setattr(torch.backends.cudnn, 'allow_tf32', state[5]), lambda: torch.set_num_threads(state[6]),
                   lambda: torch.set_default_dtype(state[7]))
        for action in actions:
            try:
                action()
            except BaseException as problem:
                errors.append(type(problem).__name__ + ': ' + str(problem))
        for key, value in environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        try:
            ns = np.random.get_state()
            need(random.getstate() == state[0] and ns[0] == state[1][0] and np.array_equal(ns[1], state[1][1]) and ns[2:] == state[1][2:]
                 and torch.equal(torch.get_rng_state(), state[2]) and torch.equal(torch.cuda.get_rng_state(0), state[3]), 'RNG restore failed')
            need((torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.get_num_threads(), torch.get_default_dtype()) == state[4:], 'backend restore failed')
        except BaseException as problem:
            errors.append(type(problem).__name__ + ': ' + str(problem))
        terminal.secondary.extend(errors)
        if errors and primary is None:
            raise RuntimeError('runtime restore failed: ' + '; '.join(errors))


def run_folds(args, out, terminal, source, room, meta, op, base_ops, head, controls, torch):
    rooms, fold_ids = np.unique(room, return_inverse=True)
    probability, differences = np.full((2, 7, N, C), np.nan), np.full((2, 4, N, C), np.nan)
    probability[:, 0], probability[:, 5:] = source['prob'], controls[None]
    coverage, records, prep_total, save_total = np.zeros(N, np.int64), [], 0., 0.
    for fold, held_room in enumerate(rooms):
        terminal.progress(len(records), held_room, phase='split_then_training_labels')
        tick = time.perf_counter()
        directory, train, held, labels = prepare_outer(args.bank, out, source, room, held_room, fold, meta)
        features, p0 = source['feat'][train], source['prob'][train]
        training_identity = fingerprint((features, p0, labels, room[train], train))
        triplets = op.prepare_triplets(features, labels, room[train], train)
        counts = check_triplets(triplets, labels, room[train], train)
        triplet_identity = fingerprint(triplets)
        prep_total += time.perf_counter() - tick
        tick = time.perf_counter()
        save(directory / 'triplets.npz', triplets)
        write(directory / 'training_counts.json', dict(counts, triplets_sha256=sha(directory / 'triplets.npz'), held_labels_interpreted=False))
        save_total += time.perf_counter() - tick
        shared = {}
        for si, seed in enumerate(SEEDS):
            for bi, branch in enumerate(ARMS):
                terminal.progress(len(records), held_room, seed, branch)
                tick = time.perf_counter()
                fit = op.fit_one(features, p0, labels, room[train], train, head, branch, seed, base_ops, triplets=triplets, device='cuda:0')
                torch.cuda.synchronize(0)
                fit_seconds = time.perf_counter() - tick
                terminal.check()
                need(fingerprint(triplets) == triplet_identity and fingerprint((features, p0, labels, room[train], train)) == training_identity, 'fit mutated training/triplets')
                common = check_fit(fit, branch, seed)
                need(shared.setdefault(seed, common) == common, 'seed scaler/featuremap changed across branches')
                state_identity = fingerprint(fit['state'])
                tick = time.perf_counter()
                prediction = op.predict(source['feat'][held], source['prob'][held], fit['state'], head, base_ops)
                torch.cuda.synchronize(0)
                prediction_seconds = time.perf_counter() - tick
                check_prediction(prediction, source['prob'][held], fit['state'])
                need(fingerprint(fit['state']) == state_identity, 'prediction mutated fit state')
                probability[si, bi + 1, held], differences[si, bi, held] = prediction['prob'], prediction['logit_difference']
                tick = time.perf_counter()
                name = 'seed%d_%s' % (seed, branch)
                for key in ('state', 'scaler', 'featuremap'):
                    save(directory / (name + '_' + key + '.npz'), fit[key])
                write(directory / (name + '_trace.json'), fit['trace'])
                save(directory / (name + '_diagnostics.npz'), tree_arrays({k: v for k, v in fit.items() if k not in ('state', 'scaler', 'featuremap', 'trace')}))
                save(directory / (name + '_held.npz'), dict(row=held, **prediction))
                records.append(dict(fold=fold, physical_room=str(held_room), seed=seed, branch=branch, fit_seconds=fit_seconds,
                     prediction_seconds=prediction_seconds, save_seconds=time.perf_counter() - tick, updates=STEPS, trace_records=STEPS + 1,
                     state_identity=state_identity, triplet_identity=triplet_identity, held_labels_interpreted=False))
                terminal.progress(len(records), held_room, seed, branch, phase='fit_saved')
        coverage[held] += 1
    need(len(records) == FOLDS * 8 and np.all(coverage == 1) and np.isfinite(probability).all() and np.isfinite(differences).all(), 'incomplete OOF coverage')
    need(all(probability[s, 0].tobytes() == source['prob'].astype(np.float64).tobytes()
             and probability[s, 5:].tobytes() == controls.tobytes() for s in range(2)), 'OOF frozen predictions changed')
    tick = time.perf_counter()
    save(out / 'predictions.npz', dict(prob=probability, pred=probability.argmax(3).astype(np.int64), logit_difference=differences,
         branches=np.asarray(BRANCHES), residual_branches=np.asarray(ARMS), residual_feature_seed=np.asarray(SEEDS),
         control_residual_feature_seed=np.asarray(SEEDS), source_prob=source['prob'], row_index=source['row_index'], scene=source['scene'],
         point_id=source['point_id'], coord=source['coord'], room=room, fold_id=fold_ids, fold_room=rooms, coverage=coverage))
    write(out / 'fit_costs.json', records)
    return dict(fit_count=len(records), fold_count=FOLDS, predicted_rows=N, updates_per_fit=STEPS,
         triplet_prepare_calls=FOLDS, prepare_seconds=prep_total, fit_total_seconds=sum(r['fit_seconds'] for r in records),
         prediction_seconds=sum(r['prediction_seconds'] for r in records),
         save_seconds=save_total + sum(r['save_seconds'] for r in records) + time.perf_counter() - tick,
         frozen_CE_controls_refitted=False, frozen_CE_controls_same_compute=False)


def execute(args, out, terminal):
    tick = time.perf_counter()
    baseline = verify_baseline(args)
    source, room, meta, paths, identity = bind(args)
    source_identity = fingerprint(source)
    controls = control_predictions(args.control_predictions, source, room)
    write(out / 'input_identity.json', dict(inputs=identity, baseline=baseline, source_seen_support=True,
         full_pipeline_unseen_room=False, residual_feature_seeds=SEEDS, formal_source_seeds_verified=False,
         frozen_CE_control_fields_read='pred/prob/identity only'))
    with np.load(args.head_state, allow_pickle=False) as archive:
        save(out / 'head_state.npz', {key: archive[key] for key in archive.files})
    input_prepare_seconds = time.perf_counter() - tick
    import torch
    with runtime_scope(torch, terminal):
        op = module(args.operators, args.operators_sha256, '_n21_operators')
        base_ops = module(args.reference_operators, FIXED['reference_operators'], '_n21_frozen_n16_operators')
        evaluator = module(args.evaluator, args.evaluator_sha256, '_n21_evaluator')
        need(tuple(op.BRANCHES) == ARMS and tuple(evaluator.BRANCHES) == BRANCHES, 'branch inventory mismatch')
        head = base_ops.prepare_head(args.head_state, device='cuda:0')
        head_identity = fingerprint(head)
        costs = run_folds(args, out, terminal, source, room, meta, op, base_ops, head, controls, torch)
        need(fingerprint(head) == head_identity and fingerprint(source) == source_identity, 'head/source mutated')
        costs.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(0), peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
    terminal.check()
    need({name: sha(path) for name, path in paths.items()} == identity, 'input/code changed during fit')
    need(sha(Path(args.baseline_dir) / 'summary.json') == args.baseline_summary_sha256
         and sha(Path(args.baseline_dir) / baseline['seal_name']) == args.baseline_seal_sha256, 'A baseline changed during B')
    costs.update(input_prepare_seconds=input_prepare_seconds, elapsed_before_seal_seconds=time.monotonic() - terminal.started,
                 inner_seconds=BUDGET, outer_seconds=OUTER_BUDGET, not_deployment_benchmark=True)
    write(out / 'cost.json', costs)
    files = {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob('*'))
             if p.is_file() and p.name not in ('summary.json', 'run.json', 'progress.json', 'prediction_seal.json')}
    write(out / 'prediction_seal.json', dict(status='sealed', inputs=identity, baseline=baseline,
         predictions_before_full_label_evaluation=True, held_labels_used_for_predictions=False,
         per_fold_training_labels_used=True, all_folds=FOLDS, fit_count=FOLDS * 8, branches=list(BRANCHES), files=files))
    terminal.check(); check_seal(out, 'prediction_seal.json')
    with np.load(out / 'predictions.npz', allow_pickle=False) as archive:
        pred, prob = archive['pred'], archive['prob']
        need(pred.shape == (2, 7, N) and prob.shape == (2, 7, N, C) and np.array_equal(pred, prob.argmax(3))
             and tuple(archive['branches']) == BRANCHES and np.array_equal(archive['room'], room), 'saved prediction pack axes/identity')
    del prob
    terminal.check(); tick = time.perf_counter()
    labels = labels_at(args.bank, np.ones(N, bool))
    authorize(labels, source['scene'], meta)
    evaluation = evaluator.evaluate(labels, room, pred)
    save(out / 'evaluation.npz', dict(label=labels, room=room, pred=pred, row_index=source['row_index']))
    write(out / 'evaluation.json', evaluation)
    write(out / 'evaluation_cost.json', dict(seconds=time.perf_counter() - tick, labels_interpreted_after_prediction_seal=True))
    write(out / 'evaluation_seal.json', dict(status='sealed', prediction_seal_sha256=sha(out / 'prediction_seal.json'),
         files={name: sha(out / name) for name in ('evaluation.npz', 'evaluation.json', 'evaluation_cost.json')}))
    check_seal(out, 'evaluation_seal.json'); terminal.check()
    return dict(evaluation, prediction_seal_sha256=sha(out / 'prediction_seal.json'), evaluation_seal_sha256=sha(out / 'evaluation_seal.json'),
         labels_evaluated_after_seal=True, held_labels_used_for_predictions=False, source_seen_support=True,
         rng_backend_intra_restored=True, fit_count=costs['fit_count'], fold_count=FOLDS, cost=costs,
         limits=['Support class-room accuracy is not formal scene IoU/HM.', 'Frozen source and head already saw support.',
                 'Metric singleton-room classes retain full CE and held evaluation.', 'ZIP seeks may decompress uninterpreted held bytes.',
                 'Residual seeds are not source inference seeds.', 'Cached support cost is not full deployment cost.'])


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in tuple(k.replace('_', '-') for k in FIXED) + ('operators', 'operators-sha256', 'evaluator', 'evaluator-sha256',
                 'protocol', 'protocol-sha256', 'worker-sha256', 'baseline-dir', 'baseline-summary-sha256', 'baseline-seal-sha256', 'out-dir'):
        result.add_argument('--' + name, required=True)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    out = Path(args.out_dir).resolve()
    need(not out.exists(), 'fresh B output required; retain previous attempts')
    out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, _ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, BUDGET - (time.monotonic() - terminal.started)), terminal.expire)
    timer.daemon = True; timer.start()
    result, error = {}, None
    try:
        terminal.check(); result = execute(args, out, terminal); terminal.check()
    except BaseException as problem:
        error = TimeoutError('N21-B fixed7200 budget exceeded') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        error.__traceback__ = problem.__traceback__
    finally:
        with terminal.lock:
            timer.cancel(); terminal.finish(result, error)
    return 0 if error is None else 2 if isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
