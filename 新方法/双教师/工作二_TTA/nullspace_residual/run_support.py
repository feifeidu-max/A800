#!/usr/bin/env python3
"""N16-B: room-complement fits, complete prediction seal, then support evaluation."""
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '4'
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import threading
import time
import traceback
import zipfile
import numpy as np

sys.dont_write_bytecode = True
BRANCHES = ('unconstrained', 'random_null', 'base_KL', 'base_null')
SEEDS = (42, 43)
FIXED = dict(bank='0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
             bank_manifest='ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
             source_cache='3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920',
             head_state='eb792525afa0d023934130c2527707392c77f45579bb2ab2b477b14381d63944')
BUDGET = 7200


def need(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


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
    path = Path(path)
    with path.open('xb') as stream:
        np.savez(stream, **data)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def module(path, expected, name):
    need(sha(path) == expected, 'module SHA changed: ' + name)
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def labels_at(path, mask):
    """Only selected label values are interpreted; ZIP seeks can decompress others."""
    need(mask.dtype == bool and mask.shape == (7135,), 'label selection schema')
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
            need(len(raw) == (right - left) * dtype.itemsize, 'truncated label values')
            values[left:right] = np.frombuffer(raw, dtype=dtype)
    need(np.all((values >= 0) & (values < 57)), 'invalid authorized label')
    return values


def check_seal(root, name):
    receipt = read(root / name)
    need(receipt['status'] == 'sealed', 'not sealed: ' + name)
    for relative, digest in receipt['files'].items():
        path = Path(relative)
        need(not path.is_absolute() and '..' not in path.parts and '\\' not in relative and ':' not in relative,
             'unsafe seal path')
        need(not (root / path).is_symlink() and sha(root / path) == digest, 'sealed file changed: ' + relative)
    return receipt


class Terminal:
    def __init__(self, out):
        self.out, self.started = out, time.monotonic()
        self.lock, self.finished = threading.RLock(), False

    def check(self):
        if time.monotonic() - self.started >= BUDGET:
            raise TimeoutError('fixed7200 budget exceeded')

    def progress(self, index, total, room, seed, branch):
        self.check()
        write(self.out / 'progress.json', dict(status='running', phase='fit', index=index, total=total,
                                               room=room, residual_feature_seed=seed, branch=branch,
                                               elapsed_seconds=time.monotonic() - self.started))

    def finish(self, result, error=None, secondary=None):
        with self.lock:
            if self.finished:
                return
            record = dict(result, status='timeout' if isinstance(error, TimeoutError) else 'failed' if error else 'completed',
                          completed=error is None, method_success=False, automatic_next_stage=False,
                          unlock_locked_validation=False, elapsed_seconds=time.monotonic() - self.started,
                          secondary_errors=secondary or [])
            if error:
                record.update(decision='stop', primary_error=dict(type=type(error).__name__, message=str(error),
                                                                 traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__))))
            for name in ('summary.json', 'run.json', 'progress.json'):
                write(self.out / name, record)
            self.finished = True

    def expire(self):
        with self.lock:
            if not self.finished:
                try:
                    self.finish({}, TimeoutError('fixed7200 budget exceeded'))
                finally:
                    os._exit(2)


def bind(args):
    paths = {name: Path(getattr(args, name)) for name in FIXED}
    paths.update(operators=Path(args.operators), evaluator=Path(args.evaluator), protocol=Path(args.protocol),
                 worker=Path(__file__))
    identity = dict(FIXED, operators=args.operators_sha256, evaluator=args.evaluator_sha256,
                    protocol=args.protocol_sha256, worker=args.worker_sha256)
    need({name: sha(path) for name, path in paths.items()} == identity, 'input/code identity mismatch')
    source, meta = load(args.source_cache), read(args.bank_manifest)
    need(set(source) == {'row_index', 'scene', 'point_id', 'coord', 'feat', 'prob'}, 'source support fields')
    need(np.array_equal(source['row_index'], np.arange(7135)) and source['feat'].shape == (7135, 256)
         and source['prob'].shape == (7135, 57), 'source support shape')
    need(source['feat'].dtype == source['prob'].dtype == np.float32
         and np.isfinite(source['feat']).all() and np.isfinite(source['prob']).all(), 'source support dtype/finite')
    need(np.all(source['prob'] >= 0) and np.max(np.abs(source['prob'].sum(1) - 1)) <= 1e-5, 'source p0')
    with np.load(args.bank, allow_pickle=False) as bank:
        for name in ('scene', 'point_id', 'coord', 'feat'):
            value = bank[name]
            need(value.dtype == source[name].dtype and value.shape == source[name].shape
                 and value.tobytes() == source[name].tobytes(), 'source/bank mismatch: ' + name)
    room = np.asarray([str(scene)[:9] for scene in source['scene']])
    need(len(np.unique(room)) == 191 and len(np.unique(source['scene'])) == 237, 'support room/scene inventory')
    need(meta['control_memory_sha256'] == FIXED['bank'] and meta['control_nodes'] == 7135
         and meta['num_classes'] == 57 and meta['num_base'] == 12, 'authorization manifest')
    need(set(meta['allowed_labels_by_scene']) == set(map(str, source['scene'])), 'authorization scene inventory')
    return source, room, meta, paths, identity


def run_folds(args, out, terminal, source, room, meta, op, head, torch):
    rooms, fold_ids = np.unique(room, return_inverse=True)
    probability = np.broadcast_to(source['prob'], (2, 5, 7135, 57)).astype(np.float64).copy()
    coverage = np.zeros(7135, np.int64)
    arms = []
    total = 191 * 2 * 4
    completed = 0
    for fold, held_room in enumerate(rooms):
        terminal.check()
        trainmask = room != held_room
        train, held = np.flatnonzero(trainmask), np.flatnonzero(~trainmask)
        directory = out / 'folds' / ('fold%03d' % fold)
        directory.mkdir(parents=True, exist_ok=False)
        save(directory / 'split.npz', dict(train_row=train, held_row=held, held_room=np.asarray(held_room)))
        write(directory / 'split_seal.json', dict(status='sealed', training_labels_interpreted=False,
                                                  files={'split.npz': sha(directory / 'split.npz')},
                                                  physical_room=str(held_room)))
        labels = labels_at(args.bank, trainmask)
        for scene in np.unique(source['scene'][train]):
            need(set(map(int, labels[source['scene'][train] == scene])).issubset(
                set(meta['allowed_labels_by_scene'][str(scene)])), 'unauthorized training label')
        need(np.array_equal(np.unique(labels), np.arange(57)), 'missing class in training complement')
        write(directory / 'training_counts.json', dict(
            class_point_count=np.bincount(labels, minlength=57),
            class_room_count=[len(np.unique(room[train][labels == cls])) for cls in range(57)],
            class_room_point_count=[dict(cls=cls, room=str(value), count=int(np.count_nonzero(
                (labels == cls) & (room[train] == value))))
                for cls in range(57) for value in np.unique(room[train][labels == cls])],
            held_labels_interpreted=False))
        for si, seed in enumerate(SEEDS):
            frozen_featuremap = None
            for bi, branch in enumerate(BRANCHES):
                terminal.progress(completed, total, str(held_room), seed, branch)
                started = time.perf_counter()
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.manual_seed(seed)
                fit = op.fit_one(source['feat'][train], source['prob'][train], labels, room[train],
                                 head, branch, seed, device='cuda:0')
                torch.cuda.synchronize(0)
                fit_seconds = time.perf_counter() - started
                state = fit['state']
                key = (state['mu'].tobytes(), state['s'].tobytes(), state['U'].tobytes())
                if frozen_featuremap is None:
                    frozen_featuremap = key
                need(frozen_featuremap == key, 'feature map changed across same-seed branches')
                tick = time.perf_counter()
                prediction = op.predict(source['feat'][held], source['prob'][held], state, head)
                torch.cuda.synchronize(0)
                predict_seconds = time.perf_counter() - tick
                need(prediction['prob'].shape == (len(held), 57) and np.isfinite(prediction['prob']).all(), 'held probability schema')
                probability[si, bi + 1, held] = prediction['prob']
                name = 'seed%d_%s' % (seed, branch)
                save(directory / (name + '_state.npz'), state)
                save(directory / (name + '_pred.npz'), dict(row=held, prob=prediction['prob'],
                                                          delta=prediction['delta'], logit_difference=prediction['logit_difference']))
                receipt = dict(seed=seed, branch=branch, fit_seconds=fit_seconds, predict_seconds=predict_seconds,
                               projection=fit['projection'], diagnostics=fit['diagnostics'], trace=fit['trace'],
                               held_base_logit_drift_max=prediction['base_logit_drift_max'])
                write(directory / (name + '_fit.json'), receipt)
                arms.append(dict(fold=fold, room=str(held_room), seed=seed, branch=branch,
                                 fit_seconds=fit_seconds, predict_seconds=predict_seconds,
                                 final=fit['diagnostics']['final']))
                completed += 1
                terminal.progress(completed, total, str(held_room), seed, branch)
                terminal.check()
        coverage[held] += 1
    need(np.all(coverage == 1), 'OOF coverage mismatch')
    save(out / 'predictions.npz', dict(prob=probability, pred=probability.argmax(3).astype(np.int64),
                                      branches=np.asarray(('source',) + BRANCHES), residual_feature_seed=np.asarray(SEEDS),
                                      row_index=source['row_index'], scene=source['scene'], point_id=source['point_id'],
                                      coord=source['coord'], room=room, fold_id=fold_ids, fold_room=rooms, coverage=coverage))
    write(out / 'fit_costs.json', arms)
    return dict(fit_seconds=float(sum(a['fit_seconds'] for a in arms)),
                predict_seconds=float(sum(a['predict_seconds'] for a in arms)), fit_count=completed,
                fold_count=len(rooms), predicted_rows=7135)


def execute(args, out, terminal, torch):
    tick = time.perf_counter()
    source, room, meta, paths, identity = bind(args)
    base = Path(args.baseline_dir)
    need(sha(base / 'summary.json') == args.baseline_summary_sha256
         and sha(base / 'prediction_seal.json') == args.baseline_seal_sha256, 'A baseline identity')
    baseline = read(base / 'summary.json')
    need(baseline.get('completed') is True and baseline.get('engineering_passed') is True
         and baseline.get('method_success') is False, 'A did not pass engineering')
    check_seal(base, 'prediction_seal.json')
    op = module(args.operators, args.operators_sha256, '_n16_full_operators')
    evaluator = module(args.evaluator, args.evaluator_sha256, '_n16_full_evaluator')
    head = op.prepare_head(args.head_state, device='cuda:0')
    head_before = {k: v.detach().clone() for k, v in head.items() if isinstance(v, torch.Tensor)}
    weights_before = {k: tuple(w.detach().clone() for w in head[k]) for k in ('weights_base', 'weights_novel')}
    write(out / 'input_identity.json', dict(inputs=identity, baseline_summary_sha256=args.baseline_summary_sha256,
                                           baseline_seal_sha256=args.baseline_seal_sha256,
                                           source_seen_support=True, full_pipeline_unseen_room=False,
                                           residual_feature_seeds=SEEDS, formal_source_seeds_verified=False))
    prepare_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    costs = run_folds(args, out, terminal, source, room, meta, op, head, torch)
    full_fit_seconds = time.perf_counter() - tick
    need(all(torch.equal(head[k], v) for k, v in head_before.items()), 'head state changed')
    need(all(torch.equal(actual, original) for key, values in weights_before.items()
             for actual, original in zip(head[key], values)), 'head MLP changed')
    need({name: sha(path) for name, path in paths.items()} == identity, 'input changed during fit')
    costs.update(prepare_seconds=prepare_seconds, all_folds_including_output_seconds=full_fit_seconds,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                 peak_reserved_bytes=torch.cuda.max_memory_reserved(0), not_deployment_benchmark=True)
    write(out / 'cost.json', costs)
    files = {str(p.relative_to(out)).replace('\\', '/'): sha(p) for p in sorted(out.rglob('*'))
             if p.is_file() and p.name not in ('summary.json', 'run.json', 'progress.json', 'prediction_seal.json')}
    write(out / 'prediction_seal.json', dict(status='sealed', inputs=identity,
                                            predictions_before_full_label_evaluation=True,
                                            per_fold_training_labels_used=True, held_labels_used_for_predictions=False,
                                            files=files))
    terminal.check()
    check_seal(out, 'prediction_seal.json')
    predictions = load(out / 'predictions.npz')
    need(np.array_equal(predictions['pred'], predictions['prob'].argmax(3)), 'saved prediction axis')
    tick = time.perf_counter()
    labels = labels_at(args.bank, np.ones(7135, bool))
    evaluation = evaluator.evaluate(labels, room, predictions['pred'])
    save(out / 'evaluation.npz', dict(label=labels, room=room, pred=predictions['pred']))
    write(out / 'evaluation.json', evaluation)
    write(out / 'evaluation_cost.json', dict(seconds=time.perf_counter() - tick))
    write(out / 'evaluation_seal.json', dict(status='sealed', prediction_seal_sha256=sha(out / 'prediction_seal.json'),
                                             files={name: sha(out / name) for name in
                                                    ('evaluation.npz', 'evaluation.json', 'evaluation_cost.json')}))
    return dict(evaluation, engineering_passed=True, prediction_seal_sha256=sha(out / 'prediction_seal.json'),
                evaluation_seal_sha256=sha(out / 'evaluation_seal.json'),
                labels_evaluated_after_seal=True, held_labels_used_for_predictions=False, source_seen_support=True,
                limits=['Support room-balanced accuracy, not scene IoU/HM.',
                        'Frozen source and support-conditioned head have seen the full support.',
                        'ZIP seeks may decompress uninterpreted held bytes.',
                        'Residual random-feature seeds are not source inference seeds.'], cost=costs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    names = ('source-cache', 'bank', 'bank-manifest', 'head-state', 'operators', 'operators-sha256',
             'evaluator', 'evaluator-sha256', 'protocol', 'protocol-sha256', 'worker-sha256',
             'baseline-dir', 'baseline-summary-sha256', 'baseline-seal-sha256', 'out-dir')
    for name in names:
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args(argv)
    out = Path(args.out_dir).resolve()
    need(not out.exists(), 'fresh support output required')
    out.mkdir(parents=True)
    terminal = Terminal(out)
    timer = threading.Timer(BUDGET, terminal.expire)
    timer.daemon = True
    timer.start()
    error, result, secondary, restore = None, {}, [], None
    try:
        import torch
        from threadpoolctl import threadpool_limits
        need(os.environ.get('CUDA_VISIBLE_DEVICES') == '7' and torch.cuda.is_available()
             and torch.cuda.device_count() == 1, 'GPU7 only')
        torch.cuda.init()
        torch.cuda.set_device(0)
        restore = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state(0),
                   torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.get_num_threads())
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats(0)
        with threadpool_limits(limits=4):
            result = execute(args, out, terminal, torch)
        terminal.check()
    except BaseException as problem:
        error = problem
    finally:
        if restore is not None:
            try:
                random.setstate(restore[0])
                np.random.set_state(restore[1])
                torch.set_rng_state(restore[2])
                torch.cuda.set_rng_state(restore[3], 0)
                torch.backends.cuda.matmul.allow_tf32 = restore[4]
                torch.backends.cudnn.allow_tf32 = restore[5]
                torch.set_num_threads(restore[6])
                need(torch.equal(torch.get_rng_state(), restore[2])
                     and torch.equal(torch.cuda.get_rng_state(0), restore[3]), 'RNG restore failed')
                result['rng_backend_restored'] = True
            except BaseException as problem:
                secondary.append(type(problem).__name__ + ': ' + str(problem))
                if error is None:
                    error = problem
        with terminal.lock:
            timer.cancel()
            terminal.finish(result, error, secondary)
    return 0 if error is None else 2 if isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
