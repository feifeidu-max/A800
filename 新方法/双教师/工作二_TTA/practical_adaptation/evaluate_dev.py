#!/usr/bin/env python3
"""Evaluate seven sealed development predictions against existing base-only targets."""
import time
_ENTRY = time.monotonic()
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import threading
import traceback
import numpy as np

SCENES = ('scene0392_00', 'scene0181_01', 'scene0276_00', 'scene0445_01',
          'scene0336_01', 'scene0656_01', 'scene0617_00')
BRANCHES = ('source', 'CE42_half', 'CE42_full', 'CE43_half', 'CE43_full')
CLASSES, BASE, INNER, OUTER = 57, 12, 120, 150
THREAD_ENV = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def write_json(path, data):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
    os.replace(temp, path)


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def absolute_path(value):
    need(isinstance(value, str) and Path(value).is_absolute(), 'manifest path must be absolute')
    return Path(value).resolve()


def sealed_path(root, name):
    need(isinstance(name, str) and name and '\\' not in name and ':' not in name, 'unsafe sealed path')
    parts = PurePosixPath(name)
    need(not parts.is_absolute() and '..' not in parts.parts and str(parts) == name, 'unsafe sealed path')
    path = Path(root)
    for part in parts.parts:
        path = path / part
        need(not path.is_symlink(), 'sealed path contains symlink')
    need(path.is_file(), 'missing sealed file: ' + name)
    return path


def confusion(pred, target):
    """Rows are base targets; all 57 prediction columns remain present."""
    pred, target = np.asarray(pred), np.asarray(target)
    need(pred.ndim == 1 and pred.shape == target.shape and pred.dtype.kind in 'iu', 'confusion axes')
    need(target.dtype.kind == 'i' and np.all((target >= -1) & (target < BASE)), 'target must be base-only')
    need(np.all((pred >= 0) & (pred < CLASSES)), 'prediction class range')
    selected = target >= 0
    ids = target[selected].astype(np.int64) * CLASSES + pred[selected].astype(np.int64)
    return np.bincount(ids, minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)


def summarize(cm):
    cm = np.asarray(cm)
    need(cm.shape == (CLASSES, CLASSES) and cm.dtype.kind in 'iu' and np.all(cm >= 0), 'confusion schema')
    need(not np.any(cm[BASE:]), 'non-base target row in confusion')
    intersection = np.diag(cm)[:BASE]
    target, output = cm.sum(1)[:BASE], cm.sum(0)[:BASE]
    union = target + output - intersection
    iou = np.zeros(BASE, dtype=np.float64)
    np.divide(intersection, union, out=iou, where=union > 0)
    points, present = int(target.sum()), target > 0
    correct = int(intersection.sum())
    return dict(base_macro_iou=float(100 * iou.mean()),
                base_target_accuracy=float(100 * correct / points) if points else None,
                base_present_target_macro_iou=float(100 * iou[present].mean()) if present.any() else None,
                intersection=intersection.tolist(), target=target.tolist(), union=union.tolist(),
                iou=(100 * iou).tolist(), present_target_classes=np.flatnonzero(present).tolist(),
                zero_union_classes=np.flatnonzero(union == 0).tolist(),
                evaluated_base_points=points, correct_base_points=correct)


def transition(pred, source, target):
    pred, source, target = np.asarray(pred), np.asarray(source), np.asarray(target)
    need(pred.shape == source.shape == target.shape and pred.ndim == 1, 'transition axes')
    valid = target >= 0
    old, new, true = source[valid], pred[valid], target[valid]
    changed = old != new
    corrected = int(np.count_nonzero((old != true) & (new == true)))
    damaged = int(np.count_nonzero((old == true) & (new != true)))
    return dict(evaluated_base_points=int(len(true)), changed=int(changed.sum()), corrected=corrected, damaged=damaged,
                net_corrected=corrected - damaged,
                correct_base_to_novel_damage=int(np.count_nonzero((old == true) & (new >= BASE))),
                novel_to_correct_base=int(np.count_nonzero((old >= BASE) & (new == true))),
                base_to_novel=int(np.count_nonzero((old < BASE) & (new >= BASE))),
                novel_to_base=int(np.count_nonzero((old >= BASE) & (new < BASE))),
                novel_to_novel_changed=int(np.count_nonzero(changed & (old >= BASE) & (new >= BASE))))


def validate_manifest(path, expected):
    need(valid_sha(expected) and sha(path) == expected, 'query manifest SHA mismatch')
    data = read_json(path)
    need(data.get('schema_version') == 1 and data.get('partition') == 'development' and data.get('split') == 'train'
         and data.get('num_classes') == CLASSES and data.get('num_base') == BASE
         and data.get('source_seed') == 20261106, 'query manifest protocol identity')
    root = absolute_path(data['dev_root'])
    need(valid_sha(data.get('dev_run_sha256')) and valid_sha(data.get('dev_identity_sha256')), 'dev run identity schema')
    run_path = root / 'run.json'
    need(sha(run_path) == data['dev_run_sha256'], 'dev run SHA changed')
    run = read_json(run_path)
    need(run.get('identity_sha256') == data['dev_identity_sha256'], 'dev identity mismatch')
    need(run.get('status') == 'completed' and run.get('identity', {}).get('partition') == 'development'
         and run.get('identity', {}).get('split') == 'train' and run.get('identity', {}).get('seed') == 20261106,
         'historical run is not completed development')
    rows = data.get('scenes')
    need(isinstance(rows, list) and tuple(row.get('scene') for row in rows) == SCENES, 'seven fixed dev scenes required')
    commits = run.get('scene_commit_sha256', {})
    need(set(commits) == set(SCENES), 'historical scene commit inventory')
    for row in rows:
        scene = row['scene']
        need(type(row.get('n_points')) is int and row['n_points'] > 0, 'scene point count')
        for key in ('query_sha256', 'commit_sha256', 'target_sha256'):
            need(valid_sha(row.get(key)), 'invalid manifest SHA: ' + key)
        for key, expected_path in (('query_path', root / 'scenes' / scene / 'query.npz'),
                                   ('commit_path', root / 'scenes' / scene / 'commit.json'),
                                   ('target_path', root / 'evaluator' / ('targets_' + scene + '.npz'))):
            need(absolute_path(row.get(key)) == expected_path.resolve(), 'manifest scene path mismatch: ' + key)
        need(row['commit_sha256'] == commits[scene] and sha(row['commit_path']) == row['commit_sha256'], 'scene commit SHA mismatch')
        commit = read_json(row['commit_path'])
        need(commit.get('status') == 'committed' and commit.get('scene') == scene
             and commit.get('identity_sha256') == data['dev_identity_sha256'] and commit.get('n_points') == row['n_points'],
             'historical scene commit identity')
        need(commit.get('files', {}).get('query.npz') == row['query_sha256'], 'historical query SHA mismatch')
        need(commit.get('evaluator_files', {}).get('evaluator/targets_' + scene + '.npz') == row['target_sha256'],
             'historical target SHA mismatch')
    return data


def verify_predictions(root, seal_sha, manifest_sha, manifest):
    """Hash every seal entry and validate all seven NPZs before any target is opened."""
    root = Path(root).resolve()
    seal_path = root / 'prediction_seal.json'
    need(not seal_path.is_symlink() and valid_sha(seal_sha) and sha(seal_path) == seal_sha, 'prediction seal SHA mismatch')
    seal = read_json(seal_path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and tuple(seal.get('branches', ())) == BRANCHES and seal.get('inputs', {}).get('query_manifest') == manifest_sha,
         'prediction seal identity')
    files, rows = seal.get('files'), seal.get('scene_predictions')
    need(isinstance(files, dict) and files and isinstance(rows, list)
         and tuple(row.get('scene') for row in rows) == SCENES, 'sealed scene inventory')
    for name, digest in files.items():
        need(valid_sha(digest) and sha(sealed_path(root, name)) == digest, 'sealed file SHA mismatch: ' + name)
    predictions = []
    for row, source in zip(rows, manifest['scenes']):
        scene, n = source['scene'], source['n_points']
        name = 'predictions_' + scene + '.npz'
        need(row.get('scene') == scene and row.get('n_points') == n and row.get('path') == name
             and valid_sha(row.get('sha256')) and files.get(name) == row['sha256'], 'prediction/scene manifest mismatch')
        with np.load(sealed_path(root, name), allow_pickle=False) as data:
            need(set(data.files) == {'scene', 'point_id', 'pred', 'branches'}, 'prediction NPZ fields')
            scene_array, ids, pred, branches = (data[k] for k in ('scene', 'point_id', 'pred', 'branches'))
            need(scene_array.shape == () and scene_array.dtype.kind == 'U' and str(scene_array) == scene, 'prediction scene identity')
            need(ids.shape == (n,) and ids.dtype == np.int64 and np.array_equal(ids, np.arange(n, dtype=np.int64)), 'prediction original row identity')
            need(pred.shape == (len(BRANCHES), n) and pred.dtype == np.uint8 and np.all(pred < CLASSES), 'prediction shape/dtype/range')
            need(branches.shape == (len(BRANCHES),) and branches.dtype.kind == 'U' and tuple(branches) == BRANCHES, 'prediction branch order')
            predictions.append((ids.copy(), pred.copy()))
    need(sha(seal_path) == seal_sha, 'prediction seal changed while verifying')
    return seal, predictions


def read_target(row, point_id):
    path, expected = Path(row['target_path']), row['target_sha256']
    need(sha(path) == expected, 'historical base target SHA mismatch')
    with np.load(path, allow_pickle=False) as data:
        need(set(data.files) == {'point_id', 'target'}, 'base target NPZ fields')
        ids, target = data['point_id'], data['target']
        need(ids.dtype.kind in 'iu' and ids.shape == point_id.shape and np.array_equal(ids, point_id), 'target/original row mismatch')
        need(target.dtype.kind == 'i' and target.shape == point_id.shape
             and np.all((target >= -1) & (target < BASE)), 'target contains non-base/invalid values')
        target = target.copy()
    need(sha(path) == expected, 'historical target changed while reading')
    return target


def evaluate(manifest, predictions):
    scene_cm = np.zeros((len(SCENES), len(BRANCHES), CLASSES, CLASSES), np.int64)
    scene_records, total_transitions = {}, [None] * len(BRANCHES)
    for index, (row, pair) in enumerate(zip(manifest['scenes'], predictions)):
        ids, pred = pair
        target = read_target(row, ids)
        metrics = {}
        for branch_index, branch in enumerate(BRANCHES):
            cm = confusion(pred[branch_index], target)
            scene_cm[index, branch_index] = cm
            changes = transition(pred[branch_index], pred[0], target)
            metrics[branch] = dict(metrics=summarize(cm), versus_source=changes)
            if total_transitions[branch_index] is None:
                total_transitions[branch_index] = changes.copy()
            else:
                for key, value in changes.items():
                    total_transitions[branch_index][key] += value
        scene_records[row['scene']] = dict(n_points=row['n_points'], branches=metrics)
    total_cm = scene_cm.sum(0)
    need(total_cm[0].sum() > 0 and np.array_equal(total_cm.sum((1, 2)), np.repeat(total_cm[0].sum(), len(BRANCHES))),
         'empty or inconsistent base-target evaluation')
    aggregate = {}
    for index, branch in enumerate(BRANCHES):
        aggregate[branch] = dict(metrics=summarize(total_cm[index]), versus_source=total_transitions[index])
    source = aggregate['source']['metrics']
    for branch in BRANCHES[1:]:
        metrics = aggregate[branch]['metrics']
        aggregate[branch]['delta_vs_source_pp'] = dict(base_macro_iou=metrics['base_macro_iou'] - source['base_macro_iou'],
                                                        base_target_accuracy=metrics['base_target_accuracy'] - source['base_target_accuracy'])
    result = dict(schema_version=1, stage='development_base_only', scenes=list(SCENES), branches=list(BRANCHES),
                  aggregate=aggregate, per_scene=scene_records, decision='descriptive_only',
                  auto_select_branch=False, blocks_later_validation=False, formal_eligible=False,
                  source_model_seed=20261106, residual_feature_seeds=[42, 43],
                  no_novel_or_hm_metrics=True, zero_union_policy='zero_iou_in_12_class_macro',
                  present_class_policy='target_count_positive', target_mask='base 0..11 only; -1 ignored',
                  limitations=['Seven development scans are train-sourced; this is not novel IoU or HM.',
                               'The source model and support head have seen the support inventory.',
                               'The four residual branches share one source inference seed.',
                               'Results do not select strength or independently validate a later choice.'])
    return result, scene_cm, total_cm


@contextmanager
def cpu_four():
    from threadpoolctl import threadpool_limits
    old = {key: os.environ.get(key) for key in THREAD_ENV}
    try:
        for key in THREAD_ENV:
            os.environ[key] = '4'
        with threadpool_limits(limits=4):
            yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('prediction-dir', 'prediction-seal-sha256', 'query-manifest', 'query-manifest-sha256',
                 'protocol', 'protocol-sha256', 'worker-sha256', 'out-dir'):
        ap.add_argument('--' + name, required=True)
    return ap


def run(args, out, started):
    need(valid_sha(args.protocol_sha256) and sha(args.protocol) == args.protocol_sha256, 'protocol SHA mismatch')
    need(valid_sha(args.worker_sha256) and sha(__file__) == args.worker_sha256, 'evaluator SHA mismatch')
    manifest = validate_manifest(args.query_manifest, args.query_manifest_sha256)
    root = absolute_path(manifest['dev_root'])
    need(out != root and root not in out.parents, 'output must be outside original development root')
    seal, predictions = verify_predictions(args.prediction_dir, args.prediction_seal_sha256, args.query_manifest_sha256, manifest)
    result, scene_cm, total_cm = evaluate(manifest, predictions)
    need(sha(Path(args.prediction_dir) / 'prediction_seal.json') == args.prediction_seal_sha256
         and sha(args.query_manifest) == args.query_manifest_sha256 and sha(args.protocol) == args.protocol_sha256
         and sha(__file__) == args.worker_sha256, 'sealed evaluation identity changed')
    for name, digest in seal['files'].items():
        need(sha(sealed_path(args.prediction_dir, name)) == digest, 'sealed prediction changed during evaluation: ' + name)
    result.update(prediction_seal_sha256=args.prediction_seal_sha256, query_manifest_sha256=args.query_manifest_sha256,
                  protocol_sha256=args.protocol_sha256, evaluator_sha256=args.worker_sha256,
                  target_sha256={row['scene']: row['target_sha256'] for row in manifest['scenes']},
                  predictions_fully_sealed_before_target_read=True,
                  source_query_bytes_rehashed_by_this_evaluator=False,
                  elapsed_seconds=time.monotonic() - started, inner_seconds=INNER, outer_seconds=OUTER,
                  cpu_threads=4, device='cpu')
    write_json(out / 'evaluation.json', result)
    with (out / 'confusion.npz').open('xb') as stream:
        np.savez(stream, scene_confusion=scene_cm, confusion=total_cm,
                 scenes=np.asarray(SCENES), branches=np.asarray(BRANCHES))
    write_json(out / 'evaluation_seal.json', dict(schema_version=1, status='sealed',
               prediction_seal_sha256=args.prediction_seal_sha256, query_manifest_sha256=args.query_manifest_sha256,
               protocol_sha256=args.protocol_sha256, evaluator_sha256=args.worker_sha256,
               files={name: sha(out / name) for name in ('evaluation.json', 'confusion.npz')}))
    return result


def main(argv=None):
    started = _ENTRY if argv is None else time.monotonic()
    args = parser().parse_args(argv)
    out, prediction_dir = Path(args.out_dir).resolve(), Path(args.prediction_dir).resolve()
    need(out != prediction_dir and prediction_dir not in out.parents, 'output must be outside prediction directory')
    need(not out.exists(), 'fresh output required')
    out.mkdir(parents=True, exist_ok=False)
    expired = threading.Event()
    def expire():
        expired.set()
        import _thread
        _thread.interrupt_main()
    timer = threading.Timer(max(.001, INNER - (time.monotonic() - started)), expire)
    timer.daemon = True
    timer.start()
    error = None
    try:
        with cpu_four():
            run(args, out, started)
        if expired.is_set() or time.monotonic() - started >= INNER:
            raise TimeoutError('fixed 120-second evaluator budget exceeded')
    except BaseException as problem:
        error = TimeoutError('fixed 120-second evaluator budget exceeded') if expired.is_set() else problem
        error.__traceback__ = problem.__traceback__
    finally:
        timer.cancel()
    summary = dict(status='completed' if error is None else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                   completed=error is None, decision='descriptive_only' if error is None else 'error',
                   blocks_later_validation=False if error is None else None, elapsed_seconds=time.monotonic() - started)
    if error is not None:
        summary['error'] = dict(type=type(error).__name__, message=str(error),
                                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    else:
        summary['evaluation_seal_sha256'] = sha(out / 'evaluation_seal.json')
    write_json(out / 'summary.json', summary)
    return 0 if error is None else 2 if isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
