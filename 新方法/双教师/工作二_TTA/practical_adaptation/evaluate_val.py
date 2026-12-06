#!/usr/bin/env python3
"""CPU-only evaluation of twelve sealed validation-development scene predictions."""
import time
_ENTRY = time.monotonic()
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import threading
import traceback
import numpy as np

SCENES = ('scene0011_00', 'scene0015_00', 'scene0019_00', 'scene0025_00',
          'scene0030_00', 'scene0046_00', 'scene0050_00', 'scene0063_00',
          'scene0064_00', 'scene0077_00', 'scene0081_00', 'scene0084_00')
BRANCHES = ('source', 'CE42_half', 'CE42_full', 'CE43_half', 'CE43_full')
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
DATA_ROOT = '/datasets/public/ScanNet200'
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


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def write_json(path, data):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
    os.replace(temp, path)


def inside(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    return path == root or root in path.parents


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


def validate_plan(path, expected, data_root):
    need(expected == PLAN_SHA and sha(path) == PLAN_SHA, 'fixed scene plan SHA mismatch')
    plan = read_json(path)
    need(plan.get('schema_version') == 1 and plan.get('partition') == 'validation_development'
         and plan.get('split') == 'val' and plan.get('source_seed') == 20261106
         and plan.get('num_classes') == CLASSES and plan.get('num_base') == BASE, 'scene plan protocol identity')
    need(Path(data_root).resolve() == Path(DATA_ROOT).resolve()
         and Path(plan.get('data_root', '')).resolve() == Path(DATA_ROOT).resolve(), 'fixed data root mismatch')
    rows = plan.get('scenes')
    need(isinstance(rows, list) and tuple(row.get('scene') for row in rows) == SCENES, 'fixed twelve-scene inventory')
    rooms = [row.get('physical_room') for row in rows]
    need(len(set(rooms)) == len(SCENES) and all(room == scene[:9] for room, scene in zip(rooms, SCENES)),
         'physical room identity')
    need(plan.get('labels_read') is False and plan.get('selection_used_labels') is False
         and plan.get('selection_used_predictions') is False, 'plan must be fixed before labels and predictions')
    return plan


def load_extractor(path, expected):
    need(expected == EXTRACTOR_SHA and sha(path) == EXTRACTOR_SHA, 'fixed extractor SHA mismatch')
    spec = importlib.util.spec_from_file_location('_practical_val_feature_io', path)
    need(spec is not None and spec.loader is not None, 'cannot load fixed feature_io')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raw = np.asarray(module.RAW_CLASS_IDS)
    need(module.NUM_BASE == BASE and raw.shape == (CLASSES,) and raw.dtype.kind in 'iu'
         and len(np.unique(raw)) == CLASSES and np.all((raw >= 0) & (raw < 200))
         and len(module.CLASS_NAMES) == CLASSES and callable(module.mask_raw_labels), 'fixed extractor class mapping')
    return module


def verify_predictions(root, seal_sha, plan_sha, plan):
    """Verify every sealed file and read all 12 predictions before opening any labels."""
    root = Path(root).resolve()
    seal_path = root / 'prediction_seal.json'
    need(not seal_path.is_symlink() and valid_sha(seal_sha) and sha(seal_path) == seal_sha, 'prediction seal SHA mismatch')
    seal = read_json(seal_path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and tuple(seal.get('branches', ())) == BRANCHES and seal.get('inputs', {}).get('scene_plan') == plan_sha,
         'prediction seal identity')
    files, rows = seal.get('files'), seal.get('scene_predictions')
    need(isinstance(files, dict) and files and isinstance(rows, list)
         and tuple(row.get('scene') for row in rows) == tuple(row['scene'] for row in plan['scenes']), 'sealed scene inventory')
    for name, digest in files.items():
        need(valid_sha(digest) and sha(sealed_path(root, name)) == digest, 'sealed file SHA mismatch: ' + name)
    predictions = []
    for row, scene in zip(rows, SCENES):
        n, name = row.get('n_points'), 'predictions_' + scene + '.npz'
        need(type(n) is int and n > 0 and row.get('path') == name and valid_sha(row.get('sha256'))
             and files.get(name) == row['sha256'], 'prediction/scene identity mismatch')
        with np.load(sealed_path(root, name), allow_pickle=False) as data:
            need(set(data.files) == {'scene', 'point_id', 'pred', 'branches'}, 'prediction NPZ fields')
            name_array, ids, pred, branches = (data[k] for k in ('scene', 'point_id', 'pred', 'branches'))
            need(name_array.shape == () and name_array.dtype.kind == 'U' and str(name_array) == scene, 'prediction scene identity')
            need(ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n, dtype=np.int64)),
                 'prediction original point rows')
            need(pred.dtype == np.uint8 and pred.shape == (len(BRANCHES), n) and np.all(pred < CLASSES),
                 'prediction shape/dtype/range')
            need(branches.dtype.kind == 'U' and branches.shape == (len(BRANCHES),) and tuple(branches) == BRANCHES,
                 'prediction branch order')
            predictions.append((ids.copy(), pred.copy()))
    need(sha(seal_path) == seal_sha, 'prediction seal changed while verifying')
    return seal, predictions


def read_target(root, scene, point_id, extractor):
    path = Path(root) / 'val' / scene / 'segment200.npy'
    before = sha(path)
    raw = np.load(path, allow_pickle=False)
    n = len(point_id)
    need(raw.dtype.kind in 'iu' and raw.shape in ((n,), (n, 1)), 'raw label dtype/point count mismatch')
    need(np.all((raw >= -1) & (raw < 200)), 'raw labels outside [-1,199]')
    target = np.asarray(extractor.mask_raw_labels(raw, range(CLASSES)))
    need(target.shape == (n,) and target.dtype.kind == 'i' and np.all((target >= -1) & (target < CLASSES)),
         'mapped label schema')
    after = sha(path)
    need(before == after, 'raw target changed while reading')
    return target, dict(path=str(path), sha256_before=before, sha256_after=after,
                        raw_shape=list(raw.shape), raw_dtype=str(raw.dtype), original_point_count=n)


def confusion(pred, target):
    pred, target = np.asarray(pred), np.asarray(target)
    need(pred.ndim == 1 and pred.shape == target.shape and pred.dtype.kind in 'iu'
         and np.all((pred >= 0) & (pred < CLASSES)), 'prediction schema')
    need(target.dtype.kind == 'i' and np.all((target >= -1) & (target < CLASSES)), 'target schema')
    valid = target >= 0
    ids = target[valid].astype(np.int64) * CLASSES + pred[valid].astype(np.int64)
    return np.bincount(ids, minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)


def summarize(cm):
    cm = np.asarray(cm)
    need(cm.shape == (CLASSES, CLASSES) and cm.dtype.kind in 'iu' and np.all(cm >= 0), 'confusion schema')
    intersection, target, output = np.diag(cm), cm.sum(1), cm.sum(0)
    union = target + output - intersection
    iou = np.zeros(CLASSES, dtype=np.float64)
    np.divide(intersection, union, out=iou, where=union > 0)
    base, novel = float(iou[:BASE].mean()), float(iou[BASE:].mean())
    hm = 2 * base * novel / (base + novel) if base + novel else 0.
    present = target > 0
    def present_mean(start, end):
        selected = present[start:end]
        return float(100 * iou[start:end][selected].mean()) if selected.any() else None
    points, correct = int(target.sum()), int(intersection.sum())
    return dict(base_iou=100 * base, novel_iou=100 * novel, hm=100 * hm,
                mean_iou=float(100 * iou.mean()), accuracy=float(100 * correct / points) if points else None,
                present_target_base_iou=present_mean(0, BASE), present_target_novel_iou=present_mean(BASE, CLASSES),
                present_target_mean_iou=present_mean(0, CLASSES), present_target_classes=np.flatnonzero(present).tolist(),
                zero_union_classes=np.flatnonzero(union == 0).tolist(), intersection=intersection.tolist(),
                target=target.tolist(), union=union.tolist(), iou=(100 * iou).tolist(),
                evaluated_points=points, correct_points=correct)


def transition(pred, source, target):
    pred, source, target = np.asarray(pred), np.asarray(source), np.asarray(target)
    need(pred.shape == source.shape == target.shape and pred.ndim == 1, 'transition axes')
    valid = target >= 0
    old, new, true = source[valid], pred[valid], target[valid]
    changed = old != new
    corrected_mask, damaged_mask = (old != true) & (new == true), (old == true) & (new != true)
    corrected, damaged = int(corrected_mask.sum()), int(damaged_mask.sum())
    return dict(evaluated_points=int(len(true)), changed=int(changed.sum()), corrected=corrected, damaged=damaged,
                net_corrected=corrected - damaged, base_to_novel=int(np.count_nonzero((old < BASE) & (new >= BASE))),
                novel_to_base=int(np.count_nonzero((old >= BASE) & (new < BASE))),
                correct_base_to_novel_damage=int(np.count_nonzero(damaged_mask & (old < BASE) & (new >= BASE))),
                correct_novel_to_base_damage=int(np.count_nonzero(damaged_mask & (old >= BASE) & (new < BASE))),
                novel_to_correct_base=int(np.count_nonzero(corrected_mask & (old >= BASE) & (new < BASE))),
                base_to_correct_novel=int(np.count_nonzero(corrected_mask & (old < BASE) & (new >= BASE))))


def evaluate(plan, predictions, root, extractor):
    scene_cm = np.zeros((len(SCENES), len(BRANCHES), CLASSES, CLASSES), dtype=np.int64)
    scene_records, target_identity, totals = {}, {}, [None] * len(BRANCHES)
    for index, (row, pair) in enumerate(zip(plan['scenes'], predictions)):
        scene, (ids, pred) = row['scene'], pair
        target, target_identity[scene] = read_target(root, scene, ids, extractor)
        metrics = {}
        for branch_index, branch in enumerate(BRANCHES):
            cm = confusion(pred[branch_index], target)
            scene_cm[index, branch_index] = cm
            changes = transition(pred[branch_index], pred[0], target)
            metrics[branch] = dict(metrics=summarize(cm), versus_source=changes)
            if totals[branch_index] is None:
                totals[branch_index] = changes.copy()
            else:
                for key, value in changes.items():
                    totals[branch_index][key] += value
        scene_records[scene] = dict(n_points=len(ids), branches=metrics)
    total_cm = scene_cm.sum(0)
    need(total_cm[0].sum() > 0 and np.array_equal(total_cm.sum((1, 2)), np.repeat(total_cm[0].sum(), len(BRANCHES))),
         'empty or inconsistent evaluation')
    aggregate = {branch: dict(metrics=summarize(total_cm[i]), versus_source=totals[i]) for i, branch in enumerate(BRANCHES)}
    source = aggregate['source']['metrics']
    for branch in BRANCHES[1:]:
        value = aggregate[branch]['metrics']
        aggregate[branch]['delta_vs_source_pp'] = {k: value[k] - source[k] for k in ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy')}
    result = dict(schema_version=1, stage='validation_development_12_scenes', scenes=list(SCENES), branches=list(BRANCHES),
                  aggregate=aggregate, per_scene=scene_records, target_identity=target_identity,
                  class_names=list(extractor.CLASS_NAMES), raw_class_ids=list(map(int, extractor.RAW_CLASS_IDS)),
                  decision='descriptive_only', auto_select_branch=False, formal_eligible=False,
                  labels_used_only_for_evaluation=True, predictions_fully_sealed_before_target_read=True,
                  source_model_seed=20261106, residual_feature_seeds=[42, 43],
                  zero_union_policy='zero_iou_in_all_class_macro', present_class_policy='target_count_positive_auxiliary_only',
                  limitations=['Twelve validation-development scenes, not the full 312-scene validation set.',
                               'Historical validation exposure means this is not blind validation.',
                               'Residual seeds share one source inference seed; not formal dual-source-seed evaluation.',
                               'All fixed branches are reported without automatic selection or GT-based training.'])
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
    for name in ('prediction-dir', 'prediction-seal-sha256', 'scene-plan', 'scene-plan-sha256', 'data-root',
                 'extractor', 'extractor-sha256', 'protocol', 'protocol-sha256', 'worker-sha256', 'out-dir'):
        ap.add_argument('--' + name, required=True)
    return ap


def run(args, out, started):
    need(valid_sha(args.protocol_sha256) and sha(args.protocol) == args.protocol_sha256, 'protocol SHA mismatch')
    need(valid_sha(args.worker_sha256) and sha(__file__) == args.worker_sha256, 'evaluator SHA mismatch')
    plan = validate_plan(args.scene_plan, args.scene_plan_sha256, args.data_root)
    extractor = load_extractor(args.extractor, args.extractor_sha256)
    seal, predictions = verify_predictions(args.prediction_dir, args.prediction_seal_sha256, args.scene_plan_sha256, plan)
    result, scene_cm, total_cm = evaluate(plan, predictions, args.data_root, extractor)
    need(sha(Path(args.prediction_dir) / 'prediction_seal.json') == args.prediction_seal_sha256
         and sha(args.scene_plan) == args.scene_plan_sha256 and sha(args.extractor) == args.extractor_sha256
         and sha(args.protocol) == args.protocol_sha256 and sha(__file__) == args.worker_sha256,
         'sealed evaluation identity changed')
    for name, digest in seal['files'].items():
        need(sha(sealed_path(args.prediction_dir, name)) == digest, 'sealed prediction changed during evaluation: ' + name)
    result.update(prediction_seal_sha256=args.prediction_seal_sha256, scene_plan_sha256=args.scene_plan_sha256,
                  extractor_sha256=args.extractor_sha256, protocol_sha256=args.protocol_sha256,
                  evaluator_sha256=args.worker_sha256, elapsed_seconds=time.monotonic() - started,
                  inner_seconds=INNER, outer_seconds=OUTER, cpu_threads=4, device='cpu')
    write_json(out / 'evaluation.json', result)
    with (out / 'confusion.npz').open('xb') as stream:
        np.savez(stream, scene_confusion=scene_cm, confusion=total_cm,
                 scenes=np.asarray(SCENES), branches=np.asarray(BRANCHES))
    write_json(out / 'evaluation_seal.json', dict(schema_version=1, status='sealed',
               prediction_seal_sha256=args.prediction_seal_sha256, scene_plan_sha256=args.scene_plan_sha256,
               extractor_sha256=args.extractor_sha256, protocol_sha256=args.protocol_sha256,
               evaluator_sha256=args.worker_sha256, files={name: sha(out / name) for name in ('evaluation.json', 'confusion.npz')}))
    return result


def main(argv=None):
    started = _ENTRY if argv is None else time.monotonic()
    args = parser().parse_args(argv)
    out, prediction_dir, root = Path(args.out_dir).resolve(), Path(args.prediction_dir).resolve(), Path(args.data_root).resolve()
    need(not inside(out, prediction_dir) and not inside(out, root), 'output must be outside prediction and data inputs')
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
                   elapsed_seconds=time.monotonic() - started)
    if error is not None:
        summary['error'] = dict(type=type(error).__name__, message=str(error),
                                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    else:
        summary['evaluation_seal_sha256'] = sha(out / 'evaluation_seal.json')
    write_json(out / 'summary.json', summary)
    return 0 if error is None else 2 if isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
