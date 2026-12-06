#!/usr/bin/env python3
"""Evaluate a completed, sealed normalization-entropy run in a separate CPU process."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
import time
import traceback

sys.dont_write_bytecode = True
for _thread_env in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_thread_env] = '4'
import numpy as np

SCENES = ('scene0011_00', 'scene0015_00', 'scene0019_00', 'scene0025_00',
          'scene0030_00', 'scene0046_00', 'scene0050_00', 'scene0063_00',
          'scene0064_00', 'scene0077_00', 'scene0081_00', 'scene0084_00')
BRANCHES = ('source', 'zero_update', 'norm_entropy')
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
PROTOCOL_SHA = 'd56bf476c08799b3f51d7b76fbe1e1fd299b2bb8eeda527750fb8445e58dbc46'
PREDICTION_WORKER_SHA = '6546817548f5f579c40ca82770fdaf52d43edc595412763516c7605033f456fc'
OPERATORS_SHA = '6a8261a193566118764a84a1bfa2c17ba909595051c234157c0e6c7a0cb4f404'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
CACHE_SHA = '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'
OLD_PROTOCOL_SHA = '18fbe01cea5c8f1d0facb524e91279720fa5efb61304c9dfcc577b54d47f70a8'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
REGISTRATION_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
BANK_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
SOURCE_SHA = {
    'pointcept/datasets/scannet.py': '22e0866f25174b5c9fea75fcb62c97911ced16a4369c70d8956f1c5165387934',
    'pointcept/datasets/defaults.py': '8fa1174d41d00960496f7087718557e73f77acb28719ce257a2b581fb51a76f3',
    'pointcept/datasets/transform.py': '96102149811374dd7420c2d588d25aa5f4da9269605d627f1cb3f9bbbfb362f7',
    'pointcept/datasets/utils.py': '5b28af152dd072088162583902ba7594611c6e4ca8fe277728787e76379cae6e',
    'pointcept/models/default.py': '1e3b44e4ffc9404e02cccd5999584ebac2997bd7e8a3574a48488d64fb90128b',
    'pointcept/engines/test.py': '7fd9f152a3e272a04bbc8052bcddeda13bd6655802148ae8028538e7c8a71084',
    'pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py': '868ee0946d7aa382526d858fe89377a567da2761518bfffa9194d0253187f362',
}
DATA_ROOT = '/datasets/public/ScanNet200'
SEED, CLASSES, BASE = 20261106, 57, 12
# Fixed feature_io.py RAW_CLASS_IDS: contiguous segment200 indices, not NYU IDs.
RAW_CLASS_IDS = (23, 8, 18, 16, 10, 3, 14, 6, 4, 1, 2, 0, 48, 35, 118, 172, 7, 12, 13, 41,
                 5, 22, 11, 80, 61, 45, 24, 15, 19, 17, 26, 28, 27, 21, 9, 29, 40, 31,
                 42, 81, 25, 36, 85, 34, 32, 39, 53, 103, 47, 20, 51, 54, 173, 117, 101, 71, 65)
CLASS_NAMES = ('refrigerator', 'desk', 'curtain', 'bookshelf', 'bed', 'table', 'window', 'cabinet',
               'door', 'chair', 'floor', 'wall', 'trash can', 'ceiling', 'doorframe', 'object', 'shelf',
               'sink', 'picture', 'backpack', 'couch', 'box', 'pillow', 'radiator', 'mirror', 'whiteboard',
               'lamp', 'toilet', 'book', 'monitor', 'towel', 'tv', 'clothes', 'coffee table', 'office chair',
               'nightstand', 'bag', 'dresser', 'toilet paper', 'recycling bin', 'kitchen cabinet', 'bathtub',
               'telephone', 'plant', 'stool', 'keyboard', 'shoe', 'jacket', 'shower curtain', 'armchair',
               'microwave', 'computer tower', 'bathroom vanity', 'kitchen counter', 'shower wall',
               'paper towel dispenser', 'file cabinet')
METRICS = ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy')
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'prediction_seal.json', 'timeout.json'}


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def bind(path, digest):
    need(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest) is not None, 'invalid SHA-256')
    need(sha(path) == digest, 'SHA mismatch: ' + str(path))


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, 'duplicate JSON key: ' + key)
        result[key] = value
    return result


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream, object_pairs_hook=_unique_pairs,
                         parse_constant=lambda value: (_ for _ in ()).throw(ValueError('invalid JSON number: ' + value)))


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def sealed_path(root, name):
    need(isinstance(name, str) and name and '\\' not in name and ':' not in name, 'unsafe sealed member')
    parts = PurePosixPath(name)
    need(not parts.is_absolute() and '..' not in parts.parts and str(parts) == name, 'unsafe sealed member')
    path = Path(root)
    for part in parts.parts:
        path = path / part
        need(not path.is_symlink(), 'sealed member is a symlink: ' + name)
    need(path.is_file(), 'missing sealed member: ' + name)
    return path


def validate_plan(path):
    bind(path, PLAN_SHA)
    plan = read_json(path)
    need(plan.get('schema_version') == 1 and plan.get('partition') == 'validation_development'
         and plan.get('split') == 'val' and plan.get('source_seed') == SEED
         and plan.get('num_classes') == CLASSES and plan.get('num_base') == BASE
         and plan.get('bank_manifest_sha256') == BANK_SHA and plan.get('excluded_support_room_count') == 191,
         'plan identity mismatch')
    need(plan.get('labels_read') is False and plan.get('selection_used_labels') is False
         and plan.get('selection_used_predictions') is False, 'plan was not fixed without labels')
    need(Path(plan.get('data_root', '')).resolve() == Path(DATA_ROOT).resolve(), 'fixed data root mismatch')
    rows = plan.get('scenes')
    need(isinstance(rows, list) and all(isinstance(row, dict) for row in rows)
         and tuple(row.get('scene') for row in rows) == SCENES, 'fixed twelve-scene inventory')
    rooms = [row.get('physical_room') for row in rows]
    need(len(set(rooms)) == 12 and rooms == [scene[:9] for scene in SCENES]
         and not set(rooms) & set(plan.get('excluded_locked_rooms', [])), 'plan room inventory mismatch')
    return plan


def verify_summary(root, seal_sha):
    path = sealed_path(root, 'summary.json')
    digest = sha(path)
    summary = read_json(path)
    bind(path, digest)
    need(summary.get('status') == 'completed' and summary.get('completed') is True
         and summary.get('engineering_passed') is True and summary.get('mode') == 'full'
         and type(summary.get('scene_count')) is int and summary['scene_count'] == 12
         and type(summary.get('fit_count')) is int and summary['fit_count'] == 12
         and type(summary.get('zero_lr_step_count')) is int and summary['zero_lr_step_count'] == 12
         and summary.get('query_labels_read') is False and summary.get('evaluation_performed') is False
         and summary.get('prediction_seal_sha256') == seal_sha, 'prediction summary gate failed')
    return summary, digest


def verify_sealed_files(root, seal, seal_sha):
    bind(sealed_path(root, 'prediction_seal.json'), seal_sha)
    for name, digest in seal['files'].items():
        bind(sealed_path(root, name), digest)
    bind(sealed_path(root, 'prediction_seal.json'), seal_sha)


def check_scene_evidence(root, scene, record, prediction):
    checks = read_json(sealed_path(root, record['paths']['checks']))
    need(checks.get('source_definition') == 'independent frozen extractor'
         and checks.get('historical_cache_role') == 'historical comparison only, not a same-run exact-parity gate'
         and checks.get('query_labels_read') is False
         and all(checks.get(key) is True for key in ('raw_axis_identity', 'inverse_none', 'constant_ignore_only',
                                                     'zero_lr_parameters_unchanged', 'model_restored', 'rng_restored',
                                                     'backend_unchanged', 'fragment_input_unchanged'))
         and checks.get('model_sha256_before') == checks.get('model_sha256_after') == MODEL_SHA,
         'independent source evidence mismatch: ' + scene)
    for key in ('grad_source_vs_reference', 'zero_update_vs_reference'):
        parity = checks.get(key, {})
        diff = parity.get('max_abs_diff')
        need(type(parity.get('argmax_different')) is int and parity['argmax_different'] == 0
             and type(diff) in (int, float) and math.isfinite(diff) and 0 <= diff <= 1e-5,
             'source parity evidence mismatch: ' + scene)
    need(np.array_equal(prediction[0], prediction[1]), 'source/zero prediction parity mismatch: ' + scene)


def verify_predictions(root, seal_sha, plan):
    root = Path(root)
    seal_path = sealed_path(root, 'prediction_seal.json')
    bind(seal_path, seal_sha)
    seal = read_json(seal_path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('mode') == 'full'
         and tuple(seal.get('branches', ())) == BRANCHES and seal.get('query_labels_read') is False
         and seal.get('evaluation_performed') is False and seal.get('formal_eligible') is False,
         'prediction seal identity mismatch')
    expected_inputs = dict(scene_plan=PLAN_SHA, extractor=EXTRACTOR_SHA, config=CONFIG_SHA, checkpoint=CHECKPOINT_SHA,
                           operators=OPERATORS_SHA, protocol=PROTOCOL_SHA, worker=PREDICTION_WORKER_SHA)
    need(seal.get('inputs') == expected_inputs and seal.get('cache_seal_sha256') == CACHE_SHA,
         'prediction seal input identity mismatch')
    rows, files = seal.get('scene_predictions'), seal.get('files')
    need(isinstance(rows, list) and all(isinstance(row, dict) for row in rows)
         and tuple(row.get('scene') for row in rows) == SCENES, 'sealed scene inventory mismatch')
    expected_files = {'runtime.json', 'input_identity.json', 'cost.json'}
    for scene in SCENES:
        expected_files.update({prefix + scene + suffix for prefix, suffix in
                               (('predictions_', '.npz'), ('sample_', '.npz'),
                                ('adaptation_state_', '.npz'), ('checks_', '.json'))})
    need(isinstance(files, dict) and set(files) == expected_files, 'sealed file inventory mismatch')
    observed = {item.name for item in root.iterdir() if item.name not in MUTABLE}
    need(observed == expected_files, 'unsealed or missing output member')
    verify_sealed_files(root, seal, seal_sha)
    identity = read_json(sealed_path(root, 'input_identity.json'))
    need(identity.get('inputs') == expected_inputs and identity.get('cache_seal_sha256') == CACHE_SHA
         and identity.get('source_sha256') == SOURCE_SHA and identity.get('registration_sha256') == REGISTRATION_SHA
         and identity.get('model_state_sha256') == MODEL_SHA and identity.get('source_seed') == SEED
         and identity.get('query_labels_read') is False and identity.get('historical_cache_protocol_sha256') == OLD_PROTOCOL_SHA,
         'sealed input_identity mismatch')
    runtime = read_json(sealed_path(root, 'runtime.json'))
    need(runtime.get('source_seed') == SEED and runtime.get('model_state_sha256') == MODEL_SHA
         and runtime.get('query_labels_read') is False and runtime.get('amp') is False,
         'sealed runtime identity mismatch')
    predictions = []
    for row, scene in zip(rows, SCENES):
        n = row.get('points')
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     adaptation_state='adaptation_state_' + scene + '.npz', checks='checks_' + scene + '.json')
        digests = row.get('sha256')
        need(type(n) is int and n > 0 and row.get('paths') == paths and isinstance(digests, dict)
             and set(digests) == set(paths) and all(digests[key] == files[name] for key, name in paths.items()),
             'scene member binding mismatch: ' + scene)
        with np.load(sealed_path(root, paths['prediction']), allow_pickle=False) as data:
            need(len(data.files) == 4 and set(data.files) == {'scene', 'point_id', 'pred', 'branches'},
                 'prediction fields or duplicate members: ' + scene)
            name, ids, pred, branches = (data[key] for key in ('scene', 'point_id', 'pred', 'branches'))
            need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene, 'prediction scene mismatch')
            need(ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n, dtype=np.int64)),
                 'prediction point_id mismatch: ' + scene)
            need(pred.dtype == np.uint8 and pred.shape == (3, n) and np.all(pred < CLASSES),
                 'prediction shape/dtype/range mismatch: ' + scene)
            need(branches.dtype.kind == 'U' and branches.shape == (3,) and tuple(branches) == BRANCHES,
                 'prediction branch mismatch: ' + scene)
            pred, ids = pred.copy(), ids.copy()
        check_scene_evidence(root, scene, row, pred)
        predictions.append((ids, pred))
    need(tuple(row['scene'] for row in plan['scenes']) == SCENES, 'plan/prediction inventory mismatch')
    return seal, predictions


def read_target(root, scene, point_id):
    path = Path(root) / 'val' / scene / 'segment200.npy'
    before = sha(path)
    raw = np.load(path, allow_pickle=False)
    n = len(point_id)
    need(raw.dtype.kind in 'iu' and raw.shape in ((n,), (n, 1)), 'target dtype/shape mismatch: ' + scene)
    need(np.all((raw >= -1) & (raw < 200)), 'target values outside [-1,199]: ' + scene)
    raw_shape = list(raw.shape)
    raw = raw.reshape(-1)
    lookup = np.full(200, -1, dtype=np.int32)
    lookup[np.asarray(RAW_CLASS_IDS)] = np.arange(CLASSES, dtype=np.int32)
    target = np.full(n, -1, dtype=np.int32)
    valid = raw >= 0
    target[valid] = lookup[raw[valid]]
    after = sha(path)
    need(before == after, 'target changed while reading: ' + scene)
    return target, dict(path=str(path), sha256_before=before, sha256_after=after,
                        raw_shape=raw_shape, raw_dtype=str(raw.dtype), original_point_count=n)


def confusion(pred, target):
    valid = target >= 0
    indices = target[valid].astype(np.int64) * CLASSES + pred[valid].astype(np.int64)
    return np.bincount(indices, minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)


def summarize(cm):
    intersection, target, output = np.diag(cm), cm.sum(1), cm.sum(0)
    union = target + output - intersection
    iou = np.zeros(CLASSES, dtype=np.float64)
    np.divide(intersection, union, out=iou, where=union > 0)
    base, novel = float(iou[:BASE].mean()), float(iou[BASE:].mean())
    present = target > 0
    def present_mean(start, end):
        selected = present[start:end]
        return float(100 * iou[start:end][selected].mean()) if selected.any() else None
    points, correct = int(target.sum()), int(intersection.sum())
    return dict(base_iou=100 * base, novel_iou=100 * novel,
                hm=100 * (2 * base * novel / (base + novel) if base + novel else 0),
                mean_iou=float(100 * iou.mean()), accuracy=float(100 * correct / points) if points else None,
                present_target_base_iou=present_mean(0, BASE), present_target_novel_iou=present_mean(BASE, CLASSES),
                present_target_mean_iou=present_mean(0, CLASSES), present_target_classes=np.flatnonzero(present).tolist(),
                zero_union_classes=np.flatnonzero(union == 0).tolist(), intersection=intersection.tolist(),
                target=target.tolist(), union=union.tolist(), iou=(100 * iou).tolist(),
                evaluated_points=points, correct_points=correct)


def coverage(cm, total_points):
    target = cm.sum(1)
    present = np.flatnonzero(target > 0).tolist()
    count = int(target.sum())
    base_count = sum(index < BASE for index in present)
    return dict(total_points=total_points, evaluated_points=count, ignored_points=total_points - count,
                base_present_count=base_count, novel_present_count=len(present) - base_count,
                base_coverage=base_count / BASE, novel_coverage=(len(present) - base_count) / (CLASSES - BASE),
                present_class_indices=present)


def transition(pred, reference, target):
    valid = target >= 0
    old, new, true = reference[valid], pred[valid], target[valid]
    changed = old != new
    corrected = (old != true) & (new == true)
    damaged = (old == true) & (new != true)
    return dict(total_points=int(target.size), evaluated_points=int(valid.sum()),
                changed_all_points=int(np.count_nonzero(reference != pred)), changed=int(changed.sum()),
                corrected=int(corrected.sum()), damaged=int(damaged.sum()),
                net_corrected=int(corrected.sum()) - int(damaged.sum()),
                base_to_novel=int(np.count_nonzero((old < BASE) & (new >= BASE))),
                novel_to_base=int(np.count_nonzero((old >= BASE) & (new < BASE))),
                correct_base_to_novel_damage=int(np.count_nonzero(damaged & (old < BASE) & (new >= BASE))),
                correct_novel_to_base_damage=int(np.count_nonzero(damaged & (old >= BASE) & (new < BASE))),
                novel_to_correct_base=int(np.count_nonzero(corrected & (old >= BASE) & (new < BASE))),
                base_to_correct_novel=int(np.count_nonzero(corrected & (old < BASE) & (new >= BASE))))


def comparisons(index):
    return {'vs_source': 0, **({'vs_zero_update': 1} if index == 2 else {})}


def compare(metrics, reference, changes, ref_index):
    return dict(reference_branch=BRANCHES[ref_index],
                delta_pp={key: None if metrics[key] is None or reference[key] is None
                          else metrics[key] - reference[key] for key in METRICS}, transition=changes)


def evaluate(plan, predictions, mark_target):
    scene_cm = np.zeros((12, 3, CLASSES, CLASSES), dtype=np.int64)
    records, identities = {}, {}
    totals = [{key: None for key in comparisons(index)} for index in range(3)]
    for scene_index, (row, (ids, pred)) in enumerate(zip(plan['scenes'], predictions)):
        tick = time.monotonic()
        scene = row['scene']
        mark_target()
        target, identities[scene] = read_target(plan['data_root'], scene, ids)
        cms = [confusion(pred[index], target) for index in range(3)]
        scene_cm[scene_index] = cms
        metrics = [summarize(cm) for cm in cms]
        arms = {}
        for index, branch in enumerate(BRANCHES):
            result = {}
            for key, ref_index in comparisons(index).items():
                changes = transition(pred[index], pred[ref_index], target)
                result[key] = compare(metrics[index], metrics[ref_index], changes, ref_index)
                if totals[index][key] is None:
                    totals[index][key] = changes.copy()
                else:
                    for name, value in changes.items():
                        totals[index][key][name] += value
            arms[branch] = dict(metrics=metrics[index], comparisons=result)
        records[scene] = dict(n_points=len(ids), target_present=coverage(cms[0], len(ids)), branches=arms,
                              elapsed_seconds=time.monotonic() - tick)
    total_cm = scene_cm.sum(axis=0)
    need(total_cm[0].sum() > 0 and all(int(cm.sum()) == int(total_cm[0].sum()) for cm in total_cm),
         'empty or inconsistent evaluation')
    metrics = [summarize(cm) for cm in total_cm]
    aggregate = {}
    for index, branch in enumerate(BRANCHES):
        aggregate[branch] = dict(metrics=metrics[index], comparisons={
            key: compare(metrics[index], metrics[ref_index], totals[index][key], ref_index)
            for key, ref_index in comparisons(index).items()})
    result = dict(schema_version=1, stage='norm_entropy_dev12', scenes=list(SCENES), branches=list(BRANCHES),
                  aggregate=aggregate, per_scene=records, target_identity=identities,
                  target_present=coverage(total_cm[0], sum(len(ids) for ids, _ in predictions)),
                  class_names=list(CLASS_NAMES), raw_class_ids=list(RAW_CLASS_IDS),
                  raw_class_id_semantics='segment200 contiguous index, not NYU ID',
                  zero_union_policy='zero_iou_in_all_class_macro',
                  present_class_policy='target_count_positive_auxiliary_only',
                  predictions_fully_sealed_before_target_read=True, labels_used_only_for_evaluation=True,
                  source_definition='same-run independent frozen extractor', historical_validation_exposure=True,
                  formal_eligible=False, auto_select_branch=False, decision='descriptive_only',
                  prediction_fit_count=12, evaluation_fit_count=0, source_seed=SEED, device='cpu')
    return result, scene_cm, total_cm


def overlap(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or a in b.parents or b in a.parents


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=('full',), required=True)
    for key in ('prediction-dir', 'prediction-seal-sha256', 'scene-plan', 'protocol',
                'prediction-worker', 'operators', 'out-dir'):
        ap.add_argument('--' + key, required=True)
    return ap


def main(argv=None):
    started = time.monotonic()
    args = parser().parse_args(argv)
    out = Path(args.out_dir).resolve()
    need(not out.exists(), 'fresh output directory required')
    for path in (args.prediction_dir, args.scene_plan, args.protocol, args.prediction_worker,
                 args.operators, __file__, DATA_ROOT):
        need(not overlap(out, path), 'output overlaps an input: ' + str(path))
    out.mkdir(parents=True, exist_ok=False)
    labels_read = [False]
    error = None
    try:
        evaluator_sha = sha(__file__)
        bind(args.scene_plan, PLAN_SHA)
        bind(args.protocol, PROTOCOL_SHA)
        bind(args.prediction_worker, PREDICTION_WORKER_SHA)
        bind(args.operators, OPERATORS_SHA)
        plan = validate_plan(args.scene_plan)
        summary, summary_sha = verify_summary(args.prediction_dir, args.prediction_seal_sha256)
        seal, predictions = verify_predictions(args.prediction_dir, args.prediction_seal_sha256, plan)
        # All prediction arrays are resident before this second complete seal verification.
        verify_sealed_files(args.prediction_dir, seal, args.prediction_seal_sha256)
        bind(sealed_path(args.prediction_dir, 'summary.json'), summary_sha)
        for path, digest in ((args.scene_plan, PLAN_SHA), (args.protocol, PROTOCOL_SHA),
                             (args.prediction_worker, PREDICTION_WORKER_SHA), (args.operators, OPERATORS_SHA),
                             (__file__, evaluator_sha)):
            bind(path, digest)
        def mark_target():
            labels_read[0] = True
        result, scene_cm, total_cm = evaluate(plan, predictions, mark_target)
        verify_sealed_files(args.prediction_dir, seal, args.prediction_seal_sha256)
        bind(sealed_path(args.prediction_dir, 'summary.json'), summary_sha)
        for path, digest in ((args.scene_plan, PLAN_SHA), (args.protocol, PROTOCOL_SHA),
                             (args.prediction_worker, PREDICTION_WORKER_SHA), (args.operators, OPERATORS_SHA),
                             (__file__, evaluator_sha)):
            bind(path, digest)
        for identity in result['target_identity'].values():
            bind(identity['path'], identity['sha256_after'])
        result.update(prediction_seal_sha256=args.prediction_seal_sha256, prediction_summary_sha256=summary_sha,
                      prediction_inputs=seal['inputs'], scene_plan_sha256=PLAN_SHA, protocol_sha256=PROTOCOL_SHA,
                      prediction_worker_sha256=PREDICTION_WORKER_SHA, operators_sha256=OPERATORS_SHA,
                      evaluator_sha256=evaluator_sha, prediction_elapsed_seconds=summary.get('elapsed_seconds'),
                      elapsed_seconds=time.monotonic() - started)
        write_json(out / 'evaluation.json', result)
        with (out / 'confusion.npz').open('xb') as stream:
            np.savez(stream, scene_confusion=scene_cm, confusion=total_cm,
                     scenes=np.asarray(SCENES), branches=np.asarray(BRANCHES))
            stream.flush()
            os.fsync(stream.fileno())
        write_json(out / 'evaluation_seal.json', dict(schema_version=1, status='sealed', stage='norm_entropy_dev12',
                   prediction_seal_sha256=args.prediction_seal_sha256, prediction_summary_sha256=summary_sha,
                   prediction_inputs=seal['inputs'], evaluator_sha256=evaluator_sha,
                   files={name: sha(out / name) for name in ('evaluation.json', 'confusion.npz')}))
    except Exception as problem:
        error = problem
    result_summary = dict(status='completed' if error is None else 'failed', completed=error is None,
                          query_labels_read=labels_read[0], evaluation_performed=error is None,
                          formal_eligible=False, elapsed_seconds=time.monotonic() - started,
                          prediction_seal_sha256=args.prediction_seal_sha256)
    if error is None:
        result_summary.update(scene_count=12, evaluation_seal_sha256=sha(out / 'evaluation_seal.json'))
    else:
        result_summary['error'] = dict(type=type(error).__name__, message=str(error),
                                       traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    write_json(out / 'summary.json', result_summary)
    return 0 if error is None else 1


if __name__ == '__main__':
    raise SystemExit(main())
