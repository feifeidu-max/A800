#!/usr/bin/env python3
"""Evaluate sealed SAR reliability/SAM branches on CPU after prediction sealing."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback

sys.dont_write_bytecode = True
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '4'
import numpy as np

SCENES = ('scene0011_00', 'scene0015_00', 'scene0019_00', 'scene0025_00',
          'scene0030_00', 'scene0046_00', 'scene0050_00', 'scene0063_00',
          'scene0064_00', 'scene0077_00', 'scene0081_00', 'scene0084_00')
BRANCHES = ('source', 'zero_update', 'adam_half', 'sgd_entropy', 'reliable_entropy', 'sam_entropy', 'sar')
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
PROTOCOL_SHA = '59ff34f7c2d819ab672ceb1518025a0c3223a759f896c89a047e5fdb5b66d98d'
REFERENCE_WORKER_SHA = '6546817548f5f579c40ca82770fdaf52d43edc595412763516c7605033f456fc'
REFERENCE_SHA = '9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db'
DATA_ROOT = '/datasets/public/ScanNet200'
CLASSES = 57
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'prediction_seal.json', 'timeout.json'}


def need(value, message):
    if not bool(value):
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


def load_reference(path):
    bind(path, REFERENCE_SHA)
    spec = importlib.util.spec_from_file_location('_sar_adaptation_reference', str(path))
    need(spec is not None and spec.loader is not None, 'cannot load reference evaluator')
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    bind(path, REFERENCE_SHA)
    need(ref.SCENES == SCENES and ref.PLAN_SHA == PLAN_SHA and ref.CLASSES == CLASSES
         and ref.PREDICTION_WORKER_SHA == REFERENCE_WORKER_SHA, 'reference evaluator identity mismatch')
    return ref


def expected_inputs(ref, worker_sha, operators_sha):
    return dict(reference_worker=REFERENCE_WORKER_SHA, operators=operators_sha, protocol=PROTOCOL_SHA,
                scene_plan=PLAN_SHA, source_cache=ref.CACHE_SHA, extractor=ref.EXTRACTOR_SHA,
                config=ref.CONFIG_SHA, checkpoint=ref.CHECKPOINT_SHA, worker=worker_sha)


def verify_summary(ref, root, seal_sha):
    path = ref.sealed_path(root, 'summary.json')
    digest = sha(path)
    value = ref.read_json(path)
    bind(path, digest)
    need(value.get('status') == 'completed' and value.get('completed') is True
         and value.get('engineering_passed') is True and value.get('mode') == 'full'
         and type(value.get('scene_count')) is int and value['scene_count'] == 12
         and type(value.get('requested_nonzero_steps')) is int and value['requested_nonzero_steps'] == 60
         and type(value.get('fit_count')) is int and 0 <= value['fit_count'] <= 60
         and type(value.get('zero_lr_step_count')) is int and value['zero_lr_step_count'] == 12
         and value.get('query_labels_read') is False and value.get('evaluation_performed') is False
         and value.get('prediction_seal_sha256') == seal_sha, 'prediction summary gate failed')
    return value, digest


def verify_files(ref, root, seal, seal_sha):
    bind(ref.sealed_path(root, 'prediction_seal.json'), seal_sha)
    for name, digest in seal['files'].items():
        bind(ref.sealed_path(root, name), digest)
    bind(ref.sealed_path(root, 'prediction_seal.json'), seal_sha)


def check_scene_evidence(ref, scene, checks, predictions, mask_info):
    need(checks.get('query_labels_read') is False and checks.get('source_definition') == 'independent frozen extractor'
         and all(checks.get(key) is True for key in ('raw_axis_identity', 'inverse_none', 'constant_ignore_only',
             'fragment_input_unchanged', 'model_restored', 'rng_restored', 'backend_unchanged'))
         and checks.get('model_sha256_before') == checks.get('model_sha256_after') == ref.MODEL_SHA,
         'scene source/restoration evidence mismatch: ' + scene)
    for key in ('stat_source_vs_reference', 'zero_update_vs_reference'):
        parity = checks.get(key, {})
        diff = parity.get('max_abs_diff')
        need(type(parity.get('argmax_different')) is int and parity['argmax_different'] == 0
             and type(diff) in (int, float) and math.isfinite(diff) and 0 <= diff <= 1e-5,
             'source parity evidence mismatch: ' + scene)
    threshold = checks.get('threshold')
    need(type(threshold) in (int, float) and math.isfinite(threshold)
         and abs(threshold - .4 * math.log(CLASSES)) <= 1e-12, 'reliability threshold mismatch: ' + scene)
    masses, visits = checks.get('selected_mass'), checks.get('selected_visits')
    need(isinstance(masses, dict) and isinstance(visits, dict), 'missing reliability statistics: ' + scene)
    d1, d2 = masses.get('D1'), masses.get('D2')
    def valid_mass(value):
        return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1 + 1e-12
    need(valid_mass(d1) and type(visits.get('first')) is int and visits['first'] == mask_info['first']
         and ((d1 == 0) == (mask_info['first'] == 0)), 'first mask/mass mismatch: ' + scene)
    if mask_info['available']:
        need(valid_mass(d2) and d2 <= d1 + 1e-12 and type(visits.get('second')) is int
             and visits['second'] == mask_info['second'] and ((d2 == 0) == (mask_info['second'] == 0)),
             'second mask/mass mismatch: ' + scene)
    else:
        need(d2 is None and visits.get('second') is None, 'unavailable second mask must not report mass: ' + scene)
    arms = checks.get('branch_checks', {})
    need(isinstance(arms, dict) and set(arms) == set(BRANCHES[1:]), 'branch checks inventory mismatch: ' + scene)
    skipped, actual_steps = [], 0
    for index, (name, lr) in enumerate((('zero_update', 0.), ('adam_half', .0005), ('sgd_entropy', .001),
                                       ('reliable_entropy', .001), ('sam_entropy', .001), ('sar', .001)), 1):
        arm = arms[name]
        need(isinstance(arm, dict), 'invalid branch checks: ' + scene)
        step, skip, grad, update = (arm.get(key) for key in ('optimizer_steps', 'skipped', 'grad_norm', 'norm_update_l2'))
        need(arm.get('lr') == lr and type(step) is int and step in (0, 1) and type(skip) is bool
             and type(grad) in (int, float) and math.isfinite(grad) and grad >= 0
             and type(update) in (int, float) and math.isfinite(update) and update >= 0,
             'invalid branch optimization evidence: ' + scene)
        for field in ('first_grad_norm', 'second_grad_norm', 'first_loss', 'second_loss'):
            value = arm.get(field)
            need(value is None or (type(value) in (int, float) and math.isfinite(value)
                 and (not field.endswith('_grad_norm') or value >= 0)), 'nonfinite branch diagnostic: ' + scene)
        if name == 'zero_update':
            need(not skip and step == 1 and update == 0 and arm.get('skip_stage') is None
                 and arm.get('skip_reason') is None, 'zero update evidence mismatch: ' + scene)
        elif skip:
            stage, reason = arm.get('skip_stage'), arm.get('skip_reason')
            need(step == 0 and update == 0 and np.array_equal(predictions[index], predictions[0]),
                 'skipped branch must preserve source: ' + scene)
            if stage == 'first_selection':
                valid_skip = name in ('reliable_entropy', 'sar') and reason == 'empty_reliable_mass' and d1 == 0
            elif stage == 'second_selection':
                valid_skip = name == 'sar' and reason == 'empty_reliable_mass' and mask_info['available'] and d2 == 0
            elif stage == 'first_gradient':
                valid_skip = reason == 'zero_gradient' and arm.get('first_grad_norm') == 0
            elif stage == 'second_gradient':
                valid_skip = name in ('sam_entropy', 'sar') and reason == 'zero_gradient' and arm.get('second_grad_norm') == 0
            else:
                valid_skip = False
            need(valid_skip, 'invalid skip reason or evidence: ' + scene)
            skipped.append(dict(scene=scene, branch=name, stage=stage, reason=reason))
        else:
            need(step == 1 and arm.get('skip_stage') is None and arm.get('skip_reason') is None,
                 'non-skipped branch step mismatch: ' + scene)
            actual_steps += 1
        for field in ('first_replay', 'second_replay'):
            replay = arm.get(field)
            if replay is not None:
                need(isinstance(replay, dict), 'invalid replay evidence: ' + scene)
                diff = replay.get('max_prob_diff')
                need(type(diff) in (int, float) and math.isfinite(diff) and 0 <= diff <= 1e-5,
                     'stat/gradient replay probability mismatch: ' + scene)
                for key in ('argmax_different', 'mask_flips'):
                    need(type(replay.get(key)) is int and replay[key] >= 0, 'invalid replay counter: ' + scene)
                entropy_diff = replay.get('max_entropy_diff')
                need(type(entropy_diff) in (int, float) and math.isfinite(entropy_diff) and entropy_diff >= 0,
                     'invalid replay entropy difference: ' + scene)
        if name in ('reliable_entropy', 'sar') and arm.get('first_grad_norm') is not None:
            need(arm.get('first_replay') is not None, 'missing first reliable replay: ' + scene)
        if name == 'sar' and arm.get('second_grad_norm') is not None:
            need(arm.get('second_replay') is not None, 'missing second reliable replay: ' + scene)
    return actual_steps, skipped


def read_masks(ref, root, name, scene):
    with np.load(ref.sealed_path(root, name), allow_pickle=False) as data:
        need(len(data.files) == 5 and set(data.files) == {'scene', 'fragment_offsets', 'm1', 'm2', 'm2_available'},
             'reliability mask fields mismatch: ' + scene)
        name_array, offsets, first, second, available = (data[key] for key in
                                                         ('scene', 'fragment_offsets', 'm1', 'm2', 'm2_available'))
        need(name_array.shape == () and name_array.dtype.kind == 'U' and str(name_array) == scene
             and offsets.dtype == np.int64 and offsets.ndim == 1 and len(offsets) >= 2 and offsets[0] == 0
             and np.all(np.diff(offsets) > 0), 'reliability mask offsets mismatch: ' + scene)
        need(first.dtype == np.bool_ and first.shape == (int(offsets[-1]),)
             and second.dtype == np.bool_ and second.shape == first.shape
             and available.dtype == np.bool_ and available.shape == (), 'reliability mask schema mismatch: ' + scene)
        need(not np.any(second & ~first) and (bool(available) or not np.any(second)),
             'second mask subset/availability mismatch: ' + scene)
        return dict(first=int(first.sum()), second=int(second.sum()), available=bool(available))


def verify_predictions(ref, root, seal_sha, plan, worker_sha, operators_sha):
    path = ref.sealed_path(root, 'prediction_seal.json')
    bind(path, seal_sha)
    seal = ref.read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('mode') == 'full'
         and tuple(seal.get('branches', ())) == BRANCHES and seal.get('query_labels_read') is False
         and seal.get('evaluation_performed') is False and seal.get('formal_eligible') is False,
         'prediction seal metadata mismatch')
    inputs = expected_inputs(ref, worker_sha, operators_sha)
    need(seal.get('inputs') == inputs, 'prediction input identity mismatch')
    rows, files = seal.get('scene_predictions'), seal.get('files')
    need(isinstance(rows, list) and all(isinstance(row, dict) for row in rows)
         and tuple(row.get('scene') for row in rows) == SCENES and isinstance(files, dict),
         'prediction scene inventory mismatch')
    expected = {'runtime.json', 'input_identity.json', 'cost.json'}
    for scene in SCENES:
        expected.update(prefix + scene + suffix for prefix, suffix in
                        (('predictions_', '.npz'), ('probabilities_', '.npz'), ('sample_', '.npz'),
                         ('adaptation_state_', '.npz'), ('reliability_masks_', '.npz'), ('checks_', '.json')))
    need(set(files) == expected, 'prediction sealed file inventory mismatch')
    observed = {item.name for item in Path(root).iterdir() if item.name not in MUTABLE}
    need(observed == expected, 'unsealed or missing output member')
    verify_files(ref, root, seal, seal_sha)
    identity = ref.read_json(ref.sealed_path(root, 'input_identity.json'))
    need(identity.get('inputs') == inputs and identity.get('source_seed') == ref.SEED
         and identity.get('query_labels_read') is False and identity.get('source_sha256') == ref.SOURCE_SHA
         and identity.get('registration_sha256') == ref.REGISTRATION_SHA
         and identity.get('model_state_sha256') == ref.MODEL_SHA, 'sealed input_identity mismatch')
    predictions, diagnostics, skipped, actual_steps = [], {}, [], 0
    for row, scene in zip(rows, SCENES):
        n = row.get('points')
        paths = {kind: stem + '_' + scene + suffix for kind, stem, suffix in
                 (('prediction', 'predictions', '.npz'), ('probability', 'probabilities', '.npz'),
                  ('sample', 'sample', '.npz'), ('adaptation_state', 'adaptation_state', '.npz'),
                  ('masks', 'reliability_masks', '.npz'), ('checks', 'checks', '.json'))}
        digests = row.get('sha256')
        need(type(n) is int and n > 0 and row.get('paths') == paths and isinstance(digests, dict)
             and set(digests) == set(paths) and all(digests[key] == files.get(name) for key, name in paths.items()),
             'scene member binding mismatch: ' + scene)
        with np.load(ref.sealed_path(root, paths['prediction']), allow_pickle=False) as data:
            need(len(data.files) == 4 and set(data.files) == {'scene', 'point_id', 'pred', 'branches'},
                 'prediction fields or duplicate members: ' + scene)
            name, ids, pred, branches = (data[key] for key in ('scene', 'point_id', 'pred', 'branches'))
            need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene
                 and ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n, dtype=np.int64)),
                 'prediction scene/point_id mismatch: ' + scene)
            need(pred.dtype == np.uint8 and pred.shape == (len(BRANCHES), n) and np.all(pred < CLASSES)
                 and branches.dtype.kind == 'U' and branches.shape == (len(BRANCHES),) and tuple(branches) == BRANCHES,
                 'prediction schema mismatch: ' + scene)
            need(np.array_equal(pred[0], pred[1]), 'source/zero point parity mismatch: ' + scene)
            ids, pred = ids.copy(), pred.copy()
        with np.load(ref.sealed_path(root, paths['probability']), allow_pickle=False) as data:
            need(len(data.files) == 4 and set(data.files) == {'scene', 'point_id', 'prob', 'branches'},
                 'probability fields or duplicate members: ' + scene)
            name, point_id, prob, branches = (data[key] for key in ('scene', 'point_id', 'prob', 'branches'))
            need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene
                 and point_id.dtype == np.int64 and np.array_equal(point_id, ids)
                 and branches.dtype.kind == 'U' and branches.shape == (len(BRANCHES),) and tuple(branches) == BRANCHES,
                 'probability scene/point_id/branches mismatch: ' + scene)
            need(prob.dtype == np.float32 and prob.shape == (len(BRANCHES), n, CLASSES)
                 and np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1))
                 and np.allclose(prob.sum(axis=2, dtype=np.float64), 1., atol=1e-5, rtol=0)
                 and np.array_equal(prob.argmax(axis=2), pred), 'probability/prediction mismatch: ' + scene)
            need(float(np.max(np.abs(prob[0] - prob[1]))) <= 1e-5,
                 'source/zero probability parity mismatch: ' + scene)
            checks = ref.read_json(ref.sealed_path(root, paths['checks']))
            mask_info = read_masks(ref, root, paths['masks'], scene)
            steps, scene_skips = check_scene_evidence(ref, scene, checks, pred, mask_info)
            for item in scene_skips:
                index = BRANCHES.index(item['branch'])
                need(np.array_equal(prob[index], prob[0]), 'skipped branch probability differs from source: ' + scene)
            actual_steps += steps
            skipped.extend(scene_skips)
        del prob
        diagnostics[scene] = checks
        predictions.append((ids, pred))
    need(tuple(row['scene'] for row in plan['scenes']) == SCENES, 'plan/prediction scene mismatch')
    return seal, predictions, diagnostics, actual_steps, skipped


def compare_indices(index):
    if index == 6:
        return {'vs_source': 0, 'vs_zero_update': 1, 'vs_adam_half': 2, 'vs_sgd_entropy': 3,
                'vs_reliable_entropy': 4, 'vs_sam_entropy': 5}
    return {'vs_source': 0}


def evaluate(ref, plan, predictions, mark_target):
    scene_cm = np.zeros((len(SCENES), len(BRANCHES), CLASSES, CLASSES), dtype=np.int64)
    scene_records, identities = {}, {}
    totals = [{key: None for key in compare_indices(index)} for index in range(len(BRANCHES))]
    for scene_index, (row, (ids, pred)) in enumerate(zip(plan['scenes'], predictions)):
        tick = time.monotonic()
        scene = row['scene']
        mark_target()
        target, identities[scene] = ref.read_target(plan['data_root'], scene, ids)
        cms = [ref.confusion(pred[index], target) for index in range(len(BRANCHES))]
        scene_cm[scene_index] = cms
        metrics = [ref.summarize(cm) for cm in cms]
        arms = {}
        for index, branch in enumerate(BRANCHES):
            result = {}
            for key, reference_index in compare_indices(index).items():
                changes = ref.transition(pred[index], pred[reference_index], target)
                result[key] = comparison(ref, metrics[index], metrics[reference_index], changes, reference_index)
                if totals[index][key] is None:
                    totals[index][key] = changes.copy()
                else:
                    for name, value in changes.items():
                        totals[index][key][name] += value
            arms[branch] = dict(metrics=metrics[index], comparisons=result)
        scene_records[scene] = dict(n_points=len(ids), target_present=ref.coverage(cms[0], len(ids)),
                                    branches=arms, elapsed_seconds=time.monotonic() - tick)
    total_cm = scene_cm.sum(axis=0)
    need(total_cm[0].sum() > 0 and all(int(cm.sum()) == int(total_cm[0].sum()) for cm in total_cm),
         'empty or inconsistent evaluation')
    metrics = [ref.summarize(cm) for cm in total_cm]
    aggregate = {branch: dict(metrics=metrics[index], comparisons={
        key: comparison(ref, metrics[index], metrics[ref_index], totals[index][key], ref_index)
        for key, ref_index in compare_indices(index).items()}) for index, branch in enumerate(BRANCHES)}
    result = dict(schema_version=1, stage='sar_adaptation_dev12', scenes=list(SCENES), branches=list(BRANCHES),
                  aggregate=aggregate, per_scene=scene_records, target_identity=identities,
                  target_present=ref.coverage(total_cm[0], sum(len(ids) for ids, _ in predictions)),
                  class_names=list(ref.CLASS_NAMES), raw_class_ids=list(ref.RAW_CLASS_IDS),
                  raw_class_id_semantics='segment200 contiguous index, not NYU ID',
                  zero_union_policy='zero_iou_in_all_class_macro',
                  present_class_policy='target_count_positive_auxiliary_only',
                  predictions_fully_sealed_before_target_read=True, labels_used_only_for_evaluation=True,
                  source_definition='same-run independent frozen extractor', historical_validation_exposure=True,
                  formal_eligible=False, auto_select_branch=False, decision='descriptive_only',
                  prediction_fit_count=None, evaluation_fit_count=0, source_seed=ref.SEED, device='cpu')
    return result, scene_cm, total_cm


def comparison(ref, current, previous, changes, reference_index):
    return dict(reference_branch=BRANCHES[reference_index],
                delta_pp={metric: None if current[metric] is None or previous[metric] is None
                          else current[metric] - previous[metric] for metric in ref.METRICS}, transition=changes)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', required=True, choices=('full',))
    for key in ('prediction-dir', 'prediction-seal-sha256', 'scene-plan', 'protocol', 'worker', 'worker-sha256',
                'operators', 'operators-sha256', 'reference-worker', 'reference-evaluator', 'out-dir'):
        ap.add_argument('--' + key, required=True)
    return ap


def main(argv=None):
    started = time.monotonic()
    args = parser().parse_args(argv)
    out = Path(args.out_dir).resolve()
    need(not out.exists(), 'fresh output directory required')
    def overlaps(a, b):
        a, b = Path(a).resolve(), Path(b).resolve()
        return a == b or a in b.parents or b in a.parents
    for path in (args.prediction_dir, args.scene_plan, args.protocol, args.worker, args.operators,
                 args.reference_worker, args.reference_evaluator, __file__, DATA_ROOT):
        need(not overlaps(out, path), 'output overlaps input: ' + str(path))
    out.mkdir(parents=True, exist_ok=False)
    labels_read, error = [False], None
    try:
        evaluator_sha = sha(__file__)
        for path, digest in ((args.scene_plan, PLAN_SHA), (args.protocol, PROTOCOL_SHA),
                             (args.worker, args.worker_sha256), (args.operators, args.operators_sha256),
                             (args.reference_worker, REFERENCE_WORKER_SHA)):
            bind(path, digest)
        ref = load_reference(args.reference_evaluator)
        plan = ref.validate_plan(args.scene_plan)
        summary, summary_sha = verify_summary(ref, args.prediction_dir, args.prediction_seal_sha256)
        seal, predictions, diagnostics, actual_steps, skips = verify_predictions(
            ref, args.prediction_dir, args.prediction_seal_sha256, plan, args.worker_sha256, args.operators_sha256)
        need(summary['fit_count'] == actual_steps and summary.get('skipped_branches') == skips
             and actual_steps + len(skips) == summary['requested_nonzero_steps'],
             'summary branch step/skip inventory mismatch')
        def recheck():
            verify_files(ref, args.prediction_dir, seal, args.prediction_seal_sha256)
            bind(ref.sealed_path(args.prediction_dir, 'summary.json'), summary_sha)
            for path, digest in ((args.scene_plan, PLAN_SHA), (args.protocol, PROTOCOL_SHA),
                                 (args.worker, args.worker_sha256), (args.operators, args.operators_sha256),
                                 (args.reference_worker, REFERENCE_WORKER_SHA),
                                 (args.reference_evaluator, REFERENCE_SHA), (__file__, evaluator_sha)):
                bind(path, digest)
        # Every predicted point is in memory; probabilities have been checked and released.
        recheck()
        def mark_target():
            labels_read[0] = True
        result, scene_cm, total_cm = evaluate(ref, plan, predictions, mark_target)
        for scene in SCENES:
            result['per_scene'][scene]['prediction_diagnostics'] = diagnostics[scene]
        recheck()
        for identity in result['target_identity'].values():
            bind(identity['path'], identity['sha256_after'])
        result.update(prediction_fit_count=summary['fit_count'],
                      requested_nonzero_steps=summary['requested_nonzero_steps'],
                      skipped_branches=summary['skipped_branches'],
                      prediction_seal_sha256=args.prediction_seal_sha256, prediction_summary_sha256=summary_sha,
                      prediction_inputs=seal['inputs'], prediction_cost=ref.read_json(
                          ref.sealed_path(args.prediction_dir, 'cost.json')),
                      prediction_elapsed_seconds=summary.get('elapsed_seconds'),
                      worker_sha256=args.worker_sha256, operators_sha256=args.operators_sha256,
                      reference_worker_sha256=REFERENCE_WORKER_SHA, reference_evaluator_sha256=REFERENCE_SHA,
                      evaluator_sha256=evaluator_sha, elapsed_seconds=time.monotonic() - started)
        ref.write_json(out / 'evaluation.json', result)
        with (out / 'confusion.npz').open('xb') as stream:
            np.savez(stream, scene_confusion=scene_cm, confusion=total_cm,
                     scenes=np.asarray(SCENES), branches=np.asarray(BRANCHES))
            stream.flush()
            os.fsync(stream.fileno())
        ref.write_json(out / 'evaluation_seal.json', dict(schema_version=1, status='sealed', stage='sar_adaptation_dev12',
                       prediction_seal_sha256=args.prediction_seal_sha256, prediction_summary_sha256=summary_sha,
                       prediction_inputs=seal['inputs'], evaluator_sha256=evaluator_sha,
                       reference_evaluator_sha256=REFERENCE_SHA,
                       files={name: sha(out / name) for name in ('evaluation.json', 'confusion.npz')}))
    except Exception as problem:
        error = problem
    record = dict(status='completed' if error is None else 'failed', completed=error is None,
                  query_labels_read=labels_read[0], evaluation_performed=error is None,
                  formal_eligible=False, elapsed_seconds=time.monotonic() - started,
                  prediction_seal_sha256=args.prediction_seal_sha256)
    if error is None:
        record.update(scene_count=12, evaluation_seal_sha256=sha(out / 'evaluation_seal.json'))
    else:
        record['error'] = dict(type=type(error).__name__, message=str(error),
                               traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    with (out / 'summary.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    return 0 if error is None else 1


if __name__ == '__main__':
    raise SystemExit(main())
