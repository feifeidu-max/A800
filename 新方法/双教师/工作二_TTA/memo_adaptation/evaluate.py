#!/usr/bin/env python3
"""Evaluate sealed seven-branch two-view marginal entropy predictions on CPU."""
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
BRANCHES = ('source', 'zero_update', 'entropy_half', 'rotate_vote', 'mean_entropy', 'marginal_entropy', 'repeat_marginal')
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
PROTOCOL_SHA = '3f85403320c1e0e0b69c3d7962dbfc2662261e5a6ec9997745bdc806fe219e41'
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
    spec = importlib.util.spec_from_file_location('_memo_adaptation_reference', str(path))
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
         and type(value.get('fit_count')) is int and value['fit_count'] == 48
         and type(value.get('zero_lr_step_count')) is int and value['zero_lr_step_count'] == 12
         and value.get('query_labels_read') is False and value.get('evaluation_performed') is False
         and value.get('prediction_seal_sha256') == seal_sha, 'prediction summary gate failed')
    return value, digest


def verify_files(ref, root, seal, seal_sha):
    bind(ref.sealed_path(root, 'prediction_seal.json'), seal_sha)
    for name, digest in seal['files'].items():
        bind(ref.sealed_path(root, name), digest)
    bind(ref.sealed_path(root, 'prediction_seal.json'), seal_sha)


def check_scene_evidence(ref, scene, checks):
    need(checks.get('query_labels_read') is False and checks.get('source_definition') == 'independent frozen extractor'
         and all(checks.get(key) is True for key in ('raw_axis_identity', 'inverse_none', 'constant_ignore_only',
             'fragment_input_unchanged', 'augmentation_restored', 'model_restored', 'rng_restored', 'backend_unchanged'))
         and checks.get('model_sha256_before') == checks.get('model_sha256_after') == ref.MODEL_SHA,
         'scene source/restoration evidence mismatch: ' + scene)
    for key in ('stat_view0_vs_reference', 'grad_source_vs_reference', 'zero_update_vs_reference'):
        parity = checks.get(key, {})
        diff = parity.get('max_abs_diff')
        need(type(parity.get('argmax_different')) is int and parity['argmax_different'] == 0
             and type(diff) in (int, float) and math.isfinite(diff) and 0 <= diff <= 1e-5,
             'source parity evidence mismatch: ' + scene)
    arms = checks.get('branch_checks', {})
    need(set(arms) == {'zero_update', 'entropy_half', 'mean_entropy', 'marginal_entropy', 'repeat_marginal'},
         'branch checks inventory mismatch: ' + scene)
    for name, lr in (('zero_update', 0.), ('entropy_half', .0005), ('mean_entropy', .001),
                     ('marginal_entropy', .001), ('repeat_marginal', .001)):
        arm = arms[name]
        grad, update = arm.get('grad_norm'), arm.get('norm_update_l2')
        need(arm.get('lr') == lr and type(arm.get('optimizer_steps')) is int and arm['optimizer_steps'] == 1
             and type(arm.get('gradient_tensors')) is int and arm['gradient_tensors'] > 0
             and type(grad) in (int, float) and math.isfinite(grad) and grad > 0
             and type(update) in (int, float) and math.isfinite(update)
             and ((update == 0) if lr == 0 else (update > 0)), 'branch optimization evidence mismatch: ' + scene)
    for name, views in (('mean_entropy', ('view0', 'rotate90')), ('marginal_entropy', ('view0', 'rotate90')),
                        ('repeat_marginal', ('view0', 'repeat0'))):
        replay = arms[name].get('replay')
        need(isinstance(replay, dict) and set(replay) == set(views), 'replay views mismatch: ' + scene)
        for view in views:
            item = replay[view]
            diff, different = item.get('max_abs_diff'), item.get('argmax_different')
            need(type(diff) in (int, float) and math.isfinite(diff) and 0 <= diff <= 1e-5
                 and type(different) is int and different >= 0, 'replay parity evidence mismatch: ' + scene)


def check_view_statistics(ref, root, name, scene, point_id, prediction, source_prob, vote_cache_argmax):
    n = len(point_id)
    with np.load(ref.sealed_path(root, name), allow_pickle=False) as data:
        fields = {'scene', 'point_id', 'views', 'prob64', 'mass64', 'prob32'}
        need(len(data.files) == len(fields) and set(data.files) == fields, 'view statistics fields: ' + scene)
        scene_name, ids, views = data['scene'], data['point_id'], data['views']
        p64, mass, p32 = data['prob64'], data['mass64'], data['prob32']
        need(scene_name.shape == () and scene_name.dtype.kind == 'U' and str(scene_name) == scene
             and ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, point_id)
             and views.dtype.kind == 'U' and views.shape == (3,)
             and tuple(views) == ('view0', 'repeat0', 'rotate90'), 'view statistics identity: ' + scene)
        need(p64.dtype == np.float64 and p64.shape == (3, n, CLASSES) and np.isfinite(p64).all()
             and np.all((p64 >= 0) & (p64 <= 1))
             and np.allclose(p64.sum(axis=2), 1., rtol=0, atol=1e-10)
             and mass.dtype == np.float64 and mass.shape == (3, n) and np.isfinite(mass).all()
             and np.all(mass > 0), 'view statistics fp64 schema: ' + scene)
        need(p32.dtype == np.float32 and p32.shape == (3, n, CLASSES) and np.isfinite(p32).all()
             and np.all((p32 >= 0) & (p32 <= 1))
             and np.allclose(p32.sum(axis=2, dtype=np.float64), 1., rtol=0, atol=1e-5),
             'view statistics fp32 schema: ' + scene)
        need(np.array_equal(p32[0].argmax(axis=1), prediction[0])
             and float(np.max(np.abs(p32[0] - source_prob))) <= 1e-5,
             'view0/source parity mismatch: ' + scene)
        vote = (p32[0].astype(np.float64) + p32[2].astype(np.float64)) * .5
        need(np.array_equal(vote.argmax(axis=1), prediction[3]), 'float64 rotation vote mismatch: ' + scene)
        return dict(vote_cache_argmax_different=int(np.count_nonzero(vote_cache_argmax != prediction[3])))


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
                         ('adaptation_state_', '.npz'), ('view_statistics_', '.npz'), ('checks_', '.json')))
    need(set(files) == expected, 'prediction sealed file inventory mismatch')
    observed = {item.name for item in Path(root).iterdir() if item.name not in MUTABLE}
    need(observed == expected, 'unsealed or missing output member')
    verify_files(ref, root, seal, seal_sha)
    identity = ref.read_json(ref.sealed_path(root, 'input_identity.json'))
    need(identity.get('inputs') == inputs and identity.get('source_seed') == ref.SEED
         and identity.get('query_labels_read') is False and identity.get('source_sha256') == ref.SOURCE_SHA
         and identity.get('registration_sha256') == ref.REGISTRATION_SHA
         and identity.get('model_state_sha256') == ref.MODEL_SHA, 'sealed input_identity mismatch')
    predictions, diagnostics = [], {}
    for row, scene in zip(rows, SCENES):
        n = row.get('points')
        paths = {kind: stem + '_' + scene + suffix for kind, stem, suffix in
                 (('prediction', 'predictions', '.npz'), ('probability', 'probabilities', '.npz'),
                  ('sample', 'sample', '.npz'), ('adaptation_state', 'adaptation_state', '.npz'),
                  ('view_statistics', 'view_statistics', '.npz'), ('checks', 'checks', '.json'))}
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
                 and np.allclose(prob.sum(axis=2, dtype=np.float64), 1., atol=1e-5, rtol=0),
                 'probability schema mismatch: ' + scene)
            need(all(np.array_equal(prob[index].argmax(axis=1), pred[index])
                     for index in (0, 1, 2, 4, 5, 6)), 'probability/prediction mismatch: ' + scene)
            need(float(np.max(np.abs(prob[0] - prob[1]))) <= 1e-5,
                 'source/zero probability parity mismatch: ' + scene)
            source_prob = prob[0].copy()
            vote_cache_argmax = prob[3].argmax(axis=1)
        del prob
        vote_cache_differences = check_view_statistics(ref, root, paths['view_statistics'], scene, ids, pred,
                                                       source_prob, vote_cache_argmax)
        del source_prob, vote_cache_argmax
        checks = ref.read_json(ref.sealed_path(root, paths['checks']))
        check_scene_evidence(ref, scene, checks)
        diagnostics[scene] = dict(checks=checks, **vote_cache_differences)
        predictions.append((ids, pred))
    need(tuple(row['scene'] for row in plan['scenes']) == SCENES, 'plan/prediction scene mismatch')
    return seal, predictions, diagnostics


def compare_indices(index):
    if index == 5:
        return {'vs_source': 0, 'vs_zero_update': 1, 'vs_entropy_half': 2, 'vs_rotate_vote': 3,
                'vs_mean_entropy': 4, 'vs_repeat_marginal': 6}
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
    result = dict(schema_version=1, stage='memo_adaptation_dev12', scenes=list(SCENES), branches=list(BRANCHES),
                  aggregate=aggregate, per_scene=scene_records, target_identity=identities,
                  target_present=ref.coverage(total_cm[0], sum(len(ids) for ids, _ in predictions)),
                  class_names=list(ref.CLASS_NAMES), raw_class_ids=list(ref.RAW_CLASS_IDS),
                  raw_class_id_semantics='segment200 contiguous index, not NYU ID',
                  zero_union_policy='zero_iou_in_all_class_macro',
                  present_class_policy='target_count_positive_auxiliary_only',
                  predictions_fully_sealed_before_target_read=True, labels_used_only_for_evaluation=True,
                  source_definition='same-run independent frozen extractor', historical_validation_exposure=True,
                  formal_eligible=False, auto_select_branch=False, decision='descriptive_only',
                  prediction_fit_count=48, evaluation_fit_count=0, source_seed=ref.SEED, device='cpu')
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
        seal, predictions, diagnostics = verify_predictions(ref, args.prediction_dir, args.prediction_seal_sha256,
                                                             plan, args.worker_sha256, args.operators_sha256)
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
        result.update(prediction_seal_sha256=args.prediction_seal_sha256, prediction_summary_sha256=summary_sha,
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
        ref.write_json(out / 'evaluation_seal.json', dict(schema_version=1, status='sealed', stage='memo_adaptation_dev12',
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
