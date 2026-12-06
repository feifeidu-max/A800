#!/usr/bin/env python3
"""Evaluate the sealed frozen support cache on fixed development scenes, on CPU."""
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
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '4'
import numpy as np

SCENES = ('scene0011_00', 'scene0015_00', 'scene0019_00', 'scene0025_00',
          'scene0030_00', 'scene0046_00', 'scene0050_00', 'scene0063_00',
          'scene0064_00', 'scene0077_00', 'scene0081_00', 'scene0084_00')
BRANCHES = ('source', 'zero_update', 'point_kernel', 'prototype', 'room_kernel')
VARIANTS = ('room_kernel', 'point_kernel', 'prototype')
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
PROTOCOL_SHA = '5fd72b50dfdb6bd95216332524f554ff80ad81a6b2f69831ff3acecd3a337893'
REFERENCE_SHA = '9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db'
SOURCE_SUPPORT_SHA = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
BANK_MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
SOURCE_CACHE_SHA = '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
OLD_PROTOCOL_SHA = '18fbe01cea5c8f1d0facb524e91279720fa5efb61304c9dfcc577b54d47f70a8'
SOURCE_SEAL_SHA = 'b3de2cce3dc5998c33d0533ec2efc82a3713d3d369aae4c2a3c97533a7ca3018'
DATA_ROOT = '/datasets/public/ScanNet200'
CLASSES = 57
BETAS, ALPHAS = (1., 5.5, 10.), (0., .25, .5, 1., 2., 4.)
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


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def load_reference(path):
    bind(path, REFERENCE_SHA)
    spec = importlib.util.spec_from_file_location('_frozen_cache_reference', str(path))
    need(spec is not None and spec.loader is not None, 'cannot load reference evaluator')
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    bind(path, REFERENCE_SHA)
    need(ref.SCENES == SCENES and ref.PLAN_SHA == PLAN_SHA and ref.CLASSES == CLASSES
         and ref.MODEL_SHA == MODEL_SHA and ref.CACHE_SHA == SOURCE_CACHE_SHA,
         'reference evaluator identity mismatch')
    return ref


def expected_inputs(worker_sha, operators_sha):
    return dict(source_support=SOURCE_SUPPORT_SHA, bank=BANK_SHA, bank_manifest=BANK_MANIFEST_SHA,
                scene_plan=PLAN_SHA, source_cache=SOURCE_CACHE_SHA, operators=operators_sha,
                protocol=PROTOCOL_SHA, worker=worker_sha)


def verify_files(ref, root, seal_name, seal, seal_sha):
    bind(ref.sealed_path(root, seal_name), seal_sha)
    for name, digest in seal['files'].items():
        bind(ref.sealed_path(root, name), digest)
    bind(ref.sealed_path(root, seal_name), seal_sha)


def selection_tuples(variants):
    need(isinstance(variants, dict) and set(variants) == set(VARIANTS), 'selection variant inventory')
    chosen = {}
    for variant in VARIANTS:
        record = variants[variant]
        need(isinstance(record, dict), 'selection variant schema')
        alpha, beta = record.get('alpha'), record.get('beta')
        need(type(alpha) in (int, float) and alpha in ALPHAS
             and ((alpha == 0 and beta is None) or
                  (alpha != 0 and type(beta) in (int, float) and beta in BETAS)), 'selection tuple outside grid')
        grid = record.get('grid')
        need(isinstance(grid, list) and len(grid) == 16 and all(isinstance(row, dict) for row in grid),
             'selection grid schema')
        entries = []
        for row in grid:
            a, b, value = row.get('alpha'), row.get('beta'), row.get('nll')
            need(type(a) in (int, float) and a in ALPHAS and
                 ((a == 0 and b is None) or (a != 0 and type(b) in (int, float) and b in BETAS))
                 and type(value) in (int, float) and math.isfinite(value), 'selection grid row schema')
            entries.append((b, a))
        expected = {(None, 0.)} | {(b, a) for b in BETAS for a in ALPHAS if a != 0}
        need(len(set(entries)) == 16 and set(entries) == expected, 'selection grid inventory')
        for key in ('baseline_nll', 'selected_nll', 'improvement'):
            need(type(record.get(key)) in (int, float) and math.isfinite(record[key]), 'selection NLL schema')
        selected_row = next(row for row in grid if (row['beta'], row['alpha']) == (beta, alpha))
        baseline = next(row for row in grid if row['alpha'] == 0.)
        need(abs(record['selected_nll'] - selected_row['nll']) <= 1e-12
             and abs(record['baseline_nll'] - baseline['nll']) <= 1e-12
             and abs(record['baseline_nll'] - record['selected_nll'] - record['improvement']) <= 1e-10,
             'selection tuple/NLL binding')
        chosen[variant] = dict(alpha=alpha, beta=beta)
    return chosen


def verify_identity(ref, root, inputs):
    identity = ref.read_json(ref.sealed_path(root, 'input_identity.json'))
    need(identity.get('inputs') == inputs and identity.get('source_seed') == ref.SEED
         and identity.get('source_model_state_sha256') == MODEL_SHA
         and identity.get('source_model_forward_executed') is False and identity.get('support_labels_authorized') is True
         and identity.get('query_labels_read') is False and identity.get('source_model_saw_support') is True
         and identity.get('source_support_cache_seal_sha256') == SOURCE_SEAL_SHA, 'input identity mismatch')


def verify_selection(ref, root, seal_sha, expected):
    path = ref.sealed_path(root, 'selection_seal.json')
    bind(path, seal_sha)
    seal = ref.read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'select'
         and seal.get('query_labels_read') is False and seal.get('inputs') == expected,
         'selection seal identity mismatch')
    need(isinstance(seal.get('files'), dict) and set(seal['files']) ==
         {'selection.json', 'support_oof.npz', 'input_identity.json', 'runtime.json', 'cost.json'},
         'selection sealed file inventory')
    verify_files(ref, root, 'selection_seal.json', seal, seal_sha)
    verify_identity(ref, root, expected)
    result = ref.read_json(ref.sealed_path(root, 'selection.json'))
    chosen = selection_tuples(result.get('variants'))
    nonzero = any(item['alpha'] != 0 for item in chosen.values())
    need(result.get('any_nonzero') is nonzero and nonzero and result.get('query_labels_read') is False
         and result.get('source_model_saw_support') is True and result.get('selection_is_unbiased_evaluation') is False,
         'selection stop or provenance mismatch')
    summary_path = ref.sealed_path(root, 'summary.json')
    summary_sha = sha(summary_path)
    summary = ref.read_json(summary_path)
    bind(summary_path, summary_sha)
    need(summary.get('stage') == 'select' and summary.get('status') == 'completed'
         and summary.get('completed') is True and summary.get('engineering_passed') is True
         and type(summary.get('fit_count')) is int and summary['fit_count'] == 0
         and summary.get('query_labels_read') is False and summary.get('selection_seal_sha256') == seal_sha
         and summary.get('source_model_forward_executed') is False and summary.get('evaluation_performed') is False
         and summary.get('secondary_errors') == [] and summary.get('any_nonzero') is nonzero and summary.get('chosen') == chosen,
         'selection summary identity mismatch')
    return seal, result, chosen, summary_sha


def verify_cache(ref, root):
    path = ref.sealed_path(root, 'cache_seal.json')
    bind(path, SOURCE_CACHE_SHA)
    seal = ref.read_json(path)
    identity = seal.get('input_identity', {})
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('cache_kind') == 'source_val_development' and seal.get('scene_count') == 12
         and tuple(seal.get('scene_list', ())) == SCENES and seal.get('labels_read') is False
         and seal.get('query_gt_loaded') is False and identity.get('plan_sha256') == PLAN_SHA
         and identity.get('protocol_sha256') == OLD_PROTOCOL_SHA and identity.get('extractor_sha256') == ref.EXTRACTOR_SHA
         and identity.get('config_sha256') == ref.CONFIG_SHA and identity.get('checkpoint_sha256') == ref.CHECKPOINT_SHA
         and identity.get('model_state_sha256') == MODEL_SHA and identity.get('source_seed') == ref.SEED
         and seal.get('input_identity_sha256') == json_sha(identity), 'source cache seal identity')
    records = seal.get('scenes')
    need(isinstance(records, list) and all(isinstance(row, dict) for row in records)
         and tuple(row.get('scene') for row in records) == SCENES and isinstance(seal.get('files'), dict),
         'source cache scene inventory')
    for scene, record in zip(SCENES, records):
        prefix = 'scenes/' + scene + '/'
        for kind, filename in (('query', 'query.npz'), ('commit', 'commit.json')):
            need(seal['files'].get(prefix + filename) == record.get(kind + '_sha256'),
                 'source cache member binding: ' + scene)
            bind(ref.sealed_path(root, prefix + filename), record[kind + '_sha256'])
        commit = ref.read_json(ref.sealed_path(root, prefix + 'commit.json'))
        need(commit.get('scene') == scene and commit.get('status') == 'committed'
             and commit.get('points') == record.get('points') and commit.get('query_sha256') == record['query_sha256']
             and commit.get('source_seed') == ref.SEED and commit.get('labels_read') is False
             and commit.get('query_gt_loaded') is False and commit.get('model_state_sha256') == MODEL_SHA,
             'source cache commit identity: ' + scene)
    bind(path, SOURCE_CACHE_SHA)
    return seal


def verify_summary(ref, root, seal_sha, selection_sha):
    path = ref.sealed_path(root, 'summary.json')
    digest = sha(path)
    value = ref.read_json(path)
    bind(path, digest)
    need(value.get('status') == 'completed' and value.get('completed') is True
         and value.get('engineering_passed') is True and value.get('stage') == 'full'
         and type(value.get('scene_count')) is int and value['scene_count'] == 12
         and type(value.get('fit_count')) is int and value['fit_count'] == 0
         and value.get('query_labels_read') is False and value.get('evaluation_performed') is False
         and value.get('source_model_forward_executed') is False and value.get('secondary_errors') == []
         and value.get('prediction_seal_sha256') == seal_sha and value.get('selection_seal_sha256') == selection_sha,
         'prediction summary gate failed')
    return value, digest


def scene_probabilities(ref, root, source_root, row, cache_row, chosen):
    scene, n = row['scene'], row['points']
    with np.load(ref.sealed_path(root, row['paths']['prediction']), allow_pickle=False) as data:
        need(len(data.files) == 4 and set(data.files) == {'scene', 'point_id', 'pred', 'branches'},
             'prediction fields/duplicates: ' + scene)
        name, ids, pred, branches = (data[key] for key in ('scene', 'point_id', 'pred', 'branches'))
        need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene
             and ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n, dtype=np.int64))
             and branches.dtype.kind == 'U' and branches.shape == (5,) and tuple(branches) == BRANCHES
             and pred.dtype == np.uint8 and pred.shape == (5, n) and np.all(pred < CLASSES),
             'prediction scene/point schema: ' + scene)
        ids, pred = ids.copy(), pred.copy()
    query_name = 'scenes/' + scene + '/query.npz'
    with np.load(ref.sealed_path(source_root, query_name), allow_pickle=False) as data:
        need(len(data.files) == 4 and set(data.files) == {'point_id', 'coord', 'feat', 'prob'},
             'source cache query schema: ' + scene)
        cache_ids, feat, source = data['point_id'], data['feat'], data['prob']
        need(cache_ids.dtype == np.int64 and np.array_equal(cache_ids, ids)
             and feat.dtype == np.float32 and feat.shape == (n, 256)
             and source.dtype == np.float32 and source.shape == (n, CLASSES), 'source cache axis/schema: ' + scene)
        valid = np.isfinite(feat).all(axis=1)
        norms = np.zeros(n, dtype=np.float64)
        norms[valid] = np.linalg.norm(feat[valid].astype(np.float64), axis=1)
        valid &= np.isfinite(norms) & (norms > 0)
        invalid = np.flatnonzero(~valid)
        source = source.copy()
    need(cache_row.get('points') == n, 'source cache point count: ' + scene)
    checks = ref.read_json(ref.sealed_path(root, row['paths']['checks']))
    need(checks.get('query_labels_read') is False and checks.get('source_model_forward_executed') is False
         and checks.get('seed') == ref.SEED and checks.get('source_zero_exact') is True
         and checks.get('source_zero_argmax_equal') is True and checks.get('point_id_is_raw_row') is True
         and checks.get('probability_finite_normalized') is True and checks.get('selection') == chosen
         and type(checks.get('invalid_feature_count')) is int and checks['invalid_feature_count'] == len(invalid)
         and row.get('invalid_feature_count') == len(invalid)
         and checks.get('invalid_feature_rows') == invalid.tolist(), 'query checks/fallback identity: ' + scene)
    comparisons, reasons, casts = (checks.get(k) for k in ('cpu_gpu_score_max_abs', 'cpu_gpu_score_reason',
                                                          'fp64_to_fp32_max_abs'))
    need(all(isinstance(x, dict) and set(x) == set(VARIANTS) for x in (comparisons, reasons, casts)),
         'score diagnostic inventory: ' + scene)
    first_valid = bool(np.any(valid[:min(16, n)]))
    for variant in VARIANTS:
        diff, reason, cast = comparisons[variant], reasons[variant], casts[variant]
        need(type(cast) in (int, float) and math.isfinite(cast) and cast >= 0, 'invalid cast diagnostic: ' + scene)
        if chosen[variant]['alpha'] == 0:
            need(diff is None and reason == 'alpha_zero_no_score', 'alpha-zero score diagnostic: ' + scene)
        elif not first_valid:
            need(diff is None and reason == 'no_valid_first16', 'empty score sample diagnostic: ' + scene)
        else:
            need(type(diff) in (int, float) and math.isfinite(diff) and 0 <= diff <= 1e-5 and reason is None,
                 'CPU/GPU score diagnostic: ' + scene)
    with np.load(ref.sealed_path(root, row['paths']['probability']), allow_pickle=False) as data:
        need(len(data.files) == 4 and set(data.files) == {'scene', 'point_id', 'prob', 'branches'},
             'probability fields/duplicates: ' + scene)
        name, point_id, prob, branches = (data[key] for key in ('scene', 'point_id', 'prob', 'branches'))
        need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene
             and point_id.dtype == np.int64 and point_id.shape == (n,) and np.array_equal(point_id, ids)
             and branches.dtype.kind == 'U' and branches.shape == (5,) and tuple(branches) == BRANCHES
             and prob.dtype == np.float32 and prob.shape == (5, n, CLASSES)
             and np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1))
             and np.allclose(prob.sum(axis=2, dtype=np.float64), 1., atol=1e-5, rtol=0)
             and np.array_equal(prob.argmax(axis=2), pred), 'probability schema/prediction mismatch: ' + scene)
        need(prob[0].tobytes() == source.tobytes() and prob[1].tobytes() == source.tobytes(),
             'source cache/zero byte mismatch: ' + scene)
        for index, variant in enumerate(BRANCHES[2:], 2):
            if chosen[variant]['alpha'] == 0:
                need(prob[index].tobytes() == source.tobytes(), 'selected alpha-zero differs from source: ' + scene)
            need(np.array_equal(prob[index, invalid].view(np.uint32), source[invalid].view(np.uint32)),
                 'invalid feature fallback mismatch: ' + scene)
            need(np.all(prob[index][source == 0] == 0), 'source zero support not preserved: ' + scene)
    return ids, pred, checks


def verify_predictions(ref, root, seal_sha, plan, selection_sha, selection_inputs, cache_root, cache_seal, chosen):
    path = ref.sealed_path(root, 'prediction_seal.json')
    bind(path, seal_sha)
    seal = ref.read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'full'
         and tuple(seal.get('branches', ())) == BRANCHES and seal.get('query_labels_read') is False
         and seal.get('evaluation_performed') is False and seal.get('formal_eligible') is False,
         'prediction seal metadata mismatch')
    need(seal.get('inputs') == dict(selection_inputs, selection_seal=selection_sha), 'prediction input binding mismatch')
    rows, files = seal.get('scene_predictions'), seal.get('files')
    need(isinstance(rows, list) and all(isinstance(row, dict) for row in rows)
         and tuple(row.get('scene') for row in rows) == SCENES and isinstance(files, dict),
         'prediction scene inventory')
    expected_files = {'runtime.json', 'input_identity.json', 'cost.json'}
    for scene in SCENES:
        expected_files.update(prefix + scene + suffix for prefix, suffix in
                              (('predictions_', '.npz'), ('probabilities_', '.npz'),
                               ('sample_', '.npz'), ('checks_', '.json')))
    need(set(files) == expected_files and {p.name for p in Path(root).iterdir() if p.name not in MUTABLE} == expected_files,
         'prediction file inventory mismatch')
    verify_files(ref, root, 'prediction_seal.json', seal, seal_sha)
    verify_identity(ref, root, dict(selection_inputs, selection_seal=selection_sha))
    predictions, diagnostics = [], {}
    for row, scene, cache_row in zip(rows, SCENES, cache_seal['scenes']):
        paths = dict(prediction='predictions_' + scene + '.npz', probability='probabilities_' + scene + '.npz',
                     sample='sample_' + scene + '.npz', checks='checks_' + scene + '.json')
        digests, n = row.get('sha256'), row.get('points')
        need(type(n) is int and n > 0 and row.get('paths') == paths and isinstance(digests, dict)
             and set(digests) == set(paths) and all(digests[k] == files.get(v) for k, v in paths.items()),
             'prediction scene member identity: ' + scene)
        ids, pred, checks = scene_probabilities(ref, root, cache_root, row, cache_row, chosen)
        predictions.append((ids, pred))
        diagnostics[scene] = checks
    need(tuple(row['scene'] for row in plan['scenes']) == SCENES, 'plan/prediction inventory mismatch')
    return seal, predictions, diagnostics


def compare_indices(index):
    if index == 4:
        return {'vs_source': 0, 'vs_zero_update': 1, 'vs_point_kernel': 2, 'vs_prototype': 3}
    return {'vs_source': 0}


def comparison(ref, current, previous, changes, reference_index):
    return dict(reference_branch=BRANCHES[reference_index],
                delta_pp={metric: None if current[metric] is None or previous[metric] is None
                          else current[metric] - previous[metric] for metric in ref.METRICS}, transition=changes)


def evaluate(ref, plan, predictions, mark_target):
    scene_cm = np.zeros((12, 5, CLASSES, CLASSES), dtype=np.int64)
    records, identities = {}, {}
    totals = [{key: None for key in compare_indices(index)} for index in range(5)]
    for scene_index, (row, (ids, pred)) in enumerate(zip(plan['scenes'], predictions)):
        tick = time.monotonic()
        scene = row['scene']
        mark_target()
        target, identities[scene] = ref.read_target(plan['data_root'], scene, ids)
        cms = [ref.confusion(pred[index], target) for index in range(5)]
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
                    for field, value in changes.items():
                        totals[index][key][field] += value
            arms[branch] = dict(metrics=metrics[index], comparisons=result)
        records[scene] = dict(n_points=len(ids), target_present=ref.coverage(cms[0], len(ids)), branches=arms,
                              elapsed_seconds=time.monotonic() - tick)
    total_cm = scene_cm.sum(axis=0)
    need(total_cm[0].sum() > 0 and all(int(cm.sum()) == int(total_cm[0].sum()) for cm in total_cm),
         'empty or inconsistent evaluation')
    metrics = [ref.summarize(cm) for cm in total_cm]
    aggregate = {branch: dict(metrics=metrics[index], comparisons={
        key: comparison(ref, metrics[index], metrics[ref_index], totals[index][key], ref_index)
        for key, ref_index in compare_indices(index).items()}) for index, branch in enumerate(BRANCHES)}
    return dict(schema_version=1, stage='frozen_cache_dev12', scenes=list(SCENES), branches=list(BRANCHES),
                aggregate=aggregate, per_scene=records, target_identity=identities,
                target_present=ref.coverage(total_cm[0], sum(len(ids) for ids, _ in predictions)),
                class_names=list(ref.CLASS_NAMES), raw_class_ids=list(ref.RAW_CLASS_IDS),
                raw_class_id_semantics='segment200 contiguous index, not NYU ID',
                zero_union_policy='zero_iou_in_all_class_macro',
                present_class_policy='target_count_positive_auxiliary_only',
                predictions_fully_sealed_before_target_read=True, labels_used_only_for_evaluation=True,
                source_definition='sealed frozen complete dual-teacher student cache', historical_validation_exposure=True,
                formal_eligible=False, auto_select_branch=False, decision='descriptive_only', query_fit_count=0,
                evaluation_fit_count=0, source_seed=ref.SEED, device='cpu'), scene_cm, total_cm


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', required=True, choices=('full',))
    for key in ('prediction-dir', 'prediction-seal-sha256', 'selection-dir', 'selection-seal-sha256',
                'source-cache-dir', 'scene-plan', 'protocol', 'worker', 'worker-sha256',
                'operators', 'operators-sha256', 'reference-evaluator', 'out-dir'):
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
    for path in (args.prediction_dir, args.selection_dir, args.source_cache_dir, args.scene_plan, args.protocol,
                 args.worker, args.operators, args.reference_evaluator, __file__, DATA_ROOT):
        need(not overlaps(out, path), 'output overlaps input: ' + str(path))
    out.mkdir(parents=True, exist_ok=False)
    labels_read, error = [False], None
    try:
        evaluator_sha = sha(__file__)
        for path, digest in ((args.scene_plan, PLAN_SHA), (args.protocol, PROTOCOL_SHA),
                             (args.worker, args.worker_sha256), (args.operators, args.operators_sha256)):
            bind(path, digest)
        ref = load_reference(args.reference_evaluator)
        plan = ref.validate_plan(args.scene_plan)
        inputs = expected_inputs(args.worker_sha256, args.operators_sha256)
        selection_seal, selection, chosen, selection_summary_sha = verify_selection(
            ref, args.selection_dir, args.selection_seal_sha256, inputs)
        cache_seal = verify_cache(ref, args.source_cache_dir)
        summary, summary_sha = verify_summary(ref, args.prediction_dir, args.prediction_seal_sha256,
                                              args.selection_seal_sha256)
        seal, predictions, diagnostics = verify_predictions(ref, args.prediction_dir, args.prediction_seal_sha256,
            plan, args.selection_seal_sha256, inputs, args.source_cache_dir, cache_seal, chosen)
        def recheck():
            verify_files(ref, args.prediction_dir, 'prediction_seal.json', seal, args.prediction_seal_sha256)
            verify_files(ref, args.selection_dir, 'selection_seal.json', selection_seal, args.selection_seal_sha256)
            bind(ref.sealed_path(args.prediction_dir, 'summary.json'), summary_sha)
            bind(ref.sealed_path(args.selection_dir, 'summary.json'), selection_summary_sha)
            verify_cache(ref, args.source_cache_dir)
            for path, digest in ((args.scene_plan, PLAN_SHA), (args.protocol, PROTOCOL_SHA),
                                 (args.worker, args.worker_sha256), (args.operators, args.operators_sha256),
                                 (args.reference_evaluator, REFERENCE_SHA), (__file__, evaluator_sha)):
                bind(path, digest)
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
                      prediction_inputs=seal['inputs'], selection_seal_sha256=args.selection_seal_sha256,
                      selection_summary_sha256=selection_summary_sha, selection=selection,
                      prediction_cost=ref.read_json(ref.sealed_path(args.prediction_dir, 'cost.json')),
                      selection_cost=ref.read_json(ref.sealed_path(args.selection_dir, 'cost.json')),
                      prediction_elapsed_seconds=summary.get('elapsed_seconds'), worker_sha256=args.worker_sha256,
                      operators_sha256=args.operators_sha256, reference_evaluator_sha256=REFERENCE_SHA,
                      evaluator_sha256=evaluator_sha, elapsed_seconds=time.monotonic() - started)
        ref.write_json(out / 'evaluation.json', result)
        with (out / 'confusion.npz').open('xb') as stream:
            np.savez(stream, scene_confusion=scene_cm, confusion=total_cm,
                     scenes=np.asarray(SCENES), branches=np.asarray(BRANCHES))
            stream.flush()
            os.fsync(stream.fileno())
        ref.write_json(out / 'evaluation_seal.json', dict(schema_version=1, status='sealed', stage='frozen_cache_dev12',
                       prediction_seal_sha256=args.prediction_seal_sha256, prediction_summary_sha256=summary_sha,
                       selection_seal_sha256=args.selection_seal_sha256, prediction_inputs=seal['inputs'],
                       evaluator_sha256=evaluator_sha, reference_evaluator_sha256=REFERENCE_SHA,
                       files={name: sha(out / name) for name in ('evaluation.json', 'confusion.npz')}))
    except Exception as problem:
        error = problem
    record = dict(status='completed' if error is None else 'failed', completed=error is None,
                  query_labels_read=labels_read[0], evaluation_performed=error is None,
                  formal_eligible=False, elapsed_seconds=time.monotonic() - started,
                  prediction_seal_sha256=args.prediction_seal_sha256, selection_seal_sha256=args.selection_seal_sha256)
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
