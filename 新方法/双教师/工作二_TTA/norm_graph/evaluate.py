#!/usr/bin/env python3
"""CPU-only evaluation of sealed same-run normalization and graph predictions."""
import argparse
import hashlib
import importlib.util
import json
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
BRANCHES = ('source', 'norm_entropy', 'source_graph', 'norm_graph')
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
PROTOCOL_SHA = '1f751b2157c309002928e25284310ffcf6fe576e60a2df4e54a561112d9a955f'
NORM_PROTOCOL_SHA = 'd56bf476c08799b3f51d7b76fbe1e1fd299b2bb8eeda527750fb8445e58dbc46'
NORM_WORKER_SHA = '6546817548f5f579c40ca82770fdaf52d43edc595412763516c7605033f456fc'
NORM_OPERATORS_SHA = '6a8261a193566118764a84a1bfa2c17ba909595051c234157c0e6c7a0cb4f404'
GRAPH_SEAL_SHA = '779f59e43478611b05384d73fe166ff5d27795c0c42c9260c1cd15fcd9b7c769'
GRAPH_OPERATORS_SHA = '517789a44b4019cdb45c75d5eaf648ef2eab7d3abea6bea06b00acc815f9468e'
REFERENCE_SHA = '9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db'
DATA_ROOT = '/datasets/public/ScanNet200'
CLASSES = 57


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
    spec = importlib.util.spec_from_file_location('_norm_graph_reference', str(path))
    need(spec is not None and spec.loader is not None, 'cannot load reference evaluator')
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    bind(path, REFERENCE_SHA)
    need(ref.SCENES == SCENES and ref.PLAN_SHA == PLAN_SHA and ref.CLASSES == CLASSES
         and ref.PREDICTION_WORKER_SHA == NORM_WORKER_SHA and ref.OPERATORS_SHA == NORM_OPERATORS_SHA
         and ref.PROTOCOL_SHA == NORM_PROTOCOL_SHA, 'reference evaluator identity mismatch')
    return ref


def expected_inputs(ref, wrapper_sha):
    return dict(norm_worker=NORM_WORKER_SHA, norm_operators=NORM_OPERATORS_SHA,
                norm_protocol=NORM_PROTOCOL_SHA, combination_protocol=PROTOCOL_SHA, scene_plan=PLAN_SHA,
                source_cache=ref.CACHE_SHA, extractor=ref.EXTRACTOR_SHA, config=ref.CONFIG_SHA,
                checkpoint=ref.CHECKPOINT_SHA, graph_seal=GRAPH_SEAL_SHA,
                graph_operators=GRAPH_OPERATORS_SHA, wrapper=wrapper_sha)


def verify_graph(ref, root, rows):
    path = ref.sealed_path(root, 'prediction_seal.json')
    bind(path, GRAPH_SEAL_SHA)
    seal = ref.read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('query_labels_read') is False and seal.get('query_targets_read') is False
         and seal.get('evaluation_performed') is False and seal.get('inputs', {}).get('scene_plan') == PLAN_SHA
         and seal.get('inputs', {}).get('cache') == ref.CACHE_SHA
         and seal.get('inputs', {}).get('operators') == GRAPH_OPERATORS_SHA, 'historical graph seal identity mismatch')
    graph_rows = seal.get('scene_predictions')
    need(isinstance(graph_rows, list) and all(isinstance(row, dict) for row in graph_rows)
         and tuple(row.get('scene') for row in graph_rows) == SCENES, 'historical graph scene inventory mismatch')
    files = seal.get('files')
    need(isinstance(files, dict), 'historical graph file inventory mismatch')
    for scene, row in zip(SCENES, rows):
        name = 'graph_' + scene + '.npz'
        digest = files.get(name)
        need(row.get('graph_sha256') == digest, 'historical graph binding mismatch: ' + scene)
        bind(ref.sealed_path(root, name), digest)
    bind(path, GRAPH_SEAL_SHA)
    return seal


def verify_summary(ref, root, seal_sha):
    path = ref.sealed_path(root, 'summary.json')
    digest = sha(path)
    value = ref.read_json(path)
    bind(path, digest)
    need(value.get('status') == 'completed' and value.get('completed') is True
         and value.get('engineering_passed') is True and value.get('mode') == 'full'
         and type(value.get('scene_count')) is int and value['scene_count'] == 12
         and type(value.get('fit_count')) is int and value['fit_count'] == 12
         and value.get('query_labels_read') is False and value.get('evaluation_performed') is False
         and value.get('prediction_seal_sha256') == seal_sha, 'combination summary gate failed')
    return value, digest


def verify_files(ref, root, seal, seal_sha):
    bind(ref.sealed_path(root, 'prediction_seal.json'), seal_sha)
    for name, digest in seal['files'].items():
        bind(ref.sealed_path(root, name), digest)
    bind(ref.sealed_path(root, 'prediction_seal.json'), seal_sha)


def verify_combo(ref, root, seal_sha, plan, wrapper_sha):
    seal_path = ref.sealed_path(root, 'prediction_seal.json')
    bind(seal_path, seal_sha)
    seal = ref.read_json(seal_path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('mode') == 'full'
         and tuple(seal.get('branches', ())) == BRANCHES and seal.get('query_labels_read') is False
         and seal.get('evaluation_performed') is False and seal.get('formal_eligible') is False,
         'combination seal metadata mismatch')
    need(seal.get('inputs') == expected_inputs(ref, wrapper_sha), 'combination input identity mismatch')
    rows, files, norm = seal.get('scene_predictions'), seal.get('files'), seal.get('norm_run')
    need(isinstance(rows, list) and all(isinstance(row, dict) for row in rows)
         and tuple(row.get('scene') for row in rows) == SCENES and isinstance(files, dict),
         'combination scene inventory mismatch')
    need(seal.get('graph_member_sha256') == {row['scene']: row.get('graph_sha256') for row in rows},
         'combination graph inventory mismatch')
    need(isinstance(norm, dict) and norm.get('prediction_seal_path') == 'norm_run/prediction_seal.json'
         and norm.get('summary_path') == 'norm_run/summary.json'
         and files.get(norm['prediction_seal_path']) == norm.get('prediction_seal_sha256')
         and files.get(norm['summary_path']) == norm.get('summary_sha256'), 'norm run binding mismatch')
    verify_files(ref, root, seal, seal_sha)
    norm_root = Path(root) / 'norm_run'
    norm_summary, summary_sha = ref.verify_summary(norm_root, norm['prediction_seal_sha256'])
    need(summary_sha == norm['summary_sha256'], 'norm summary binding mismatch')
    norm_seal, norm_predictions = ref.verify_predictions(norm_root, norm['prediction_seal_sha256'], plan)
    expected = {'cost.json', norm['prediction_seal_path'], norm['summary_path']}
    expected.update('norm_run/' + name for name in norm_seal['files'])
    for name, digest in norm_seal['files'].items():
        need(files.get('norm_run/' + name) == digest, 'nested norm member binding mismatch: ' + name)
    predictions, costs, diagnostics = [], {}, {}
    for scene, row, (norm_ids, norm_pred) in zip(SCENES, rows, norm_predictions):
        n = row.get('points')
        paths = {kind: 'sidecar/' + prefix + scene + suffix for kind, prefix, suffix in
                 (('prediction', 'predictions_', '.npz'), ('unary', 'unary_', '.npz'),
                  ('sample', 'sample_', '.npz'), ('checks', 'checks_', '.json'), ('cost', 'cost_', '.json'))}
        digests = row.get('sha256')
        need(type(n) is int and n > 0 and len(norm_ids) == n and row.get('paths') == paths
             and isinstance(digests, dict) and set(digests) == set(paths)
             and all(digests[key] == files.get(name) for key, name in paths.items()),
             'combination scene member binding mismatch: ' + scene)
        expected.update(paths.values())
        with np.load(ref.sealed_path(root, paths['prediction']), allow_pickle=False) as data:
            need(len(data.files) == 4 and set(data.files) == {'scene', 'point_id', 'pred', 'branches'},
                 'combination prediction fields or duplicate members: ' + scene)
            name, ids, pred, branches = (data[key] for key in ('scene', 'point_id', 'pred', 'branches'))
            need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene,
                 'combination prediction scene mismatch: ' + scene)
            need(ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, norm_ids),
                 'combination point_id mismatch: ' + scene)
            need(pred.dtype == np.uint8 and pred.shape == (4, n) and np.all(pred < CLASSES)
                 and branches.dtype.kind == 'U' and branches.shape == (4,) and tuple(branches) == BRANCHES,
                 'combination prediction schema mismatch: ' + scene)
            need(np.array_equal(pred[0], norm_pred[0]) and np.array_equal(pred[1], norm_pred[2]),
                 'combination unary prediction differs from same-run norm worker: ' + scene)
            predictions.append((ids.copy(), pred.copy()))
        with np.load(ref.sealed_path(root, paths['unary']), allow_pickle=False) as data:
            need(len(data.files) == 4 and set(data.files) == {'scene', 'point_id', 'prob', 'views'},
                 'unary fields or duplicate members: ' + scene)
            name, ids, prob, views = (data[key] for key in ('scene', 'point_id', 'prob', 'views'))
            need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene
                 and ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, norm_ids)
                 and views.dtype.kind == 'U' and views.shape == (2,)
                 and tuple(views) == ('source', 'norm_entropy'), 'unary point axis/views mismatch: ' + scene)
            need(prob.dtype == np.float32 and prob.shape == (2, n, CLASSES)
                 and np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1))
                 and np.allclose(prob.sum(axis=2, dtype=np.float64), 1., atol=1e-5, rtol=0)
                 and np.array_equal(prob.argmax(axis=2), predictions[-1][1][:2]),
                 'unary probability/prediction mismatch: ' + scene)
        evidence = ref.read_json(ref.sealed_path(root, paths['checks']))
        need(evidence.get('query_labels_read') is False and evidence.get('raw_axis_identity') is True
             and evidence.get('graph_rebuilt') is False and evidence.get('graph_origin') == 'historical source features'
             and evidence.get('graph_member') == 'graph_' + scene + '.npz'
             and evidence.get('graph_sha256') == row.get('graph_sha256')
             and evidence.get('historical_comparison_role') == 'diagnostic only, not a parity gate',
             'combination graph evidence mismatch: ' + scene)
        diagnostics[scene] = evidence
        costs[scene] = ref.read_json(ref.sealed_path(root, paths['cost']))
        need(costs[scene].get('scene') == scene, 'combination cost scene mismatch: ' + scene)
    need(set(files) == expected, 'combination sealed file inventory mismatch')
    return seal, norm_seal, norm_summary, predictions, costs, diagnostics


def recheck(ref, root, seal, seal_sha, summary_sha, graph_root, graph_rows,
            plan, protocol, wrapper, wrapper_sha, reference, evaluator_sha):
    verify_files(ref, root, seal, seal_sha)
    norm = seal['norm_run']
    norm_root = Path(root) / 'norm_run'
    norm_seal = ref.read_json(ref.sealed_path(norm_root, 'prediction_seal.json'))
    ref.verify_sealed_files(norm_root, norm_seal, norm['prediction_seal_sha256'])
    bind(ref.sealed_path(norm_root, 'summary.json'), norm['summary_sha256'])
    bind(ref.sealed_path(root, 'summary.json'), summary_sha)
    verify_graph(ref, graph_root, graph_rows)
    for path, digest in ((plan, PLAN_SHA), (protocol, PROTOCOL_SHA), (wrapper, wrapper_sha),
                         (reference, REFERENCE_SHA), (__file__, evaluator_sha)):
        bind(path, digest)


def comparisons(index):
    if index == 3:
        return {'vs_source': 0, 'vs_norm_entropy': 1, 'vs_source_graph': 2}
    return {'vs_source': 0}


def evaluate(ref, plan, predictions, costs, mark_target):
    scene_cm = np.zeros((len(SCENES), len(BRANCHES), CLASSES, CLASSES), dtype=np.int64)
    scene_records, identities = {}, {}
    totals = [{key: None for key in comparisons(index)} for index in range(len(BRANCHES))]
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
            for key, reference_index in comparisons(index).items():
                changes = ref.transition(pred[index], pred[reference_index], target)
                result[key] = dict(reference_branch=BRANCHES[reference_index],
                                   delta_pp={metric: None if metrics[index][metric] is None or metrics[reference_index][metric] is None
                                             else metrics[index][metric] - metrics[reference_index][metric]
                                             for metric in ref.METRICS}, transition=changes)
                if totals[index][key] is None:
                    totals[index][key] = changes.copy()
                else:
                    for name, value in changes.items():
                        totals[index][key][name] += value
            arms[branch] = dict(metrics=metrics[index], comparisons=result)
        scene_records[scene] = dict(n_points=len(ids), target_present=ref.coverage(cms[0], len(ids)),
                                    branches=arms, prediction_cost=costs[scene],
                                    elapsed_seconds=time.monotonic() - tick)
    total_cm = scene_cm.sum(axis=0)
    need(total_cm[0].sum() > 0 and all(int(cm.sum()) == int(total_cm[0].sum()) for cm in total_cm),
         'empty or inconsistent evaluation')
    metrics = [ref.summarize(cm) for cm in total_cm]
    aggregate = {}
    for index, branch in enumerate(BRANCHES):
        aggregate[branch] = dict(metrics=metrics[index], comparisons={
            key: dict(reference_branch=BRANCHES[reference_index],
                      delta_pp={metric: None if metrics[index][metric] is None or metrics[reference_index][metric] is None
                                else metrics[index][metric] - metrics[reference_index][metric] for metric in ref.METRICS},
                      transition=totals[index][key]) for key, reference_index in comparisons(index).items()})
    result = dict(schema_version=1, stage='norm_graph_dev12', scenes=list(SCENES), branches=list(BRANCHES),
                  aggregate=aggregate, per_scene=scene_records, target_identity=identities,
                  target_present=ref.coverage(total_cm[0], sum(len(ids) for ids, _ in predictions)),
                  class_names=list(ref.CLASS_NAMES), raw_class_ids=list(ref.RAW_CLASS_IDS),
                  raw_class_id_semantics='segment200 contiguous index, not NYU ID',
                  zero_union_policy='zero_iou_in_all_class_macro',
                  present_class_policy='target_count_positive_auxiliary_only',
                  predictions_fully_sealed_before_target_read=True, labels_used_only_for_evaluation=True,
                  source_definition='same-run independent frozen extractor', historical_validation_exposure=True,
                  formal_eligible=False, auto_select_branch=False, decision='descriptive_only',
                  prediction_fit_count=12, evaluation_fit_count=0, source_seed=ref.SEED, device='cpu')
    return result, scene_cm, total_cm


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', required=True, choices=('full',))
    for key in ('prediction-dir', 'prediction-seal-sha256', 'scene-plan', 'protocol', 'wrapper',
                'wrapper-sha256', 'reference-evaluator', 'graph-prediction-dir', 'out-dir'):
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
    for path in (args.prediction_dir, args.scene_plan, args.protocol, args.wrapper, args.reference_evaluator,
                 args.graph_prediction_dir, __file__, DATA_ROOT):
        need(not overlaps(out, path), 'output overlaps input: ' + str(path))
    out.mkdir(parents=True, exist_ok=False)
    labels_read, error = [False], None
    try:
        evaluator_sha = sha(__file__)
        bind(args.scene_plan, PLAN_SHA)
        bind(args.protocol, PROTOCOL_SHA)
        bind(args.wrapper, args.wrapper_sha256)
        ref = load_reference(args.reference_evaluator)
        plan = ref.validate_plan(args.scene_plan)
        summary, summary_sha = verify_summary(ref, args.prediction_dir, args.prediction_seal_sha256)
        seal, norm_seal, norm_summary, predictions, costs, diagnostics = verify_combo(
            ref, args.prediction_dir, args.prediction_seal_sha256, plan, args.wrapper_sha256)
        verify_graph(ref, args.graph_prediction_dir, seal['scene_predictions'])
        recheck(ref, args.prediction_dir, seal, args.prediction_seal_sha256, summary_sha,
                args.graph_prediction_dir, seal['scene_predictions'], args.scene_plan, args.protocol,
                args.wrapper, args.wrapper_sha256, args.reference_evaluator, evaluator_sha)
        def mark_target():
            labels_read[0] = True
        result, scene_cm, total_cm = evaluate(ref, plan, predictions, costs, mark_target)
        for scene in SCENES:
            result['per_scene'][scene]['prediction_diagnostics'] = diagnostics[scene]
        recheck(ref, args.prediction_dir, seal, args.prediction_seal_sha256, summary_sha,
                args.graph_prediction_dir, seal['scene_predictions'], args.scene_plan, args.protocol,
                args.wrapper, args.wrapper_sha256, args.reference_evaluator, evaluator_sha)
        for identity in result['target_identity'].values():
            bind(identity['path'], identity['sha256_after'])
        result.update(prediction_seal_sha256=args.prediction_seal_sha256, prediction_summary_sha256=summary_sha,
                      prediction_inputs=seal['inputs'], norm_run=seal['norm_run'],
                      prediction_cost=ref.read_json(ref.sealed_path(args.prediction_dir, 'cost.json')),
                      norm_run_cost=ref.read_json(ref.sealed_path(args.prediction_dir, 'norm_run/cost.json')),
                      graph_construction_cost_scope='historical graph construction disclosed in prediction_cost, not zero',
                      prediction_elapsed_seconds=summary.get('elapsed_seconds'),
                      norm_run_elapsed_seconds=norm_summary.get('elapsed_seconds'),
                      wrapper_sha256=args.wrapper_sha256, reference_evaluator_sha256=REFERENCE_SHA,
                      evaluator_sha256=evaluator_sha, elapsed_seconds=time.monotonic() - started)
        ref.write_json(out / 'evaluation.json', result)
        with (out / 'confusion.npz').open('xb') as stream:
            np.savez(stream, scene_confusion=scene_cm, confusion=total_cm,
                     scenes=np.asarray(SCENES), branches=np.asarray(BRANCHES))
            stream.flush()
            os.fsync(stream.fileno())
        ref.write_json(out / 'evaluation_seal.json', dict(schema_version=1, status='sealed', stage='norm_graph_dev12',
                       prediction_seal_sha256=args.prediction_seal_sha256, prediction_summary_sha256=summary_sha,
                       prediction_inputs=seal['inputs'], norm_run=seal['norm_run'], evaluator_sha256=evaluator_sha,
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
