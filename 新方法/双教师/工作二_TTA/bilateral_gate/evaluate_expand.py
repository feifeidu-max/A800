#!/usr/bin/env python3
"""Evaluate sealed RGB bilateral-gate predictions on 24 exposed development rooms."""
import time
_ENTRY = time.monotonic()
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import traceback

sys.dont_write_bytecode = True
import numpy as np

BASE_EVALUATOR_PATH = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
                           'work2_bilateral_gate_20261107/code_evaluate_v1/evaluate.py')
BASE_EVALUATOR_SHA = '0fcf5f8e2df26e6a392867074ac9df87f326f3ac120e7503117f9c1fc165287f'
REFERENCE_SHA = 'bb1021c8b74cb11ec38cadcaf4143459b7289012155aa51796e2fc3b92a175db'
PLAN_SHA = '3a1abca0cca11ed98ccf27d9c9aeb61b4bd7423a5c4d356f9e3086c79fb451f3'
SOURCE_CACHE_SHA = 'd11e1005fdc1243b9a9bfaba1f5a0c0e626786601b1de6f7089c86efcb946683'
GRAPH_PREDICTIONS_SHA = '1ddbf0847d6b6671199a04665b6d624e93008d105080535f020959186d585f1a'
OPERATORS_SHA = 'f22af85a3b77b53b8e884c2a07d561d82fe1fa475878d620b9643dff046d0dd8'
REFERENCE_OPERATORS_SHA = '517789a44b4019cdb45c75d5eaf648ef2eab7d3abea6bea06b00acc815f9468e'
BRANCHES = ('source', 'ungated_l2_t10', 'rgb_gate_l2_t10')
SCENES = ('scene0086_00', 'scene0088_00', 'scene0095_00', 'scene0100_00',
          'scene0131_00', 'scene0139_00', 'scene0144_00', 'scene0146_00',
          'scene0149_00', 'scene0153_00', 'scene0164_00', 'scene0169_00',
          'scene0187_00', 'scene0193_00', 'scene0196_00', 'scene0203_00',
          'scene0207_00', 'scene0208_00', 'scene0217_00', 'scene0221_00',
          'scene0222_00', 'scene0231_00', 'scene0246_00', 'scene0249_00')
STAGE = 'bilateral_rgb_gate_dev24'
INNER, OUTER = 120, 150


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_base():
    need(sha(BASE_EVALUATOR_PATH) == BASE_EVALUATOR_SHA, 'fixed base evaluator SHA mismatch')
    spec = importlib.util.spec_from_file_location('_bilateral_gate_fixed_evaluator', BASE_EVALUATOR_PATH)
    need(spec is not None and spec.loader is not None, 'cannot load base evaluator')
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    need(base.BRANCHES == BRANCHES and sha(BASE_EVALUATOR_PATH) == BASE_EVALUATOR_SHA,
         'fixed base evaluator changed')
    return base


def load_reference(base, path, expected):
    ref = base.load_reference(path, expected)
    ref.SCENES = SCENES
    ref.PLAN_SHA = PLAN_SHA
    return ref


def verify_prediction_summary(root, expected_seal, ref):
    path = Path(root) / 'summary.json'
    need(not path.is_symlink() and path.is_file(), 'missing prediction summary')
    before = sha(path)
    summary = ref.read_json(path)
    need(sha(path) == before, 'prediction summary changed while reading')
    need(summary.get('status') == 'completed' and summary.get('completed') is True
         and type(summary.get('scene_count')) is int and summary['scene_count'] == len(SCENES)
         and type(summary.get('fit_count')) is int and summary['fit_count'] == 0
         and summary.get('query_labels_read') is False
         and summary.get('prediction_seal_sha256') == expected_seal,
         'prediction summary identity mismatch')
    return before


def verify_provenance(seal, scene_plan_sha, protocol_sha, ref):
    inputs = seal.get('inputs')
    need(isinstance(inputs, dict), 'prediction provenance mismatch')
    expected = dict(scene_plan=scene_plan_sha, source_cache=SOURCE_CACHE_SHA,
                    graph_predictions=GRAPH_PREDICTIONS_SHA, operators=OPERATORS_SHA,
                    reference_operators=REFERENCE_OPERATORS_SHA, protocol=protocol_sha)
    need(all(inputs.get(key) == value for key, value in expected.items())
         and ref.valid_sha(inputs.get('worker')) and seal.get('query_labels_read') is False
         and seal.get('query_targets_read') is False and seal.get('evaluation_performed') is False,
         'prediction provenance mismatch')


def evaluate(plan, predictions, root, extractor, ref, base):
    need(len(plan['scenes']) == len(ref.SCENES) == len(predictions) == len(SCENES) == 24,
         'complete scene predictions required')
    count = len(BRANCHES)
    scene_cm = np.zeros((len(SCENES), count, ref.CLASSES, ref.CLASSES), dtype=np.int64)
    totals = [{name: None for name in base.comparison_indices(i)} for i in range(count)]
    scene_records, target_identity = {}, {}
    for scene_index, (row, pair) in enumerate(zip(plan['scenes'], predictions)):
        scene, (ids, pred) = row['scene'], pair
        need(scene == SCENES[scene_index], 'evaluation scene order mismatch')
        target, target_identity[scene] = ref.read_target(root, scene, ids, extractor)
        cms = [ref.confusion(pred[i], target) for i in range(count)]
        scene_cm[scene_index] = cms
        metrics = [ref.summarize(cm) for cm in cms]
        arms = {}
        for index, branch in enumerate(BRANCHES):
            comparisons = {}
            for name, ref_index in base.comparison_indices(index).items():
                changes = ref.transition(pred[index], pred[ref_index], target)
                aggregate = totals[index][name]
                if aggregate is None:
                    totals[index][name] = changes.copy()
                else:
                    for key, value in changes.items():
                        aggregate[key] += value
                comparisons[name] = dict(reference_branch=BRANCHES[ref_index],
                                         delta_pp=base.deltas(metrics[index], metrics[ref_index]),
                                         transition=changes)
            arms[branch] = dict(metrics=metrics[index], comparisons=comparisons)
        scene_records[scene] = dict(n_points=len(ids), branches=arms)
    total_cm = scene_cm.sum(0)
    need(total_cm[0].sum() > 0 and np.array_equal(total_cm.sum((1, 2)),
         np.repeat(total_cm[0].sum(), count)), 'empty or inconsistent evaluation')
    metrics = [ref.summarize(cm) for cm in total_cm]
    aggregate = {}
    for index, branch in enumerate(BRANCHES):
        comparisons = {}
        for name, ref_index in base.comparison_indices(index).items():
            comparisons[name] = dict(reference_branch=BRANCHES[ref_index],
                                     delta_pp=base.deltas(metrics[index], metrics[ref_index]),
                                     transition=totals[index][name])
        aggregate[branch] = dict(metrics=metrics[index], comparisons=comparisons)
    result = dict(schema_version=1, stage=STAGE, scenes=list(SCENES), branches=list(BRANCHES),
                  aggregate=aggregate, per_scene=scene_records, target_identity=target_identity,
                  class_names=list(extractor.CLASS_NAMES), raw_class_ids=list(map(int, extractor.RAW_CLASS_IDS)),
                  decision='descriptive_only', auto_select_branch=False, formal_eligible=False,
                  historical_validation_exposure=True, labels_used_only_for_evaluation=True,
                  predictions_fully_sealed_before_target_read=True, fit_count=0,
                  source_seed=20261106, residual_feature_seeds=[],
                  formal_dual_source_seed_evaluation=False,
                  zero_union_policy='zero_iou_in_all_class_macro',
                  present_class_policy='target_count_positive_auxiliary_only',
                  limitations=['Twenty-four historically exposed development rooms are not blind validation.',
                               'One source seed is not formal dual-source-seed evaluation.',
                               'No candidate is selected or fitted using query labels.',
                               'This sparse RGB bilateral gate is not a full dense CRF reproduction.'])
    return result, scene_cm, total_cm


def run(args, out, started, ref, base):
    need(args.scene_plan_sha256 == PLAN_SHA and sha(args.scene_plan) == PLAN_SHA,
         'fixed scene plan SHA mismatch')
    need(ref.valid_sha(args.protocol_sha256) and sha(args.protocol) == args.protocol_sha256,
         'protocol SHA mismatch')
    need(ref.valid_sha(args.worker_sha256) and sha(__file__) == args.worker_sha256, 'evaluator SHA mismatch')
    need(args.reference_evaluator_sha256 == REFERENCE_SHA and sha(args.reference_evaluator) == REFERENCE_SHA,
         'fixed reference evaluator SHA mismatch')
    need(sha(BASE_EVALUATOR_PATH) == BASE_EVALUATOR_SHA, 'fixed base evaluator SHA mismatch')
    plan = ref.validate_plan(args.scene_plan, args.scene_plan_sha256, args.data_root)
    extractor = ref.load_extractor(args.extractor, args.extractor_sha256)
    summary_sha = verify_prediction_summary(args.prediction_dir, args.prediction_seal_sha256, ref)
    seal, predictions = ref.verify_predictions(args.prediction_dir, args.prediction_seal_sha256,
                                                args.scene_plan_sha256, plan)
    verify_provenance(seal, args.scene_plan_sha256, args.protocol_sha256, ref)
    base.verify_sealed_files(ref, args.prediction_dir, seal, args.prediction_seal_sha256)
    need(sha(Path(args.prediction_dir) / 'summary.json') == summary_sha, 'prediction summary changed')
    result, scene_cm, total_cm = evaluate(plan, predictions, args.data_root, extractor, ref, base)
    base.verify_sealed_files(ref, args.prediction_dir, seal, args.prediction_seal_sha256)
    need(sha(Path(args.prediction_dir) / 'summary.json') == summary_sha
         and sha(args.scene_plan) == args.scene_plan_sha256 and sha(args.extractor) == args.extractor_sha256
         and sha(args.protocol) == args.protocol_sha256 and sha(__file__) == args.worker_sha256
         and sha(args.reference_evaluator) == REFERENCE_SHA and sha(BASE_EVALUATOR_PATH) == BASE_EVALUATOR_SHA,
         'sealed evaluation identity changed')
    for identity in result['target_identity'].values():
        need(sha(identity['path']) == identity['sha256_after'], 'target changed during evaluation')
    result.update(prediction_seal_sha256=args.prediction_seal_sha256, prediction_summary_sha256=summary_sha,
                  prediction_inputs=seal['inputs'], scene_plan_sha256=args.scene_plan_sha256,
                  extractor_sha256=args.extractor_sha256, protocol_sha256=args.protocol_sha256,
                  evaluator_sha256=args.worker_sha256, reference_evaluator_sha256=REFERENCE_SHA,
                  base_evaluator_sha256=BASE_EVALUATOR_SHA, elapsed_seconds=time.monotonic() - started,
                  inner_seconds=INNER, outer_seconds=OUTER, cpu_threads=4, device='cpu')
    need(time.monotonic() - started < INNER, 'evaluation budget exceeded before sealing')
    ref.write_json(out / 'evaluation.json', result)
    with (out / 'confusion.npz').open('xb') as stream:
        np.savez(stream, scene_confusion=scene_cm, confusion=total_cm,
                 scenes=np.asarray(SCENES), branches=np.asarray(BRANCHES))
    ref.write_json(out / 'evaluation_seal.json', dict(schema_version=1, status='sealed', stage=STAGE,
                   prediction_seal_sha256=args.prediction_seal_sha256, prediction_summary_sha256=summary_sha,
                   scene_plan_sha256=args.scene_plan_sha256, extractor_sha256=args.extractor_sha256,
                   protocol_sha256=args.protocol_sha256, evaluator_sha256=args.worker_sha256,
                   reference_evaluator_sha256=REFERENCE_SHA, base_evaluator_sha256=BASE_EVALUATOR_SHA,
                   files={name: sha(out / name) for name in ('evaluation.json', 'confusion.npz')}))
    return result


def main(argv=None):
    started = _ENTRY if argv is None else time.monotonic()
    base = load_base()
    args = base.parser().parse_args(argv)
    out, prediction_dir, root = Path(args.out_dir).resolve(), Path(args.prediction_dir).resolve(), Path(args.data_root).resolve()
    need(not (out == prediction_dir or prediction_dir in out.parents or out == root or root in out.parents),
         'output must be outside prediction and data inputs')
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
        ref = load_reference(base, args.reference_evaluator, args.reference_evaluator_sha256)
        with ref.cpu_four():
            run(args, out, started, ref, base)
        if expired.is_set() or time.monotonic() - started >= INNER:
            raise TimeoutError('fixed 120-second evaluator budget exceeded')
    except BaseException as problem:
        error = TimeoutError('fixed 120-second evaluator budget exceeded') if expired.is_set() else problem
        error.__traceback__ = problem.__traceback__
    finally:
        timer.cancel()
    summary = dict(status='completed' if error is None else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                   completed=error is None, decision='descriptive_only' if error is None else 'error',
                   elapsed_seconds=time.monotonic() - started, formal_eligible=False,
                   prediction_seal_sha256=args.prediction_seal_sha256)
    if error is not None:
        summary['error'] = dict(type=type(error).__name__, message=str(error),
                                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    else:
        summary.update(scene_count=24, fit_count=0, query_labels_read=True,
                       evaluation_seal_sha256=sha(out / 'evaluation_seal.json'))
    tmp = out / 'summary.json.tmp'
    with tmp.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    os.replace(tmp, out / 'summary.json')
    return 0 if error is None else 2 if isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
