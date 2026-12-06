#!/usr/bin/env python3
"""Evaluate three sealed sparse-neighborhood branches on 24 confirmation rooms."""
import time
_ENTRY = time.monotonic()
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import threading
import traceback

import numpy as np

sys.dont_write_bytecode = True
REFERENCE_SHA = 'bb1021c8b74cb11ec38cadcaf4143459b7289012155aa51796e2fc3b92a175db'
PLAN_SHA = '3a1abca0cca11ed98ccf27d9c9aeb61b4bd7423a5c4d356f9e3086c79fb451f3'
SELECTION_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
BRANCHES = ('source', 'source__l2_t1', 'source__l2_t10')
METRICS = ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy')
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


def load_reference(path, expected):
    need(expected == REFERENCE_SHA and sha(path) == REFERENCE_SHA,
         'fixed reference evaluator SHA mismatch')
    source = Path(path).read_bytes()
    need(hashlib.sha256(source).hexdigest() == REFERENCE_SHA,
         'fixed reference evaluator changed while loading')
    spec = importlib.util.spec_from_file_location('_sparse_confirmation_frozen_evaluator', path)
    need(spec is not None and spec.loader is not None, 'cannot load reference evaluator')
    reference = importlib.util.module_from_spec(spec)
    # Execute the verified bytes, never a possibly stale cached bytecode file.
    exec(compile(source, str(path), 'exec'), reference.__dict__)
    reference.BRANCHES = BRANCHES
    return reference


def confirmation_scenes(plan):
    need(isinstance(plan, dict) and plan.get('confirmation_role') == 'disjoint_from_selection'
         and plan.get('selection_plan_sha256') == SELECTION_SHA, 'confirmation plan identity')
    need(plan.get('labels_read') is False and plan.get('selection_used_labels') is False
         and plan.get('selection_used_predictions') is False, 'confirmation plan must be label-free')
    rows = plan.get('scenes')
    need(isinstance(rows, list) and len(rows) == 24 and all(isinstance(row, dict) for row in rows),
         'confirmation scene inventory')
    scenes = tuple(row.get('scene') for row in rows)
    rooms = tuple(row.get('physical_room') for row in rows)
    need(all(isinstance(scene, str) and re.fullmatch(r'scene\d{4}_\d{2}', scene) for scene in scenes)
         and all(room == scene[:9] for room, scene in zip(rooms, scenes))
         and len(set(scenes)) == len(set(rooms)) == 24, 'confirmation physical room identity')
    excluded = []
    for name, count in (('support', 191), ('locked', 7), ('selection', 12)):
        values = plan.get('excluded_' + name + '_rooms')
        need(isinstance(values, list) and len(values) == count
             and all(isinstance(room, str) and re.fullmatch(r'scene\d{4}', room) for room in values)
             and len(set(values)) == count, 'confirmation ' + name + ' exclusion inventory')
        excluded.extend(values)
    need(not set(rooms).intersection(excluded), 'confirmation rooms overlap exclusions')
    return scenes


def bind_plan(path, expected, data_root, ref):
    need(expected == PLAN_SHA and sha(path) == PLAN_SHA, 'fixed confirmation plan SHA mismatch')
    with Path(path).open(encoding='utf-8') as stream:
        plan = json.load(stream)
    scenes = confirmation_scenes(plan)
    ref.SCENES, ref.PLAN_SHA, ref.BRANCHES = scenes, PLAN_SHA, BRANCHES
    validated = ref.validate_plan(path, expected, data_root)
    need(validated == plan and confirmation_scenes(validated) == scenes and sha(path) == PLAN_SHA,
         'confirmation plan changed while validating')
    return validated


def prediction_summary(root, seal_sha, ref):
    path = ref.sealed_path(root, 'summary.json')
    before = sha(path)
    with path.open(encoding='utf-8') as stream:
        summary = json.load(stream)
    need(sha(path) == before and summary.get('completed') is True
         and type(summary.get('scene_count')) is int and summary['scene_count'] == 24
         and type(summary.get('fit_count')) is int and summary['fit_count'] == 0
         and summary.get('query_labels_read') is False
         and summary.get('prediction_seal_sha256') == seal_sha,
         'complete no-label prediction summary required')
    return before


def comparison_indices(index):
    need(type(index) is int and 0 <= index < len(BRANCHES), 'invalid branch index')
    result = {'versus_source': 0}
    if index == 2:
        result['versus_one_hop_same_lambda'] = 1
    return result


def deltas(metrics, reference):
    return {key: None if metrics[key] is None or reference[key] is None else metrics[key] - reference[key]
            for key in METRICS}


def evaluate(plan, predictions, root, extractor, ref):
    need(len(plan['scenes']) == len(ref.SCENES) == len(predictions) == 24
         and tuple(row['scene'] for row in plan['scenes']) == ref.SCENES
         and ref.BRANCHES == BRANCHES and ref.CLASSES == 57, 'complete fixed predictions required')
    n_branches = len(BRANCHES)
    scene_cm = np.zeros((24, n_branches, 57, 57), dtype=np.int64)
    totals = [{name: None for name in comparison_indices(index)} for index in range(n_branches)]
    scene_records, target_identity = {}, {}
    for scene_index, (row, pair) in enumerate(zip(plan['scenes'], predictions)):
        scene, (ids, pred) = row['scene'], pair
        target, target_identity[scene] = ref.read_target(root, scene, ids, extractor)
        cms = [ref.confusion(pred[index], target) for index in range(n_branches)]
        scene_cm[scene_index] = cms
        metrics = [ref.summarize(cm) for cm in cms]
        arms = {}
        for index, branch in enumerate(BRANCHES):
            comparisons = {}
            for name, reference_index in comparison_indices(index).items():
                changes = ref.transition(pred[index], pred[reference_index], target)
                aggregate = totals[index][name]
                if aggregate is None:
                    totals[index][name] = changes.copy()
                else:
                    for key, value in changes.items():
                        aggregate[key] += value
                comparisons[name] = dict(reference_branch=BRANCHES[reference_index],
                                         delta_pp=deltas(metrics[index], metrics[reference_index]),
                                         transition=changes)
            arms[branch] = dict(metrics=metrics[index], comparisons=comparisons)
        scene_records[scene] = dict(n_points=len(ids), branches=arms)
    total_cm = scene_cm.sum(0)
    need(total_cm[0].sum() > 0 and np.array_equal(total_cm.sum((1, 2)),
         np.repeat(total_cm[0].sum(), n_branches)), 'empty or inconsistent evaluation')
    metrics = [ref.summarize(cm) for cm in total_cm]
    aggregate = {}
    for index, branch in enumerate(BRANCHES):
        comparisons = {}
        for name, reference_index in comparison_indices(index).items():
            comparisons[name] = dict(reference_branch=BRANCHES[reference_index],
                                     delta_pp=deltas(metrics[index], metrics[reference_index]),
                                     transition=totals[index][name])
        aggregate[branch] = dict(metrics=metrics[index], comparisons=comparisons)
    result = dict(schema_version=1, stage='sparse_confirmation_24_scenes',
                  scenes=list(ref.SCENES), branches=list(BRANCHES), aggregate=aggregate,
                  per_scene=scene_records, target_identity=target_identity,
                  class_names=list(extractor.CLASS_NAMES), raw_class_ids=list(map(int, extractor.RAW_CLASS_IDS)),
                  decision='descriptive_only', auto_select_branch=False, formal_eligible=False,
                  labels_used_only_for_evaluation=True, predictions_fully_sealed_before_target_read=True,
                  source_model_seed=20261106, residual_feature_seeds=[],
                  zero_union_policy='zero_iou_in_all_class_macro',
                  present_class_policy='target_count_positive_auxiliary_only',
                  limitations=['Twenty-four confirmation rooms are separate from the twelve selection rooms.',
                               'Historical validation exposure precludes a fully blind evaluation.',
                               'This is not full 312-scene validation or formal dual-source-seed evaluation.',
                               'All three fixed branches are reported without automatic selection or GT-based training.'])
    return result, scene_cm, total_cm


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('prediction-dir', 'prediction-seal-sha256', 'scene-plan', 'scene-plan-sha256', 'data-root',
                 'extractor', 'extractor-sha256', 'protocol', 'protocol-sha256', 'worker-sha256', 'out-dir',
                 'reference-evaluator', 'reference-evaluator-sha256'):
        ap.add_argument('--' + name, required=True)
    return ap


def write_json(path, data):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def run(args, out, started, ref):
    need(ref.valid_sha(args.protocol_sha256) and sha(args.protocol) == args.protocol_sha256, 'protocol SHA mismatch')
    need(ref.valid_sha(args.worker_sha256) and sha(__file__) == args.worker_sha256, 'evaluator SHA mismatch')
    need(args.reference_evaluator_sha256 == REFERENCE_SHA and sha(args.reference_evaluator) == REFERENCE_SHA,
         'fixed reference evaluator SHA mismatch')
    plan = bind_plan(args.scene_plan, args.scene_plan_sha256, args.data_root, ref)
    extractor = ref.load_extractor(args.extractor, args.extractor_sha256)
    summary_sha = prediction_summary(args.prediction_dir, args.prediction_seal_sha256, ref)
    seal, predictions = ref.verify_predictions(args.prediction_dir, args.prediction_seal_sha256,
                                               args.scene_plan_sha256, plan)

    def verify_inputs():
        need(sha(Path(args.prediction_dir) / 'prediction_seal.json') == args.prediction_seal_sha256
             and sha(ref.sealed_path(args.prediction_dir, 'summary.json')) == summary_sha
             and sha(args.scene_plan) == args.scene_plan_sha256 and sha(args.extractor) == args.extractor_sha256
             and sha(args.protocol) == args.protocol_sha256 and sha(__file__) == args.worker_sha256
             and sha(args.reference_evaluator) == REFERENCE_SHA, 'sealed evaluation identity changed')
        for name, digest in seal['files'].items():
            need(sha(ref.sealed_path(args.prediction_dir, name)) == digest,
                 'sealed prediction changed during evaluation: ' + name)

    verify_inputs()
    result, scene_cm, total_cm = evaluate(plan, predictions, args.data_root, extractor, ref)
    verify_inputs()
    result.update(prediction_seal_sha256=args.prediction_seal_sha256, prediction_summary_sha256=summary_sha,
                  scene_plan_sha256=args.scene_plan_sha256, extractor_sha256=args.extractor_sha256,
                  protocol_sha256=args.protocol_sha256, evaluator_sha256=args.worker_sha256,
                  reference_evaluator_sha256=REFERENCE_SHA, elapsed_seconds=time.monotonic() - started,
                  inner_seconds=INNER, outer_seconds=OUTER, cpu_threads=4, device='cpu')
    write_json(out / 'evaluation.json', result)
    with (out / 'confusion.npz').open('xb') as stream:
        np.savez(stream, scene_confusion=scene_cm, confusion=total_cm,
                 scenes=np.asarray(ref.SCENES), branches=np.asarray(BRANCHES))
    verify_inputs()
    write_json(out / 'evaluation_seal.json', dict(schema_version=1, status='sealed',
               prediction_seal_sha256=args.prediction_seal_sha256, prediction_summary_sha256=summary_sha,
               scene_plan_sha256=args.scene_plan_sha256, extractor_sha256=args.extractor_sha256,
               protocol_sha256=args.protocol_sha256, evaluator_sha256=args.worker_sha256,
               reference_evaluator_sha256=REFERENCE_SHA,
               files={name: sha(out / name) for name in ('evaluation.json', 'confusion.npz')}))
    return result


def main(argv=None):
    started = _ENTRY if argv is None else time.monotonic()
    args = parser().parse_args(argv)
    out, prediction_dir, root = (Path(args.out_dir).resolve(), Path(args.prediction_dir).resolve(),
                                 Path(args.data_root).resolve())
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
        ref = load_reference(args.reference_evaluator, args.reference_evaluator_sha256)
        with ref.cpu_four():
            run(args, out, started, ref)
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
