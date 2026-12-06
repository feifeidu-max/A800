#!/usr/bin/env python3
"""Evaluate the five sealed standard two-view branches on twelve development scenes."""
import time
_ENTRY = time.monotonic()
import argparse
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

BRANCHES = ('source', 'repeat0', 'rotate90', 'two0_vote', 'rotate_vote')
REFERENCE_SHA = 'bb1021c8b74cb11ec38cadcaf4143459b7289012155aa51796e2fc3b92a175db'
PROTOCOL_SHA = 'd603f22395a5025fffd949802b32d9546966b79603cdaf4f811c5eef548ce95f'
SOURCE_CACHE_SHA = '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'
BASELINE_SHA = '9b44c400a64587ab2cdf4f9e2e43ceb8abc892677b10ae3ae4f4a0920687c685'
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
    spec = importlib.util.spec_from_file_location('_standard_voting_reference_evaluator', path)
    need(spec is not None and spec.loader is not None, 'cannot load reference evaluator')
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    reference.BRANCHES = BRANCHES
    return reference


def comparison_indices(index):
    need(0 <= index < len(BRANCHES), 'branch index out of range')
    comparisons = {'vs_source': 0}
    if BRANCHES[index] == 'rotate_vote':
        comparisons['vs_two0_vote'] = 3
    return comparisons


def deltas(metrics, reference):
    return {key: None if metrics[key] is None or reference[key] is None
            else metrics[key] - reference[key] for key in METRICS}


def evaluate(plan, predictions, root, extractor, ref):
    need(len(plan['scenes']) == len(ref.SCENES) == len(predictions), 'complete scene predictions required')
    count = len(BRANCHES)
    scene_cm = np.zeros((len(ref.SCENES), count, ref.CLASSES, ref.CLASSES), dtype=np.int64)
    totals = [{name: None for name in comparison_indices(i)} for i in range(count)]
    scene_records, target_identity = {}, {}
    for scene_index, (row, pair) in enumerate(zip(plan['scenes'], predictions)):
        scene, (ids, pred) = row['scene'], pair
        need(scene == ref.SCENES[scene_index], 'evaluation scene order mismatch')
        target, target_identity[scene] = ref.read_target(root, scene, ids, extractor)
        cms = [ref.confusion(pred[i], target) for i in range(count)]
        scene_cm[scene_index] = cms
        metrics = [ref.summarize(cm) for cm in cms]
        arms = {}
        for index, branch in enumerate(BRANCHES):
            comparisons = {}
            for name, ref_index in comparison_indices(index).items():
                changes = ref.transition(pred[index], pred[ref_index], target)
                aggregate = totals[index][name]
                if aggregate is None:
                    totals[index][name] = changes.copy()
                else:
                    for key, value in changes.items():
                        aggregate[key] += value
                comparisons[name] = dict(reference_branch=BRANCHES[ref_index],
                                         delta_pp=deltas(metrics[index], metrics[ref_index]),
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
        for name, ref_index in comparison_indices(index).items():
            comparisons[name] = dict(reference_branch=BRANCHES[ref_index],
                                     delta_pp=deltas(metrics[index], metrics[ref_index]),
                                     transition=totals[index][name])
        aggregate[branch] = dict(metrics=metrics[index], comparisons=comparisons)
    result = dict(schema_version=1, stage='standard_two_view_voting_dev12',
                  scenes=list(ref.SCENES), branches=list(BRANCHES), aggregate=aggregate,
                  per_scene=scene_records, target_identity=target_identity,
                  class_names=list(extractor.CLASS_NAMES), raw_class_ids=list(map(int, extractor.RAW_CLASS_IDS)),
                  decision='descriptive_only', auto_select_branch=False, formal_eligible=False,
                  historical_validation_exposure=True, labels_used_only_for_evaluation=True,
                  predictions_fully_sealed_before_target_read=True, source_seed=20261106,
                  secondview_seed=20261107, formal_dual_source_seed_evaluation=False,
                  zero_union_policy='zero_iou_in_all_class_macro',
                  present_class_policy='target_count_positive_auxiliary_only',
                  limitations=['Twelve historically exposed validation-development scenes, not blind validation.',
                               'One shared first source pass and one second-view seed are not formal dual-source-seed evaluation.',
                               'repeat0 and rotate90 are descriptive; no branch is selected using query labels.'])
    return result, scene_cm, total_cm


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('prediction-dir', 'prediction-seal-sha256', 'scene-plan', 'scene-plan-sha256', 'data-root',
                 'extractor', 'extractor-sha256', 'protocol', 'protocol-sha256', 'worker-sha256', 'out-dir',
                 'reference-evaluator', 'reference-evaluator-sha256'):
        ap.add_argument('--' + name, required=True)
    return ap


def verify_sealed_files(ref, root, seal, expected_seal):
    need(sha(Path(root) / 'prediction_seal.json') == expected_seal, 'prediction seal changed')
    for name, digest in seal['files'].items():
        need(ref.valid_sha(digest) and sha(ref.sealed_path(root, name)) == digest,
             'sealed prediction changed: ' + name)
    need(sha(Path(root) / 'prediction_seal.json') == expected_seal, 'prediction seal changed')


def run(args, out, started, ref):
    need(args.protocol_sha256 == PROTOCOL_SHA and sha(args.protocol) == PROTOCOL_SHA, 'fixed protocol SHA mismatch')
    need(ref.valid_sha(args.worker_sha256) and sha(__file__) == args.worker_sha256, 'evaluator SHA mismatch')
    need(args.reference_evaluator_sha256 == REFERENCE_SHA and sha(args.reference_evaluator) == REFERENCE_SHA,
         'fixed reference evaluator SHA mismatch')
    plan = ref.validate_plan(args.scene_plan, args.scene_plan_sha256, args.data_root)
    extractor = ref.load_extractor(args.extractor, args.extractor_sha256)
    seal, predictions = ref.verify_predictions(args.prediction_dir, args.prediction_seal_sha256,
                                                args.scene_plan_sha256, plan)
    inputs = seal.get('inputs', {})
    need(inputs.get('protocol') == PROTOCOL_SHA and inputs.get('source_cache') == SOURCE_CACHE_SHA
         and inputs.get('baseline_predictions') == BASELINE_SHA and ref.valid_sha(inputs.get('view_cache'))
         and ref.valid_sha(inputs.get('worker')) and seal.get('query_labels_read') is False
         and seal.get('query_targets_read') is False and seal.get('evaluation_performed') is False,
         'prediction provenance mismatch')
    verify_sealed_files(ref, args.prediction_dir, seal, args.prediction_seal_sha256)
    result, scene_cm, total_cm = evaluate(plan, predictions, args.data_root, extractor, ref)
    verify_sealed_files(ref, args.prediction_dir, seal, args.prediction_seal_sha256)
    need(sha(args.scene_plan) == args.scene_plan_sha256 and sha(args.extractor) == args.extractor_sha256
         and sha(args.protocol) == PROTOCOL_SHA and sha(__file__) == args.worker_sha256
         and sha(args.reference_evaluator) == REFERENCE_SHA, 'sealed evaluation identity changed')
    for identity in result['target_identity'].values():
        need(sha(identity['path']) == identity['sha256_after'], 'target changed during evaluation')
    result.update(prediction_seal_sha256=args.prediction_seal_sha256, scene_plan_sha256=args.scene_plan_sha256,
                  extractor_sha256=args.extractor_sha256, protocol_sha256=PROTOCOL_SHA,
                  evaluator_sha256=args.worker_sha256, reference_evaluator_sha256=REFERENCE_SHA,
                  elapsed_seconds=time.monotonic() - started, inner_seconds=INNER, outer_seconds=OUTER,
                  cpu_threads=4, device='cpu')
    need(time.monotonic() - started < INNER, 'evaluation budget exceeded before sealing')
    ref.write_json(out / 'evaluation.json', result)
    with (out / 'confusion.npz').open('xb') as stream:
        np.savez(stream, scene_confusion=scene_cm, confusion=total_cm,
                 scenes=np.asarray(ref.SCENES), branches=np.asarray(BRANCHES))
    ref.write_json(out / 'evaluation_seal.json', dict(schema_version=1, status='sealed',
                   stage='standard_two_view_voting_dev12', prediction_seal_sha256=args.prediction_seal_sha256,
                   scene_plan_sha256=args.scene_plan_sha256, extractor_sha256=args.extractor_sha256,
                   protocol_sha256=PROTOCOL_SHA, evaluator_sha256=args.worker_sha256,
                   reference_evaluator_sha256=REFERENCE_SHA,
                   files={name: sha(out / name) for name in ('evaluation.json', 'confusion.npz')}))
    return result


def main(argv=None):
    started = _ENTRY if argv is None else time.monotonic()
    args = parser().parse_args(argv)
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
                   elapsed_seconds=time.monotonic() - started, formal_eligible=False)
    if error is not None:
        summary['error'] = dict(type=type(error).__name__, message=str(error),
                                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    else:
        summary['evaluation_seal_sha256'] = sha(out / 'evaluation_seal.json')
    tmp = out / 'summary.json.tmp'
    with tmp.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    os.replace(tmp, out / 'summary.json')
    return 0 if error is None else 2 if isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
