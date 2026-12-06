#!/usr/bin/env python3
"""CPU evaluation helpers for the registered feature preprocessing runs."""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import threading
import time
import traceback
from pathlib import Path

START = time.monotonic()
sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '4'
import numpy as np

BRANCHES = ('source', 'zero_update', 'original_linear', 'l2_linear', 'cl2_linear', 'support_selected')
VARIANTS = ('raw', 'l2', 'cl2')
VARIANT_BRANCH = dict(raw='original_linear', l2='l2_linear', cl2='cl2_linear')
SEEDS = (20261106, 20261107)
CLASSES = 57
STAGE = 'feature_preprocess_registered_rng2'


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def check():
    if time.monotonic() - START >= 600:
        raise TimeoutError('evaluation inner budget exceeded')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def bind(path, digest):
    need(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest), 'invalid SHA-256')
    need(sha(path) == digest, 'SHA mismatch: ' + str(path))


def finite_number(value):
    return type(value) in (int, float) and np.isfinite(value)


def validate_branch_evidence(pred, prob, row, checks, selection):
    """Validate saved sample, invalid-row fallbacks and exact branch evidence."""
    n = row['points']
    m = min(16, n)
    need(pred.dtype == np.uint8 and pred.shape == (6, n) and np.all(pred < CLASSES), 'prediction axis')
    need(prob.dtype == np.float32 and prob.shape == (6, m, CLASSES) and np.isfinite(prob).all()
         and np.all((prob >= 0) & (prob <= 1))
         and np.allclose(prob.sum(axis=2, dtype=np.float64), 1, rtol=0, atol=1e-5)
         and np.array_equal(prob.argmax(axis=2), pred[:, :m]), 'sample identity')
    need(np.array_equal(pred[0], pred[1]) and prob[0].tobytes() == prob[1].tobytes(), 'source zero mismatch')
    adapter = checks.get('adapter_checks', {})
    need(adapter.get('source_zero_exact') is True and adapter.get('source_zero_argmax_equal') is True,
         'source zero evidence')
    invalid, by_variant = adapter.get('invalid_feature_rows'), adapter.get('invalid_rows_by_variant')
    need(isinstance(invalid, list) and all(type(i) is int and 0 <= i < n for i in invalid)
         and invalid == sorted(set(invalid))
         and adapter.get('invalid_feature_count') == row.get('invalid_feature_count') == len(invalid)
         and isinstance(by_variant, dict) and set(by_variant) == set(VARIANTS), 'invalid feature inventory')
    hashes = checks.get('probability_sha256')
    need(isinstance(hashes, dict) and set(hashes) == set(BRANCHES)
         and all(isinstance(v, str) and re.fullmatch(r'[0-9a-f]{64}', v) for v in hashes.values())
         and hashes['source'] == hashes['zero_update']
         and checks.get('probability_hash_format') == dict(algorithm='sha256', dtype='float32',
             byte_order='little', order='C', shape=[n, CLASSES]), 'probability hash identity')
    scores = adapter.get('cpu_gpu_score_max_abs')
    need(isinstance(scores, dict) and set(scores) == set(VARIANTS), 'score comparison inventory')
    for variant, branch in VARIANT_BRANCH.items():
        rows = by_variant[variant]
        need(isinstance(rows, list) and all(type(i) is int and 0 <= i < n for i in rows)
             and len(set(rows)) == len(rows) and set(invalid).issubset(rows)
             and (variant != 'raw' or set(rows) == set(invalid)), 'variant invalid rows')
        idx, first = BRANCHES.index(branch), [i for i in rows if i < m]
        need(np.array_equal(pred[idx, rows], pred[0, rows])
             and prob[idx, first].tobytes() == prob[0, first].tobytes(), 'variant invalid fallback')
        value = scores[variant]
        need((value is None and (selection['variants'][variant]['alpha'] == 0
                                 or set(range(m)).issubset(rows)))
             or (finite_number(value) and 0 <= value <= 1e-8), 'CPU GPU score mismatch')
        if selection['variants'][variant]['alpha'] == 0:
            need(hashes[branch] == hashes['source'] and np.array_equal(pred[idx], pred[0])
                 and prob[idx].tobytes() == prob[0].tobytes(), 'zero alpha branch')
    winner = selection['winner']
    selected = 'source' if winner['alpha'] == 0 else VARIANT_BRANCH[winner['variant']]
    idx = BRANCHES.index(selected)
    need(adapter.get('selected_branch') == selected and adapter.get('selected_exact') is True
         and hashes['support_selected'] == hashes[selected] and np.array_equal(pred[5], pred[idx])
         and prob[5].tobytes() == prob[idx].tobytes(), 'selected branch mismatch')


def comparison(ref, metrics, reference, transition, index):
    return dict(reference_branch=BRANCHES[index], delta_pp={
        k: None if metrics[k] is None or reference[k] is None else metrics[k] - reference[k]
        for k in ref.METRICS}, transition=transition)


def evaluate(ref, plan, predictions, mark_target, registration, scene_count=312):
    rows = plan['scenes']
    need(len(rows) == scene_count and len(predictions) == 2
         and all(len(run) == scene_count for run in predictions), 'two full prediction inventories required')
    for si, row in enumerate(rows):
        n = row['points']
        for run in predictions:
            ids, pred = run[si]
            need(ids.dtype == np.int64 and np.array_equal(ids, np.arange(n, dtype=np.int64))
                 and pred.dtype == np.uint8 and pred.shape == (6, n) and np.all(pred < CLASSES), 'evaluation axis')
    scene_cm = np.zeros((2, scene_count, 6, CLASSES, CLASSES), dtype=np.int64)
    records, identities = [{}, {}], {}
    totals = [[{'vs_source': None, 'vs_original_linear': None} for _ in BRANCHES] for _ in SEEDS]
    for si, row in enumerate(rows):
        scene, n = row['scene'], row['points']
        ids = predictions[0][si][0]
        need(np.array_equal(ids, predictions[1][si][0]), 'inference point axes differ')
        mark_target()
        target, identities[scene] = ref.read_target(plan['data_root'], scene, ids)
        need(target.shape == ids.shape and target.dtype.kind in 'iu' and np.all((target >= -1) & (target < CLASSES)),
             'invalid mapped target')
        for ri, run in enumerate(predictions):
            pred = run[si][1]
            cms = [ref.confusion(pred[i], target) for i in range(6)]
            scene_cm[ri, si] = cms
            metrics = [ref.summarize(cm) for cm in cms]
            arms = {}
            for i, branch in enumerate(BRANCHES):
                changes = {}
                for key, j in (('vs_source', 0), ('vs_original_linear', 2)):
                    trans = ref.transition(pred[i], pred[j], target)
                    changes[key] = comparison(ref, metrics[i], metrics[j], trans, j)
                    if totals[ri][i][key] is None:
                        totals[ri][i][key] = trans.copy()
                    else:
                        for field, value in trans.items():
                            totals[ri][i][key][field] += value
                arms[branch] = dict(metrics=metrics[i], comparisons=changes)
            records[ri][scene] = dict(n_points=n, target_coverage=ref.coverage(cms[0], n), branches=arms)
    total = scene_cm.sum(axis=1)
    runs = {}
    for ri, seed in enumerate(SEEDS):
        need(total[ri, 0].sum() > 0 and all(int(c.sum()) == int(total[ri, 0].sum()) for c in total[ri]),
             'empty or inconsistent evaluation')
        metrics = [ref.summarize(cm) for cm in total[ri]]
        aggregate = {branch: dict(metrics=metrics[i], comparisons={
            key: comparison(ref, metrics[i], metrics[j], totals[ri][i][key], j)
            for key, j in (('vs_source', 0), ('vs_original_linear', 2))},
            delta_pp_vs_original_linear={k: None if metrics[i][k] is None or metrics[2][k] is None
                                         else metrics[i][k] - metrics[2][k] for k in ref.METRICS})
            for i, branch in enumerate(BRANCHES)}
        leave = {}
        for si, row in enumerate(rows):
            lm = [ref.summarize(total[ri, i] - scene_cm[ri, si, i]) for i in range(6)]
            leave[row['scene']] = {branch: dict(metrics=lm[i], delta_pp_vs_source={
                k: None if lm[i][k] is None or lm[0][k] is None else lm[i][k] - lm[0][k]
                for k in ref.METRICS}) for i, branch in enumerate(BRANCHES)}
        runs[str(seed)] = dict(aggregate=aggregate, per_scene=records[ri], leave_one_scan=leave,
                               target_coverage=ref.coverage(total[ri, 0], sum(r['points'] for r in rows)))
    means = {b: {k: (sum(runs[str(seed)]['aggregate'][b]['metrics'][k] for seed in SEEDS) / 2
                         if all(runs[str(seed)]['aggregate'][b]['metrics'][k] is not None for seed in SEEDS)
                         else None) for k in ref.METRICS} for b in BRANCHES}
    def delta(index):
        return {b: {k: None if means[b][k] is None or means[BRANCHES[index]][k] is None
                    else means[b][k] - means[BRANCHES[index]][k] for k in ref.METRICS} for b in BRANCHES}
    result = dict(schema_version=1, status='completed', stage=STAGE, scenes=[r['scene'] for r in rows],
                  branches=list(BRANCHES), by_seed=runs, mean_metrics=means, mean_delta_pp_vs_source=delta(0),
                  mean_delta_pp_vs_raw=delta(2), target_identity=identities, class_names=list(ref.CLASS_NAMES),
                  raw_class_ids=list(ref.RAW_CLASS_IDS), zero_union_policy='zero_iou_in_all_class_macro',
                  primary_metric='cumulative_confusion_hm', base_hard_veto=False, source_train=registration,
                  training_model_count=1, support_registration_count=1, inference_rng_seeds=list(SEEDS),
                  labels_only='eval', query_labels_read=True, predictions_fully_sealed_before_target_read=True,
                  historical_validation_exposure=True, blind=False, formal_eligible=False, auto_select_branch=False,
                  fit_count=0, temperature_fit_count=0, model_forward_count=0, device='cpu',
                  full_probability_saved=False, full_probability_independently_verifiable=False)
    return result, scene_cm, total


def verify_prediction_seal(common, ctx, root, digest, plan, inputs, seed, selection_sha):
    path = common.safe_path(root, 'prediction_seal.json')
    bind(path, digest)
    seal = common.read_json(path)
    names = [row['scene'] for row in plan['scenes']]
    rows, files = seal.get('scene_predictions'), seal.get('files')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'full'
         and seal.get('regis') == ctx['regis'] and seal.get('seed') == seed
         and seal.get('branches') == list(BRANCHES) and seal.get('scenes') == names
         and seal.get('inputs') == inputs and seal.get('selection_seal') == selection_sha
         and seal.get('query_labels_read') is False and seal.get('evaluation_performed') is False
         and seal.get('formal_eligible') is False and seal.get('no_full_probability_saved') is True
         and isinstance(rows, list) and len(rows) == len(names) and all(isinstance(r, dict) for r in rows)
         and [r.get('scene') for r in rows] == names and isinstance(files, dict), 'prediction seal identity')
    expected = {'runtime.json', 'input_identity.json', 'cost.json'}
    for row, planned in zip(rows, plan['scenes']):
        scene = planned['scene']
        paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                     checks='checks_' + scene + '.json')
        expected.update(paths.values())
        need(type(row.get('points')) is int and row['points'] == planned['points']
             and row.get('paths') == paths and isinstance(row.get('sha256'), dict)
             and set(row['sha256']) == set(paths) and all(row['sha256'][k] == files.get(v) for k, v in paths.items()),
             'prediction member identity: ' + scene)
    need(set(files) == expected and len(files) == 3 * len(names) + 3, 'prediction member inventory')
    common.rebind_seal(root, 'prediction_seal.json', digest, seal, check)
    return seal


def load_predictions(common, ctx, root, seal, plan, inputs, seed, selection):
    identity = common.read_json(common.safe_path(root, 'input_identity.json'))
    cost = common.read_json(common.safe_path(root, 'cost.json'))
    runtime = common.read_json(common.safe_path(root, 'runtime.json'))
    state = ctx['entry']['model_state_sha256']
    need(identity.get('inputs') == inputs and identity.get('regis') == ctx['regis']
         and identity.get('inference_seed') == seed
         and identity.get('source_model_state_sha256') == state and identity.get('source_model_saw_support') is True
         and identity.get('support_point_labels_read') is False and identity.get('support_registration_metadata_read') is True
         and identity.get('query_labels_read') is False and identity.get('shared_source_extraction_for_all_branches') is True
         and identity.get('historical_validation_exposure') is True and identity.get('blind_test') is False
         and identity.get('training_test_rng_bitwise_reproduced') is False
         and identity.get('physical_gpu') == ctx['entry']['physical_gpu'], 'prediction input identity')
    need(runtime.get('source_model_forward_executed') is True and cost.get('source_model_forward_executed') is True
         and cost.get('query_labels_read') is False and cost.get('source_model_update_count') == 0
         and cost.get('fit_count') == 0 and cost.get('temperature_fit_count') == 0, 'prediction cost identity')
    costs = cost.get('scenes')
    need(isinstance(costs, list) and len(costs) == len(plan['scenes'])
         and all(isinstance(x, dict) for x in costs)
         and [x.get('scene') for x in costs] == [x['scene'] for x in plan['scenes']]
         and type(cost.get('source_forward_fragment_calls')) is int
         and cost.get('source_forward_attempted') == cost['source_forward_fragment_calls']
         and all(type(x.get('source_forward_fragment_calls')) is int and x['source_forward_fragment_calls'] > 0
                 and x.get('source_model_state_before') == x.get('source_model_state_after') == state
                 and x.get('extractor_timings', {}).get('fragments') == x['source_forward_fragment_calls'] for x in costs)
         and sum(x['source_forward_fragment_calls'] for x in costs) == cost['source_forward_fragment_calls'],
         'source forward fragment evidence')
    predictions, diagnostics = [], {}
    for row, planned in zip(seal['scene_predictions'], plan['scenes']):
        scene, n, paths = row['scene'], row['points'], row['paths']
        with np.load(common.safe_path(root, paths['prediction']), allow_pickle=False) as data:
            need(set(data.files) == {'scene', 'point_id', 'pred', 'branches'} and len(data.files) == 4, 'prediction fields')
            name, ids, pred, branches = (data[k] for k in ('scene', 'point_id', 'pred', 'branches'))
            need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene
                 and ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n, dtype=np.int64))
                 and branches.dtype.kind == 'U' and branches.shape == (6,) and tuple(branches) == BRANCHES,
                 'prediction axis: ' + scene)
            ids, pred = ids.copy(), pred.copy()
        with np.load(common.safe_path(root, paths['sample']), allow_pickle=False) as data:
            need(set(data.files) == {'scene', 'point_id', 'prob', 'branches'} and len(data.files) == 4, 'sample fields')
            name, sample_ids, prob, branches = (data[k] for k in ('scene', 'point_id', 'prob', 'branches'))
            m = min(16, n)
            need(name.shape == () and name.dtype.kind == 'U' and str(name) == scene
                 and sample_ids.dtype == np.int64 and sample_ids.shape == (m,) and np.array_equal(sample_ids, ids[:m])
                 and branches.dtype.kind == 'U' and branches.shape == (6,) and tuple(branches) == BRANCHES,
                 'sample axis: ' + scene)
            prob = prob.copy()
        checks = common.read_json(common.safe_path(root, paths['checks']))
        adapter, extraction = checks.get('adapter_checks', {}), checks.get('source_extraction', {})
        expected_seed = int(hashlib.sha256(json.dumps([seed, 'val', scene], ensure_ascii=False,
                            sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()[:8], 16)
        need(checks.get('query_labels_read') is False and checks.get('source_model_forward_executed') is True
             and checks.get('full_probability_saved') is False and adapter.get('query_labels_read') is False
             and adapter.get('source_model_forward_executed') is False and adapter.get('source_model_update_count') == 0
             and adapter.get('model_parameters_unchanged') is True and adapter.get('point_id_is_raw_row') is True
             and extraction.get('query_gt_loaded') is False and extraction.get('same_forward') is True
             and extraction.get('point_id_is_raw_row') is True and extraction.get('raw_points') == n
             and extraction.get('amp') is False and extraction.get('scene_seed') == expected_seed
             and type(extraction.get('min_point_visits')) is int and extraction['min_point_visits'] >= 1
             and type(extraction.get('max_point_visits')) is int
             and extraction['max_point_visits'] >= extraction['min_point_visits']
             and extraction.get('original_mapping') in ('identity', 'inverse')
             and checks.get('geometry_sha256') == {k: planned['geometry'][k]['sha256'] for k in ('coord', 'color', 'normal')},
             'source/adapter checks: ' + scene)
        validate_branch_evidence(pred, prob, row, checks, selection)
        predictions.append((ids, pred))
        diagnostics[scene] = checks
    return predictions, diagnostics, cost


def run(args, out, common, ctx, ref, labels_read):
    plan, rows = common.load_plan(ctx, check)
    need(not common.overlaps(out, plan['data_root']), 'output overlaps dataset')
    need(len(rows) == 312 and plan['scenes'] == rows, 'full validation plan required')
    selection, models, selection_seal = common.load_selection(ctx, args.selection_dir, args.selection_seal_sha256, check)
    selector = common.module_at(ctx['paths']['select'], ctx['manifest']['select_worker_sha256'], '_registered_select_eval')
    selector.validate_new_selection(selection, models, ctx)
    inputs = common.prediction_inputs(ctx, args.selection_seal_sha256, selection_seal)
    roots = (args.first_dir, args.second_dir)
    digests = (args.first_seal_sha256, args.second_seal_sha256)
    seals = [verify_prediction_seal(common, ctx, root, digest, plan, inputs, seed, args.selection_seal_sha256)
             for root, digest, seed in zip(roots, digests, SEEDS)]
    loaded = [load_predictions(common, ctx, root, seal, plan, inputs, seed, selection)
              for root, seal, seed in zip(roots, seals, SEEDS)]
    def recheck():
        common.rebind_context(ctx, check)
        common.rebind_seal(args.selection_dir, 'selection_seal.json', args.selection_seal_sha256, selection_seal,
                           check, skip=('support_oof.npz',))
        for root, digest, seal in zip(roots, digests, seals):
            common.rebind_seal(root, 'prediction_seal.json', digest, seal, check)
    recheck()
    def mark():
        labels_read[0] = True
    result, scene_cm, total = evaluate(ref, plan, [item[0] for item in loaded], mark,
                                       'regis' + str(ctx['regis']))
    recheck()
    for target in result['target_identity'].values():
        bind(target['path'], target['sha256_after'])
    identity = dict(schema_version=1, stage=STAGE, regis=ctx['regis'], inputs=common.base_inputs(ctx, 'evaluate'),
                    first_prediction_seal_sha256=digests[0], second_prediction_seal_sha256=digests[1],
                    selection_seal_sha256=args.selection_seal_sha256, prediction_inputs=inputs)
    result.update(regis=ctx['regis'], selection=selection,
                  prediction_diagnostics={str(seed): item[1] for seed, item in zip(SEEDS, loaded)})
    common.write_json(out / 'evaluation.json', result)
    with (out / 'confusion.npz').open('xb') as stream:
        np.savez(stream, scene_confusion=scene_cm, confusion=total, seeds=np.asarray(SEEDS, dtype=np.int64),
                 scenes=np.asarray(result['scenes']), branches=np.asarray(BRANCHES))
        stream.flush()
        os.fsync(stream.fileno())
    common.write_json(out / 'input_identity.json', identity)
    common.write_json(out / 'cost.json', dict(schema_version=1, stage=STAGE, regis=ctx['regis'],
        elapsed_seconds=time.monotonic() - START, inner_budget_seconds=600, outer_budget_seconds=630,
        cpu_threads=4, device='cpu', fit_count=0, temperature_fit_count=0, model_forward_count=0,
        query_labels_read=labels_read[0], prediction_cost={str(seed): item[2] for seed, item in zip(SEEDS, loaded)}))
    common.write_json(out / 'results_summary.json', dict(schema_version=1, stage=STAGE, regis=ctx['regis'],
        status='completed', by_seed={k: dict(aggregate=v['aggregate'], target_coverage=v['target_coverage'])
                                    for k, v in result['by_seed'].items()}, mean_metrics=result['mean_metrics'],
        mean_delta_pp_vs_source=result['mean_delta_pp_vs_source'], mean_delta_pp_vs_raw=result['mean_delta_pp_vs_raw'],
        historical_validation_exposure=True, base_hard_veto=False))
    recheck()
    for target in result['target_identity'].values():
        bind(target['path'], target['sha256_after'])
    need(time.monotonic() - START < 600, 'evaluation inner budget exceeded')
    names = ('evaluation.json', 'confusion.npz', 'input_identity.json', 'cost.json', 'results_summary.json')
    common.write_json(out / 'evaluation_seal.json', dict(schema_version=1, status='sealed', stage=STAGE,
        regis=ctx['regis'], inputs=common.base_inputs(ctx, 'evaluate'),
        first_prediction_seal_sha256=digests[0], second_prediction_seal_sha256=digests[1],
        selection_seal_sha256=args.selection_seal_sha256, files={name: sha(out / name) for name in names}))


def main(argv=None):
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument('--manifest', required=True)
    bootstrap.add_argument('--manifest-sha256', required=True)
    early, _ = bootstrap.parse_known_args(argv)
    bind(early.manifest, early.manifest_sha256)
    with Path(early.manifest).open(encoding='utf-8') as stream:
        manifest = json.load(stream)
    common_path = Path(__file__).resolve().parent / 'common.py'
    bind(common_path, manifest['common_sha256'])
    spec = importlib.util.spec_from_file_location('_registered_common_eval', str(common_path))
    need(spec is not None and spec.loader is not None, 'common import')
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    bind(common_path, manifest['common_sha256'])
    bind(early.manifest, early.manifest_sha256)
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_arguments(parser)
    for key in ('first-dir', 'first-seal-sha256', 'second-dir', 'second-seal-sha256', 'selection-dir',
                'selection-seal-sha256'):
        parser.add_argument('--' + key, required=True)
    args = parser.parse_args(argv)
    out = Path(args.out_dir).resolve()
    need(not out.exists(), 'fresh output directory required')
    need(not common.overlaps(args.first_dir, args.second_dir), 'prediction directories overlap')
    for path in (args.first_dir, args.second_dir, args.selection_dir, args.manifest, __file__, common_path,
                 '/datasets/public/ScanNet200'):
        need(not common.overlaps(out, path), 'output overlaps input: ' + str(path))
    out.mkdir(parents=True, exist_ok=False)
    labels_read, error, expired = [False], None, threading.Event()
    def expire():
        expired.set()
        import _thread
        _thread.interrupt_main()
    timer = threading.Timer(max(.001, 600 - (time.monotonic() - START)), expire)
    timer.daemon = True
    timer.start()
    try:
        if hasattr(os, 'sched_getaffinity'):
            available = sorted(os.sched_getaffinity(0))
            need(len(available) >= 4, 'four CPU cores required')
            os.sched_setaffinity(0, set(available[:4]))
        ctx = common.load_context(args, 'evaluate', check)
        reference_sha = '9504761d7b8fbd4e810bd388b6e5c65d29de42d236910535875a88890db651db'
        ref = common.module_at(ctx['paths']['reference_evaluator'], reference_sha, '_registered_reference_eval')
        need(ref.CLASSES == 57 and ref.BASE == 12 and len(ref.CLASS_NAMES) == len(ref.RAW_CLASS_IDS) == 57,
             'reference identity')
        run(args, out, common, ctx, ref, labels_read)
        if expired.is_set() or time.monotonic() - START >= 600:
            raise TimeoutError('evaluation inner budget exceeded')
    except BaseException as problem:
        error = TimeoutError('evaluation inner budget exceeded') if expired.is_set() else problem
        error.__traceback__ = problem.__traceback__
    finally:
        timer.cancel()
    status = 'completed' if error is None else 'timeout' if isinstance(error, TimeoutError) else 'failed'
    summary = dict(schema_version=1, stage=STAGE, regis=args.regis, status=status, completed=error is None,
                   engineering_passed=error is None, evaluation_performed=error is None,
                   query_labels_read=labels_read[0], elapsed_seconds=time.monotonic() - START, automatic_next_stage=False)
    if error is None:
        summary['evaluation_seal_sha256'] = sha(out / 'evaluation_seal.json')
    else:
        summary['error'] = dict(type=type(error).__name__, message=str(error),
                                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    common.write_json(out / 'summary.json', summary)
    return 0 if error is None else 2 if isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
