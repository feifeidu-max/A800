#!/usr/bin/env python
"""Independently audit D1/D2 artifacts and recompute metrics from saved decisions."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def statistics(pred, base, y, classes):
    mask = np.isin(y, classes)
    cm = np.bincount(y[mask] * 57 + pred[mask], minlength=57 * 57).reshape(57, 57)
    bm = np.bincount(y[mask] * 57 + base[mask], minlength=57 * 57).reshape(57, 57)
    corrected = mask & (base != y) & (pred == y)
    damaged = mask & (base == y) & (pred != y)
    wrong = mask & (base != y) & (pred != y) & (base != pred)
    return cm, bm, int(corrected.sum()), int(damaged.sum()), int(wrong.sum())


def iou(cm, classes):
    inter = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - inter
    values = inter / np.maximum(union, 1e-10) * 100
    return float(values[classes].mean()), values[classes].tolist()


def compare_metrics(metric, cm, bm, corrected, damaged, wrong, classes):
    m, per_class = iou(cm, classes)
    b, _ = iou(bm, classes)
    assert np.array_equal(np.asarray(metric['cm']), cm[:12])
    assert np.array_equal(np.asarray(metric['baseline']['cm']), bm[:12])
    assert abs(m - metric['macro_iou']) < 1e-9
    assert abs(m - b - metric['delta_macro_iou']) < 1e-9
    assert metric['corrected'] == corrected and metric['damaged'] == damaged
    assert metric['wrong_to_wrong'] == wrong and metric['net_corrected'] == corrected - damaged
    assert metric['eligible'] == (m - b >= -0.3 and corrected - damaged >= 0)
    return dict(macro_iou=m, delta_macro_iou=m - b, corrected=corrected, damaged=damaged,
                wrong_to_wrong=wrong, net_corrected=corrected - damaged, per_class_iou=per_class)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs-root', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root, out = Path(args.runs_root), Path(args.out)
    if out.exists():
        raise FileExistsError(str(out))
    started = time.perf_counter()
    selection = root / 'selection'
    summary, run, dev = load(selection / 'summary.json'), load(selection / 'run.json'), load(root / 'dev/run.json')
    bank = load(root / 'bank/manifest.json')
    plan = load(root.parent / 'code/redesign_base_split.json')
    tests = load(root / 'unit_tests_v2.json')
    checks = {}
    def check(name, condition):
        checks[name] = bool(condition)
        assert condition, name
    check('actual_server_68_tests', tests['success'] and tests['tests_run'] == 68 and not tests['errors'] and not tests['failures'])
    check('stages_completed', all(load(root / ('jobs/' + name + '.json'))['status'] == 'completed' for name in ('bank', 'dev', 'selection')))
    check('model_frozen', bank['model_sha256_before'] == bank['model_sha256_after'] == dev['model_sha256_before'] == dev['model_sha256_after'])
    check('development_only', dev['identity']['partition'] == 'development' and dev['identity']['split'] == 'train')
    check('stop_without_unlock', summary['decision'] == 'stop_no_eligible_candidate' and not summary['eligible'] and not summary['unlock_locked_validation'])
    check('freeze_absent', not (selection / 'frozen.json').exists())
    check('locked_not_run', not (root / 'locked').exists() and not (root / 'jobs/locked.json').exists())
    check('formal_not_run', not (root / 'test').exists() and not (root / 'jobs/test.json').exists())
    check('complete_controls', summary['control_complete'] and len(summary['structures']) == 12 and len(summary['frozen_outputs']) == 8)
    check('cache_run_identity', sha(root / 'dev/run.json') == summary['cache_run_sha256'])
    check('bank_identity', sha(root / 'bank/manifest.json') == summary['bank_manifest_sha256'])
    check('split_identity', sha(root.parent / 'code/redesign_base_split.json') == summary['split_plan_sha256'])
    paths = {}
    for source in (dev['identity']['source_sha256'], dev['identity']['resource_sha256'],
                   dev['identity']['query_input_sha256'], summary['source_sha256'], summary['code_sha256']):
        for path, value in source.items():
            if path in paths:
                assert paths[path] == value
            paths[path] = value
    for path, value in paths.items():
        assert sha(path) == value, path
    check('all_frozen_sources_and_inputs_unchanged', True)
    rooms = {s.split('_')[0] for s in bank['memory_scenes']}
    devrooms = {r['physical_room'] for r in plan['partitions']['development']['selected']}
    lockedrooms = {r['physical_room'] for r in plan['partitions']['locked_validation']['selected']}
    check('physical_room_isolation', not rooms & (devrooms | lockedrooms) and not devrooms & lockedrooms)
    check('all12_classes_min3rooms', all(min(part['coverage']) >= 3 for part in plan['partitions'].values()))
    for name in ('control', 'coverage', 'legacy'):
        assert sha(root / 'bank' / (name + '_memory.npz')) == bank[name + '_memory_sha256']
    check('three_bank_hashes', True)
    check('same_unique_budget', bank['control_nodes'] == bank['coverage_nodes'] == 7135 and bank['same_scene_class_unique_budget'])
    scenes = summary['scenes']
    check('seven_expected_dev_scenes', scenes == [r['scene'] for r in plan['partitions']['development']['selected']] and len(scenes) == 7)
    data = {}
    file_count = 0
    for scene in scenes:
        folder = root / 'dev/scenes' / scene
        assert sha(folder / 'commit.json') == dev['scene_commit_sha256'][scene]
        commit = load(folder / 'commit.json')
        for p, value in commit['files'].items():
            assert sha(folder / p) == value
            file_count += 1
        for p, value in commit['evaluator_files'].items():
            assert sha(root / 'dev' / p) == value
            file_count += 1
        pred = npz(folder / 'predictions.npz')
        target = npz(root / 'dev/evaluator' / ('targets_' + scene + '.npz'))
        assert np.array_equal(pred['point_id'], target['point_id'])
        assert np.array_equal(pred['point_id'], np.arange(len(pred['point_id'])))
        y = target['target'].astype(np.int64)
        assert np.all((y >= -1) & (y < 12))
        for name in ('control', 'coverage'):
            e = npz(folder / ('evidence_' + name + '.npz'))
            assert np.array_equal(e['baseline'], pred['baseline'])
            assert (e['candidate_classes'] == pred['baseline'][:, None]).any(1).all()
        data[scene] = (pred['baseline'].astype(np.int64), y, commit)
    check('dev_cache_file_hashes_and_point_ids', True)
    check('all_targets_only_base', True)
    predicted_files = summary['prediction_sha256']
    for path, value in predicted_files.items():
        assert sha(selection / path) == value, path
    check('all_prediction_hashes', True)
    verified_metrics = 0
    folds = []
    for structure in summary['structures']:
        for fold, settings in enumerate(structure['folds']):
            allowed = np.asarray([c for c in range(12) if c % 3 != fold])
            held = np.asarray([c for c in range(12) if c % 3 == fold])
            for setting in settings:
                param = setting['param'] + ('_fold%d' % fold if structure['bank'] != 'legacy' else '')
                all_preds = {}
                for scene in scenes:
                    prediction = npz(selection / 'candidates' / structure['name'] / param / (scene + '.npz'))
                    base, y, _ = data[scene]
                    assert np.array_equal(prediction['point_id'], np.arange(len(y)))
                    assert np.array_equal(prediction['changed'], prediction['predictions'] != base)
                    all_preds[scene] = prediction['predictions'].astype(np.int64)
                for kind, classes in (('development', allowed), ('held4_diagnostic', held)):
                    cm = np.zeros((57, 57), dtype=np.int64)
                    bm = cm.copy()
                    cor = dam = wrong = 0
                    for scene in scenes:
                        base, y, _ = data[scene]
                        a, b, c, d, w = statistics(all_preds[scene], base, y, classes)
                        cm += a
                        bm += b
                        cor += c
                        dam += d
                        wrong += w
                    result = compare_metrics(setting[kind], cm, bm, cor, dam, wrong, classes)
                    verified_metrics += 1
                    if structure['mode'] in ('unilateral', 'bilateral') and kind == 'development':
                        folds.append(dict(name=structure['name'], fold=fold, param=setting['param'],
                                          allowed_classes=classes.tolist(), **result))
        print('verified ' + structure['name'], flush=True)
    check('all_candidate_control_and_heldout_metrics_recomputed', True)
    classes = np.arange(12)
    control_metrics = {}
    for name, output in summary['frozen_outputs'].items():
        cm = np.zeros((57, 57), dtype=np.int64)
        bm = cm.copy()
        cor = dam = wrong = 0
        for scene in scenes:
            p = npz(selection / 'candidates' / name / output['prediction_param'] / (scene + '.npz'))
            base, y, _ = data[scene]
            a, b, c, d, w = statistics(p['predictions'].astype(np.int64), base, y, classes)
            cm += a
            bm += b
            cor += c
            dam += d
            wrong += w
        control_metrics[name] = compare_metrics(output['base12'], cm, bm, cor, dam, wrong, classes)
    check('frozen_controls_full12_metrics_recomputed', True)
    failures = {}
    for name in ('control_unilateral', 'control_bilateral', 'coverage_unilateral', 'coverage_bilateral'):
        missing = [f for f in range(3) if not any(r['delta_macro_iou'] >= -.3 and r['net_corrected'] >= 0 for r in folds if r['name'] == name and r['fold'] == f)]
        assert missing
        failures[name] = missing
    check('no_candidate_satisfies_all_three_folds', True)
    budgets = {stage: load(root / ('jobs/' + stage + '.json'))['elapsed_seconds'] for stage in ('bank', 'dev', 'selection')}
    check('development_gpu_budget_within_7200s', budgets['bank'] + budgets['dev'] <= 7200)
    result = dict(audited_unix=time.time(), status='passed', checks=checks,
                  verified_source_resource_files=len(paths), verified_dev_files=file_count,
                  verified_prediction_files=len(predicted_files), recomputed_fold_metrics=verified_metrics,
                  stage_wall_seconds=budgets, gpu_stage_wall_seconds=budgets['bank'] + budgets['dev'],
                  candidate_failing_folds=failures, candidate_development_metrics=folds,
                  controls_full12=control_metrics, selection_summary_sha256=sha(selection / 'summary.json'),
                  elapsed_seconds=time.perf_counter() - started,
                  research_decision='stop_current_version_at_D2; locked/formal/efficiency not run',
                  limitations=['D1 recall is not segmentation improvement.',
                               'Development folds are base-target restricted, not encoder-unseen or real novel validation.',
                               'Artifact verification does not establish effectiveness; it verifies this negative decision.'])
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'checks', 'verified_prediction_files', 'recomputed_fold_metrics', 'gpu_stage_wall_seconds', 'research_decision')}, indent=2))


if __name__ == '__main__':
    main()
