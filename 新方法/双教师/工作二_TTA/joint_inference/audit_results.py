#!/usr/bin/env python
"""Audit artifacts and render evidence; does not infer success from a green gate."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from run_eval import ARMS, atomic_json, sha256, summarize_confusion


def audit(root):
    root = Path(root)
    bank = root / 'bank_k5r1'
    manifest = json.loads((bank / 'manifest.json').read_text(encoding='utf-8'))
    gate = json.loads((root / 'gates.json').read_text(encoding='utf-8'))
    frozen = json.loads((root / 'frozen_settings.json').read_text(encoding='utf-8'))
    test = json.loads((root / 'test' / 'run.json').read_text(encoding='utf-8'))
    dev = json.loads((root / 'dev' / 'run.json').read_text(encoding='utf-8'))
    rows = [json.loads(p.read_text(encoding='utf-8'))
            for p in sorted((root / 'test' / 'scenes').glob('*.json'))]
    issues = []
    checks = {}
    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            issues.append(name)
    check('bank_hash', sha256(bank / 'memory.npz') == manifest['memory_sha256'])
    check('bank_model_frozen', manifest['model_sha256_before'] == manifest['model_sha256_after'])
    check('eval_model_frozen', test['model_before_sha256'] == test['model_after_sha256'])
    check('dev_model_frozen', dev['model_before_sha256'] == dev['model_after_sha256'])
    check('frozen_before_test', frozen['frozen_unix'] <= test['started_unix'])
    check('dev_before_freeze', dev['completed_unix'] <= frozen['frozen_unix'])
    check('full_312_scenes', len(test['scenes']) == 312 and len(set(test['scenes'])) == 312)
    check('two_seeds', len(set(test['seeds'])) >= 2)
    check('memory_dev_disjoint', not(set(manifest['memory_scenes']) & set(manifest['dev_scenes'])))
    check('no_formal_dev_overlap', not(set(test['scenes']) & set(manifest['dev_scenes'])))
    check('complete_records', len(rows) == len(test['scenes']) * len(test['seeds']) * len(frozen['configs']))
    check('shared_resource_identity', all(test[k] == dev[k] for k in (
        'bank_sha256', 'manifest_sha256', 'checkpoint_sha256', 'config_sha256')))
    check('frozen_source_code', test['source_sha256'] == dev['source_sha256'])
    with np.load(bank / 'memory.npz', allow_pickle=False) as arrays:
        check('all57_classes_in_bank', np.array_equal(np.unique(arrays['label']), np.arange(57)))
        check('bounded_bank', len(arrays['label']) <= 57 * 8 * 16)
    prediction_hash_ok = True
    same_forward = True
    model_guards = True
    masks_ok = True
    same_baseline = {}
    for row in rows:
        if sha256(row['prediction_path']) != row['prediction_sha256']:
            prediction_hash_ok = False
        same_forward &= bool(row['extraction']['checks'].get('same_forward'))
        model_guards &= (row['extraction']['checks'].get('query_gt_loaded') is False and
                         row['gt_loaded_after_prediction'] is True and row['base_only'] is False)
        with np.load(row['prediction_path']) as preds:
            key = (row['scene'], row['seed'])
            base = np.asarray(preds['baseline'])
            baseline_hash = hashlib.sha256(base.tobytes()).hexdigest()
            if key in same_baseline:
                if baseline_hash != same_baseline[key]:
                    issues.append('different_baseline_' + str(key))
            else:
                same_baseline[key] = baseline_hash
            for arm in row['confusion']:
                mk = 'accepted__' + arm
                if mk not in preds or len(preds[mk]) != row['n_points']:
                    masks_ok = False
                    continue
                masks_ok &= int(preds[mk].sum()) == int(row['diagnostics'][arm]['accept_points'])
                if not np.array_equal(preds[arm][~preds[mk]], base[~preds[mk]]):
                    masks_ok = False
    check('prediction_hashes', prediction_hash_ok)
    check('same_forward', same_forward)
    check('label_guard_records', model_guards)
    check('acceptance_masks_and_identity', masks_ok)
    check('same_baseline_across_configs', not any(x.startswith('different_baseline') for x in issues))
    del same_baseline
    for name in ('all_capacity_checks_pass', 'all_energy_checks_pass'):
        check(name, all(row['checks'].get(name, True) for row in rows))
    diagnostics = {}
    failures = []
    for seed in test['seeds']:
        selected = [r for r in rows if r['seed'] == seed and r['tag'] == frozen['chosen']['joint']]
        metrics = {}
        for arm in ARMS:
            cm = sum(np.asarray(r['confusion'][arm], dtype=np.int64) for r in selected)
            m = summarize_confusion(cm, 12)
            acceptance = {k: sum(r['acceptance_metrics'][arm][k] for r in selected)
                          for k in selected[0]['acceptance_metrics'][arm]}
            total = sum(r['n_points'] for r in selected)
            accepted = sum(r['diagnostics'][arm]['accept_points'] for r in selected)
            tr = {k: sum(r['transitions'][arm][k] for r in selected) for k in selected[0]['transitions'][arm]}
            metrics[arm] = dict(metrics=m, acceptance=acceptance, transitions=tr,
                               accept_fraction=accepted / max(total, 1),
                               x_moves=sum(r['diagnostics'][arm].get('x_moves', 0) for r in selected),
                               relation_active_edges=sum(r['diagnostics'][arm].get('active_edges', 0) for r in selected),
                               relation_edges=sum(r['diagnostics'][arm].get('edges', 0) for r in selected))
        diagnostics[str(seed)] = metrics
        for row in selected:
            tr = row['transitions']['joint']
            failures.append(dict(scene=row['scene'], seed=seed,
                                 net_point_correction=tr['corrected'] - tr['damaged'],
                                 corrected=tr['corrected'], damaged=tr['damaged'],
                                 accepted=row['diagnostics']['joint']['accept_points'],
                                 prediction_path=row['prediction_path']))
    failures.sort(key=lambda r: r['net_point_correction'])
    result = dict(audited_unix=time.time(), checks=checks, uncovered_or_failed=issues,
                  artifact_audit_pass=not issues, gate=gate['decision'],
                  same_settings_mechanism=diagnostics, worst_cases=failures[:10],
                  best_cases=failures[-10:][::-1],
                  limitations=['Only ScanNet200 5-shot regis1 unless P2 triggers P3.',
                               'Numerical pass requires separate interpretation of structural causality.',
                               'Timing uses shared feature extraction; if it passes 2x, verify pure official source timing.'])
    atomic_json(root / 'completion_evidence.json', result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-root', required=True)
    args = ap.parse_args()
    result = audit(args.runs_root)
    print(json.dumps({k: result[k] for k in ('checks', 'uncovered_or_failed', 'artifact_audit_pass', 'gate')}, indent=2))


if __name__ == '__main__':
    main()
