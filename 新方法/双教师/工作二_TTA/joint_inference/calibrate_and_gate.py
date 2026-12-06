#!/usr/bin/env python
"""Freeze development choices and audit the predeclared research gates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from run_eval import ARMS, atomic_json, sha256, summarize_confusion


def load_records(directory):
    return [json.loads(p.read_text(encoding='utf-8'))
            for p in sorted((Path(directory) / 'scenes').glob('*.json'))]


def freeze(dev_dir, output):
    dev_dir = Path(dev_dir)
    run = json.loads((dev_dir / 'run.json').read_text(encoding='utf-8'))
    if run.get('stage') != 'dev' or run.get('status') != 'completed':
        raise ValueError('Need completed base-only development run')
    if not run.get('model_unchanged'):
        raise ValueError('Model freeze not verified')
    rows = load_records(dev_dir)
    if not rows or not all(row['base_only'] for row in rows):
        raise ValueError('Development records are not base-only')
    candidates = run['specification']['candidates']
    expected = {(scene, seed, item['name']) for scene in run['scenes']
                for seed in run['seeds'] for item in candidates}
    actual = [(row['scene'], row['seed'], row['tag']) for row in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('Incomplete or duplicated development records')
    byname = {item['name']: item for item in candidates}
    scores = {}
    chosen = {}
    for arm in ARMS:
        if arm == 'shuffled':
            continue
        scores[arm] = {}
        for name, item in byname.items():
            selected = [row for row in rows if row['tag'] == name and arm in row['confusion']]
            if not selected:
                continue
            expected = len(run['scenes']) * len(run['seeds'])
            if len(selected) != expected:
                raise ValueError('Incomplete development candidate ' + name)
            cm = sum(np.asarray(row['confusion'][arm], dtype=np.int64) for row in selected)
            if np.any(cm[int(run['num_base']):].sum(1)):
                raise ValueError('Novel target labels used during development')
            metric = summarize_confusion(cm, int(run['num_base']))
            scores[arm][name] = metric['base']
        if not scores[arm]:
            raise ValueError('Missing development arm ' + arm)
        chosen[arm] = sorted(scores[arm], key=lambda name: (-scores[arm][name], name))[0]
    chosen['shuffled'] = chosen['joint']
    configs = []
    for name in sorted(set(chosen.values())):
        arms = [a for a in ARMS if chosen[a] == name]
        if name == chosen['joint']:
            arms = list(ARMS)
        if 'baseline' not in arms:
            arms.insert(0, 'baseline')
        configs.append(dict(name=name, settings=byname[name]['settings'], arms=arms))
    result = dict(frozen_before_test=True, frozen_unix=time.time(),
                  selection='maximum aggregate base IoU on authorized train-base dev scenes; lexicographic tie break',
                  source_dev_run=str(dev_dir / 'run.json'), source_dev_sha256=sha256(dev_dir / 'run.json'),
                  bank_sha256=run['bank_sha256'], manifest_sha256=run['manifest_sha256'],
                  checkpoint_sha256=run['checkpoint_sha256'], config_sha256=run['config_sha256'],
                  dev_scenes=run['scenes'], dev_seeds=run['seeds'], chosen=chosen,
                  scores_base_iou=scores, configs=configs,
                  limits=dict(hm_gain=0.5, base_floor=-0.3, gain_over_strongest=0.3,
                              total_latency_ratio=2.0),
                  warning='Encoder was trained on source data; this is not an independent unseen-model test.')
    if Path(output).exists():
        raise FileExistsError('Frozen settings cannot be overwritten: ' + str(output))
    atomic_json(output, result)
    return result


def gates(test_dir, output):
    root = Path(test_dir)
    run = json.loads((root / 'run.json').read_text(encoding='utf-8'))
    if run.get('stage') != 'test' or run.get('status') != 'completed':
        raise ValueError('Need completed formal evaluation')
    spec = run['specification']
    rows = load_records(root)
    if len(set(run['seeds'])) != len(run['seeds']):
        raise ValueError('Seeds are repeated')
    expected = {(scene, seed, item['name']) for scene in run['scenes']
                for seed in run['seeds'] for item in spec['configs']}
    actual = [(row['scene'], row['seed'], row['tag']) for row in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('Missing, duplicate or unexpected scene/seed/config records')
    if len(run['scenes']) != 312 or len(set(run['scenes'])) != 312:
        raise ValueError('P2 requires all 312 ScanNet200 evaluation scenes')
    if spec['frozen_unix'] > run['started_unix']:
        raise ValueError('Settings were not frozen before evaluation')
    if run['model_before_sha256'] != run['model_after_sha256']:
        raise ValueError('Model changed')
    chosen = spec['chosen']
    byseed = {}
    for seed in run['seeds']:
        metrics, timings = {}, {}
        for arm in ARMS:
            selected = [r for r in rows if r['seed'] == seed and r['tag'] == chosen[arm]]
            if len(selected) != len(run['scenes']):
                raise ValueError('Incomplete formal arm %s seed%d' % (arm, seed))
            cm = sum(np.asarray(row['confusion'][arm], dtype=np.int64) for row in selected)
            metrics[arm] = summarize_confusion(cm, int(run['num_base']))
            overhead = sum(float(r['timings'].get(arm, 0)) for r in selected)
            encode = sum(float(r['extraction']['seconds']) for r in selected)
            ratio = (encode + overhead) / max(encode, 1e-12)
            timings[arm] = dict(encoding_seconds=encode, module_seconds=overhead,
                                end_to_end_ratio=ratio,
                                p50=float(np.median([r['extraction']['seconds'] +
                                     r['timings'].get(arm, 0) for r in selected])),
                                p95=float(np.percentile([r['extraction']['seconds'] +
                                     r['timings'].get(arm, 0) for r in selected], 95)))
        baseline, joint = metrics['baseline'], metrics['joint']
        strong = max(('knn', 'graph', 'no_structure', 'fixed'), key=lambda a: metrics[a]['hm'])
        delta = dict(hm=joint['hm'] - baseline['hm'], base=joint['base'] - baseline['base'],
                     novel=joint['novel'] - baseline['novel'],
                     strongest_arm=strong, over_strongest=joint['hm'] - metrics[strong]['hm'],
                     over_no_structure=joint['hm'] - metrics['no_structure']['hm'],
                     over_fixed=joint['hm'] - metrics['fixed']['hm'],
                     over_shuffled=joint['hm'] - metrics['shuffled']['hm'])
        numerical = dict(hm_gain=delta['hm'] >= 0.5, base_floor=delta['base'] >= -0.3,
                         strongest_gain=delta['over_strongest'] >= 0.3,
                         latency=timings['joint']['end_to_end_ratio'] <= 2.0)
        joint_rows = [r for r in rows if r['seed'] == seed and r['tag'] == chosen['joint']]
        matched = {}
        for arm in ARMS:
            cm = sum(np.asarray(row['confusion'][arm], dtype=np.int64) for row in joint_rows)
            matched[arm] = summarize_confusion(cm, int(run['num_base']))
        byseed[str(seed)] = dict(metrics=metrics, timings=timings, deltas=delta,
                                same_settings_ablation=matched,
                                numerical_gates=numerical)
    enough_seeds = len(run['seeds']) >= 2
    numerical_pass = enough_seeds and all(all(v['numerical_gates'].values()) for v in byseed.values())
    result = dict(test_run_sha256=sha256(root / 'run.json'), seeds=byseed,
                  at_least_two_seeds=enough_seeds, numerical_pass=numerical_pass,
                  model_unchanged=run.get('model_unchanged', False),
                  decision='review_mechanism_required' if numerical_pass else 'stop_P3_numerical_gate_failed',
                  mechanism_review_required=True,
                  limitation='Automatic numerical gates do not establish structural causality or completion. '
                  'Inspect geometry-shuffle, coverage, fixed-correspondence, costs and original evidence.',
                  evaluated_scenes=len(run['scenes']), created_unix=time.time())
    atomic_json(output, result)
    return result


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('freeze')
    p.add_argument('--dev-dir', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('gates')
    p.add_argument('--test-dir', required=True)
    p.add_argument('--out', required=True)
    args = ap.parse_args()
    result = freeze(args.dev_dir, args.out) if args.command == 'freeze' else gates(args.test_dir, args.out)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
