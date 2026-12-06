#!/usr/bin/env python3
"""Recompute and aggregate metrics from five independently scored registrations."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np


AXES = {'sc200': (312, 49540568, 57), 'scpp': (50, 75624966, 30)}
BASE = 12
METRICS = ('base_iou', 'novel_iou', 'hm', 'miou', 'accuracy')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def read_bound(path, expected):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= 128 * 1024**2,
            'artifact is missing, linked, or oversized')
    buf = path.read_bytes()
    require(sha(buf) == expected, f'digest mismatch: {path.name}')
    return buf


def metrics(cm):
    diag = np.diag(cm)
    total = cm.sum(axis=0) + cm.sum(axis=1) - diag
    iou = np.divide(diag, total, out=np.zeros(len(cm), dtype=np.float64), where=total > 0)
    b, n = 100 * float(iou[:BASE].mean()), 100 * float(iou[BASE:].mean())
    return dict(base_iou=b, novel_iou=n, hm=2*b*n/(b+n) if b+n else 0.0,
                miou=100 * float(iou.mean()), accuracy=100 * int(diag.sum()) / int(cm.sum()))


def registration(path, expected, dataset, family):
    seal = json.loads(read_bound(path / 'evaluation_seal.json', expected))
    require(seal['status'] == 'sealed' and seal['seed'] == 20261106 and seal['gt_files_opened'] == AXES[dataset][0]
            and seal['all_predictions_verified_before_first_gt_read'] is True and seal['evaluation_performed'] is True
            and seal['labels_used_only_for_evaluation'] is True, 'not a complete independent evaluation')
    eval_json = json.loads(read_bound(path / 'eval.json', seal['files']['eval.json']))
    require(eval_json['status'] == 'completed' and len(eval_json['runs']) == len(seal['inputs']) == 1,
            'use a separately sealed evaluation for each registration')
    run, identity = eval_json['runs'][0], seal['inputs'][0]
    require(all(run[k] == v for k, v in identity.items()) and run['dataset'] == dataset
            and run['model_family'] == family and run['registration'] in range(1, 6), 'wrong registration or encoder lineage')
    coverage = eval_json['datasets'][dataset]
    scenes, total, classes = AXES[dataset]
    require(coverage['scene_count'] == scenes and coverage['total_points'] == total and
            0 < coverage['valid_points'] <= total and coverage['axes_sha256'] == identity['axes_sha256'],
            'unexpected validation coverage')
    confusion = read_bound(path / 'confusion.npz', seal['files']['confusion.npz'])
    key = run['confusion_npz_key']
    with np.load(io.BytesIO(confusion), allow_pickle=False) as archive:
        require(archive.files == [key], 'unexpected confusion members')
        cm = archive[key]
    branches = identity['branches']
    require(cm.dtype == np.int64 and cm.shape == (len(branches), classes, classes) and np.all(cm >= 0)
            and np.all(cm.sum(axis=(1, 2)) == coverage['valid_points']), 'confusion count or shape mismatch')
    require(len(set(branches)) == len(branches) and set(branches) == set(run['scores']), 'unexpected branch axis')
    values = {b: metrics(cm[i]) for i, b in enumerate(branches)}
    for b in values:
        require(all(math.isclose(values[b][k], run['scores'][b][k], rel_tol=0, abs_tol=1e-9) for k in METRICS),
                'reported metrics do not match confusion: ' + b)
    return identity, values, dict(evaluation_seal_sha256=expected, evaluation=str(path), axes=coverage['axes_sha256'],
                                  gt_inventory_sha256=coverage['gt_inventory_sha256'])


def aggregate(results, baseline, branches):
    require(len(results) == 5 and {i['registration'] for i, _, _ in results} == set(range(1, 6)),
            'five independent registrations are required')
    require(len({r['axes'] for _, _, r in results}) == 1 and len({r['gt_inventory_sha256'] for _, _, r in results}) == 1,
            'paired validation inputs or scoring labels changed')
    ordered = sorted(results, key=lambda r: r[0]['registration'])
    names = [baseline] + branches
    require(len(set(names)) == len(names), 'duplicate comparison branch')
    require(all(set(names) <= set(values) for _, values, _ in ordered), 'missing branch is not a zero score')
    rows = {}
    for method in names:
        scores = [v[method] for _, v, _ in ordered]
        delta = [v[method]['hm'] - v[baseline]['hm'] for _, v, _ in ordered]
        rows[method] = {'by_registration': scores,
                        'mean': {m: statistics.mean(s[m] for s in scores) for m in METRICS},
                        'sample_std': {m: statistics.stdev(s[m] for s in scores) for m in METRICS},
                        'paired_hm_delta_pp': delta, 'mean_paired_hm_delta_pp': statistics.mean(delta),
                        'positive_hm_registrations': sum(d > 0 for d in delta)}
    return rows, [dict(identity=identity, **p) for identity, _, p in ordered]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=tuple(AXES), required=True)
    p.add_argument('--family', choices=('dualteacher', 'hop3d', 'phase1'), required=True)
    p.add_argument('--eval', nargs=2, required=True, action='append', metavar=('DIR', 'SEAL_SHA256'))
    p.add_argument('--baseline', required=True)
    p.add_argument('--branch', required=True, action='append')
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    require(sys.flags.isolated and sys.dont_write_bytecode and not a.out.exists(), 'isolation and fresh output required')
    results = [registration(Path(d), h, a.dataset, a.family) for d, h in a.eval]
    rows, inputs = aggregate(results, a.baseline, a.branch)
    with a.out.open('x', encoding='utf-8', newline='\n') as out:
        json.dump(dict(schema='hcis_fedfold_five_registration_metrics_v1', dataset=a.dataset, family=a.family,
                       seed=20261106, baseline=a.baseline, metrics=rows, inputs=inputs, query_gt_read_by_aggregator=False),
                  out, indent=2, allow_nan=False)
        out.write('\n')
    print('Five independently scored registrations verified and aggregated')


if __name__ == '__main__':
    main()
