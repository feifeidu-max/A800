#!/usr/bin/env python3
"""Frozen-result exporter for the HCIS FedFold-3D experiment matrix.

Reads the read-only inventory produced by the audit walker and writes:
  - FROZEN_RESULTS_20261202.csv   long-format per-fold branch scores
  - FROZEN_RESULTS_20261202.json  provenance + five-fold aggregates

Every row is traceable to an eval.json SHA-256 and the prediction-seal
SHA-256 recorded inside that evaluation. No remote writes are performed.
"""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

# (block, eval rel_dir prefix, expected folds)
BLOCKS = (
    ('E2.sc200.dual', 'gpu5_retry_tail/r1_101_evaluation', 1),
    ('E2.sc200.dual', 'gpu6_accel_supplement/dualteacher_sc200_k5_r2_evaluation', 2),
    ('E2.sc200.dual', 'gpu6_accel_supplement/dualteacher_sc200_k5_r3_evaluation', 3),
    ('E2.sc200.dual', 'gpu6_accel_supplement/dualteacher_sc200_k5_r4_evaluation', 4),
    ('E2.sc200.dual', 'gpu6_accel_supplement/dualteacher_sc200_k5_r5_evaluation', 5),
    ('E2.scpp.dual', 'scpp_dual_query_aligned_gpu6_flat/dualteacher_scpp_k5_r1_scores', 1),
    ('E2.scpp.dual', 'scpp_dual_query_aligned_gpu6_flat/dualteacher_scpp_k5_r2_scores', 2),
    ('E2.scpp.dual', 'scpp_dual_query_aligned_gpu6_flat/dualteacher_scpp_k5_r3_scores', 3),
    ('E2.scpp.dual', 'scpp_dual_query_aligned_gpu6_flat/dualteacher_scpp_k5_r4_scores', 4),
    ('E2.scpp.dual', 'scpp_dual_query_aligned_gpu6_flat/dualteacher_scpp_k5_r5_scores', 5),
    ('E2.sc200.hop3d', 'formal_hop3d_runs_res57_20261201/hop3d_sc200_k5_r1/evaluation', 1),
    ('E2.sc200.hop3d', 'formal_hop3d_runs_res57_20261201/hop3d_sc200_k5_r2/evaluation', 2),
    ('E2.sc200.hop3d', 'formal_hop3d_runs_res75_20261201/hop3d_sc200_k5_r3/evaluation', 3),
    ('E2.sc200.hop3d', 'formal_hop3d_runs_res75_20261201/hop3d_sc200_k5_r4/evaluation', 4),
    ('E2.sc200.hop3d', 'formal_hop3d_runs_res74_20261201/hop3d_sc200_k5_r5/evaluation', 5),
    ('E2.scpp.hop3d', 'p1_hop3d_res73_20261201_run01/hop3d_scpp_k5_r1/evaluation', 1),
    ('E2.scpp.hop3d', 'p1_hop3d_res73_20261201_run01/hop3d_scpp_k5_r2/evaluation', 2),
    ('E2.scpp.hop3d', 'formal_hop3d_runs_res75_20261201/hop3d_scpp_k5_r3/evaluation', 3),
    ('E2.scpp.hop3d', 'formal_hop3d_runs_res74_20261201/hop3d_scpp_k5_r4/evaluation', 4),
    ('E2.scpp.hop3d', 'formal_hop3d_runs_res75_20261201/hop3d_scpp_k5_r5/evaluation', 5),
    ('E5.sc200.fused', 'full_query_batch_res35/dualteacher_sc200_k5_r1_evaluation', 1),
    ('E5.sc200.fused', 'full_query_batch_res35/dualteacher_sc200_k5_r2_evaluation', 2),
    ('E5.sc200.fused', 'gpu5_retry_tail/dualteacher_sc200_k5_r3_evaluation', 3),
    ('E5.sc200.fused', 'full_query_batch_res35/dualteacher_sc200_k5_r4_evaluation', 4),
    ('E5.sc200.fused', 'gpu5_retry_tail/dualteacher_sc200_k5_r5_evaluation', 5),
    ('E4.scpp.dp7', 'scpp_dp7_runs_res57_20261201_run01/dualteacher_scpp_k5_r1/evaluation', 1),
    ('E4.scpp.dp7', 'scpp_dp7_runs_res57_20261201_run01/dualteacher_scpp_k5_r2/evaluation', 2),
    ('E4.scpp.dp7', 'scpp_dp7_runs_res57_20261201_run01/dualteacher_scpp_k5_r3/evaluation', 3),
    ('E4.scpp.dp7', 'scpp_dp7_runs_res57_20261201_run01/dualteacher_scpp_k5_r4/evaluation', 4),
    ('E4.scpp.dp7', 'scpp_dp7_runs_res57_20261201_run01/dualteacher_scpp_k5_r5/evaluation', 5),
)


def load_inventory(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def index_eval(items):
    table = {}
    for item in items:
        if item.get('name') != 'eval.json' or 'eval' not in item:
            continue
        table[item['rel_dir']] = item
    return table


def pick(table, prefix):
    hits = [key for key in table if key == prefix]
    if len(hits) != 1:
        raise SystemExit('expected exactly one eval for %s, got %d' % (prefix, len(hits)))
    return table[hits[0]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', required=True)
    parser.add_argument('--out-dir', default='.')
    args = parser.parse_args()
    inventory = load_inventory(args.inventory)
    table = index_eval(inventory['items'])

    rows = []
    provenance = []
    missing = []
    for block, prefix, fold in BLOCKS:
        try:
            item = pick(table, prefix)
        except SystemExit:
            missing.append({'block': block, 'source': prefix, 'fold': fold})
            continue
        run = item['eval']['runs'][0]
        provenance.append({'block': block, 'fold': fold, 'rel_dir': item['rel_dir'],
                           'eval_json_sha256': item['sha256'],
                           'prediction_seal_sha256': run.get('prediction_seal_sha256'),
                           'scope': run.get('scope'), 'registration': run.get('registration'),
                           'eval_status': item['eval'].get('status')})
        for branch, score in sorted(run['scores'].items()):
            rows.append({'block': block, 'dataset': run.get('dataset'),
                         'model_family': run.get('model_family'), 'fold': fold,
                         'branch': branch, 'hm': score.get('hm'),
                         'base_iou': score.get('base_iou'), 'novel_iou': score.get('novel_iou'),
                         'eval_json_sha256': item['sha256'],
                         'prediction_seal_sha256': run.get('prediction_seal_sha256')})

    aggregates = {}
    for row in rows:
        key = (row['block'], row['branch'])
        aggregates.setdefault(key, []).append(row['hm'])
    summary = []
    for (block, branch), values in sorted(aggregates.items()):
        clean = [value for value in values if value is not None]
        entry = {'block': block, 'branch': branch, 'n': len(clean),
                 'mean': round(statistics.fmean(clean), 6) if clean else None,
                 'stdev': round(statistics.stdev(clean), 6) if len(clean) > 1 else None,
                 'min': round(min(clean), 6) if clean else None,
                 'max': round(max(clean), 6) if clean else None}
        summary.append(entry)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / 'FROZEN_RESULTS_20261202.csv'
    json_path = out_dir / 'FROZEN_RESULTS_20261202.json'
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=('block', 'dataset', 'model_family', 'fold',
                                                    'branch', 'hm', 'base_iou', 'novel_iou',
                                                    'eval_json_sha256', 'prediction_seal_sha256'))
        writer.writeheader()
        writer.writerows(rows)
    document = {'schema': 'hcis_fedfold_frozen_results_v1', 'generated_from': str(args.inventory),
                'inventory_sha256': hashlib.sha256(Path(args.inventory).read_bytes()).hexdigest(),
                'block_count': len({row['block'] for row in rows}),
                'row_count': len(rows), 'aggregates': summary,
                'provenance': provenance, 'missing_sources': missing}
    json_path.write_text(json.dumps(document, ensure_ascii=True, indent=1, allow_nan=False) + '\n',
                         encoding='utf-8')
    print(json.dumps({'csv': str(csv_path), 'json': str(json_path), 'rows': len(rows),
                      'aggregates': len(summary), 'missing': missing}, ensure_ascii=True))


if __name__ == '__main__':
    main()
