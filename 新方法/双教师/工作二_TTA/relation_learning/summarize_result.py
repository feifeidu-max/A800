#!/usr/bin/env python3
"""Print compact recorded N4 metrics; this is not an independent audit."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('result_dir', type=Path)
args = parser.parse_args()
summary = json.loads((args.result_dir/'summary.json').read_text(encoding='utf-8'))
for seed in summary['seeds']:
    for row in seed['rows']:
        selected = {k: v for k, v in row.items() if not isinstance(v, (dict, list))}
        print(json.dumps({'seed': seed['seed'], **selected}, ensure_ascii=False))
    comparison = seed['comparison']
    selected = {k: v for k, v in comparison.items() if not isinstance(v, (dict, list))}
    print(json.dumps({'seed': seed['seed'], 'comparison': selected}, ensure_ascii=False))
print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, (dict, list))}, ensure_ascii=False))
for seed in (20261107, 20261108):
    for branch in ('linear_relation', 'embedding_cosine', 'nonlinear_relation'):
        record = json.loads((args.result_dir/('seed_'+str(seed))/(branch+'_training.json')).read_text())
        loss = record['loss']
        print(json.dumps({'seed': seed, 'branch': branch, 'train_loss_first50': sum(loss[:50])/50,
                          'train_loss_last50': sum(loss[-50:])/50,
                          'parameter_count': record['parameter_count']}, ensure_ascii=False))
