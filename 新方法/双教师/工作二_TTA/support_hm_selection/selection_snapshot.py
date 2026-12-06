#!/usr/bin/env python3
"""Inspect explicitly sealed selection metadata without touching OOF arrays."""
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--selection-dir', type=Path, required=True)
parser.add_argument('--seal-sha256', required=True)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
if args.out.exists():
    raise ValueError('fresh output required')
root = args.selection_dir.resolve()
seal_path = root / 'selection_seal.json'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
if seal_path.is_symlink() or sha(seal_path) != args.seal_sha256:
    raise ValueError('external selection seal differs')
seal = json.loads(seal_path.read_text(encoding='utf-8'))
if seal.get('stage') != 'select' or seal.get('status') != 'sealed' or seal.get('query_labels_read') is not False:
    raise ValueError('invalid selection seal')
path = root / 'selection.json'
if path.is_symlink() or sha(path) != seal['files']['selection.json']:
    raise ValueError('selection member differs')
value = json.loads(path.read_text(encoding='utf-8'))
result = {key: value[key] for key in ('winner','source_metrics','selected_metrics','improvement_hm','raw_tuple',
                                      'nll_winner','model_reused','duplicate_of','fit_count','oof_fit_count',
                                      'temperature_fit_count','final_fit_count')}
result.update(selection_seal_sha256=args.seal_sha256, query_gt_read=False, source_forward_executed=False,
              support_oof_read=False, model_arrays_read=False)
if sha(seal_path) != args.seal_sha256 or sha(path) != seal['files']['selection.json']:
    raise ValueError('selection changed during read')
with args.out.open('x', encoding='utf-8', newline='\n') as stream:
    json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    stream.write('\n')
print(json.dumps(result, ensure_ascii=False))
