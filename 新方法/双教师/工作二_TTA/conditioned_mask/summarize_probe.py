#!/usr/bin/env python3
"""Print compact recorded N5-B results, without changing or independently re-evaluating them."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('result_dir', type=Path)
a = p.parse_args()
s = json.loads((a.result_dir/'summary.json').read_text())
for row in s.get('results', []):
    print(json.dumps({k: v for k, v in row.items() if not isinstance(v, (list, dict))}))
for key in ('best_control', 'main_comparison', 'gates', 'equivalence'):
    value = s.get(key)
    if isinstance(value, dict):
        value = {k: v for k, v in value.items() if not isinstance(v, (dict, list))}
    print(json.dumps({key: value}))
print(json.dumps({k: v for k, v in s.items() if not isinstance(v, (list, dict))}))
