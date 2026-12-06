"""Condense the read-only deletion audit into a short human-readable state table."""
import json
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
r = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
print('checkpoints hash-matched:', r['checkpoints_hashed'], '/', len(r['sources']))
bad_ckpt = [k for k, v in r['sources'].items() if not v['checkpoint'].get('sha256_match')]
bad_cfg = [k for k, v in r['sources'].items() if not v['config'].get('sha256_match')]
bad_orig = [k for k, v in r['sources'].items() if not v['original_config'].get('sha256_match')]
bad_sup = [k for k, v in r['sources'].items() if not v['support'].get('is_file')]
print('bad checkpoints:', bad_ckpt)
print('bad configs:', bad_cfg, 'bad original configs:', bad_orig)
print('missing supports:', bad_sup)
geo_bad = {k: (v['query_geometry_present'], v['query_geometry_expected'])
           for k, v in r['sources'].items() if v['query_geometry_present'] != v['query_geometry_expected']}
print('query geometry incomplete:', geo_bad)
print('sealed code files ok:', r['sealed_code_ok'], '/', len(r['sealed_code_files']))
print('sealed runs:', json.dumps(r['sealed_runs'], ensure_ascii=False)[:600])
for name, v in r['experiments'].items():
    print('EXP', name, 'exists=', v['exists'], 'children=', v['children'][:10])
    for folder in ('runs', 'dumps', 'features'):
        print('   ', folder, v.get(folder))
print('paths:')
for k, v in r['paths'].items():
    print('   ', k, v)
print('env packages:', r['env_package_count'])
print('has torch/spconv/scatter/flash:', [p for p in r['env_packages'] if any(
    t in p for t in ('torch-', 'spconv', 'scatter', 'flash', 'timm', 'addict', 'yapf'))])
print('reports:')
for k, v in r['recovery_reports'].items():
    print('   ', k, v.get('exists'), (v.get('tail') or '')[:220].replace('\n', ' '))
print('sc200 backup trees:', r['sc200_backup'])
print('missing entries:', len(r['missing']))
for item in r['missing'][:40]:
    print('   MISSING', item)
