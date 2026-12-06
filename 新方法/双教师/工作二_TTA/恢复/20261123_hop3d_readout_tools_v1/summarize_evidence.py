"""Print compact, non-secret summaries of recovery evidence."""
import argparse
import collections
import json
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
p = argparse.ArgumentParser()
p.add_argument('kind', choices=['inventory', 'probe'])
p.add_argument('path')
a = p.parse_args()
r = json.loads(Path(a.path).read_text(encoding='utf-8'))
if a.kind == 'inventory':
    for root in r['roots']:
        print('ROOT', root['path'], 'exists=', root['exists'], 'children=', root.get('children', []))
    present = [v for v in r['files'] if 'bytes' in v]
    missing = [v for v in r['files'] if 'unavailable' in v]
    print('TOTAL', len(present), 'present;', len(missing), 'unavailable')
    counts = collections.Counter()
    for row in r['files']:
        parts = row['path'].split('/')
        try:
            ix = parts.index('exp')
            group = '/'.join(parts[ix + 1:ix + 3])
        except ValueError:
            group = str(Path(row['path']).parent.parent)
        counts[(group, 'present' if 'bytes' in row else 'unavailable')] += 1
    for (group, state), count in sorted(counts.items()):
        if 'exp/' in group or ('exp' + chr(92)) in group:
            print('GROUP', group, state, count)
    relevant = []
    for row in present:
        path = row['path']
        if any(token in path for token in ('formal_phase2', 'REQUIRED_CHECKPOINTS', 'hop3d_')):
            relevant.append(row)
    print('RELEVANT', len(relevant))
    for row in relevant[:20]:
        print('ASSET', row['path'], row['bytes'])
else:
    print('utc', r['utc'], 'hostname', r['hostname'])
    print('packages', r['packages'])
    print('reports', r['reports'])
    print('own processes', r['own_recovery_processes'])
    print('gpu', r['gpu_samples'], r['gpu_processes'])
    for row in r['assets']:
        if row['path'].endswith(('.whl', 'bin/nvcc', '.py')):
            print('ASSET', row)
