"""Summarize candidate baseline physical files and final metric log lines."""
import json
import sys
from pathlib import Path, PurePosixPath
sys.stdout.reconfigure(encoding='utf-8')
base = Path(__file__).resolve().parents[1]
r = json.loads((base / '20261123_hop3d_candidate_inventory_a2/stdout.txt').read_text(encoding='utf-8'))
print('SCANNET200 FORMAL LAST')
for v in r['files']:
    path = v['path']
    if 'hop3d_formal_phase2' in path and path.endswith('.pth') and '_model_last' in path:
        print(path, v.get('bytes', v.get('unavailable')))
print('SCANNETPP LAST CANDIDATES')
for v in r['files']:
    path = v['path']
    if '/scannetpp/' in path and path.endswith('.pth') and any(t in path.lower() for t in ('hop3d', 'baseline')):
        print(path, v.get('bytes', v.get('unavailable')))
r = json.loads((base / '20261123_hop3d_paper_baseline_evidence_a1/stdout.txt').read_text(encoding='utf-8'))
print('LOG SUMMARY')
for row in r['candidates']:
    print(PurePosixPath(row['path']).name, [v['name'] for v in row['checkpoints']])
    for log in row['logs']:
        metrics = [(n, line) for n, line in log['selected']
                   if any(t in line.lower() for t in ('hmean', 'harmonic', 'base_iou', 'novel_iou', 'hm:'))]
        print(log['name'], 'lines', log['lines'], metrics[-4:])
