"""Condense HOP3D source identity checks without dumping configs or tensor data."""
import json
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
p = Path(__file__).resolve().parents[1] / '20261123_hop3d_source_inventory_a1/stdout.txt'
r = json.loads(p.read_text(encoding='utf-8'))
print('checkpoints', r['verified_checkpoint_count'], 'source files', len(r['source_inventory']))
for key, row in r['entries'].items():
    values = [{'file': Path(log['path']).name, 'class_count': log['class_count'],
               'derived': log['derived_final'], 'metrics': log['metric_lines'][-2:]}
              for log in row['logs']]
    print(key, row['checkpoint_bytes'], row['checkpoint_sha256'][:12], 'historical', row['historical_hm'])
    print(json.dumps(values, ensure_ascii=False))
    fields = [line for _, line in row['config_summary'] if any(t in line for t in
              ('GFS_VL_', 'Dataset_REGIS', 'dual_teacher_strict', 'backbone_out_channels', 'num_novel_classes'))]
    print('config', fields)
