"""Inspect surviving experiment directories and source configs, without mutating."""
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


import sys
request = json.load(sys.stdin)
ledger = request.get('ledger', request)
root = Path('/chencen005/users/duqifei')
report = {'configs': [], 'experiments': {}}
for key, entry in sorted(ledger['entries'].items()):
    path = Path(entry['original_config_path'])
    actual = digest(path) if path.is_file() else None
    report['configs'].append({'key': key, 'path': str(path), 'sha256': actual,
                              'expected': entry['config_sha256'], 'match': actual == entry['config_sha256']})
for name in ('work2_anchor_readout_20261111_v1','work2_decision_repair_20261111_v2',
             'work2_selector_20261112_v1','work2_readout_objective_20261112_v1',
             'work2_pipeline_revisit_20261112_v1'):
    base = root/name
    records = []
    for folder_name in ('runs','dumps','features','source_v1','plans_v1','plans_v2','plans_v3'):
        folder = base/folder_name
        if not folder.is_dir():
            continue
        for child in sorted(folder.iterdir()):
            row = {'path': str(child), 'directory': child.is_dir()}
            if child.is_dir():
                row['files'] = [p.name for p in sorted(child.iterdir()) if p.is_file()][:32]
                row['npz_count'] = len(list(child.glob('*.npz')))
                row['predictions_count'] = len(list((child/'predictions').glob('*.npz'))) if (child/'predictions').is_dir() else 0
                row['dump_npz_count'] = len(list((child/'dump').glob('*.npz'))) if (child/'dump').is_dir() else 0
                row['bank_candidates'] = [str(p) for p in child.glob('*bank*')]
            else:
                row['bytes'] = child.stat().st_size
            records.append(row)
    report['experiments'][name] = records
print(json.dumps(report, ensure_ascii=False, indent=2))
