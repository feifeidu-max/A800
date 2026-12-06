"""Print a compact survivor summary from the read-only captured JSON."""
import json
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
r=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
print('original_configs_matched', sum(x['match'] for x in r['configs']), '/',len(r['configs']))
for name,rows in r['experiments'].items():
    print(name)
    for row in rows:
        if row.get('directory') and (row.get('bank_candidates') or row.get('dump_npz_count') or '/features/' in row['path'] or 'bfull' in row['path']):
            print(row['path'], 'npz',row.get('npz_count'), 'pred',row.get('predictions_count'), 'dump',row.get('dump_npz_count'), 'files',row.get('files'))
