"""Summarize the recorded remote inventory without modifying it."""
import json
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
p = Path(sys.argv[1])
r = json.loads(p.read_text(encoding='utf-8'))
ckpts = [(k, e.get('checkpoint_path', {})) for k, e in r['source_entries'].items()]
print('checkpoints', len(ckpts), 'present', sum(v.get('is_file', False) for _, v in ckpts),
      'hash_match', sum(v.get('sha256_match', False) for _, v in ckpts))
for k, e in r['source_entries'].items():
    print(k, 'checkpoint=', e.get('checkpoint_path', {}).get('sha256_match'),
          'config=', e.get('config_path', {}).get('is_file'),
          'original_config=', e.get('original_config_path', {}).get('is_file'),
          'support=', e.get('support_path', {}).get('is_file'))
for k, v in r['experiment_roots'].items():
    print('ROOT', k, 'exists=', v['exists'], 'children=', v.get('children'))
    runs = v.get('runs', [])
    if runs:
        print('runs', len(runs), 'banks=', sum(x.get('bank_exists', False) for x in runs),
              'models=', sum(x.get('models_exists', False) for x in runs),
              'predictions=', sum(x.get('prediction_npz_count', 0) for x in runs))
print('CORE', sum(x.get('is_file', False) for x in r['core_files']), '/', len(r['core_files']))
