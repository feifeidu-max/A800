"""Extract safe config snapshots from the read-only source evidence and check hashes."""
import hashlib
import json
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
base = Path(__file__).resolve().parents[1]
r = json.loads((base / '20261123_hop3d_baseline_controls_a1/stdout.txt').read_text(encoding='utf-8'))
out = base / '20261123_hop3d_source_configs_v1'
out.mkdir(exist_ok=False)
for key, row in r['entries'].items():
    raw = row['text'].encode('utf-8')
    if hashlib.sha256(raw).hexdigest() != row['sha256']:
        raise RuntimeError('config text normalization changed identity: ' + key)
    (out / (key + '.py')).write_bytes(raw)
    controls = [line for line in row['text'].splitlines() if any(t in line.lower() for t in
                ('teacher', 'distill', 'lambda_', 'kd_', 'anchor_', 'warmup', 'accum'))]
    print(key, json.dumps(controls, ensure_ascii=False))
print('saved', len(r['entries']), 'hash-matching original configs to', str(out))
