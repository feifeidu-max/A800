"""Verify offline recovery member bytes and inspect sealed identity schema."""
import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument('--package', required=True)
parser.add_argument('--tools', required=True)
args = parser.parse_args()
package = Path(args.package)
manifest = json.loads((package / 'members.json').read_text(encoding='utf-8'))
failures = []
for member in manifest['members']:
    path = Path(member['package_path'])
    if not path.is_file() or path.stat().st_size != member['bytes'] or digest(path) != member['sha256']:
        failures.append(str(path))
assert not failures, failures
syntax = []
for path in Path(args.tools).glob('*.py'):
    ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    syntax.append(path.name)
ledger = json.loads((package / 'payload' / 'raw_four_settings' / 'plans_v1' / 'source_ledger.json').read_text(encoding='utf-8'))
for key in ('sc200_k1_r1', 'sc200_k5_r1', 'scpp_k1_r1', 'scpp_k5_r1'):
    entry = ledger['entries'][key]
    fields = {name: value for name, value in entry.items()
              if name not in ('query_geometry', 'query_scenes', 'query_gt')}
    print(key, json.dumps(fields, ensure_ascii=False)[:13000])
print(json.dumps({'members_verified': len(manifest['members']), 'sha256_failures': failures,
                  'scripts_parsed': syntax}, ensure_ascii=False, indent=2))
