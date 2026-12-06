"""Check that the recovery handoff is complete locally, without inspecting secrets."""
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
root = Path(sys.argv[1])
report = root / '服务器数据恢复核查与待办_20261118.md'
text = report.read_text(encoding='utf-8')
assert len(text.encode('utf-8')) < 240000
missing = []
for link in re.findall(r'\[[^\]]+\]\(([^)]+)\)', text):
    if not link.startswith(('http://', 'https://')) and not (root / link).is_file():
        missing.append(link)
assert not missing, missing
package = root / '20261118_server_recovery_package_a2'
manifest = json.loads((package / 'members.json').read_text(encoding='utf-8'))
for member in manifest['members']:
    path = Path(member['package_path'])
    assert path.stat().st_size == member['bytes']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == member['sha256'], str(path)
archive = json.loads((root / '20261118_sc200_archive_verified_a2.json').read_text(encoding='utf-8'))
assert archive['verified_archives'] == 14
assert archive['full_scene_prediction_files'] == 3120
for result in archive['results']:
    assert not result['missing_from_archive'] and not result['mismatched_members']
for path in (root / '20261118_server_recovery_tools_v1').glob('*.py'):
    ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
print(json.dumps({'report_bytes': len(text.encode('utf-8')), 'report_links_missing': missing,
    'package_sha_verified': len(manifest['members']), 'sealed_sc200_archives_verified': archive['verified_archives'],
    'full_scene_prediction_files': archive['full_scene_prediction_files'],
    'remote_verified': False, 'remote_blocker': 'ssh public-key authentication denied'}, ensure_ascii=False, indent=2))
