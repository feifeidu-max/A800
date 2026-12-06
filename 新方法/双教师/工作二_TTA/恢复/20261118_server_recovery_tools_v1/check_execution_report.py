"""Verify local references in the current execution report without remote access."""
import json
import re
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
report=Path(sys.argv[1])
text=report.read_text(encoding='utf-8')
missing=[]
for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)',text):
    if not target.startswith(('http://','https://')) and not (report.parent/target).is_file():missing.append(target)
assert not missing,missing
assert len(text.encode('utf-8'))<240000
print(json.dumps({'report':str(report),'utf8_bytes':len(text.encode('utf-8')),'missing_links':missing,
    'status':'local_handoff_checked_remote_acceptance_incomplete'},ensure_ascii=False,indent=2))
