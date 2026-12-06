"""Check that experiment Markdown links resolve and the preview size stays bounded."""
import json
import re
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
base=Path(__file__).resolve().parents[2]/'实验记录/20261123_hop3d_transfer'
rows=[]
for path in sorted(base.glob('*.md')):
    raw=path.read_bytes();missing=[]
    for target in re.findall(r'\]\(([^)]+)\)',raw.decode('utf-8')):
        if target.startswith(('http://','https://','#')):continue
        if not (path.parent/target).exists():missing.append(target)
    rows.append({'file':path.name,'utf8_bytes':len(raw),'under_240000':len(raw)<240000,'missing_links':missing})
print(json.dumps(rows,ensure_ascii=False,indent=2))
assert all(v['under_240000'] and not v['missing_links'] for v in rows)
