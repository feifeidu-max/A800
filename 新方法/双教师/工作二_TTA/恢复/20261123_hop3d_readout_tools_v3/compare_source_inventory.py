"""Compare the registered recovery source hashes with the local HOP3D reference."""
import hashlib
import json
from pathlib import Path

RECOVERY=Path(__file__).resolve().parents[1]
reference=Path('C:/Ai/a800/fewshot/HOP3D_official_20260626')
inventory=json.loads((RECOVERY/'20261123_hop3d_eval_source_inventory_v1.json').read_text(encoding='utf-8'))
rows=[]
for relative,row in sorted(inventory['files'].items()):
    p=reference/relative
    if not p.is_file():
        rows.append({'relative':relative,'reference_present':False,'runtime_sha256':row['sha256']})
        continue
    raw=p.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    rows.append({'relative':relative,'reference_present':True,'runtime_sha256':row['sha256'],
                 'reference_sha256':digest,'byte_identical':digest==row['sha256']})
report={'runtime_root':inventory['root'],'reference_root':str(reference),'files':rows,
        'byte_identical':sum(r.get('byte_identical',False) for r in rows),
        'different_or_missing':[r for r in rows if not r.get('byte_identical',False)],
        'reference_downloaded_source_executed':False}
out=RECOVERY/'20261123_hop3d_full_source_comparison_v1.json'
with out.open('x',encoding='utf-8') as stream:json.dump(report,stream,ensure_ascii=False,indent=2)
print(json.dumps({k:v for k,v in report.items() if k!='files'},ensure_ascii=False,indent=2))
