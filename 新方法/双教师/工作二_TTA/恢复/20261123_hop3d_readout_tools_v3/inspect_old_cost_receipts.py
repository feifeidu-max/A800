"""Get stage time estimates from previous sealed cost receipts, without labels."""
import json
from pathlib import Path
roots=[Path('/chencen005/users/duqifei/work2_anchor_readout_20261111_v1/runs'),
       Path('/chencen005/users/duqifei/work2_pipeline_revisit_20261112_v1/runs')]
r=[]
for root in roots:
    if not root.is_dir():continue
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not any(t in folder.name for t in ('support','query','bfull')):continue
        p=folder/'cost.json'
        if p.is_file():
            row=json.loads(p.read_text())
            r.append({'name':folder.name,'elapsed':row.get('elapsed'),
                      'peak_allocated_bytes':row.get('peak_allocated_bytes')})
print(json.dumps(r[:70],ensure_ascii=False,indent=2))
