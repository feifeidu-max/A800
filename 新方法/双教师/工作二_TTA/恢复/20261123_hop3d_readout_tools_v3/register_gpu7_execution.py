"""Record GPU7-only user steering and immutable experiment version lineage."""
import datetime
import hashlib
import json
from pathlib import Path
ROOT=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
manifest=ROOT/'plans_v1/manifest.json'
rows=[]
for version in ('v1','v2','v3'):
    root=ROOT.with_name('work2_hop3d_readout_20261123_'+version)
    p=root/'plans_v1/manifest.json'
    rows.append({'version':version,'root':str(root),'manifest_sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
r={'schema_version':1,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
   'active_root':str(ROOT),'active_manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
   'physical_gpu_allowed_for_current_experiment':[7],
   'device_uuid':'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f',
   'user_instruction':'不要使用2号显卡了，就使用7号显卡就行',
   'supersedes_conditional_gpu2_instruction':True,
   'protocol_root_resolution':'active root comes from v3 manifest; v1/v2 root strings in inherited protocol describe version lineage',
   'versions':rows,'v3_changes_from_v2':['experiment/config root suffix v3','rename namespace-local paths variable to namespace_paths'],
   'model_checkpoints_and_method_unchanged_from_v2':True,'query_gt_read_by_registration':False,
   'cpu_strict_evidence':{'source_version':'v2','entries_loaded':20,'failures':[],
        'path':str(ROOT.with_name('work2_hop3d_readout_20261123_v2')/'reports/strict_load_all_a1.json')},
   'historical_failed_attempts_retained':True}
p=ROOT/'reports/current_execution_registration_gpu7_a1.json'
with p.open('x',encoding='utf-8') as stream:json.dump(r,stream,ensure_ascii=False,indent=2)
print(json.dumps(r,ensure_ascii=False,indent=2))
