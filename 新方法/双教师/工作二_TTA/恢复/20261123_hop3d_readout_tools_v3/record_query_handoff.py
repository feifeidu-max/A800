"""Record whole-batch handoff from support selection to GPU7 query inference."""
import datetime
import hashlib
import json
from pathlib import Path

ROOT=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
support=json.loads((ROOT/'jobs/support_all_a1/done.json').read_text())
select=json.loads((ROOT/'jobs/select_remaining15_a1/done.json').read_text())
submitted=json.loads((ROOT/'jobs/query_all40_a1/submitted.json').read_text())
assert support['status']=='complete' and support['completed']==20
assert select['status']=='complete' and select['completed']==15
r={
    'schema_version':1,
    'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'phase':'whole_batch_queries_submitted',
    'support_jobs_complete':20,
    'selection_jobs_complete':20,
    'previous_selection_jobs_reused':5,
    'query_jobs_registered':40,
    'query_rngs':[20261106,20261107],
    'physical_gpu':7,
    'query_submission':submitted,
    'source_method_manifest_sha256':hashlib.sha256((ROOT/'plans_v1/manifest.json').read_bytes()).hexdigest(),
    'user_preference':'run whole batches; unified acceptance after all experiments',
    'manual_per_registration_acceptance_performed':False,
    'query_ground_truth_read_by_this_record':False,
    'final_hm_available':False,
    'next_action_on_query_batch_complete':'controller submits all-registration independent CPU evaluation batch, then unified acceptance',
}
out=ROOT/'reports/whole_batch_query_handoff_a1.json'
with out.open('x',encoding='utf-8') as stream:
    json.dump(r,stream,ensure_ascii=False,indent=2)
print(json.dumps({'status':'recorded','path':str(out),'physical_gpu':7,'registered_query_jobs':40},ensure_ascii=False))
