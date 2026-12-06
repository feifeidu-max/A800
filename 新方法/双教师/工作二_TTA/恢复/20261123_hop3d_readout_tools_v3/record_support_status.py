"""Record a bounded status event for the fixed HOP3D experiment."""
import datetime
import hashlib
import json
from pathlib import Path
ROOT=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
p=ROOT/'runs/scpp_k5_r1_support_s20261106_a1/progress.json'
r={'schema_version':1,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
   'physical_gpu':7,'current_stage':'support','progress':json.loads(p.read_text()),
   'next_stage_policy':'primary controller verifies complete support seal and bank, then submits CPU select',
   'query_stages_submitted':False,'new_query_hm_available':False,
   'summary_tool_target_environment_selftest':'pass under Python3.8.20; synthetic structural data only',
   'support_check_script_sha256':hashlib.sha256((ROOT/'control_v1/verify_support_banks_v1.py').read_bytes()).hexdigest(),
   'summary_script_sha256':hashlib.sha256((ROOT/'control_v1/summarize_transfer_v1.py').read_bytes()).hexdigest()}
with (ROOT/'reports/status_support_progress_a1.json').open('x') as f:json.dump(r,f,ensure_ascii=False,indent=2)
print(json.dumps(r,ensure_ascii=False,indent=2))
