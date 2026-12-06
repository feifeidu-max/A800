"""Record the user's batch-only acceptance preference as a new control receipt."""
import datetime
import hashlib
import json
from pathlib import Path

ROOT=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
state=json.loads((ROOT/'jobs/support_all_a1/state.json').read_text())
report={
    'schema_version':1,
    'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'user_instruction':'不需要每套都检查，全部跑完检查就行',
    'physical_gpu':7,
    'execution_policy':'finish registered whole-stage batches; unified acceptance after all experiments',
    'per_registration_manual_acceptance':False,
    'per_registration_agent_notifications':False,
    'existing_support_job_preserved':True,
    'support_job':str(ROOT/'jobs/support_all_a1'),
    'support_state_at_registration':{
        k:state.get(k) for k in ('status','pid','pgid','completed','total','current','child_pid')},
    'source_method_manifest_sha256':hashlib.sha256((ROOT/'plans_v1/manifest.json').read_bytes()).hexdigest(),
    'source_method_or_model_changed':False,
    'next_steps':[
        'wait for entire support_all_a1 terminal state',
        'submit one CPU select batch for all registrations without a completed selection',
        'submit one GPU7 batch for all twenty registrations and both inference RNGs',
        'after all queries complete, submit one CPU independent evaluation batch',
        'run unified support-bank, prediction, metric, source-identity and cost acceptance',
    ],
    'necessary_runtime_contracts_retained':[
        'strict checkpoint and source identity',
        'sealed prerequisite integrity',
        'GPU7 UUID and shared resource locks',
        'query GT accessed only by independent evaluation after sealed predictions',
        'fresh outputs and failed directories retained',
    ],
    'controller_submits_stage_batches_after_previous_stage_terminal':True,
    'no_automatic_next_stage_in_running_scripts':True,
    'pending_single_select_plan_not_launched':'plans_v1/select_scpp_k1_r2_a1.json',
    'completed_selection_keys':['scpp_k5_r1','scpp_k1_r1','sc200_k5_r1','sc200_k1_r1','scpp_k5_r2'],
    'query_gt_read_by_this_record':False,
}
out=ROOT/'reports/batch_execution_preference_a1.json'
with out.open('x',encoding='utf-8') as stream:
    json.dump(report,stream,ensure_ascii=False,indent=2)
print(json.dumps({'status':'registered','path':str(out),'physical_gpu':7,
                  'per_registration_manual_acceptance':False},ensure_ascii=False))
