"""Record the completed read-only identity review without altering sealed inputs."""
import datetime
import hashlib
import json
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
r={'schema_version':1,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
   'source_model':'HOP3D_REGISTrain_same_protocol_reproduction',
   'no_extra_dualteacher_anchor':True,'hop3d_native_vlm_terms_retained':True,
   'trainer_counts':{'GFS_VL_Trainer':5,'GFS_VL_DualTeacherAccum_Trainer':15},
   'accumulation_trainer_scope':'GFS_VL_Trainer inheritance; microbatch2 accumulation4; no additional dualteacher anchor dataset',
   'smoke_proves':['frozen_model_state','same_forward_features_and_probabilities','raw_point_axis',
                   'source_zero_probability_copy','synthetic_CPU_GPU_FP64_scores'],
   'smoke_does_not_prove':['historical_HM_reproduction','query_metric_gain'],
   'historical_hm_comparison':'posthoc reference after independent paired evaluation; never used as delta denominator',
   'identity_excludes_stage_and_seed':True,
   'source_select_rng':20261106,'query_rngs':[20261106,20261107],
   'CPU_select_visibility':'empty CUDA_VISIBLE_DEVICES; no model construction',
   'query_labels':'only independent evaluate after both complete query seals',
   'source_zero_probability_bytes_checked_in_query':True,
   'readonly_review_blockers_found':False,
   'query_gt_read_by_this_record':False,
   'immutable_manifest_sha256':hashlib.sha256((root/'plans_v1/manifest.json').read_bytes()).hexdigest()}
with (root/'reports/identity_review_clarifications_a1.json').open('x',encoding='utf-8') as f:
    json.dump(r,f,ensure_ascii=False,indent=2)
print(json.dumps(r,ensure_ascii=False,indent=2))
