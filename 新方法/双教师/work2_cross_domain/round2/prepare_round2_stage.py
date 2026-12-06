"""Prepare one explicit second-round stage; never submit or auto-chain jobs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
ROOT='/duqifei/duqifei/fewshot/HOP3D'
RUN=ROOT+'/dual_teacher_v4/work2_cross_domain_20261106_gpu'
PY='/duqifei/duqifei/.conda/envs/pointcept/bin/python'
SOURCE=ROOT+'/exp/scannet200/hop3d_formal_phase1_scannet200_5shot_gpu4567_20260701_run1'


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['train_main','train_ablation','predict','score',
                                     'cost_base','cost_linear','cost_protected'],required=True)
    ap.add_argument('--attempt',required=True)
    ap.add_argument('--prediction-code',default='predcode03')
    args=ap.parse_args()
    assert all('/' not in value and '..' not in value for value in vars(args).values())
    code=RUN+'/round2/'+args.prediction_code
    if args.stage.startswith('train'):
        ablate=args.stage=='train_ablation'
        spec='ablation_k5_trial1.json' if ablate else 'main_ten_trials.json'
        destination='ablation01' if ablate else 'confirmation01'
        argv=[PY,'-I','-u',RUN+'/round2/traincode02/train_registered_trials.py',
              '--code-root',RUN+'/snapshots/verify04','--development-code-root',RUN+'/round2/devcode01',
              '--linear-code-root',RUN+'/round2/linearcode01','--cache-root',RUN+'/round2/allcache01',
              '--registrations-dir',RUN+'/round2/registrations_v1',
              '--spec',RUN+'/round2/confirmation_specs_v1/'+spec,'--out',RUN+'/round2/'+destination]
    elif args.stage=='predict':
        argv=[PY,'-I','-u',code+'/run_frozen_head_predictions.py',
              '--code-root',RUN+'/snapshots/verify04','--registry',RUN+'/round2/final_registry01/models.json',
              '--repository',ROOT,'--source-config',SOURCE+'/config.py','--source-weight',SOURCE+'/model/model_best.pth',
              '--source-head',RUN+'/cache01/source_head.pt','--source-head-sha256','94b9c92ab54c12dc587c2f3697643b4aed7a49a678ece32e96eb7d264992a351',
              '--target-root','/datasets/public/ScanNetpp','--live-verification',RUN+'/evidence/live_verification04.json',
              '--gate-execution-spec',RUN+'/snapshots/verify04/execution_spec_gpu.json',
              '--linear-code-root',RUN+'/round2/linearcode01',
              '--shared-forward-root',RUN+'/round2/sharedcode01','--shared-forward-evidence',RUN+'/evidence/shared_forward_gpu01.json',
              '--memory-fraction','0.85','--out',RUN+'/round2/final_predictions01','--resume']
    elif args.stage.startswith('cost_'):
        candidate={'cost_base':'B2_ORTH','cost_linear':'LF0','cost_protected':'LF01'}[args.stage]
        argv=[PY,'-I','-u',RUN+'/round2/costcode02/benchmark_single_model.py',
              '--code-root',RUN+'/snapshots/verify04','--prediction-code-root',code,
              '--linear-code-root',RUN+'/round2/linearcode01',
              '--predictions',RUN+'/round2/final_predictions01',
              '--repository',ROOT,'--source-config',SOURCE+'/config.py','--source-weight',SOURCE+'/model/model_best.pth',
              '--source-head',RUN+'/cache01/source_head.pt','--source-head-sha256','94b9c92ab54c12dc587c2f3697643b4aed7a49a678ece32e96eb7d264992a351',
              '--target-root','/datasets/public/ScanNetpp','--live-verification',RUN+'/evidence/live_verification04.json',
              '--model-id',candidate+'_k5_trial1_seed20261106',
              '--out',RUN+'/evidence/'+args.attempt+'.json']
    else:
        argv=[PY,'-I','-u',code+'/score_frozen_heads.py','--code-root',RUN+'/snapshots/verify04',
              '--predictions',RUN+'/round2/final_predictions01','--target-root','/datasets/public/ScanNetpp',
              '--out-json',RUN+'/evidence/final_score01.json','--out-md',RUN+'/evidence/final_score01.md']
    value=dict(repository_root=ROOT,lock_file=RUN+'/gpu7.lock',uses_gpu=args.stage!='score',argv=argv)
    out=Path(__file__).resolve().parents[1]/'stage_requests'/(args.attempt+'.json')
    with out.open('x',encoding='utf-8') as handle:json.dump(value,handle,indent=2)
    print(str(out))


if __name__=='__main__':
    main()
