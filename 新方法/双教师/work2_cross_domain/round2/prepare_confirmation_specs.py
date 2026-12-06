"""Write fixed thesis-confirmation specs before observing any new query score."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True)
    args=ap.parse_args()
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    shared=dict(schema='cross_domain_confirmation_training_v1',
        protocol_sha256='9383535441dc3d979a4ca721d9914943bbb9c60cc043f1c5b19e175debcec1e0',
        source_checkpoint_sha256='4cea217dd2059556dbd60c7caa840734544250a0c3e91cb9ecb9daf29e30ec2d',
        selected_from_development='a99661f8fec22192c0738dab89dbdde9b09369222dc5768fdd9bd3dd1355556b',
        feature_seed=20261106,seeds=[20261106,20261107],
        training=dict(passes=10,learning_rate=.001,weight_decay=.01,positive_points=1024,unlabelled_points=1024,
            gradient_clip=5.,source_confidence_threshold=.9,optimizer='AdamW',validation_chunk_points=2048,
            checkpoint_selection='fixed last step only'),
        resources=dict(gpu=7,device='cuda:0',memory_fraction=.85,concurrent_processes=1),
        scope='固定已见50query确认，不按query选择方法；LF0为支持选择优胜者，LF01是预指定保护消融，所有正负结果报告。')
    baseline=dict(id='B2_ORTH',role='baseline',init='random',orth_weight=1.,anchor_weight=0.,anchor='uniform')
    linear=dict(id='LF0',role='method',init='linear_full',orth_weight=0.,anchor_weight=0.,anchor='uniform',feature_space='full')
    protect=dict(id='LF01',role='ablation',init='linear_full',orth_weight=0.,anchor_weight=.1,anchor='uniform',feature_space='full')
    candidates=[baseline,linear,protect]
    main=dict(shared,experiments=[dict(shot=k,trial=t) for k in (1,5) for t in range(1,6)],candidates=candidates)
    ablation=dict(shared,experiments=[dict(shot=5,trial=1)],candidates=candidates+[
        dict(id='B1',role='ablation',init='random',orth_weight=0.,anchor_weight=0.,anchor='uniform'),
        dict(id='A1',role='ablation',init='random',orth_weight=0.,anchor_weight=.1,anchor='uniform'),
        dict(id='LR0',role='ablation',init='linear_residual',orth_weight=0.,anchor_weight=0.,anchor='uniform',feature_space='residual'),
        dict(id='LF1',role='ablation',init='linear_full',orth_weight=0.,anchor_weight=1.,anchor='uniform',feature_space='full')])
    for name,value in [('main_ten_trials.json',main),('ablation_k5_trial1.json',ablation)]:
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(main_models=60,ablation_models=14,files=[str(p) for p in out.iterdir()]),ensure_ascii=False))


if __name__=='__main__':
    main()
