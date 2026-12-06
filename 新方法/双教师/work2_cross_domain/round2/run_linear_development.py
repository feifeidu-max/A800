"""Explore six predeclared linear heads using exactly the existing support folds."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import torch
import torch.nn.functional as F


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap=argparse.ArgumentParser()
    for name in ('code-root','development-code-root','cache','folds','spec','reference-summary','out'):
        ap.add_argument('--'+name,required=True)
    args=ap.parse_args()
    dev=load_module('dev_authored',Path(args.development_code_root)/'run_development.py')
    lin=load_module('linear_authored',Path(__file__).with_name('linear_head.py'))
    old=dev.load_old_code(args.code_root)
    spec=old.cache.read_json(args.spec)
    folds=old.cache.read_json(args.folds)
    baseline=old.cache.read_json(args.reference_summary)
    assert baseline['status']=='complete' and baseline['completed']==48
    assert baseline['summary_sha256']==dev.digest(dev.excluding(baseline,'summary_sha256'))
    assert spec['schema']=='cross_domain_linear_development_v1' and len(spec['candidates'])==6
    assert spec['seeds']==[20261106,20261107]
    registration=old.cache.read_json(old.root/'evidence/target_k5_trial1_manifest.json')
    entries,source_state,cache_manifest=old.cache.load_cache(args.cache,registration)
    assert folds['canonical_sha256']==dev.digest(dev.excluding(folds,'canonical_sha256'))
    assert cache_manifest['cache_identity_sha256']==baseline['binding']['cache_identity_sha256']
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='7'
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.85,0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    hp=spec['training']
    binding=dict(spec_sha256=dev.digest(spec),folds_sha256=folds['canonical_sha256'],
        cache_identity_sha256=cache_manifest['cache_identity_sha256'],reference_summary_sha256=baseline['summary_sha256'],
        code_sha256={str(p.name):old.cache.sha256_file(p) for p in
            (Path(__file__),Path(__file__).with_name('linear_head.py'),Path(args.development_code_root)/'run_development.py')})
    runs=[]
    started=time.time()
    with old.cache.directory_lock(out):
        if (out/'summary.json').exists():
            prior=old.cache.read_json(out/'summary.json')
            assert prior['binding']==binding
        summary=dict(schema='cross_domain_linear_development_result_v1',binding=binding,status='running',runs=[],
                     completed=0,total=36,query_gt_used=False)
        old.cache.atomic_json(out/'summary.json',summary)
        for candidate in spec['candidates']:
            for fold in folds['folds']:
                train,val,trainreg,valreg=dev.split_fold(old,entries,registration,fold)
                for seed in spec['seeds']:
                    name='%s_fold%d_%d'%(candidate['id'],fold['fold_id'],seed)
                    result_path=out/('result_'+name+'.json')
                    checkpoint_path=out/('head_'+name+'.pth')
                    active=dict(candidate=candidate['id'],fold_id=fold['fold_id'],seed=seed)
                    def progress(step=0):
                        elapsed=time.time()-started
                        old.cache.atomic_json(out/'progress.json',dict(status='running',completed=len(runs),total=36,
                            active=active,active_step=step,elapsed_seconds=elapsed,
                            eta_seconds=(elapsed/len(runs)*(36-len(runs))) if runs else None))
                    progress()
                    if result_path.exists():
                        result=old.cache.read_json(result_path)
                        assert result['binding']==binding and result['candidate']==candidate['id']
                        assert old.cache.sha256_file(checkpoint_path)==result['checkpoint_sha256']
                    else:
                        tick=time.time()
                        source=old.head.CrossDomainHead.from_source_state(source_state,old.head.SOURCE_BASE_NAMES,seed=seed)
                        head=lin.LinearNovelHead(source,seed,candidate['feature_space']).cuda()
                        basehash=old.train.tensor_state_hash(head,('base_proto','classifier'))
                        init_hash=old.train.tensor_state_hash(head)
                        optimizer=torch.optim.AdamW(head.novel_classifier.parameters(),lr=hp['learning_rate'],weight_decay=hp['weight_decay'])
                        gen=torch.Generator().manual_seed(seed)
                        fingerprint='0'*64
                        exposure={e['entry_id']:0 for e in train}
                        cachehash=old.train.cache_hash(train)
                        step=0
                        for _ in range(hp['passes']):
                            for ix in torch.randperm(len(train),generator=gen).tolist():
                                entry=train[ix]
                                target=entry['support_target']
                                positive=old.train._sample(torch.nonzero(target>=0).flatten(),hp['positive_points'],gen)
                                unknown=old.train._sample(torch.nonzero(target==-1).flatten(),hp['unlabelled_points'],gen)
                                ids=torch.cat((positive,unknown))
                                feat=entry['features'][ids].cuda()
                                label=target[ids].cuda()
                                optimizer.zero_grad(set_to_none=True)
                                logits=head(feat)
                                anchor,mask=dev.protection_loss(logits,logits[:,:12].detach(),label,
                                    mode='uniform',threshold=hp['source_confidence_threshold'])
                                ce=F.cross_entropy(logits[:len(positive)],label[:len(positive)])
                                loss=ce+candidate['anchor_weight']*anchor
                                assert torch.isfinite(loss)
                                loss.backward()
                                norm=torch.nn.utils.clip_grad_norm_(list(head.novel_classifier.parameters()),hp['gradient_clip'])
                                assert torch.isfinite(norm)
                                optimizer.step()
                                fingerprint=old.runner._sampling_fingerprint(fingerprint,entry['entry_id'],entry['point_id'][ids])
                                exposure[entry['entry_id']]+=1
                                step+=1
                                if step%90==0 or step==600:
                                    progress(step)
                        assert step==600 and set(exposure.values())=={10}
                        assert basehash==old.train.tensor_state_hash(head,('base_proto','classifier'))
                        assert all(p.grad is None for p in head.classifier.parameters())
                        assert cachehash==old.train.cache_hash(train)
                        evaluated=dev.evaluate_entries(head,val,chunk_points=hp['validation_chunk_points'])
                        metrics=dev.aggregate_entries(evaluated['entries'],valreg)
                        payload=dict(schema='cross_domain_linear_head_v1',state_dict={k:v.detach().cpu() for k,v in head.state_dict().items()},
                            candidate=candidate['id'],feature_space=candidate['feature_space'],seed=seed,fold_id=fold['fold_id'],step=600,
                            initial_head_sha256=init_hash,head_sha256=old.train.tensor_state_hash(head),frozen_base_sha256=basehash,
                            protocol_sha256=registration['protocol_sha256'],cache_identity_sha256=cache_manifest['cache_identity_sha256'])
                        old.cache.atomic_torch(checkpoint_path,payload)
                        result=dict(status='complete',binding=binding,candidate=candidate['id'],seed=seed,fold_id=fold['fold_id'],
                            elapsed_seconds=time.time()-tick,evaluation=evaluated,metrics=metrics,checkpoint=checkpoint_path.name,
                            checkpoint_sha256=old.cache.sha256_file(checkpoint_path),
                            training=dict(steps=step,exposure=exposure,sampling_fingerprint=fingerprint,cache_sha256=cachehash,frozen_base_sha256=basehash),
                            checks=dict(base_frozen=True,cache_unchanged=True,exact_budget=True,no_query_gt=True))
                        old.cache.atomic_json(result_path,result)
                        del head,optimizer,source
                        torch.cuda.empty_cache()
                    # Each run has exactly the original B1 fold's point exposure/order.
                    baseline_run=next(r for r in baseline['runs'] if r['candidate']=='B1' and r['fold_id']==fold['fold_id'] and r['seed']==seed)
                    source_result=old.cache.read_json(Path(args.reference_summary).parent/baseline_run['result'])
                    for key in ('sampling_fingerprint','exposure','cache_sha256','frozen_base_sha256'):
                        assert result['training'][key]==source_result['training'][key], key
                    runs.append(result)
                    summary['runs'].append({k:result[k] for k in ('candidate','seed','fold_id','metrics','checkpoint','checkpoint_sha256')})
                    summary['completed']=len(runs)
                    old.cache.atomic_json(out/'summary.json',summary)
                    progress(600)
                    print(json.dumps(dict(stage='linear_development',completed=len(runs),total=36,**active)),flush=True)
        summaries={'B1':baseline['candidates']['B1']}
        for candidate in spec['candidates']:
            selected=[r for r in runs if r['candidate']==candidate['id']]
            summaries[candidate['id']]=dict(oof_by_seed={str(seed):dev.aggregate_entries(
                [e for r in selected if r['seed']==seed for e in r['evaluation']['entries']],registration) for seed in spec['seeds']},
                fold_by_seed={'%d:%d'%(r['fold_id'],r['seed']):r['metrics'] for r in selected},
                checks=dict(all_runs_complete=True,all_invariants=True))
        selection_spec=dict(candidates=[dict(id='B1')]+spec['candidates'],seeds=spec['seeds'],selection=dict(minimum_nonnegative_folds=4))
        summary.update(status='complete',candidates=summaries,selection=dev.select_candidates(summaries,selection_spec),
            elapsed_seconds=time.time()-started)
        summary['summary_sha256']=dev.digest(summary)
        old.cache.atomic_json(out/'summary.json',summary)
        old.cache.atomic_json(out/'progress.json',dict(status='complete',completed=36,total=36,elapsed_seconds=time.time()-started,eta_seconds=0))
        print(json.dumps(dict(status='complete',selection=summary['selection'])),flush=True)


if __name__=='__main__':
    main()
