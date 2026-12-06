"""Read authorized cached supports to diagnose group competition, never query GT."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code-root', required=True)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--trained', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.code_root).resolve()))
    import numpy as np
    import torch
    from build_support_cache import load_cache
    from novel_head import CrossDomainHead, SOURCE_BASE_NAMES
    from head_train import protection_mask, tensor_state_hash
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '7':
        raise RuntimeError('GPU7 only')
    output = Path(args.out)
    if output.exists():
        raise FileExistsError('Keep old diagnostic evidence')
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.85, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    registration = json.loads((Path(args.code_root)/'evidence/target_k5_trial1_manifest.json').read_text())
    entries, state, manifest = load_cache(args.cache, registration)
    names = ['Sinit_20261106','B1_20261106','A1_20261106','Sinit_20261107','B1_20261107','A1_20261107']
    heads, head_hashes = {}, {}
    for name in names:
        seed = int(name.rsplit('_',1)[1])
        checkpoint = Path(args.trained)/('head_'+name+'.pth')
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        head = CrossDomainHead.from_source_state(state, SOURCE_BASE_NAMES, seed=seed)
        head.load_state_dict(payload['state_dict'], strict=True)
        if tensor_state_hash(head) != payload['head_sha256']:
            raise RuntimeError('Changed head')
        head_hashes[name] = payload['head_sha256']
        heads[name] = head.requires_grad_(False).eval().cuda()
    rows = {name: [] for name in names}
    sampled = []
    began = time.time()
    for number, entry in enumerate(entries):
        target = entry['support_target']
        gen = torch.Generator().manual_seed(20261106+number)
        pos = torch.nonzero(target>=12).flatten()
        unl = torch.nonzero(target==-1).flatten()
        ids = torch.cat([pos[torch.randperm(len(pos),generator=gen)[:512]],
                         unl[torch.randperm(len(unl),generator=gen)[:512]]])
        feature = entry['features'][ids].cuda()
        labels = target[ids].cuda()
        sampled.append(dict(entry_id=entry['entry_id'], positive=int((labels>=12).sum()),
            unlabelled=int((labels==-1).sum()), point_id_sha256=hashlib.sha256(entry['point_id'][ids].numpy().tobytes()).hexdigest()))
        with torch.inference_mode():
            source = next(iter(heads.values())).source_logits(feature)
            protect = protection_mask(source,labels,.9)
            for name, head in heads.items():
                logits = head(feature)
                prob = logits.softmax(1)
                source_max, source_class = source.max(1)
                novel_max, novel_class = logits[:,12:].max(1)
                pred = logits.argmax(1)
                positive = labels>=12
                gap = novel_max-source_max
                def values(mask):
                    if not mask.any():
                        return None
                    return dict(count=int(mask.sum()),
                        base_mass_mean=float(prob[mask,:12].sum(1).mean()),
                        base_prediction_rate=float((pred[mask]<12).float().mean()),
                        source_max_mean=float(source_max[mask].mean()), novel_max_mean=float(novel_max[mask].mean()),
                        source_max_q=torch.quantile(source_max[mask],torch.tensor([.1,.5,.9],device='cuda')).cpu().tolist(),
                        novel_max_q=torch.quantile(novel_max[mask],torch.tensor([.1,.5,.9],device='cuda')).cpu().tolist(),
                        novel_minus_base_margin_q=torch.quantile(gap[mask],torch.tensor([.1,.5,.9],device='cuda')).cpu().tolist())
                row=dict(entry_id=entry['entry_id'], class_id=entry['authorized_class_id'],
                    positive=values(positive), source_highconfidence_unlabelled_proxy=values(protect),
                    novel_positive_accuracy=float((pred[positive]==labels[positive]).float().mean()),
                    novel_conditional_positive_accuracy=float((novel_class[positive]+12==labels[positive]).float().mean()),
                    novel_positive_ce=float(torch.nn.functional.cross_entropy(logits[positive],labels[positive])))
                rows[name].append(row)
        if (number+1)%15==0 or number+1==len(entries):
            print(json.dumps(dict(stage='support_diagnostics',completed=number+1,total=len(entries))),flush=True)
    summary={}
    for name, records in rows.items():
        proxy=[r['source_highconfidence_unlabelled_proxy'] for r in records if r['source_highconfidence_unlabelled_proxy']]
        proxy_n=sum(r['count'] for r in proxy)
        summary[name]=dict(
            per_entry_positive_accuracy_mean=float(np.mean([r['novel_positive_accuracy'] for r in records])),
            per_entry_novel_conditional_accuracy_mean=float(np.mean([r['novel_conditional_positive_accuracy'] for r in records])),
            per_entry_positive_ce_mean=float(np.mean([r['novel_positive_ce'] for r in records])),
            source_proxy_points=proxy_n,
            source_proxy_base_mass=sum(r['base_mass_mean']*r['count'] for r in proxy)/proxy_n,
            source_proxy_base_prediction_rate=sum(r['base_prediction_rate']*r['count'] for r in proxy)/proxy_n,
            novel_proto_norms=heads[name].novel_proto.norm(dim=1).cpu().tolist(),
            novel_classifier_weight_norms=[float(p.norm()) for p in heads[name].classifier_n.parameters()])
    report=dict(schema='cross_domain_support_diagnostic_v1', elapsed_seconds=time.time()-began,
        cache_identity_sha256=manifest['cache_identity_sha256'],head_sha256=head_hashes,
        query_gt_accessed=False,source_samples_accessed=False,
        source_proxy_caution='Unlabelled high-confidence source predictions are only proxies, not verified base GT or precision.',
        sampling=sampled,summary=summary,entries=rows,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as handle:
        json.dump(report,handle,ensure_ascii=False,indent=2)
    print(json.dumps(dict(status='complete',summary=summary,seconds=report['elapsed_seconds'])),flush=True)


if __name__=='__main__':
    main()
