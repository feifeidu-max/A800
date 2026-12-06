"""Exact-expression shared source path for frozen prototype and linear heads.

Callers must bind this file hash and pass a real-device equivalence check before
using it for formal predictions. All head calls retain 4096-point boundaries.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F


def shared_logits_chunk(features, heads):
    if not heads:
        raise ValueError('Empty head registry')
    sample=next(iter(heads.values()))
    if features.shape[0]>4096:
        raise ValueError('Keep the verified original head chunk size')
    with torch.no_grad(), torch.autocast(device_type=features.device.type,enabled=False):
        q=features.detach().float()
        base=F.normalize(sample.base_proto.float(),p=2,dim=-1)
        projection=q@base.t()
        base_fg=projection.unsqueeze(2)*base.unsqueeze(0)
        base_logits=sample.classifier(base_fg.reshape(len(q)*12,256)).view(len(q),12)
        prototype_residual=q.unsqueeze(1)-base_fg.sum(1,keepdim=True)
        linear_residual=None
        output={}
        for name,head in heads.items():
            if hasattr(head,'novel_classifier'):
                if head.feature_space=='full':
                    novel=head.novel_classifier(q)
                elif head.feature_space=='residual':
                    if linear_residual is None:
                        linear_residual=q-(q@base.t())@base
                    novel=head.novel_classifier(linear_residual)
                else:
                    raise ValueError('Unknown linear feature space')
            else:
                prototypes=F.normalize(head.novel_proto.float(),p=2,dim=-1)
                projection_n=prototype_residual.squeeze(1)@prototypes.t()
                novel_fg=projection_n.unsqueeze(2)*prototypes.unsqueeze(0)
                background=prototype_residual-novel_fg.sum(1,keepdim=True)
                features_n=torch.cat([background,novel_fg],dim=1)
                novel=head.classifier_n(features_n.reshape(len(q)*19,256)).view(len(q),19)[:,1:]
            output[name]=torch.cat([base_logits,novel],dim=1)
        return output


def shared_fragment_logits_cpu(features,heads):
    collected={name:[] for name in heads}
    with torch.inference_mode():
        for part in features.split(4096):
            output=shared_logits_chunk(part,heads)
            for name,value in output.items():
                collected[name].append(value)
        return {name:torch.cat(parts,dim=0).cpu() for name,parts in collected.items()}
