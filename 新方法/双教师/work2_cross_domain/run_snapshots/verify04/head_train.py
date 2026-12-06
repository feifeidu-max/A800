"""CPU-first head-only training on authorized frozen-feature cache entries.

No raw dataset, source samples, checkpoint loader, process launcher or GPU scan
is used here. Actual feature extraction and GPU execution remain separate gates.
"""
from __future__ import annotations

import hashlib
import math
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F


class TrainingBoundaryError(ValueError):
    pass


def tensor_state_hash(module, prefixes=None):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        if prefixes and not any(name == p or name.startswith(p + '.') for p in prefixes):
            continue
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def cache_hash(entries):
    digest = hashlib.sha256()
    for entry in entries:
        digest.update(entry['entry_id'].encode())
        for name in ('features', 'support_target', 'point_id'):
            value = entry[name].detach().cpu().contiguous()
            digest.update(name.encode())
            digest.update(str(value.dtype).encode())
            digest.update(str(tuple(value.shape)).encode())
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def validate_entries(entries, protocol_sha256, source_sha256, registration, *, require_all_novel=True):
    if not entries:
        raise TrainingBoundaryError('No support cache entries')
    if registration.get('protocol_sha256') != protocol_sha256:
        raise TrainingBoundaryError('Registration/protocol mismatch')
    registered = {item['relative_path']: item for item in registration['entries']}
    if len(registered) != len(registration['entries']):
        raise TrainingBoundaryError('Duplicate registered support chunks')
    seen, labels = set(), set()
    for entry in entries:
        required = {'entry_id','features','support_target','point_id','authorized_class_id',
                    'protocol_sha256','source_checkpoint_sha256','parent_scene','split'}
        if not required.issubset(entry):
            raise TrainingBoundaryError('Missing cache provenance: ' + str(sorted(required - set(entry))))
        if set(entry) - required:
            raise TrainingBoundaryError('Unexpected cache field may expose annotation: ' +
                                        str(sorted(set(entry) - required)))
        if entry['entry_id'] in seen:
            raise TrainingBoundaryError('Repeated support entry')
        seen.add(entry['entry_id'])
        if entry['split'] != 'train':
            raise TrainingBoundaryError('Only target train support entries may train a head')
        if entry['protocol_sha256'] != protocol_sha256 or entry['source_checkpoint_sha256'] != source_sha256:
            raise TrainingBoundaryError('Cache/source/protocol mismatch')
        c = entry['authorized_class_id']
        if isinstance(c, bool) or not isinstance(c, int) or c not in range(12, 30):
            raise TrainingBoundaryError('Only authorized novel internal classes 12..29 are supervised')
        labels.add(c)
        authorized = registered.get(entry['entry_id'])
        if authorized is None or authorized['internal_class_id'] != c or authorized['parent_scene'] != entry['parent_scene']:
            raise TrainingBoundaryError('Cache does not correspond to a registered chunk/class/parent')
        if authorized['shot'] != registration['shot'] or authorized['trial'] != registration['trial']:
            raise TrainingBoundaryError('Registration mixes shot/trial budgets')
        feature, target, ids = (entry[k] for k in ('features','support_target','point_id'))
        if not all(isinstance(x, torch.Tensor) and x.device.type == 'cpu' for x in (feature,target,ids)):
            raise TrainingBoundaryError('Cache must be CPU tensors; no hidden GPU allocation')
        if feature.ndim != 2 or feature.shape[1] != 256 or target.shape != (len(feature),) or ids.shape != target.shape:
            raise TrainingBoundaryError('Feature/label/raw-point shape mismatch')
        if not feature.is_floating_point() or not torch.isfinite(feature).all() or feature.requires_grad:
            raise TrainingBoundaryError('Features must be finite frozen float tensors')
        if target.dtype != torch.int64 or ids.dtype != torch.int64 or (ids < 0).any():
            raise TrainingBoundaryError('Labels and raw point IDs must be int64')
        if len(torch.unique(ids)) != len(ids):
            raise TrainingBoundaryError('Cache entry repeats a raw point')
        if not torch.all((target == -1) | (target == c)) or not (target == c).any():
            raise TrainingBoundaryError('Cache exposes nonregistered labels or has no authorized positives')
    if require_all_novel and (labels != set(range(12, 30)) or seen != set(registered)):
        raise TrainingBoundaryError('Real training cache must cover all registered entries and 18 novel classes')
    return {'entries': len(entries), 'novel_classes': sorted(labels),
            'parent_scenes': sorted(set(e['parent_scene'] for e in entries))}


def protection_mask(source_logits, support_target, threshold=0.9, common_ids=(5,6,7,8,9,10,11)):
    if source_logits.shape != (len(support_target), 12):
        raise TrainingBoundaryError('Source logits must have 12 columns')
    probability = source_logits.detach().softmax(-1)
    confidence, prediction = probability.max(-1)
    common = torch.zeros_like(prediction, dtype=torch.bool)
    for c in common_ids:
        common |= prediction == c
    return (confidence >= threshold) & common & (support_target == -1)


def forward_base_mass_loss(logits, source_logits, mask):
    """KL([source12 probability, zero18] || full30 probability), selected points only."""
    if logits.shape != (len(mask), 30) or source_logits.shape != (len(mask), 12):
        raise TrainingBoundaryError('Expected full30 and source12 aligned logits')
    if mask.dtype != torch.bool:
        raise TrainingBoundaryError('Protection mask must be boolean')
    if not mask.any():
        return logits.sum() * 0.0
    q = source_logits.detach().softmax(-1)[mask]
    log_q = source_logits.detach().log_softmax(-1)[mask]
    log_p = logits.log_softmax(-1)[mask, :12]
    return (q * (log_q - log_p)).sum(-1).mean()


def _sample(ids, size, generator):
    if len(ids) <= size:
        return ids
    return ids[torch.randperm(len(ids), generator=generator)[:size]]


def train_on_entries(head, entries: Sequence[Mapping], *, protocol_sha256, source_sha256, registration,
                     seed=20261106, steps_per_entry=10, positive_points=1024,
                     unlabelled_points=1024, learning_rate=1e-3, weight_decay=0.01,
                     anchor_weight=0.0, confidence_threshold=0.9, gradient_clip=5.0,
                     require_all_novel=True):
    """Preparation implementation uses CPU only. GPU use needs a separate reviewed runner.

    Each support entry has equal cyclic exposure. Unlabelled candidates are
    sampled identically in B1/A1; only their loss coefficient differs. No target
    validation labels are accepted by this interface.
    """
    metadata = validate_entries(entries, protocol_sha256, source_sha256, registration,
                                require_all_novel=require_all_novel)
    if any(p.device.type != 'cpu' for p in head.parameters()):
        raise TrainingBoundaryError('This preparation runner is CPU-only')
    if isinstance(steps_per_entry, bool) or int(steps_per_entry) != steps_per_entry or steps_per_entry < 1:
        raise TrainingBoundaryError('Invalid support exposure count')
    if positive_points < 1 or unlabelled_points < 0 or not 0 <= confidence_threshold <= 1:
        raise TrainingBoundaryError('Invalid sampling/threshold')
    if not all(math.isfinite(x) for x in (learning_rate,weight_decay,anchor_weight,gradient_clip)):
        raise TrainingBoundaryError('Non-finite optimization settings')
    if learning_rate <= 0 or weight_decay < 0 or anchor_weight < 0 or gradient_clip <= 0:
        raise TrainingBoundaryError('Invalid optimizer settings')
    named = [(n,p) for n,p in head.named_parameters() if p.requires_grad]
    if not named or any(not (n == 'novel_proto' or n.startswith('classifier_n.')) for n,p in named):
        raise TrainingBoundaryError('Only new novel parameters may be trained')
    frozen_hash = tensor_state_hash(head, ('base_proto','classifier'))
    initial_hash = tensor_state_hash(head)
    inputs_hash = cache_hash(entries)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    optimizer = torch.optim.AdamW([p for _,p in named], lr=learning_rate, weight_decay=weight_decay)
    head.train()
    head.classifier.eval()
    records = []
    exposure = {e['entry_id']: 0 for e in entries}
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(previous_threads, 2))
    try:
        for epoch in range(int(steps_per_entry)):
            order = torch.randperm(len(entries), generator=generator).tolist()
            for entry_index in order:
                e = entries[entry_index]
                target = e['support_target']
                pos = _sample(torch.nonzero(target >= 0).flatten(), positive_points, generator)
                unlab = _sample(torch.nonzero(target == -1).flatten(), unlabelled_points, generator)
                ids = torch.cat((pos, unlab))
                feature = e['features'][ids]
                labels = target[ids]
                optimizer.zero_grad(set_to_none=True)
                logits = head(feature)
                source_logits = logits[:, :12].detach()
                cross_entropy = F.cross_entropy(logits[:len(pos)], labels[:len(pos)])
                protect = protection_mask(source_logits, labels, confidence_threshold)
                anchor = forward_base_mass_loss(logits, source_logits, protect)
                loss = cross_entropy + anchor_weight * anchor
                if not torch.isfinite(loss):
                    raise TrainingBoundaryError('Non-finite head loss')
                loss.backward()
                if any(p.grad is not None for n,p in head.named_parameters()
                       if n == 'base_proto' or n.startswith('classifier.')):
                    raise TrainingBoundaryError('Frozen source head received a gradient')
                norm = torch.nn.utils.clip_grad_norm_([p for _,p in named], gradient_clip)
                if not torch.isfinite(norm):
                    raise TrainingBoundaryError('Non-finite head gradient')
                optimizer.step()
                exposure[e['entry_id']] += 1
                records.append(dict(step=len(records), epoch=epoch, entry_id=e['entry_id'],
                    sample_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                    positive_points=len(pos), unlabelled_points=len(unlab), protected_points=int(protect.sum()),
                    ce=float(cross_entropy.detach()), anchor=float(anchor.detach()),
                    loss=float(loss.detach()), gradient_norm=float(norm)))
    finally:
        torch.set_num_threads(previous_threads)
    if tensor_state_hash(head, ('base_proto','classifier')) != frozen_hash:
        raise TrainingBoundaryError('Frozen source head state changed')
    if cache_hash(entries) != inputs_hash:
        raise TrainingBoundaryError('Frozen-feature cache was modified')
    return dict(status='completed_cpu_preparation', initial_head_sha256=initial_hash,
        final_head_sha256=tensor_state_hash(head), frozen_base_sha256=frozen_hash,
        cache_sha256=inputs_hash, frozen_base_unchanged=True, cache_unchanged=True,
        trainable_names=[n for n,p in named], exposure=exposure, records=records,
        metadata=metadata, seed=seed, anchor_weight=anchor_weight,
        limitations=['CPU cached-feature preparation, not a real domain-adaptation result',
                     'No model backbone or target validation accessed'])
