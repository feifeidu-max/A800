#!/usr/bin/env python3
"""Scene-level reliable entropy and SAM adaptation, without query ground truth."""
import time

_ENTRY = time.monotonic()
import _thread
import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
from pathlib import Path
import sys
import threading
import traceback

sys.dont_write_bytecode = True
import numpy as np

REFERENCE_SHA = '6546817548f5f579c40ca82770fdaf52d43edc595412763516c7605033f456fc'
PROTOCOL_SHA = '59ff34f7c2d819ab672ceb1518025a0c3223a759f896c89a047e5fdb5b66d98d'
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
CACHE_SHA = '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
BRANCHES = ('source', 'zero_update', 'adam_half', 'sgd_entropy', 'reliable_entropy', 'sam_entropy', 'sar')
NONZERO = ('adam_half', 'sgd_entropy', 'reliable_entropy', 'sam_entropy', 'sar')
BUDGETS = {'smoke': (1500, 1530), 'full': (9000, 9030)}
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'prediction_seal.json', 'timeout.json'}
CLASSES = 57
E0 = .4 * math.log(CLASSES)


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value, replace=False):
    path = Path(path); target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('w' if replace else 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace:
        os.replace(target, path)


def save_arrays(path, arrays):
    need(all(isinstance(v, np.ndarray) and v.dtype.kind != 'O' for v in arrays.values()), 'object arrays forbidden')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays); stream.flush(); os.fsync(stream.fileno())


def load_module(path, expected, name):
    need(sha(path) == expected, 'module SHA before import')
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'cannot load verified module')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    need(sha(path) == expected and Path(module.__file__).resolve() == Path(path).resolve(), 'module changed during import')
    return module


def offsets_for(indices):
    return np.asarray([0] + list(np.cumsum([len(index) for index in indices], dtype=np.int64)), dtype=np.int64)


def grad_norm(ref, params, names):
    gradients = ref.tensor_arrays(names, params, grads=True)
    keys = [key for key in gradients if key != 'names']
    value = float(np.sqrt(sum(float(np.square(gradients[key].astype(np.float64)).sum()) for key in keys)))
    need(np.isfinite(value), 'nonfinite gradient norm')
    return gradients, value


def displacement(arm):
    total = 0.
    for key, before in arm['source'].items():
        if key != 'names':
            delta = arm['after'][key].astype(np.float64) - before.astype(np.float64)
            total += float(np.square(delta).sum(dtype=np.float64))
    return float(np.sqrt(total))


def arm_arrays(arms):
    names = arms['zero_update']['names']; result = {'names': np.asarray(names)}
    for label, arm in arms.items():
        need(arm['names'] == names, 'normalization parameter inventory changed')
        for kind in ('source', 'after', 'gradients'):
            for key, value in arm.get(kind, {}).items():
                if key != 'names': result[label + '_' + kind + '_' + key] = value
        for key, value in arm.get('first_gradients', {}).items():
            if key != 'names': result[label + '_first_gradients_' + key] = value
    return result


def batch_outputs(ref, extractor, io, ops, torch, collate, fragment, index):
    batch = ref.fresh_batch(fragment, index, collate, io, torch, extractor.device)
    logits = extractor.model(batch)['seg_logits']
    need(logits.shape == (len(index), CLASSES) and logits.dtype == torch.float32, 'fragment logits schema')
    entropy = ops.entropy_values(logits)
    need(entropy.shape == (len(index),) and bool(torch.isfinite(entropy).all().item()), 'invalid fragment entropy')
    prob = torch.softmax(logits.detach(), dim=-1).float().cpu().numpy()
    need(prob.shape == (len(index), CLASSES) and np.isfinite(prob).all(), 'invalid fragment probability')
    return logits, entropy, prob, batch


def make_stat_storage(directory, label, nvisits):
    path = Path(directory) / (label + '_prob.npy')
    return np.lib.format.open_memmap(str(path), mode='w+', dtype=np.float32, shape=(nvisits, CLASSES))


def stat_pass(ref, extractor, io, ops, torch, collate, prepared, directory, label, check, progress, cost,
              first_masks=None, aggregate=False):
    cuda = extractor.device.startswith('cuda'); model = extractor.model
    offsets = offsets_for(prepared['indices']); total = int(offsets[-1])
    probs = make_stat_storage(directory, label, total)
    cost.update(scratch_probability_bytes=total*CLASSES*np.dtype(np.float32).itemsize,
                scratch_write_seconds=0.)
    entropies = np.empty(total, np.float32); masks = []; captured = []
    accumulator = io.FragmentAccumulator(len(prepared['raw']), CLASSES) if aggregate else None
    def capture(_module, _inputs, output):
        feat = output.feat if hasattr(output, 'feat') else output
        need(isinstance(feat, torch.Tensor) and feat.ndim == 2 and feat.shape[1] == 256, 'backbone hook schema')
        captured.append(feat.detach())
    handle = model.backbone.register_forward_hook(capture) if aggregate else None
    cost.update(forward_seconds=0., aggregate_seconds=0., forward_calls=0)
    ref.restore_rng(torch, prepared['post_rng'], cuda)
    try:
        with torch.no_grad():
            for k, (fragment, index) in enumerate(zip(prepared['fragments'], prepared['indices'])):
                check(); progress('stat', k+1, len(prepared['fragments']))
                captured.clear(); ref.sync(torch, cuda); tick = time.perf_counter()
                logits, entropy, prob, batch = batch_outputs(ref, extractor, io, ops, torch, collate, fragment, index)
                if aggregate:
                    need(len(captured) == 1 and captured[0].shape[0] == len(index), 'stat feature/logit alignment')
                    feat = captured[0].float().cpu().numpy()
                h = entropy.detach().float().cpu().numpy()
                ref.sync(torch, cuda); cost['forward_seconds'] += time.perf_counter()-tick; cost['forward_calls'] += 1
                tick = time.perf_counter(); start, end = int(offsets[k]), int(offsets[k+1])
                write_tick = time.perf_counter(); probs[start:end] = prob
                cost['scratch_write_seconds'] += time.perf_counter()-write_tick; entropies[start:end] = h
                mask = h < E0
                if first_masks is not None: mask = mask & first_masks[k]
                masks.append(mask)
                if aggregate: accumulator.add(index, prob, feat)
                cost['aggregate_seconds'] += time.perf_counter()-tick
                captured.clear(); del logits, entropy, prob, batch, h
                if extractor.cfg.get('empty_cache', False) and cuda: torch.cuda.empty_cache()
        probs.flush()
        mass = float(ops.selected_mass(prepared['weights'], masks))
        need(np.isfinite(mass) and 0 <= mass <= 1.+1e-12, 'invalid scene selected mass')
        prob32 = None
        if aggregate:
            tick = time.perf_counter(); prob32, _ = accumulator.finish(None, len(prepared['raw']))
            cost['aggregate_seconds'] += time.perf_counter()-tick; ref.probability_gate(prob32, len(prepared['raw']))
        need(ref.tree_fingerprint(prepared['fragments']) == prepared['input_hash'], 'stat changed fragments')
        return dict(probs=probs, entropies=entropies, masks=masks, mass=mass, offsets=offsets, prob32=prob32)
    finally:
        if handle is not None: handle.remove()


def gradient_pass(ref, extractor, io, ops, torch, collate, prepared, params, names, optimizer, check, progress, cost,
                  stat=None, mask=None, mass=1., threshold_reference=None):
    cuda = extractor.device.startswith('cuda'); optimizer.zero_grad(set_to_none=True)
    cost.update(forward_seconds=0., backward_seconds=0., scratch_read_seconds=0., forward_calls=0, backward_calls=0)
    ref.restore_rng(torch, prepared['post_rng'], cuda)
    replay = dict(max_prob_diff=0., argmax_different=0, max_entropy_diff=0., mask_flips=0,
                  min_threshold_distance=None)
    losses = []
    for k, (fragment, index, weights) in enumerate(zip(prepared['fragments'], prepared['indices'], prepared['weights'])):
        check(); progress('adapt', k+1, len(prepared['fragments']))
        ref.sync(torch, cuda); tick = time.perf_counter()
        logits, entropy, prob, batch = batch_outputs(ref, extractor, io, ops, torch, collate, fragment, index)
        mask_k = np.ones(len(index), dtype=bool) if mask is None else mask[k]
        if mask is None:
            weight_t = torch.as_tensor(weights, dtype=torch.float32, device=logits.device)
            loss = ops.entropy_weighted(logits, weight_t)
        else:
            loss = ops.masked_entropy(logits, weights, mask_k, mass)
        need(loss.ndim == 0 and bool(torch.isfinite(loss).item()), 'nonfinite masked entropy')
        if stat is not None:
            begin, end = int(stat['offsets'][k]), int(stat['offsets'][k+1])
            read_tick = time.perf_counter(); old = np.asarray(stat['probs'][begin:end]).copy()
            cost['scratch_read_seconds'] += time.perf_counter()-read_tick; h = entropy.detach().float().cpu().numpy()
            replay['max_prob_diff'] = max(replay['max_prob_diff'], float(np.max(np.abs(prob-old))))
            replay['argmax_different'] += int(np.count_nonzero(prob.argmax(1) != old.argmax(1)))
            replay['max_entropy_diff'] = max(replay['max_entropy_diff'], float(np.max(np.abs(h-stat['entropies'][begin:end]))))
            current = h < E0
            if threshold_reference is not None: current = current & threshold_reference[k]
            replay['mask_flips'] += int(np.count_nonzero(current != mask_k))
            distance = float(np.min(np.abs(h.astype(np.float64)-E0)))
            previous = replay['min_threshold_distance']
            replay['min_threshold_distance'] = distance if previous is None else min(previous, distance)
        ref.sync(torch, cuda); cost['forward_seconds'] += time.perf_counter()-tick; cost['forward_calls'] += 1
        losses.append(float(loss.detach().cpu().item()))
        progress('backward', k+1, len(prepared['fragments']))
        tick = time.perf_counter(); loss.backward(); ref.sync(torch, cuda)
        cost['backward_seconds'] += time.perf_counter()-tick; cost['backward_calls'] += 1
        del logits, entropy, prob, batch, loss
        if extractor.cfg.get('empty_cache', False) and cuda: torch.cuda.empty_cache()
    gradients, norm = grad_norm(ref, params, names)
    if stat is not None: need(replay['max_prob_diff'] <= 1e-5, 'stat/gradient replay probability mismatch')
    need(ref.tree_fingerprint(prepared['fragments']) == prepared['input_hash'], 'gradient changed fragments')
    return dict(gradients=gradients, grad_norm=norm, loss=float(sum(losses)), replay=replay)


def run_branch(ref, extractor, io, ops, torch, collate, prepared, label, first_stat, directory, check, progress, cost):
    cuda = extractor.device.startswith('cuda'); model = extractor.model
    names, params = ops.configure(model)
    selected = {id(p) for p in params}
    need(names and len(names) == len(params) and not any(m.training for m in model.modules())
         and all(p.requires_grad == (id(p) in selected) for p in model.parameters()), 'normalization parameter scope')
    source = ref.tensor_arrays(names, params); before_state = ops.state_fingerprint(model)
    lr = 0. if label == 'zero_update' else .0005 if label == 'adam_half' else .001
    optimizer = ops.make_optimizer(params, lr) if label in ('zero_update', 'adam_half') else ops.make_sgd(params)
    arm = dict(names=names, source=source, after=source, gradients={'names': np.asarray(names)},
               first_gradients={'names': np.asarray(names)}, grad_norm=0., first_grad_norm=None, second_grad_norm=None,
               first_loss=None, second_loss=None, first_replay=None, second_replay=None,
               perturb=None, skipped=False, skip_stage=None, skip_reason=None, counts=cost)
    sar = label == 'sar'; reliable = label in ('reliable_entropy', 'sar'); sam = label in ('sam_entropy', 'sar')
    mask = first_stat['masks'] if reliable else None
    mass = first_stat['mass'] if reliable else 1.
    second_stat = None; perturb = None
    try:
        if reliable and mass == 0:
            arm.update(skipped=True, skip_stage='first_selection', skip_reason='empty_reliable_mass')
            return arm, second_stat
        cost['first_gradient'] = {}
        first = gradient_pass(ref, extractor, io, ops, torch, collate, prepared, params, names, optimizer,
                              check, progress, cost['first_gradient'], stat=first_stat if reliable else None,
                              mask=mask, mass=mass)
        arm.update(first_loss=first['loss'], first_grad_norm=first['grad_norm'], first_replay=first['replay'] if reliable else None,
                   first_gradients=first['gradients'], gradients=first['gradients'], grad_norm=first['grad_norm'])
        if label != 'zero_update' and first['grad_norm'] == 0:
            arm.update(skipped=True, skip_stage='first_gradient', skip_reason='zero_gradient')
            return arm, second_stat
        if sam:
            progress('perturb', 0, len(prepared['fragments']))
            ref.sync(torch, cuda); tick = time.perf_counter()
            perturb = ops.perturb(params)
            ref.sync(torch, cuda); cost['perturb_seconds'] = time.perf_counter()-tick
            arm['perturb'] = perturb['diagnostics']
            need(not perturb['diagnostics']['skipped'], 'positive gradient unexpectedly skipped perturb')
            if sar:
                cost['second_stat'] = {}
                second_stat = stat_pass(ref, extractor, io, ops, torch, collate, prepared, directory, 'sar_second',
                                        check, progress, cost['second_stat'], first_masks=first_stat['masks'])
                if second_stat['mass'] == 0:
                    arm.update(skipped=True, skip_stage='second_selection', skip_reason='empty_reliable_mass')
                    return arm, second_stat
            cost['second_gradient'] = {}
            second = gradient_pass(ref, extractor, io, ops, torch, collate, prepared, params, names, optimizer,
                                   check, progress, cost['second_gradient'], stat=second_stat,
                                   mask=second_stat['masks'] if sar else None,
                                   mass=second_stat['mass'] if sar else 1.,
                                   threshold_reference=first_stat['masks'] if sar else None)
            arm.update(second_loss=second['loss'], second_grad_norm=second['grad_norm'],
                       second_replay=second['replay'] if sar else None,
                       gradients=second['gradients'], grad_norm=second['grad_norm'])
            if second['grad_norm'] == 0:
                arm.update(skipped=True, skip_stage='second_gradient', skip_reason='zero_gradient')
                return arm, second_stat
            ref.sync(torch, cuda); tick = time.perf_counter(); ops.restore_perturb(params, perturb['saved'])
            ref.sync(torch, cuda); cost['perturb_restore_seconds'] = time.perf_counter()-tick
            perturb = None
            need(ref.params_equal(source, ref.tensor_arrays(names, params)), 'SAM restore not bitwise exact')
            # restore_perturb copies parameter values only; g2 remains attached to params.
            current, current_norm = grad_norm(ref, params, names)
            need(ref.params_equal(current, arm['gradients']) and current_norm == arm['grad_norm'], 'SAM restore changed second gradient')
        progress('update', len(prepared['fragments']), len(prepared['fragments']))
        ref.sync(torch, cuda); tick = time.perf_counter(); optimizer.step(); ref.sync(torch, cuda)
        cost['update_seconds'] = time.perf_counter()-tick; cost['update_steps'] = 1
        arm['after'] = ref.tensor_arrays(names, params)
        after_state = ops.state_fingerprint(model)
        need(all(after_state[key] == before_state[key] for key in ('non_norm_parameters', 'buffers')), 'branch changed non-norm parameters or buffers')
        if label == 'zero_update': need(ref.params_equal(source, arm['after']), 'zero learning rate changed parameters')
        return arm, second_stat
    finally:
        if perturb is not None:
            ref.sync(torch, cuda); tick = time.perf_counter(); ops.restore_perturb(params, perturb['saved']); ref.sync(torch, cuda)
            cost['perturb_restore_seconds'] = cost.get('perturb_restore_seconds', 0.) + time.perf_counter()-tick
            need(ref.params_equal(source, ref.tensor_arrays(names, params)), 'SAM finally restore failed')


def scene_run(ref, extractor, io, ops, torch, collate, scene, n, directory, check, cost, progress=lambda *args: None):
    cuda = extractor.device.startswith('cuda'); model = extractor.model
    initial_rng, initial_backend = ref.capture_rng(torch, cuda), ref.backend_state(torch)
    initial_fingerprint = ops.state_fingerprint(model); initial_sha = extractor.sha256_model()
    snapshot = ops.snapshot_model(model); primary = None
    try:
        need(initial_sha == MODEL_SHA, 'source model SHA before scene')
        cost['phase'] = 'reference'; progress('source', None, None, None)
        ref.sync(torch, cuda); tick = time.perf_counter(); reference = extractor.extract_scene(scene, split='val')
        ref.sync(torch, cuda); cost['reference_wall_seconds'] = time.perf_counter()-tick
        ref.validate_reference(reference, scene, n)
        need(ops.state_fingerprint(model) == initial_fingerprint and ref.rng_equal(initial_rng, ref.capture_rng(torch, cuda)),
             'independent source changed model/RNG')
        cost['reference_timings'] = reference['timings']; cost['reference_forward_fragment_calls'] = int(reference['timings']['fragments'])
        cost['phase'] = 'prepare'; progress('prepare', None, None, None); tick = time.perf_counter()
        with extractor._rng(ref.scene_seed(scene)):
            prepared = ref.prepare_fragments(extractor, io, scene, torch, cuda)
            cost['prepare_seconds'] = time.perf_counter()-tick
            need(len(prepared['raw']) == n and reference['coord'].tobytes() == prepared['raw'].tobytes(), 'prepared raw axis mismatch')
            sumvisits = sum(len(index) for index in prepared['indices'])
            expected_bytes = sumvisits * CLASSES * np.dtype(np.float32).itemsize
            free_bytes = shutil.disk_usage(directory).free
            cost.update(scratch_visits=sumvisits, scratch_expected_probability_bytes_each=expected_bytes,
                        scratch_expected_two_arrays_bytes=2*expected_bytes, scratch_free_bytes=free_bytes)
            need(free_bytes > 2*expected_bytes + 1024*1024, 'insufficient scratch disk for visit probabilities')
            cost['phase'] = 'source_reliable_stat'; cost['source_reliable_stat'] = {}
            def stat_progress(phase, pos, total): progress(phase, 'source_stat', pos, total)
            first = stat_pass(ref, extractor, io, ops, torch, collate, prepared, directory, 'source_first',
                              check, stat_progress, cost['source_reliable_stat'], aggregate=True)
            stat_parity = ref.source_parity(reference['prob'], first['prob32'])
            probabilities = np.empty((7, n, CLASSES), dtype=np.float32); probabilities[0] = reference['prob']
            arms = {}; second_stat = None; skipped = []
            for branch_index, label in enumerate(BRANCHES[1:], 1):
                check(); ops.restore_model(model, snapshot)
                need(ops.state_fingerprint(model) == initial_fingerprint, 'source restore before branch')
                cost['phase'] = label; branch_cost = cost[label] = {}
                def branch_progress(phase, pos, total): progress(phase, label, pos, total)
                arm, selected_second = run_branch(ref, extractor, io, ops, torch, collate, prepared, label, first,
                                                  directory, check, branch_progress, branch_cost)
                if selected_second is not None: second_stat = selected_second
                arms[label] = arm
                if arm['skipped']:
                    probabilities[branch_index] = reference['prob']
                    skipped.append(dict(scene=scene, branch=label, stage=arm['skip_stage'], reason=arm['skip_reason']))
                else:
                    cost['phase'] = label + '_evaluation'; branch_cost['evaluation_pass'] = {}
                    prob, _ = ref.play_eval(extractor, io, ops, torch, collate, prepared, check,
                                            branch_progress, branch_cost['evaluation_pass'])
                    probabilities[branch_index] = prob; del prob
                if label == 'zero_update': zero_parity = ref.source_parity(reference['prob'], probabilities[branch_index])
                ops.restore_model(model, snapshot)
                need(ops.state_fingerprint(model) == initial_fingerprint, 'source restore after branch')
                ref.restore_rng(torch, prepared['post_rng'], cuda)
                need(ref.rng_equal(prepared['post_rng'], ref.capture_rng(torch, cuda)), 'branch RNG restore')
            need(ref.backend_state(torch) == initial_backend, 'backend changed during scene')
            checks = {}
            for label, arm in arms.items():
                checks[label] = dict(lr=0. if label == 'zero_update' else .0005 if label == 'adam_half' else .001,
                    optimizer_steps=arm['counts'].get('update_steps', 0), skipped=arm['skipped'],
                    skip_stage=arm['skip_stage'], skip_reason=arm['skip_reason'], grad_norm=arm['grad_norm'],
                    norm_update_l2=displacement(arm), first_loss=arm['first_loss'], second_loss=arm['second_loss'],
                    first_grad_norm=arm['first_grad_norm'], second_grad_norm=arm['second_grad_norm'],
                    perturb=arm['perturb'], first_replay=arm['first_replay'], second_replay=arm['second_replay'])
            m1 = np.concatenate(first['masks'])
            m2 = np.concatenate(second_stat['masks']) if second_stat is not None else np.zeros(len(m1), dtype=bool)
            result = dict(probabilities=probabilities, arms=arms, masks=dict(fragment_offsets=first['offsets'], m1=m1, m2=m2,
                          m2_available=np.asarray(second_stat is not None)), skipped=skipped,
                          checks=dict(query_labels_read=False, source_definition='independent frozen extractor',
                          stat_source_vs_reference=stat_parity, zero_update_vs_reference=zero_parity,
                          raw_axis_identity=True, inverse_none=True, constant_ignore_only=True,
                          fragment_input_unchanged=True, threshold=E0,
                          selected_mass=dict(D1=first['mass'], D2=second_stat['mass'] if second_stat is not None else None),
                          selected_visits=dict(first=int(m1.sum()), second=int(m2.sum()) if second_stat is not None else None),
                          branch_checks=checks, norm_module_counts=ops.norm_module_counts(model)))
            for stat in (first, second_stat):
                if stat is not None: stat['probs'].flush()
            cost['scratch_actual_bytes'] = sum((Path(directory) / name).stat().st_size
                for name in ('source_first_prob.npy', 'sar_second_prob.npy') if (Path(directory) / name).is_file())
    except BaseException as error:
        primary = error; raise
    finally:
        tick = time.perf_counter(); cost['phase_at_cleanup'] = cost.get('phase'); failures = []
        try:
            ops.restore_model(model, snapshot)
            need(ops.state_fingerprint(model) == initial_fingerprint and extractor.sha256_model() == initial_sha == MODEL_SHA,
                 'full source model/grad/flags restore failed'); cost['model_restored'] = True
        except BaseException as error: failures.append('model: ' + repr(error))
        try:
            ref.restore_rng(torch, initial_rng, cuda)
            need(ref.rng_equal(initial_rng, ref.capture_rng(torch, cuda)), 'scene RNG restore failed'); cost['rng_restored'] = True
        except BaseException as error: failures.append('rng: ' + repr(error))
        if ref.backend_state(torch) != initial_backend: failures.append('backend changed')
        cost['cleanup_errors'] = failures; cost['restore_seconds'] = time.perf_counter()-tick
        if failures and primary is None: raise RuntimeError('scene cleanup failure: ' + '; '.join(failures))
    result['checks'].update(model_restored=True, rng_restored=True, backend_unchanged=True,
                            model_sha256_before=initial_sha, model_sha256_after=extractor.sha256_model())
    return result


def save_scene(out, scene, result, historical, cost, check):
    tick = time.perf_counter(); prob = result['probabilities']; n = prob.shape[1]
    need(prob.dtype == np.float32 and prob.shape == (len(BRANCHES), n, CLASSES), 'seven-branch probability shape')
    ids = np.arange(n, dtype=np.int64); pred = np.stack([value.argmax(1) for value in prob]).astype(np.uint8)
    paths = {kind: stem + '_' + scene + suffix for kind, stem, suffix in
             (('prediction', 'predictions', '.npz'), ('probability', 'probabilities', '.npz'),
              ('sample', 'sample', '.npz'), ('adaptation_state', 'adaptation_state', '.npz'),
              ('masks', 'reliability_masks', '.npz'), ('checks', 'checks', '.json'))}
    result['checks']['historical_cache_vs_reference'] = dict(max_abs_diff=float(np.max(np.abs(prob[0]-historical))),
        argmax_different=int(np.count_nonzero(prob[0].argmax(1) != historical.argmax(1))))
    result['checks']['historical_comparison_role'] = 'historical diagnostic only, not a parity gate'
    check()
    save_arrays(out / paths['prediction'], dict(scene=np.asarray(scene), point_id=ids, pred=pred, branches=np.asarray(BRANCHES)))
    save_arrays(out / paths['probability'], dict(scene=np.asarray(scene), point_id=ids, prob=prob, branches=np.asarray(BRANCHES)))
    save_arrays(out / paths['sample'], dict(scene=np.asarray(scene), point_id=ids[:16].copy(), prob=prob[:, :16].copy(), branches=np.asarray(BRANCHES)))
    save_arrays(out / paths['adaptation_state'], arm_arrays(result['arms']))
    save_arrays(out / paths['masks'], dict(scene=np.asarray(scene), **result['masks']))
    write_json(out / paths['checks'], result['checks']); cost['save_seconds'] = time.perf_counter()-tick; check()
    return dict(scene=scene, points=n, paths=paths, sha256={key: sha(out / path) for key, path in paths.items()})


def verify_output(out, mode, ref):
    out = Path(out); seal = read_json(out / 'prediction_seal.json')
    need(seal['schema_version'] == 1 and seal['status'] == 'sealed' and seal['mode'] == mode
         and tuple(seal['branches']) == BRANCHES and seal['query_labels_read'] is False
         and seal['evaluation_performed'] is False and seal['formal_eligible'] is False, 'prediction seal metadata')
    rows = seal['scene_predictions']; need(len(rows) == (1 if mode == 'smoke' else 12), 'incomplete prediction inventory')
    for name, digest in seal['files'].items(): ref.bind(ref.safe_path(out, name), digest)
    need({p.name for p in out.iterdir() if p.is_file() and p.name not in MUTABLE} == set(seal['files']), 'unsealed output')
    for row in rows:
        need(set(row['paths']) == {'prediction', 'probability', 'sample', 'adaptation_state', 'masks', 'checks'}
             and all(seal['files'][name] == row['sha256'][key] for key, name in row['paths'].items()), 'scene member binding')
        with np.load(str(out / row['paths']['prediction']), allow_pickle=False) as data:
            need(set(data.files) == {'scene', 'point_id', 'pred', 'branches'} and str(data['scene']) == row['scene']
                 and tuple(data['branches']) == BRANCHES and data['pred'].shape == (7, row['points'])
                 and data['pred'].dtype == np.uint8 and np.all(data['pred'] < CLASSES)
                 and np.array_equal(data['point_id'], np.arange(row['points'], dtype=np.int64)), 'prediction schema')
        with np.load(str(out / row['paths']['probability']), allow_pickle=False) as data:
            need(set(data.files) == {'scene', 'point_id', 'prob', 'branches'} and str(data['scene']) == row['scene']
                 and tuple(data['branches']) == BRANCHES and data['prob'].shape == (7, row['points'], CLASSES)
                 and data['prob'].dtype == np.float32 and np.array_equal(data['point_id'], np.arange(row['points'], dtype=np.int64)),
                 'full probability schema')
    return seal


class Terminal:
    def __init__(self, out, mode, started=None):
        self.out, self.mode = Path(out), mode; self.started = time.monotonic() if started is None else started
        self.inner, self.outer = BUDGETS[mode]; self.expired, self.finished = threading.Event(), threading.Event()
        self.lock = threading.RLock(); self.cost = dict(scenes=[], inner_budget_seconds=self.inner, outer_budget_seconds=self.outer)
        self.secondary = []; self.torch = None; self.completed_scenes = 0; self.fit_count = 0
        self.zero_lr_step_count = 0; self.skipped = []

    def check(self):
        if self.expired.is_set() or time.monotonic()-self.started >= self.inner:
            self.expired.set(); raise TimeoutError('SAR worker inner wall budget exhausted')

    def progress(self, phase, index, total, scene=None, branch=None, fragment_index=None, fragment_total=None):
        with self.lock:
            self.check(); value = dict(status='running', mode=self.mode, phase=phase, index=index, total=total, scene=scene, branch=branch,
                fragment_index=fragment_index, fragment_total=fragment_total, elapsed_seconds=time.monotonic()-self.started, query_labels_read=False)
            write_json(self.out / 'progress.json', value, replace=True); write_json(self.out / 'run.json', value, replace=True)
            print('[SAR]', phase, index, '/', total, scene or '', branch or '', flush=True)

    def expire(self):
        if self.finished.is_set(): return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            try: write_json(self.out / 'timeout.json', dict(status='timeout', mode=self.mode,
                           elapsed_seconds=time.monotonic()-self.started, cleanup_incomplete=True))
            finally: os._exit(2)

    def capture_peak(self):
        if self.torch is not None:
            self.cost.update(peak_allocated_bytes=int(self.torch.cuda.max_memory_allocated(0)),
                             peak_reserved_bytes=int(self.torch.cuda.max_memory_reserved(0)))

    def finish(self, result, error, ref=None):
        if error is None:
            try:
                self.check(); verify_output(self.out, self.mode, ref); n = 1 if self.mode == 'smoke' else 12
                need(result.get('scene_count') == n and 0 <= result.get('fit_count', -1) <= 5*n
                     and result.get('requested_nonzero_steps') == 5*n
                     and result.get('zero_lr_step_count') == n, 'incomplete scene updates')
            except BaseException as problem: error = problem
        ok = error is None and not self.secondary
        summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                       completed=ok, mode=self.mode, scene_count=result.get('scene_count', self.completed_scenes),
                       fit_count=result.get('fit_count', self.fit_count), requested_nonzero_steps=result.get('requested_nonzero_steps', 5*(1 if self.mode == 'smoke' else 12)),
                       zero_lr_step_count=result.get('zero_lr_step_count', self.zero_lr_step_count),
                       skipped_branches=result.get('skipped_branches', self.skipped), query_labels_read=False,
                       prediction_seal_sha256=result.get('prediction_seal_sha256'), engineering_passed=ok,
                       elapsed_seconds=time.monotonic()-self.started, evaluation_performed=False, formal_eligible=False,
                       method_success=False, automatic_next_stage=False, secondary_errors=self.secondary)
        if error is not None:
            summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        try:
            for name in ('summary.json', 'run.json', 'progress.json'): write_json(self.out / name, summary, replace=True)
        finally: self.finished.set()
        return ok


def execute(args, terminal):
    check, out = terminal.check, terminal.out
    expected = dict(reference_worker=REFERENCE_SHA, protocol=PROTOCOL_SHA, scene_plan=PLAN_SHA,
                    source_cache_seal=CACHE_SHA, extractor=EXTRACTOR_SHA, config=CONFIG_SHA, checkpoint=CHECKPOINT_SHA)
    need(all(getattr(args, key + '_sha256') == value for key, value in expected.items()), 'fixed CLI SHA mismatch')
    paths = {key: Path(getattr(args, key)) for key in ('reference_worker', 'operators', 'protocol',
                                                       'scene_plan', 'extractor', 'config', 'checkpoint')}
    paths['worker'] = Path(__file__); hashes = {key: getattr(args, key + '_sha256') for key in paths}
    need(all(isinstance(v, str) and len(v) == 64 for v in hashes.values()), 'input SHA syntax')
    for key, path in paths.items(): check(); need(sha(path) == hashes[key], 'input SHA mismatch: ' + key)
    for path in list(paths.values()) + [Path(args.source_cache_dir)]:
        target, value = out.resolve(), path.resolve()
        need(target != value and target not in value.parents and value not in target.parents, 'output overlaps input')
    ref = load_module(paths['reference_worker'], REFERENCE_SHA, '_sar_reference_worker')
    rows = ref.validate_plan(read_json(paths['scene_plan']))
    plan = read_json(paths['scene_plan']); data_root = Path(plan['data_root']).resolve()
    need(out.resolve() != data_root and out.resolve() not in data_root.parents and data_root not in out.resolve().parents,
         'output overlaps geometry data')
    cache = ref.verify_cache(args.source_cache_dir, CACHE_SHA, rows, check)
    selected = [row for row in rows if args.mode == 'full' or row['scene'] == 'scene0081_00']
    need(len(selected) == (1 if args.mode == 'smoke' else 12), 'selected scene count')
    for row in selected:
        for key in ref.GEOMETRY: check(); ref.bind(row['geometry'][key]['path'], row['geometry'][key]['sha256'])
    for relative, digest in ref.SOURCE_SHA.items(): check(); ref.bind(ref.ROOT / relative, digest)
    terminal.progress('load_source', 0, len(selected)); tick = time.perf_counter()
    extractor, io, ops, torch, collate, runtime = ref.load_source(args, selected)
    terminal.torch = torch; terminal.cost['source_model_load_seconds'] = time.perf_counter()-tick
    need(extractor.data_root.resolve() == data_root, 'source/plan data root mismatch')
    need(all(callable(getattr(ops, name, None)) for name in ('entropy_values', 'selected_mass', 'masked_entropy', 'make_sgd',
                                                              'perturb', 'restore_perturb')), 'SAR operator API')
    registration = Path(extractor.support_manifest['path']); ref.bind(registration, ref.REGISTRATION_SHA)
    write_json(out / 'runtime.json', runtime); inputs = dict(hashes, source_cache=CACHE_SHA)
    write_json(out / 'input_identity.json', dict(inputs=inputs, source_seed=ref.SEED, source_sha256=ref.SOURCE_SHA,
               registration_sha256=ref.REGISTRATION_SHA, model_state_sha256=MODEL_SHA, query_labels_read=False))
    initial_rng, initial_state, initial_backend = ref.capture_rng(torch, True), ops.state_fingerprint(extractor.model), ref.backend_state(torch)
    cache_records = {row['scene']: row for row in cache['scenes']}; records = []
    scratch = out / '.scratch'; scratch.mkdir(exist_ok=False)
    for index, row in enumerate(selected):
        scene = row['scene']; terminal.progress('scene', index, len(selected), scene)
        cost = dict(scene=scene, phase='start', wall_started=time.perf_counter()); terminal.cost['scenes'].append(cost)
        for key in ref.GEOMETRY: check(); ref.bind(row['geometry'][key]['path'], row['geometry'][key]['sha256'])
        tick = time.perf_counter(); historical = ref.load_historical(args.source_cache_dir, cache_records[scene], check)
        cost['historical_cache_read_seconds'] = time.perf_counter()-tick
        scene_scratch = scratch / scene; scene_scratch.mkdir(exist_ok=False)
        def scene_progress(phase, branch, fragment_index, fragment_total):
            terminal.progress(phase, index, len(selected), scene, branch, fragment_index, fragment_total)
        result = scene_run(ref, extractor, io, ops, torch, collate, scene, cache_records[scene]['points'], scene_scratch, check, cost, scene_progress)
        for key in ref.GEOMETRY: check(); ref.bind(row['geometry'][key]['path'], row['geometry'][key]['sha256'])
        records.append(save_scene(out, scene, result, historical, cost, check))
        for name in ('source_first_prob.npy', 'sar_second_prob.npy'):
            path = scene_scratch / name
            if path.exists(): path.unlink()
        scene_scratch.rmdir()
        cost['wall_seconds'] = time.perf_counter()-cost.pop('wall_started')
        terminal.completed_scenes += 1; terminal.fit_count += sum(result['arms'][label]['counts'].get('update_steps', 0) for label in NONZERO)
        terminal.zero_lr_step_count += result['arms']['zero_update']['counts'].get('update_steps', 0)
        terminal.skipped.extend(result['skipped'])
        terminal.progress('scene_predictions', index+1, len(selected), scene); del result, historical
    scratch.rmdir()
    need(ops.state_fingerprint(extractor.model) == initial_state and extractor.sha256_model() == MODEL_SHA
         and ref.rng_equal(initial_rng, ref.capture_rng(torch, True)) and ref.backend_state(torch) == initial_backend,
         'worker final model/RNG/backend mismatch')
    for key, path in paths.items(): check(); need(sha(path) == hashes[key], 'input changed: ' + key)
    ref.bind(registration, ref.REGISTRATION_SHA)
    for relative, digest in ref.SOURCE_SHA.items(): check(); ref.bind(ref.ROOT / relative, digest)
    ref.bind(Path(args.source_cache_dir) / 'cache_seal.json', CACHE_SHA)
    for row in selected:
        for key in ref.GEOMETRY: check(); ref.bind(row['geometry'][key]['path'], row['geometry'][key]['sha256'])
    terminal.capture_peak()
    terminal.cost.update(elapsed_before_seal_seconds=time.monotonic()-terminal.started, reference_included=True,
        no_amp=True, no_automatic_oom_fallback=True, theoretical_forward_passes_per_scene=17,
        theoretical_backward_passes_per_scene=8, requested_nonzero_steps_per_scene=5, zero_lr_updates_per_scene=1,
        deployment_scope='first stat, first gradient, perturbed stat, second gradient, final inference: 5F/2B without independent reference')
    write_json(out / 'cost.json', terminal.cost)
    files = sorted(path.name for path in out.iterdir() if path.is_file() and path.name not in MUTABLE); check()
    seal = dict(schema_version=1, status='sealed', mode=args.mode, branches=list(BRANCHES), inputs=inputs,
                scene_predictions=records, files={name: sha(out / name) for name in files},
                query_labels_read=False, evaluation_performed=False, formal_eligible=False)
    write_json(out / 'prediction_seal.json', seal); verify_output(out, args.mode, ref)
    return dict(scene_count=len(records), fit_count=terminal.fit_count, requested_nonzero_steps=5*len(records),
                zero_lr_step_count=terminal.zero_lr_step_count, skipped_branches=terminal.skipped,
                prediction_seal_sha256=sha(out / 'prediction_seal.json'))


def parser():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--mode', choices=('smoke', 'full'), required=True)
    for key in ('reference-worker', 'reference-worker-sha256', 'operators', 'operators-sha256',
                'protocol', 'protocol-sha256', 'scene-plan', 'scene-plan-sha256', 'source-cache-dir',
                'source-cache-seal-sha256', 'extractor', 'extractor-sha256', 'config', 'config-sha256',
                'checkpoint', 'checkpoint-sha256', 'worker-sha256', 'out-dir'):
        ap.add_argument('--' + key, required=True)
    return ap


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required'); out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, args.mode, started=_ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, terminal.inner-(time.monotonic()-terminal.started)), terminal.expire)
    timer.daemon = True; timer.start(); result, error, ref = {}, None, None
    try:
        terminal.check(); result = execute(args, terminal); terminal.check()
        ref = load_module(args.reference_worker, REFERENCE_SHA, '_sar_verify_worker')
    except BaseException as problem:
        error = TimeoutError('SAR worker inner wall budget exhausted') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem: error.__traceback__ = problem.__traceback__
        try: terminal.capture_peak()
        except BaseException as secondary: terminal.secondary.append('peak memory: ' + repr(secondary))
        try:
            terminal.fit_count = sum(c.get(label, {}).get('update_steps', 0) for c in terminal.cost['scenes'] for label in NONZERO)
            terminal.zero_lr_step_count = sum(c.get('zero_update', {}).get('update_steps', 0) for c in terminal.cost['scenes'])
            terminal.cost.update(partial=True, elapsed_seconds=time.monotonic()-terminal.started,
                                 completed_nonzero_steps=terminal.fit_count, completed_zero_lr_steps=terminal.zero_lr_step_count)
            write_json(out / 'failure_cost.json', terminal.cost)
        except BaseException as secondary: terminal.secondary.append('failure cost: ' + repr(secondary))
    finally:
        timer.cancel(); completed = terminal.finish(result, error, ref)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
