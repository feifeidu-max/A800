#!/usr/bin/env python3
"""Fixed two-view marginal entropy adaptation on raw point axes, without GT."""
import time

_ENTRY = time.monotonic()
import _thread
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import traceback

sys.dont_write_bytecode = True
import numpy as np

REFERENCE_SHA = '6546817548f5f579c40ca82770fdaf52d43edc595412763516c7605033f456fc'
PROTOCOL_SHA = '3f85403320c1e0e0b69c3d7962dbfc2662261e5a6ec9997745bdc806fe219e41'
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
CACHE_SHA = '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
BRANCHES = ('source', 'zero_update', 'entropy_half', 'rotate_vote', 'mean_entropy', 'marginal_entropy', 'repeat_marginal')
VIEWS = ('view0', 'repeat0', 'rotate90')
VIEW_SPEC = {'view0': (20261106, 0.), 'repeat0': (20261107, 0.), 'rotate90': (20261107, .5)}
VJP_ARMS = (('mean_entropy', 'mean', ('view0', 'rotate90')),
            ('marginal_entropy', 'marginal', ('view0', 'rotate90')),
            ('repeat_marginal', 'marginal', ('view0', 'repeat0')))
BUDGETS = {'smoke': (1200, 1230), 'full': (7200, 7230)}
MUTABLE = {'run.json', 'progress.json', 'summary.json', 'prediction_seal.json', 'timeout.json'}
CLASSES = 57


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
    path = Path(path)
    target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('w' if replace else 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace:
        os.replace(target, path)


def save_arrays(path, arrays):
    need(all(isinstance(value, np.ndarray) and value.dtype.kind != 'O' for value in arrays.values()), 'object arrays forbidden')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays)
        stream.flush(); os.fsync(stream.fileno())


def load_module(path, expected, name):
    need(sha(path) == expected, 'module SHA before import')
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'cannot load verified module')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    need(sha(path) == expected and Path(module.__file__).resolve() == Path(path).resolve(), 'module changed during import')
    return module


@contextmanager
def one_view(dataset, compose_type, angle):
    need(angle in (0., .5), 'unsupported view angle')
    original = dataset.aug_transform
    need(isinstance(original, list) and len(original) == 1, 'expected one original Compose')
    recipe = [dict(type='RandomRotateTargetAngle', angle=[angle], axis='z', center=[0, 0, 0], p=1)]
    replacement = compose_type(recipe)
    need(replacement.cfg == recipe and len(replacement.transforms) == 1
         and type(replacement.transforms[0]).__name__ == 'RandomRotateTargetAngle', 'unexpected official rotation')
    try:
        dataset.aug_transform = [replacement]
        yield
    finally:
        dataset.aug_transform = original


def prepare_views(ref, extractor, io, torch, compose_type, scene, n, check, cost, progress):
    cuda = extractor.device.startswith('cuda')
    dataset = extractor._dataset('val')
    original = dataset.aug_transform
    prepared = {}
    for view in VIEWS:
        check(); progress('prepare', view, None, None)
        seed, angle = VIEW_SPEC[view]
        tick = time.perf_counter()
        with extractor._rng(io.stable_seed(seed, 'val', scene)):
            with one_view(dataset, compose_type, angle):
                part = ref.prepare_fragments(extractor, io, scene, torch, cuda)
        need(dataset.aug_transform is original and len(part['raw']) == n, 'view augmentation/raw axis mismatch')
        if prepared:
            need(part['raw'].tobytes() == prepared['view0']['raw'].tobytes(), 'views do not share raw point axis')
        part['scene_seed'] = io.stable_seed(seed, 'val', scene)
        prepared[view] = part
        cost[view] = dict(prepare_seconds=time.perf_counter()-tick, fragments=len(part['fragments']),
                          min_visits=int(part['counts'].min()), max_visits=int(part['counts'].max()),
                          scene_seed=part['scene_seed'], angle_pi=angle)
    need(dataset.aug_transform is original, 'dataset augmentation not restored')
    return prepared


def fragment_sum(ref, extractor, io, ops, torch, collate, prepared, check, progress, totals, coefficients=None):
    """Replay one view; optionally accumulate VJP grads without clearing them."""
    cuda = extractor.device.startswith('cuda'); n = len(prepared['raw']); model = extractor.model
    u = np.zeros((n, CLASSES), dtype=np.float64)
    accumulator = io.FragmentAccumulator(n, CLASSES) if coefficients is None else None
    captured = []
    def capture(_module, _inputs, output):
        feature = output.feat if hasattr(output, 'feat') else output
        need(isinstance(feature, torch.Tensor) and feature.ndim == 2 and feature.shape[1] == 256, 'backbone feature hook')
        captured.append(feature.detach())
    handle = model.backbone.register_forward_hook(capture) if accumulator is not None else None
    totals.update(forward_seconds=0., backward_seconds=0., aggregate_seconds=0., forward_calls=0, backward_calls=0)
    ref.restore_rng(torch, prepared['post_rng'], cuda)
    try:
        for pos, (fragment, index) in enumerate(zip(prepared['fragments'], prepared['indices']), 1):
            check(); progress('stat' if coefficients is None else 'adapt', pos, len(prepared['fragments']))
            batch = ref.fresh_batch(fragment, index, collate, io, torch, extractor.device)
            captured.clear(); ref.sync(torch, cuda); tick = time.perf_counter()
            with torch.set_grad_enabled(coefficients is not None):
                logits = model(batch)['seg_logits']
                need(logits.shape == (len(index), CLASSES) and logits.dtype == torch.float32, 'view logits shape/dtype')
                if coefficients is None:
                    prob_t = torch.softmax(logits, dim=-1)
                    need(len(captured) == 1 and captured[0].shape[0] == len(index), 'view feature/logit alignment')
                    feat = captured[0].float().cpu().numpy()
                else:
                    # Keep the differentiable softmax in the core; detached copy is for replay checking.
                    prob_t = torch.softmax(logits.detach(), dim=-1)
                    loss = ops.vjp_loss(logits, index, coefficients)
                    need(loss.ndim == 0 and bool(torch.isfinite(loss).item()), 'nonfinite VJP surrogate')
                prob = prob_t.detach().float().cpu().numpy()
                ref.sync(torch, cuda); totals['forward_seconds'] += time.perf_counter()-tick; totals['forward_calls'] += 1
                tick = time.perf_counter()
                u[index] += prob.astype(np.float64)
                if accumulator is not None:
                    accumulator.add(index, prob, feat)
                totals['aggregate_seconds'] += time.perf_counter()-tick
                if coefficients is not None:
                    progress('backward', pos, len(prepared['fragments']))
                    tick = time.perf_counter(); loss.backward(); ref.sync(torch, cuda)
                    totals['backward_seconds'] += time.perf_counter()-tick; totals['backward_calls'] += 1
                    del loss
            captured.clear(); del logits, prob_t, prob, batch
            if extractor.cfg.get('empty_cache', False) and cuda:
                torch.cuda.empty_cache()
        stats = ops.view_statistics(u)
        need(stats['prob'].shape == (n, CLASSES) and stats['prob'].dtype == np.float64
             and stats['mass'].shape == (n,) and stats['mass'].dtype == np.float64, 'view stats schema')
        if accumulator is not None:
            tick = time.perf_counter(); prob32, _ = accumulator.finish(None, n)
            totals['aggregate_seconds'] += time.perf_counter()-tick
            ref.probability_gate(prob32, n)
        else:
            prob32 = None
        need(ref.tree_fingerprint(prepared['fragments']) == prepared['input_hash'], 'view fragments mutated')
        return dict(prob=stats['prob'], mass=stats['mass'], prob32=prob32)
    finally:
        if handle is not None:
            handle.remove()


def state_norm(arm):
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
            for key, value in arm[kind].items():
                if key != 'names': result[label + '_' + kind + '_' + key] = value
    return result


def vjp_arm(ref, extractor, io, ops, torch, collate, prepared, stats, view_names, kind, check, progress, totals):
    cuda = extractor.device.startswith('cuda'); model = extractor.model
    names, params = ops.configure(model)
    selected = {id(parameter) for parameter in params}
    need(names and len(names) == len(params) and len(set(names)) == len(names)
         and not any(module.training for module in model.modules())
         and all(parameter.requires_grad == (id(parameter) in selected) for parameter in model.parameters()), 'norm parameter scope')
    source = ref.tensor_arrays(names, params)
    state_before = ops.state_fingerprint(model)
    optimizer = ops.make_optimizer(params, .001)
    optimizer.zero_grad(set_to_none=True)
    tick = time.perf_counter()
    objective = ops.objective_coefficients(stats[view_names[0]], stats[view_names[1]], kind)
    coeffs = objective['coefficients']
    need(len(coeffs) == 2 and all(isinstance(c, np.ndarray) and c.dtype == np.float64
         and c.shape == stats[view]['prob'].shape and np.isfinite(c).all()
         for c, view in zip(coeffs, view_names)), 'VJP coefficient schema')
    need(np.isfinite(float(objective['loss'])), 'nonfinite objective')
    totals['coefficient_seconds'] = time.perf_counter()-tick
    totals['views'] = {}; replay = {}
    for view, coeff in zip(view_names, coeffs):
        check(); totals['views'][view] = {}
        def view_progress(phase, pos, total):
            progress(phase, view, pos, total)
        replayed = fragment_sum(ref, extractor, io, ops, torch, collate, prepared[view], check,
                                view_progress, totals['views'][view], coefficients=coeff)
        diff = np.abs(replayed['prob'] - stats[view]['prob'])
        replay[view] = dict(max_abs_diff=float(np.max(diff)),
                            argmax_different=int(np.count_nonzero(replayed['prob'].argmax(1) != stats[view]['prob'].argmax(1))))
        need(replay[view]['max_abs_diff'] <= 1e-5, 'VJP replay probability mismatch')
        del replayed, diff
    grads = ref.tensor_arrays(names, params, grads=True)
    grad_keys = [key for key in grads if key != 'names']
    need(grad_keys, 'no VJP normalization gradients')
    grad_norm = float(np.sqrt(sum(float(np.square(grads[key].astype(np.float64)).sum()) for key in grad_keys)))
    need(np.isfinite(grad_norm) and grad_norm > 0, 'invalid VJP gradient norm')
    progress('update', None, None, None)
    ref.sync(torch, cuda); tick = time.perf_counter(); optimizer.step(); ref.sync(torch, cuda)
    totals['update_seconds'] = time.perf_counter()-tick; totals['update_steps'] = 1
    after = ref.tensor_arrays(names, params)
    state_after = ops.state_fingerprint(model)
    need(all(state_after[key] == state_before[key] for key in ('non_norm_parameters', 'buffers'))
         and not ref.params_equal(source, after), 'VJP changed forbidden parameters/buffers or did not update norm')
    return dict(names=names, source=source, after=after, gradients=grads, grad_norm=grad_norm,
                loss=float(objective['loss']), objective_diagnostics=objective['diagnostics'],
                replay=replay, counts=totals)


def scene_run(ref, extractor, io, ops, torch, collate, compose_type, scene, n, check, cost, progress=lambda *args: None):
    cuda = extractor.device.startswith('cuda'); model = extractor.model
    initial_rng, initial_backend = ref.capture_rng(torch, cuda), ref.backend_state(torch)
    initial_fingerprint = ops.state_fingerprint(model); initial_sha = extractor.sha256_model()
    snapshot = ops.snapshot_model(model)
    dataset = extractor._dataset('val'); original_aug = dataset.aug_transform
    primary = None
    try:
        need(initial_sha == MODEL_SHA, 'source model SHA before scene')
        cost['phase'] = 'reference'; progress('source', None, None, None)
        ref.sync(torch, cuda); tick = time.perf_counter()
        reference = extractor.extract_scene(scene, split='val')
        ref.sync(torch, cuda); cost['reference_wall_seconds'] = time.perf_counter()-tick
        ref.validate_reference(reference, scene, n)
        need(ops.state_fingerprint(model) == initial_fingerprint and ref.rng_equal(initial_rng, ref.capture_rng(torch, cuda)),
             'independent source changed model/RNG')
        cost['reference_timings'] = reference['timings']
        cost['reference_forward_fragment_calls'] = int(reference['timings']['fragments'])
        cost['views'] = {}; cost['phase'] = 'prepare'
        prepared = prepare_views(ref, extractor, io, torch, compose_type, scene, n, check, cost['views'], progress)
        need(reference['coord'].tobytes() == prepared['view0']['raw'].tobytes(), 'reference/view raw axis mismatch')
        stats = {}
        for view in VIEWS:
            cost['phase'] = 'stat_' + view; cost['views'][view]['statistics'] = {}
            def view_progress(phase, pos, total): progress(phase, view, pos, total)
            with torch.no_grad():
                stats[view] = fragment_sum(ref, extractor, io, ops, torch, collate, prepared[view], check,
                                           view_progress, cost['views'][view]['statistics'])
        source_parity = ref.source_parity(reference['prob'], stats['view0']['prob32'])
        probabilities = np.empty((len(BRANCHES), n, CLASSES), dtype=np.float32)
        probabilities[0] = reference['prob']
        vote64 = (stats['view0']['prob32'].astype(np.float64) + stats['rotate90']['prob32'].astype(np.float64)) * .5
        vote_pred = vote64.argmax(1).astype(np.uint8)
        vote_sample = vote64[:16].copy()
        probabilities[3] = vote64
        vote_cast_diff = int(np.count_nonzero(vote_pred != probabilities[3].argmax(1)))
        del vote64
        arms = {}
        for label, lr, branch_idx in (('zero_update', 0., 1), ('entropy_half', .0005, 2)):
            check(); cost['phase'] = label + '_gradient'; ops.restore_model(model, snapshot)
            need(ops.state_fingerprint(model) == initial_fingerprint, 'source restore before branch')
            branch_cost = cost[label] = {'gradient_pass': {}}
            def arm_progress(phase, pos, total): progress(phase, label, pos, total)
            arm = ref.play_arm(extractor, io, ops, torch, collate, prepared['view0'], lr,
                               label == 'zero_update', check, arm_progress, branch_cost['gradient_pass'])
            cost['phase'] = label + '_evaluation'; branch_cost['evaluation_pass'] = {}
            prob, _ = ref.play_eval(extractor, io, ops, torch, collate, prepared['view0'], check,
                                    arm_progress, branch_cost['evaluation_pass'])
            probabilities[branch_idx] = prob; del prob
            if label == 'zero_update':
                grad_parity = ref.source_parity(reference['prob'], arm['grad_prob'])
                zero_parity = ref.source_parity(reference['prob'], probabilities[1]); arm['grad_prob'] = None
            arms[label] = arm
            ops.restore_model(model, snapshot)
            need(ops.state_fingerprint(model) == initial_fingerprint, 'source restore after branch')
        for idx, (label, kind, views) in enumerate(VJP_ARMS, 4):
            check(); cost['phase'] = label + '_gradient'; ops.restore_model(model, snapshot)
            need(ops.state_fingerprint(model) == initial_fingerprint, 'source restore before VJP branch')
            branch_cost = cost[label] = {'gradient_pass': {}}
            def arm_progress(phase, view, pos, total): progress(phase, label + '/' + str(view), pos, total)
            arm = vjp_arm(ref, extractor, io, ops, torch, collate, prepared, stats, views, kind,
                          check, arm_progress, branch_cost['gradient_pass'])
            cost['phase'] = label + '_evaluation'; branch_cost['evaluation_pass'] = {}
            def eval_progress(phase, pos, total): progress(phase, label, pos, total)
            prob, _ = ref.play_eval(extractor, io, ops, torch, collate, prepared['view0'], check,
                                    eval_progress, branch_cost['evaluation_pass'])
            probabilities[idx] = prob; del prob; arms[label] = arm
            ops.restore_model(model, snapshot)
            need(ops.state_fingerprint(model) == initial_fingerprint, 'source restore after VJP branch')
        need(ref.backend_state(torch) == initial_backend and dataset.aug_transform is original_aug, 'backend or augmentation changed')
        branch_checks = {}
        for label, arm in arms.items():
            branch_checks[label] = dict(lr={'zero_update': 0., 'entropy_half': .0005}.get(label, .001),
                loss=arm['loss'], grad_norm=arm['grad_norm'], norm_update_l2=state_norm(arm),
                gradient_tensors=len(arm['gradients'])-1, optimizer_steps=arm['counts']['update_steps'])
            if label in ('mean_entropy', 'marginal_entropy', 'repeat_marginal'):
                branch_checks[label].update(replay=arm['replay'], objective_diagnostics=arm['objective_diagnostics'])
        result = dict(probabilities=probabilities, vote_pred=vote_pred, vote_sample=vote_sample,
                      stats=stats, arms=arms, checks=dict(query_labels_read=False, source_definition='independent frozen extractor',
                      stat_view0_vs_reference=source_parity, grad_source_vs_reference=grad_parity,
                      zero_update_vs_reference=zero_parity, raw_axis_identity=True, inverse_none=True,
                      constant_ignore_only=True, fragment_input_unchanged=True, augmentation_restored=True,
                      vote_float32_cast_argmax_different=vote_cast_diff, branch_checks=branch_checks,
                      norm_module_counts=ops.norm_module_counts(model)))
    except BaseException as error:
        primary = error; raise
    finally:
        tick = time.perf_counter(); cost['phase_at_cleanup'] = cost.get('phase'); failures = []
        try:
            dataset.aug_transform = original_aug
            ops.restore_model(model, snapshot)
            need(ops.state_fingerprint(model) == initial_fingerprint and extractor.sha256_model() == initial_sha == MODEL_SHA,
                 'full source model/grad/flags restore failed')
            cost['model_restored'] = True
        except BaseException as error: failures.append('model: ' + repr(error))
        try:
            ref.restore_rng(torch, initial_rng, cuda)
            need(ref.rng_equal(initial_rng, ref.capture_rng(torch, cuda)), 'scene RNG restore failed')
            cost['rng_restored'] = True
        except BaseException as error: failures.append('rng: ' + repr(error))
        if ref.backend_state(torch) != initial_backend: failures.append('backend changed')
        if dataset.aug_transform is not original_aug: failures.append('augmentation changed')
        cost['cleanup_errors'] = failures; cost['restore_seconds'] = time.perf_counter()-tick
        if failures and primary is None: raise RuntimeError('scene cleanup failure: ' + '; '.join(failures))
    result['checks'].update(model_restored=True, rng_restored=True, backend_unchanged=True,
                            model_sha256_before=initial_sha, model_sha256_after=extractor.sha256_model())
    return result


def save_scene(out, scene, result, historical, cost, check):
    tick = time.perf_counter(); prob = result['probabilities']; n = prob.shape[1]
    need(prob.dtype == np.float32 and prob.shape == (len(BRANCHES), n, CLASSES), 'seven-branch probability shape')
    ids = np.arange(n, dtype=np.int64)
    pred = np.stack([value.argmax(1) for value in prob]).astype(np.uint8)
    pred[3] = result['vote_pred']
    stats = result['stats']
    paths = {kind: stem + '_' + scene + suffix for kind, stem, suffix in
             (('prediction', 'predictions', '.npz'), ('probability', 'probabilities', '.npz'),
              ('sample', 'sample', '.npz'), ('adaptation_state', 'adaptation_state', '.npz'),
              ('view_statistics', 'view_statistics', '.npz'), ('checks', 'checks', '.json'))}
    result['checks']['historical_cache_vs_reference'] = dict(max_abs_diff=float(np.max(np.abs(prob[0]-historical))),
        argmax_different=int(np.count_nonzero(prob[0].argmax(1) != historical.argmax(1))))
    result['checks']['historical_comparison_role'] = 'historical diagnostic only, not a parity gate'
    check()
    save_arrays(out / paths['prediction'], dict(scene=np.asarray(scene), point_id=ids, pred=pred, branches=np.asarray(BRANCHES)))
    save_arrays(out / paths['probability'], dict(scene=np.asarray(scene), point_id=ids, prob=prob, branches=np.asarray(BRANCHES)))
    save_arrays(out / paths['sample'], dict(scene=np.asarray(scene), point_id=ids[:16].copy(), prob=prob[:, :16].copy(),
                vote64=result['vote_sample'], branches=np.asarray(BRANCHES)))
    save_arrays(out / paths['adaptation_state'], arm_arrays(result['arms']))
    save_arrays(out / paths['view_statistics'], dict(scene=np.asarray(scene), point_id=ids, views=np.asarray(VIEWS),
                prob64=np.stack([stats[view]['prob'] for view in VIEWS]),
                mass64=np.stack([stats[view]['mass'] for view in VIEWS]),
                prob32=np.stack([stats[view]['prob32'] for view in VIEWS])))
    write_json(out / paths['checks'], result['checks'])
    cost['save_seconds'] = time.perf_counter()-tick; check()
    return dict(scene=scene, points=n, paths=paths, sha256={key: sha(out / path) for key, path in paths.items()})


def verify_output(out, mode, ref):
    out = Path(out); seal = read_json(out / 'prediction_seal.json')
    need(seal['schema_version'] == 1 and seal['status'] == 'sealed' and seal['mode'] == mode
         and tuple(seal['branches']) == BRANCHES and seal['query_labels_read'] is False
         and seal['evaluation_performed'] is False and seal['formal_eligible'] is False, 'prediction seal metadata')
    rows = seal['scene_predictions']
    need(len(rows) == (1 if mode == 'smoke' else 12), 'incomplete prediction inventory')
    for name, digest in seal['files'].items(): ref.bind(ref.safe_path(out, name), digest)
    need({p.name for p in out.iterdir() if p.is_file() and p.name not in MUTABLE} == set(seal['files']), 'unsealed output')
    for row in rows:
        need(set(row['paths']) == {'prediction', 'probability', 'sample', 'adaptation_state', 'view_statistics', 'checks'}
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
        self.out, self.mode = Path(out), mode
        self.started = time.monotonic() if started is None else started
        self.inner, self.outer = BUDGETS[mode]
        self.expired, self.finished = threading.Event(), threading.Event()
        self.lock = threading.RLock(); self.cost = dict(scenes=[], inner_budget_seconds=self.inner, outer_budget_seconds=self.outer)
        self.secondary = []; self.torch = None; self.completed_scenes = 0; self.fit_count = 0; self.zero_lr_step_count = 0

    def check(self):
        if self.expired.is_set() or time.monotonic()-self.started >= self.inner:
            self.expired.set(); raise TimeoutError('two-view worker inner wall budget exhausted')

    def progress(self, phase, index, total, scene=None, branch=None, fragment_index=None, fragment_total=None):
        with self.lock:
            self.check()
            value = dict(status='running', mode=self.mode, phase=phase, index=index, total=total, scene=scene, branch=branch,
                         fragment_index=fragment_index, fragment_total=fragment_total,
                         elapsed_seconds=time.monotonic()-self.started, query_labels_read=False)
            write_json(self.out / 'progress.json', value, replace=True); write_json(self.out / 'run.json', value, replace=True)
            print('[MEMO]', phase, index, '/', total, scene or '', branch or '', flush=True)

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
                self.check(); verify_output(self.out, self.mode, ref)
                n = 1 if self.mode == 'smoke' else 12
                need(result.get('scene_count') == n and result.get('fit_count') == 4*n
                     and result.get('zero_lr_step_count') == n, 'incomplete scene updates')
            except BaseException as problem: error = problem
        ok = error is None and not self.secondary
        summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                       completed=ok, mode=self.mode, scene_count=result.get('scene_count', self.completed_scenes),
                       fit_count=result.get('fit_count', self.fit_count),
                       zero_lr_step_count=result.get('zero_lr_step_count', self.zero_lr_step_count),
                       query_labels_read=False, prediction_seal_sha256=result.get('prediction_seal_sha256'),
                       engineering_passed=ok, elapsed_seconds=time.monotonic()-self.started,
                       evaluation_performed=False, formal_eligible=False, method_success=False,
                       automatic_next_stage=False, secondary_errors=self.secondary)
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
    ref = load_module(paths['reference_worker'], REFERENCE_SHA, '_memo_reference_worker')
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
    need(all(callable(getattr(ops, name, None)) for name in ('view_statistics', 'objective_coefficients', 'vjp_loss')), 'MEMO operator API')
    from pointcept.datasets.transform import Compose
    registration = Path(extractor.support_manifest['path']); ref.bind(registration, ref.REGISTRATION_SHA)
    write_json(out / 'runtime.json', runtime)
    inputs = dict(hashes, source_cache=CACHE_SHA)
    write_json(out / 'input_identity.json', dict(inputs=inputs, source_seed=ref.SEED, source_sha256=ref.SOURCE_SHA,
               registration_sha256=ref.REGISTRATION_SHA, model_state_sha256=MODEL_SHA, query_labels_read=False))
    initial_rng, initial_state, initial_backend = ref.capture_rng(torch, True), ops.state_fingerprint(extractor.model), ref.backend_state(torch)
    cache_records = {row['scene']: row for row in cache['scenes']}; records = []
    for index, row in enumerate(selected):
        scene = row['scene']; terminal.progress('scene', index, len(selected), scene)
        cost = dict(scene=scene, phase='start', wall_started=time.perf_counter()); terminal.cost['scenes'].append(cost)
        for key in ref.GEOMETRY: check(); ref.bind(row['geometry'][key]['path'], row['geometry'][key]['sha256'])
        tick = time.perf_counter(); historical = ref.load_historical(args.source_cache_dir, cache_records[scene], check)
        cost['historical_cache_read_seconds'] = time.perf_counter()-tick
        def scene_progress(phase, branch, fragment_index, fragment_total):
            terminal.progress(phase, index, len(selected), scene, branch, fragment_index, fragment_total)
        result = scene_run(ref, extractor, io, ops, torch, collate, Compose, scene, cache_records[scene]['points'], check, cost, scene_progress)
        for key in ref.GEOMETRY: check(); ref.bind(row['geometry'][key]['path'], row['geometry'][key]['sha256'])
        records.append(save_scene(out, scene, result, historical, cost, check))
        cost['wall_seconds'] = time.perf_counter()-cost.pop('wall_started')
        terminal.completed_scenes += 1; terminal.fit_count += 4; terminal.zero_lr_step_count += 1
        terminal.progress('scene_predictions', index+1, len(selected), scene); del result, historical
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
        theoretical_backward_passes_per_scene=8, adaptation_updates_per_scene=4, zero_lr_updates_per_scene=1,
        deployment_scope='two view statistics, two VJP replay and one final forward: 5F/2B; no extra independent reference')
    write_json(out / 'cost.json', terminal.cost)
    files = sorted(path.name for path in out.iterdir() if path.is_file() and path.name not in MUTABLE); check()
    seal = dict(schema_version=1, status='sealed', mode=args.mode, branches=list(BRANCHES), inputs=inputs,
                scene_predictions=records, files={name: sha(out / name) for name in files},
                query_labels_read=False, evaluation_performed=False, formal_eligible=False)
    write_json(out / 'prediction_seal.json', seal); verify_output(out, args.mode, ref)
    return dict(scene_count=len(records), fit_count=terminal.fit_count, zero_lr_step_count=terminal.zero_lr_step_count,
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
        ref = load_module(args.reference_worker, REFERENCE_SHA, '_memo_verify_worker')
    except BaseException as problem:
        error = TimeoutError('two-view worker inner wall budget exhausted') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem: error.__traceback__ = problem.__traceback__
        try: terminal.capture_peak()
        except BaseException as secondary: terminal.secondary.append('peak memory: ' + repr(secondary))
        try:
            terminal.fit_count = sum(c.get(label, {}).get('gradient_pass', {}).get('update_steps', 0)
                for c in terminal.cost['scenes'] for label in ('entropy_half', 'mean_entropy', 'marginal_entropy', 'repeat_marginal'))
            terminal.zero_lr_step_count = sum(c.get('zero_update', {}).get('gradient_pass', {}).get('update_steps', 0)
                                              for c in terminal.cost['scenes'])
            terminal.cost.update(partial=True, elapsed_seconds=time.monotonic()-terminal.started,
                                 completed_nonzero_steps=terminal.fit_count, completed_zero_lr_steps=terminal.zero_lr_step_count)
            write_json(out / 'failure_cost.json', terminal.cost)
        except BaseException as secondary: terminal.secondary.append('failure cost: ' + repr(secondary))
    finally:
        timer.cancel(); completed = terminal.finish(result, error, ref)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
