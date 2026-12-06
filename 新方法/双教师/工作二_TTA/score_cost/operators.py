"""Probability-only source extraction and one sealed calibrated score branch."""
import time

import numpy as np

CLASSES, DIM, BATCH = 57, 256, 1024
VARIANTS = ('linear', 'random_linear', 'random_relu')


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def extract_probability(extractor, io, scene, split='val', on_fragment=None, collate_fn=None):
    """Extract raw-point source probabilities without a feature hook or copy.

    The extractor owns the frozen model, geometry-only dataset and RNG scope.
    ``on_fragment(index, total)`` is optional and must not consume RNG state.
    """
    need(on_fragment is None or callable(on_fragment), 'fragment callback must be callable')
    extractor._scene_path(scene, split)
    extractor._ensure_model()
    torch = extractor._torch
    if collate_fn is None:
        from pointcept.datasets.utils import collate_fn
    need(callable(collate_fn), 'collate function required')
    model = extractor.model
    need(not model.training and not any(p.requires_grad for p in model.parameters()), 'model must be frozen/eval')
    started = time.perf_counter(); scene_seed = io.stable_seed(extractor.seed, split, scene)
    forward_s = aggregate_s = 0.0
    with extractor._rng(scene_seed):
        dataset = extractor._dataset(split)
        prepared = dataset.prepare_test_data(dataset.scene_to_idx[str(scene)])
        raw_coord = dataset.raw_coord
        segment = np.asarray(prepared.pop('segment'))
        need(segment.ndim == 1 and np.all(segment == io.IGNORE_INDEX), 'non-placeholder segment')
        inverse = prepared.get('inverse')
        if 'origin_segment' in prepared:
            need(np.all(np.asarray(prepared['origin_segment']) == io.IGNORE_INDEX), 'non-placeholder original segment')
        fragments = prepared.pop('fragment_list')
        need(isinstance(fragments, (list, tuple)) and len(fragments) > 0, 'no source fragments')
        sums = np.zeros((len(segment), extractor.num_classes), dtype=np.float32)
        counts = np.zeros(len(segment), dtype=np.int32)
        prepare_s = time.perf_counter()-started
        with torch.no_grad():
            for number, fragment in enumerate(fragments, 1):
                batch = io.query_model_input(collate_fn([fragment]))
                index = batch['index'].cpu().numpy()
                tick = time.perf_counter()
                batch = {key: value.to(extractor.device, non_blocking=True) if isinstance(value, torch.Tensor) else value
                         for key, value in batch.items()}
                logits = model(batch)['seg_logits']
                prob = torch.softmax(logits, dim=-1).float().cpu().numpy()
                forward_s += time.perf_counter()-tick
                tick = time.perf_counter()
                need(index.ndim == 1 and np.issubdtype(index.dtype, np.integer)
                     and not np.any((index < 0) | (index >= len(counts)))
                     and len(np.unique(index)) == len(index), 'fragment raw index')
                need(prob.shape == (len(index), extractor.num_classes) and np.isfinite(prob).all()
                     and np.all(prob >= 0) and np.allclose(prob.sum(1), 1, atol=1e-5), 'fragment probability')
                sums[index] += prob
                counts[index] += 1
                aggregate_s += time.perf_counter()-tick
                del logits, prob, batch
                if extractor.cfg.get('empty_cache', False) and str(extractor.device).startswith('cuda'):
                    torch.cuda.empty_cache()
                if on_fragment is not None:
                    on_fragment(number, len(fragments))
        tick = time.perf_counter()
        need(np.all(counts > 0), 'source fragments did not cover all points')
        sums /= sums.sum(1, keepdims=True)
        prob = io.restore_raw(sums, inverse, len(raw_coord))
        aggregate_s += time.perf_counter()-tick
    checks = dict(query_gt_loaded=False, raw_points=len(raw_coord), point_id_is_raw_row=True,
                  scene_seed=scene_seed, amp=False, min_point_visits=int(counts.min()),
                  max_point_visits=int(counts.max()), original_mapping='inverse' if inverse is not None else 'identity',
                  feature_hook=False, feature_copy=False, feature_aggregation=False)
    timings = dict(prepare_s=prepare_s, forward_s=forward_s, aggregate_s=aggregate_s,
                   total_s=time.perf_counter()-started, fragments=len(fragments))
    return dict(point_id=np.arange(len(raw_coord), dtype=np.int64), prob=prob, timings=timings, checks=checks)


def single_predict(query, variant, selection, models, cal, op, torch, device='cuda:0', check=None):
    """Apply exactly one previously selected branch to same-pass raw features."""
    need(variant in VARIANTS and (check is None or callable(check)), 'invalid single branch or check')
    need(set(query) == {'point_id', 'coord', 'feat', 'prob'}, 'query fields')
    ids, coord, feat, p0 = query['point_id'], query['coord'], query['feat'], query['prob']
    n = len(ids)
    need(isinstance(ids, np.ndarray) and ids.dtype == np.int64
         and np.array_equal(ids, np.arange(n, dtype=np.int64)) and coord.dtype == np.float32
         and coord.shape == (n, 3) and np.isfinite(coord).all() and feat.dtype == np.float32
         and feat.shape == (n, DIM) and p0.dtype == np.float32, 'query raw axes')
    cal.probability_gate(p0, n)
    valid = np.isfinite(feat).all(1); norms = np.zeros(n, dtype=np.float64)
    norms[valid] = np.linalg.norm(feat[valid].astype(np.float64), axis=1)
    valid &= np.isfinite(norms) & (norms > 0)
    indices = np.flatnonzero(valid); invalid = np.flatnonzero(~valid)
    chosen = selection['variants'][variant]; alpha = chosen['alpha']
    p = p0.copy(); times = dict(score_seconds=0., mix_seconds=0., blocks=0)
    cast_error = 0.0
    if check is not None:
        check()
    if alpha != 0. and len(indices):
        need(bool(models[variant + '_fitted']), 'selected branch model missing')
        state = cal.model_state(models, variant, torch)
        tick = time.perf_counter()
        scores = op.predict_scores(feat[indices], state, device=device, batch_size=BATCH)
        need(scores.dtype == np.float64 and scores.shape == (len(indices), CLASSES) and np.isfinite(scores).all(), 'branch scores')
        times['score_seconds'] = time.perf_counter()-tick
        times['blocks'] = (len(indices)+BATCH-1)//BATCH
        tick = time.perf_counter()
        p64 = op.newmix(p0[indices], scores, chosen['temperature'], alpha)
        cal.probability_gate(p64, len(indices))
        p32 = p64.astype(np.float32)
        cast_error = float(np.max(np.abs(p64-p32.astype(np.float64))))
        p[indices] = p32
        times['mix_seconds'] = time.perf_counter()-tick
    elif alpha == 0.:
        need(p.tobytes() == p0.tobytes(), 'alpha zero changed source')
    cal.probability_gate(p, n)
    pred = p.argmax(1).astype(np.uint8)
    if check is not None:
        check()
    checks = dict(variant=variant, query_labels_read=False, source_model_forward_executed=False,
                  source_model_update_count=0, point_id_is_raw_row=True, invalid_feature_count=len(invalid),
                  invalid_feature_rows=invalid.tolist(), fp64_to_fp32_max_abs=cast_error,
                  selection={key: chosen[key] for key in ('alpha', 'lambda_rel', 'temperature')})
    return dict(prob=p, pred=pred, checks=checks, timings=times)
