#!/usr/bin/env python3
"""ScanNet++ k5/r1 SGCA: same-forward numerical gate, separate-process E1 timing.

The stream keeps only compact FP32 probability/FP64 score sums and visit counts
on device per 1 cm representative. The measured stream never copies a query
feature row to the host; original inverse + a075 reconstruction remains CPU.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import time
import types
import uuid
import zipfile


HERE = Path(__file__).resolve().parent
POOL_SHA = '557b5fbf1f313d5c9618dc6a56f71ab1ee1bd69f08d0de6278c11c88d154ba58'
CORE_SHA = '214cdfc8901fb2b663157457df252cca62ba59eb0d5b41ff42630654892aae75'
EXPERIMENT = 'e1_scpp_stream_k5_r1_20261106'
GATE_SCHEMA = EXPERIMENT + '_gate_v1'
RUN_SCHEMA = EXPERIMENT + '_independent_arm_v1'
GATE_FILE, RUN_FILE = 'stream_gate.json', 'stream_run_seal.json'
ARMS = ('native_sgca', 'folded_stream')
STAGES = ('source', 'b0', 'a075')
THRESHOLDS = dict(probability_max_abs=5e-4, flip_fraction=1e-4, flips_outside_2x_row_abs_bound=0)
GATE_ROOMS = ('f9f95681fd', 'acd95847c5', '578511c8a9')
SEED, DIM, CLASSES, BLOCK = 20261106, 256, 30, 32768
HEX, SCENE = re.compile(r'[0-9a-f]{64}'), re.compile(r'[0-9a-f]{10}')


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def file_sha(path):
    return sha(path.read_bytes())


def write_json(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def load_module(path, expected, name):
    need(path.is_file() and not path.is_symlink(), f'missing frozen source: {path}')
    payload = path.read_bytes()
    need(sha(payload) == expected, f'frozen source SHA mismatch: {path}')
    obj = types.ModuleType(name)
    obj.__file__ = str(path)
    exec(compile(payload, str(path), 'exec'), obj.__dict__)
    return obj


def slices(n, step=BLOCK):
    for start in range(0, n, step):
        yield slice(start, min(n, start + step))


def fragment_index(index, n):
    import numpy as np

    need(index.ndim == 1 and index.dtype.kind in 'iu' and 0 < index.size <= 102400,
         'bad fragment index shape or dtype')
    need(int(index.min()) >= 0 and int(index.max()) < n and np.unique(index).size == index.size,
         'out-of-range or repeated index within fragment')


class StreamUnresolved(RuntimeError):
    def __init__(self, diagnostics):
        super().__init__('stream cannot certify native readout semantics in this scene')
        self.diagnostics = diagnostics


class FusedScores:
    def __init__(self, torch, head, weight):
        self.torch = torch
        self.classes = len(head.positive)
        self.matrix = torch.cat((head.projection, weight), 1).contiguous()
        self.pos, self.neg = head.positive, head.negative

    def __call__(self, feature):
        projected = feature.float().double() @ self.matrix
        c = projected[:, :self.classes]
        logits = (c.clamp_min(0) * self.pos + (-c).clamp_min(0) * self.neg).float()
        return logits, projected[:, self.classes:]


class ScoreStream:
    """`index` must be unique within each fragment, visited in the original order."""
    def __init__(self, torch, n, weight):
        self.torch, self.weight = torch, weight
        self.p = torch.zeros((n, weight.shape[1]), dtype=torch.float32, device=weight.device)
        self.s = torch.zeros_like(self.p, dtype=torch.float64)
        self.count = torch.zeros(n, dtype=torch.int32, device=weight.device)
        self.feature_max = torch.zeros((), dtype=torch.float32, device=weight.device)
        self.w_l1 = weight.abs().sum(0).amax()

    @property
    def accumulator_bytes(self):
        return sum(a.numel() * a.element_size() for a in (self.p, self.s, self.count))

    def add(self, index, probability, scores, feature):
        t = self.torch
        need(probability.shape == scores.shape == (index.numel(), self.p.shape[1])
             and probability.dtype == t.float32 and scores.dtype == t.float64
             and feature.shape == (index.numel(), self.weight.shape[0]) and feature.dtype == t.float32,
             'fragment values do not match compact accumulator axes')
        self.p.index_add_(0, index, probability)
        self.s.index_add_(0, index, scores)
        self.count.index_add_(0, index, t.ones_like(index, dtype=t.int32))
        lo, hi = t.aminmax(feature)
        self.feature_max = t.maximum(self.feature_max, t.maximum(lo.abs(), hi.abs()))

    def finish(self, temperature, alpha, wire, need_source_prob=False, block=BLOCK):
        import numpy as np

        t = self.torch
        need(0 < temperature and 0 <= alpha <= 1, 'invalid sealed calibration')
        n, c = self.p.shape
        source = np.empty((n, c), np.float32) if need_source_prob else np.empty(n, np.uint8)
        mixed_host = np.empty((n, c), np.float64)
        fields = ('unvisited_rows', 'invalid_source_rows', 'nonfinite_score_rows', 'exact_zero_score_rows',
                  'nonzero_score_within_cancellation_bound_rows', 'fp32_sum_overflow_risk_rows', 'invalid_mix_rows')
        tally = t.zeros(len(fields), device=self.p.device, dtype=t.int64)
        fmax = self.feature_max.double()
        f32 = t.finfo(t.float32)
        f64 = t.finfo(t.float64)
        for span in slices(n, block):
            count = self.count[span].double()
            count_safe = count.clamp_min(1)
            pp = self.p[span]
            mass = pp.sum(1, keepdim=True)
            p0 = pp / mass
            score = self.s[span] / count_safe[:, None]
            finite = t.isfinite(score).all(1)
            magnitude = score.abs().amax(1)
            # Bound the FP32 feature reduction and FP64 early projection/sum error.
            # A wide-to-narrow projection cannot distinguish zero feature means
            # from a nonzero vector in null(W); reject uncertain rows instead.
            g32 = count_safe * (f32.eps / 2)
            g64 = (4 * self.weight.shape[0] + 4 * count_safe + 16) * (f64.eps / 2)
            bound = self.w_l1 * (fmax * (g32 / (1 - g32) + g64 / (1 - g64)) + f32.tiny)
            tiny_projection = finite & (magnitude > 0) & (magnitude <= bound)
            risky = (g32 >= .5) | (count_safe * fmax > f32.max) | ~t.isfinite(bound)
            adapted = t.softmax((score - score.amax(1, keepdim=True)) / temperature, 1)
            fused = (1.0 - alpha) * p0.double() + alpha * adapted
            fused /= fused.sum(1, keepdim=True)
            bad_src = ~t.isfinite(p0).all(1) | (mass[:, 0] <= 0) | (pp < 0).any(1)
            flags = (count == 0, bad_src, ~finite, finite & (magnitude == 0), tiny_projection,
                     risky, ~t.isfinite(fused).all(1))
            tally += t.stack([flag.sum(dtype=t.int64) for flag in flags])
            src = p0 if need_source_prob else p0.argmax(1).to(t.uint8)
            hs, hm = src.cpu().numpy(), fused.cpu().numpy()
            source[span], mixed_host[span] = hs, hm
            wire['stream_representative_source'] += hs.nbytes
            wire['stream_representative_mix'] += hm.nbytes
        counts = t.stack((self.count.min().long(), self.count.max().long(), self.count.sum(dtype=t.int64)))
        diagnostics = dict(zip(fields, tally.cpu().tolist()))
        low, high, visits = counts.cpu().tolist()
        scale = fmax.cpu().item()
        wire['stream_scalar_diagnostics'] += 8 * (len(fields) + 4)
        diagnostics.update(feature_abs_max=scale if math.isfinite(scale) else None,
                           min_visits=low, max_visits=high, total_visits=visits,
                           accumulator_bytes=self.accumulator_bytes,
                           policy='abort; no fallback is inferred from projected scores')
        if not math.isfinite(scale) or any(diagnostics[k] for k in fields):
            raise StreamUnresolved(diagnostics)
        return source, mixed_host, diagnostics


def native_finish(core, acc, weight, temperature, alpha):
    import numpy as np

    need(acc.fragments > 0 and (acc.count > 0).all(), 'unvisited native representative')
    acc.prob /= acc.prob.sum(1, keepdims=True, dtype=np.float32)
    need(np.isfinite(acc.prob).all(), 'invalid native source probability mass')
    mixed = np.empty_like(acc.prob, dtype=np.float64)
    invalid = 0
    for span in slices(len(acc.count)):
        mean = acc.feat[span].astype(np.float64) / acc.count[span, None]
        valid = np.isfinite(mean).all(1) & np.any(mean != 0, axis=1)
        m = acc.prob[span].astype(np.float64)
        if valid.any():
            scores = (mean if valid.all() else mean[valid]) @ weight
            m[valid] = core.mix(m[valid], scores, temperature, alpha)
        mixed[span] = m
        invalid += int(len(valid) - valid.sum())
    return acc.prob, mixed, invalid


def reconstruct(pool, coord, color, normal, inverse, first, native, stream, gate):
    import numpy as np

    geom = pool.Reconstruct(coord, color, normal, first)
    prefixes = ('native_', 'stream_') if gate else ('',)
    labels = {p + k: np.empty(len(inverse), dtype=np.uint8) for p in prefixes for k in STAGES}
    numerical = {k: pool.Compare() for k in STAGES} if gate else None
    applied = 0
    for span in slices(len(inverse)):
        take = inverse[span]
        neighbors, weights = geom.neighbors(span)
        applied += int(np.any(weights > 0, axis=1).sum())
        if gate:
            a, b = native
            c, d = stream
            pairs = ((a[take], c[take]), (b[take], d[take]),
                     (geom.mix(b, take, neighbors, weights), geom.mix(d, take, neighbors, weights)))
            for k, (x, y) in zip(STAGES, pairs):
                labels['native_' + k][span], labels['stream_' + k][span] = numerical[k].add(x, y)
        else:
            source, mixed = native if native is not None else stream
            labels['source'][span] = source[take] if source.ndim == 1 else source[take].argmax(1)
            labels['b0'][span] = mixed[take].argmax(1)
            labels['a075'][span] = geom.mix(mixed, take, neighbors, weights).argmax(1)
    return labels, {k: v.result() for k, v in numerical.items()} if gate else None, applied


def select_scenes(history, order, phase):
    need(len(order) == len(set(order)) == 50 and set(order) == set(history), 'unexpected 50-scan scope')
    if phase == 'gate':
        return list(GATE_ROOMS)
    if phase == 'full':
        return list(order)
    ranked = sorted(order, key=lambda s: (history[s]['points'], s))
    return [ranked[i * 49 // 9] for i in range(10)]


def is_gate_pass(row):
    num = row['numeric']
    return (row['native_fallback_representatives'] == 0 and set(num) == set(STAGES)
            and all(v['points'] == row['raw_points'] and 0 <= v['max_abs'] <= THRESHOLDS['probability_max_abs']
                    and 0 <= v['flip_fraction'] <= THRESHOLDS['flip_fraction']
                    and v['flips_outside_2x_row_abs_bound'] == 0 for v in num.values()))


def setup(pool, scenes, weight, arm):
    torch = pool.torch
    fio = load_module(pool.EXTRACTOR, pool.ASSETS[pool.EXTRACTOR], '_scpp_stream_extractor')
    ex = fio.FrozenExtractor(pool.CONFIG, pool.CHECKPOINT, device='cuda:0', seed=SEED,
                             expected_metadata=dict(shot=5, regis=1, config_sha256=pool.ASSETS[pool.CONFIG],
                                                    checkpoint_sha256=pool.ASSETS[pool.CHECKPOINT],
                                                    support_sha256=pool.ASSETS[pool.REGISTRATION]))
    need(ex.root == pool.REPO and ex.data_root == pool.DATA and ex.list_scenes('val') == scenes
         and tuple(ex.class_names) == fio.CLASS_NAMES and ex.num_base == 12 and ex.num_classes == CLASSES
         and not ex.cfg.get('empty_cache', False), 'unexpected frozen extractor recipe')
    ex._ensure_model()
    need(not ex.model.training and all(not p.requires_grad for p in ex.model.parameters())
         and ex.sha256_model() == pool.MODEL_SHA, 'frozen model state mismatch')
    if arm == 'native_sgca':
        return fio, ex, None, None
    wt = torch.as_tensor(weight, dtype=torch.float64, device='cuda:0')
    head = FusedScores(torch, pool.FoldedHead(ex.model), wt)
    return fio, ex, head, wt


def run_scene(pool, core, fio, ex, head, weight, wt, scene, expected, arm):
    import resource
    from pointcept.datasets.utils import collate_fn
    from pointcept.models.default import Point

    t, np = pool.torch, pool.np
    gate = arm == 'paired_gate'
    native, streamed = arm != 'folded_stream', arm != 'native_sgca'
    wire = dict(native_fragment_256d_features=0, native_fragment_probabilities=0,
                stream_representative_source=0, stream_representative_mix=0, stream_scalar_diagnostics=0)
    t.cuda.synchronize()
    mem_before = dict(allocated_bytes=t.cuda.memory_allocated(), reserved_bytes=t.cuda.memory_reserved())
    t.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    seed = fio.stable_seed(SEED, 'val', scene)
    captured = []
    with t.no_grad(), ex._rng(seed), t.autocast(device_type='cuda', enabled=False):
        dataset = ex._dataset('val')
        room = dataset.prepare_test_data(dataset.scene_to_idx[scene])
        coord = dataset.raw_coord
        placeholder = np.asarray(room.pop('segment'))
        origin = np.asarray(room.pop('origin_segment'))
        inverse = np.asarray(room.pop('inverse'))
        nr, nv = len(coord), len(placeholder)
        need(nr == expected['points'] and nv == expected['representatives'] and origin.shape == (nr,)
             and np.all(placeholder == fio.IGNORE_INDEX) and np.all(origin == fio.IGNORE_INDEX),
             'query axis or placeholder identity failed')
        first = pool.first_for_inverse(inverse, nr, nv)
        frags = room.pop('fragment_list')
        fragment_count = len(frags)
        need(fragment_count > 0, 'empty fragment list')
        acc = fio.FragmentAccumulator(nv, CLASSES, DIM) if native else None
        st = ScoreStream(t, nv, wt) if streamed else None
        pre_s = time.perf_counter() - started
        fwd_at = time.perf_counter()
        hook = None

        def capture(_module, _args, result):
            captured.append(result.feat if hasattr(result, 'feat') else result)

        if native:
            hook = ex.model.backbone.register_forward_hook(capture)
        largest = visits = 0
        try:
            for i, frag in enumerate(frags):
                batch = fio.query_model_input(collate_fn([frag]))
                ix = batch['index'].numpy()
                need(0 < len(ix) <= 102400, 'invalid fragment size')
                largest = max(largest, len(ix))
                visits += len(ix)
                # Native FragmentAccumulator does the same range and uniqueness checks.
                if not native:
                    fragment_index(ix, nv)
                batch = {k: v.to(ex.device, non_blocking=True) if isinstance(v, t.Tensor) else v
                         for k, v in batch.items()}
                if native:
                    logits = ex.model(batch)['seg_logits']
                    need(len(captured) == 1 and logits.shape == (len(ix), CLASSES), 'native forward alignment failed')
                    feat = captured.pop().float()
                    pf = t.softmax(logits, 1).float().cpu().numpy()
                    hf = feat.cpu().numpy()  # Deliberately native-only; never reached by the independent stream.
                    wire['native_fragment_256d_features'] += hf.nbytes
                    wire['native_fragment_probabilities'] += pf.nbytes
                    acc.add(ix, pf, hf)
                    del logits, pf, hf
                else:
                    result = ex.model.backbone(Point(batch))
                    feat = (result.feat if isinstance(result, Point) else result).float()
                    del result
                if streamed:
                    logits, scores = head(feat)
                    st.add(batch['index'], t.softmax(logits, 1).float(), scores, feat)
                    del logits, scores
                frags[i] = None
                del batch, frag, feat
        finally:
            if hook is not None:
                hook.remove()
        t.cuda.synchronize()
        fwd_s = time.perf_counter() - fwd_at
        mix_at = time.perf_counter()
        old, new, diag, native_fallback = None, None, None, None
        if native:
            p0, adapted, native_fallback = native_finish(core, acc, weight, pool.TEMPERATURE, pool.ALPHA)
            old = p0, adapted
            del acc
        if streamed:
            try:
                p0, adapted, diag = st.finish(pool.TEMPERATURE, pool.ALPHA, wire, need_source_prob=gate)
            except StreamUnresolved as error:
                error.diagnostics.update(scene=scene, arm=arm, raw_points=nr, representatives=nv, d2h_bytes=wire)
                raise
            new = p0, adapted
            del st
        t.cuda.synchronize()
        mix_s = time.perf_counter() - mix_at
        restore_at = time.perf_counter()
        scene_root = pool.DATA / 'val' / scene
        out, numeric, applied = reconstruct(pool, coord, np.load(scene_root / 'color.npy', allow_pickle=False),
                                             np.load(scene_root / 'normal.npy', allow_pickle=False), inverse, first,
                                             old, new, gate)
        t.cuda.synchronize()
        ended = time.perf_counter()
    if native:
        need(wire['native_fragment_256d_features'] == visits * DIM * 4
             and wire['native_fragment_probabilities'] == visits * CLASSES * 4,
             'native selected D2H byte ledger differs')
    if streamed:
        need(diag['total_visits'] == visits
             and wire['stream_representative_mix'] == nv * CLASSES * 8
             and wire['stream_representative_source'] == nv * (CLASSES * 4 if gate else 1),
             'stream selected D2H byte ledger differs')
    need(arm != 'folded_stream' or not (wire['native_fragment_256d_features'] or wire['native_fragment_probabilities']),
         'independent stream attempted native fragment D2H')
    record = dict(scene=scene, arm=arm, raw_points=nr, representatives=nv, fragments=fragment_count,
                  backbone_forwards=fragment_count, fragment_visits=visits, largest_fragment=largest, scene_seed=seed,
                  inverse_sha256=pool.sha_array(inverse, '<i8'), reconstruction_applied_points=applied,
                  native_fallback_representatives=native_fallback, stream_diagnostics=diag, numeric=numeric,
                  query_feature_256d_d2h_bytes=wire['native_fragment_256d_features'], d2h_bytes=wire,
                  total_selected_d2h_bytes=sum(wire.values()), inference_wall_s=ended - started,
                  prepare_s=pre_s, forward_and_fragment_reduce_s=fwd_s, readout_and_compact_copy_s=mix_s,
                  geometry_inverse_and_labels_s=ended - restore_at, gpu_before=mem_before,
                  peak_allocated_bytes=t.cuda.max_memory_allocated(), peak_reserved_bytes=t.cuda.max_memory_reserved(),
                  process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    return out, record


def frozen_identity(pool):
    return dict(experiment=EXPERIMENT, worker_sha256=file_sha(Path(__file__).resolve()), pool_sha256=POOL_SHA,
                legacy_core_sha256=CORE_SHA, key='scpp_k5_r1', seed=SEED, gate_thresholds=THRESHOLDS,
                checkpoint_sha256=pool.ASSETS[pool.CHECKPOINT], model_state_sha256=pool.MODEL_SHA,
                readout_sha256=pool.MATRIX_SHA, geometry_sha256=pool.GEOMETRY_SHA, query_gt_read=False)


def verified_gate(path, expected, identity):
    need(path.name == GATE_FILE and HEX.fullmatch(expected), 'new stream gate receipt and SHA required')
    raw = path.read_bytes()
    need(sha(raw) == expected, 'stream gate SHA mismatch')
    gate = json.loads(raw)
    need(gate.get('schema') == GATE_SCHEMA and gate.get('status') == 'passed'
         and all(gate.get(k) == v for k, v in identity.items())
         and [r['scene'] for r in gate['rooms']] == list(GATE_ROOMS) and all(is_gate_pass(r) for r in gate['rooms']),
         'independent arms require a passed stream gate from this worker')


def warm_scenes(phase, policy, scenes):
    if phase == 'gate':
        return []
    if policy == 'auto':
        policy = 'all' if phase == 'bench' else 'one'
    need(policy != 'all' or phase == 'bench', 'all-room warmup is limited to the ten-room benchmark')
    return list(scenes) if policy == 'all' else [GATE_ROOMS[0]]


def run_worker(args):
    started = time.perf_counter()
    pool = load_module(HERE / 'fold_scpp_pool.py', POOL_SHA, '_scpp_stream_pool')
    core = load_module(pool.PIPELINE / 'code_v1/core.py', CORE_SHA, '_scpp_stream_core')
    need(pool.SEED == SEED and pool.CLASSES == CLASSES and pool.DIM == DIM and pool.GATE_ROOMS == GATE_ROOMS
         and pool.PROBABILITY_ATOL == THRESHOLDS['probability_max_abs']
         and pool.MAX_FLIP_FRACTION == THRESHOLDS['flip_fraction'], 'frozen protocol mismatch')
    identity = frozen_identity(pool)
    gate = args.phase == 'gate'
    arm = 'paired_gate' if gate else args.arm
    if not gate:
        verified_gate(pool.checked_stage_path(args.gate), args.gate_sha256, identity)
    out = pool.checked_stage_path(args.out)
    need(out.parent.is_dir(), 'launcher must create parent job directory')
    out.mkdir(mode=0o700)
    pred_dir, scan_dir = out / 'predictions', out / 'scans'
    pred_dir.mkdir()
    scan_dir.mkdir()
    access = pool.install_query_audit()
    scene, status = None, 'setup'
    try:
        entry, history, _, weight = pool.load_assets()
        assets_s = time.perf_counter() - started
        runtime = pool.gpu_runtime()
        clock = time.perf_counter()
        torch, np = pool.torch, pool.np
        with torch.autocast(device_type='cuda', enabled=False):
            fio, ex, head, wt = setup(pool, entry['query_scenes'], weight, arm)
        setup_s = time.perf_counter() - clock
        scenes = select_scenes(history, entry['query_scenes'], args.phase)
        warmup = warm_scenes(args.phase, args.warmup, scenes)
        receipt = dict(identity, schema=GATE_SCHEMA if gate else RUN_SCHEMA, phase=args.phase, arm=arm,
                       run_nonce=uuid.uuid4().hex, scene_order=scenes, warmup_scene_order=warmup,
                       parent_stream_gate_sha256=args.gate_sha256, runtime=runtime, rooms=[], warmup=[],
                       class_names=ex.class_names, raw_class_ids=ex.raw_class_ids,
                       layout='uint8 class indices in original NPY row order',
                       calibration=dict(temperature=pool.TEMPERATURE, alpha=pool.ALPHA, beta=pool.BETA),
                       timings_are_independent=not gate,
                       timing_boundary='scene preparation through original-axis labels; file hash, model setup, '
                                       'warmup and artifact writing separate; host process RSS is cumulative',
                       d2h_boundary='selected query tensors; frozen state SHA transfer in setup/final check excluded')
        write_json(out / 'stream_started.json', receipt)
        for status, planned in (('warmup', warmup), ('measured', scenes)):
            for position, scene in enumerate(planned, 1):
                print(f'[{args.phase}/{arm}] {status} {position}/{len(planned)} {scene}', flush=True)
                clock = time.perf_counter()
                pool.verify_geometry(scene, entry['query_geometry'][scene])
                verify_s = time.perf_counter() - clock
                labels, row = run_scene(pool, core, fio, ex, head, weight, wt, scene, history[scene], arm)
                row['geometry_verification_s'] = verify_s
                if status == 'warmup':
                    receipt['warmup'].append(row)
                    del labels
                    continue
                path = pred_dir / (scene + '.npz')
                clock = time.perf_counter()
                with path.open('xb') as f:
                    np.savez_compressed(f, **labels)
                row.update(prediction_file='predictions/' + path.name, prediction_bytes=path.stat().st_size,
                           prediction_sha256=pool.sha_file(path),
                           labels_sha256={k: pool.sha_array(a, 'u1') for k, a in labels.items()})
                row['artifact_write_and_hash_s'] = time.perf_counter() - clock
                del labels
                if gate:
                    row['stream_gate_passed'] = is_gate_pass(row)
                receipt['rooms'].append(row)
                write_json(scan_dir / (scene + '.json'), row)
                print(f'[{args.phase}/{arm}] {scene}: {row["inference_wall_s"]:.2f}s', flush=True)
                if gate:
                    need(row['stream_gate_passed'], 'same-forward stream numerical gate failed: ' + scene)
        need(ex.sha256_model() == pool.MODEL_SHA and not ex.model.training, 'frozen state changed')
        need(set(access) == {s + '/' + k + '.npy' for s in scenes for k in pool.GEOMETRY}, 'geometry audit differs')
        rows = receipt['rooms']
        receipt.update(status='passed' if gate else 'sealed', geometry_open_counts=dict(sorted(access.items())),
                       prediction_index_sha256=pool.index_sha({r['scene']: r['prediction_sha256'] for r in rows}),
                       budget=dict(assets_verified_s=assets_s, model_setup_s=setup_s,
                                   warmup_inference_wall_s=sum(r['inference_wall_s'] for r in receipt['warmup']),
                                   measured_inference_wall_s=sum(r['inference_wall_s'] for r in rows),
                                   job_wall_s=time.perf_counter() - started,
                                   raw_points=sum(r['raw_points'] for r in rows),
                                   query_feature_256d_d2h_bytes=sum(r['query_feature_256d_d2h_bytes'] for r in rows),
                                   selected_d2h_bytes=sum(r['total_selected_d2h_bytes'] for r in rows),
                                   peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in rows),
                                   peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in rows),
                                   process_peak_rss_bytes=max(r['process_peak_rss_bytes'] for r in rows)))
        result = out / (GATE_FILE if gate else RUN_FILE)
        write_json(result, receipt)
        print(f'{result} sha256={file_sha(result)}', flush=True)
    except Exception as error:
        details = error.diagnostics if isinstance(error, StreamUnresolved) else None
        write_json(out / 'stream_failed.json', dict(experiment=EXPERIMENT, phase=args.phase, arm=arm,
                                                   scene=scene, stage=status, reason=str(error),
                                                   stream_diagnostics=details, wall_s=time.perf_counter() - started))
        raise
    return 0


def read_run(root, expected, arm):
    need(root.is_dir() and not root.is_symlink() and HEX.fullmatch(expected), 'bad independent run path or SHA')
    raw = (root / RUN_FILE).read_bytes()
    need(sha(raw) == expected, 'independent stream run seal SHA mismatch')
    run = json.loads(raw)
    phase = run.get('phase')
    need(run.get('schema') == RUN_SCHEMA and run.get('experiment') == EXPERIMENT and run.get('arm') == arm
         and run.get('status') == 'sealed' and phase in ('bench', 'full') and run.get('query_gt_read') is False
         and run.get('timings_are_independent') is True and run.get('worker_sha256') == file_sha(Path(__file__).resolve()),
         'expected this worker\'s independently timed arm, not a paired gate')
    scenes = run['scene_order']
    rows = run['rooms']
    need(len(scenes) == len(set(scenes)) == len(rows) == (10 if phase == 'bench' else 50)
         and all(SCENE.fullmatch(s) for s in scenes) and [r['scene'] for r in rows] == scenes,
         'incomplete or misordered independent scene set')
    need(set(p.name for p in (root / 'predictions').iterdir()) == {s + '.npz' for s in scenes},
         'independent prediction inventory differs')
    canonical = ''.join(f'{r["scene"]}:{r["prediction_sha256"]}\n' for r in sorted(rows, key=lambda r: r['scene']))
    need(run['prediction_index_sha256'] == sha(canonical.encode('ascii')), 'independent prediction index changed')
    return run


def read_labels(np, root, row):
    scene, n = row['scene'], row['raw_points']
    path = root / 'predictions' / (scene + '.npz')
    need(row['prediction_file'] == 'predictions/' + path.name and not path.is_symlink()
         and 0 < path.stat().st_size == row['prediction_bytes'] <= 3 * (n + n // 100 + 16384),
         'unexpected prediction file or size')
    raw = path.read_bytes()
    need(sha(raw) == row['prediction_sha256'], f'{scene}: prediction bytes differ')
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        need(len(z.files) == len(STAGES) and set(z.files) == set(STAGES), 'unexpected prediction members')
        out = {k: z[k] for k in STAGES}
    for k, a in out.items():
        need(a.shape == (n,) and a.dtype == np.uint8 and int(a.max()) < CLASSES
             and sha(a) == row['labels_sha256'][k], f'{scene}/{k}: prediction array identity differs')
    return out


def compare_runs(native_dir, native_sha, stream_dir, stream_sha, out):
    import numpy as np

    n = read_run(native_dir, native_sha, 'native_sgca')
    s = read_run(stream_dir, stream_sha, 'folded_stream')
    must_match = ('phase', 'worker_sha256', 'parent_stream_gate_sha256', 'model_state_sha256',
                  'checkpoint_sha256', 'readout_sha256', 'geometry_sha256', 'seed', 'layout', 'class_names',
                  'raw_class_ids', 'scene_order', 'warmup_scene_order', 'calibration')
    need(all(n[k] == s[k] for k in must_match) and n['run_nonce'] != s['run_nonce'], 'independent arm contracts differ')
    same_device = n['runtime']['uuid'] == s['runtime']['uuid']
    rows = []
    for a, b in zip(n['rooms'], s['rooms']):
        need(all(a[k] == b[k] for k in ('scene', 'raw_points', 'representatives', 'scene_seed', 'inverse_sha256',
                                       'fragments', 'fragment_visits', 'reconstruction_applied_points'))
             and b['query_feature_256d_d2h_bytes'] == 0,
             f'{a["scene"]}: independent axes, recipe or D2H contract differs')
        x, y = read_labels(np, native_dir, a), read_labels(np, stream_dir, b)
        flips = {k: int(np.count_nonzero(x[k] != y[k])) for k in STAGES}
        del x, y
        rows.append(dict(scene=a['scene'], points=a['raw_points'], label_flips=flips,
                         label_flip_fraction={k: v / a['raw_points'] for k, v in flips.items()},
                         native_wall_s=a['inference_wall_s'], stream_wall_s=b['inference_wall_s'],
                         native_peak_allocated_bytes=a['peak_allocated_bytes'],
                         stream_peak_allocated_bytes=b['peak_allocated_bytes'],
                         native_peak_reserved_bytes=a['peak_reserved_bytes'], stream_peak_reserved_bytes=b['peak_reserved_bytes'],
                         native_d2h_bytes=a['total_selected_d2h_bytes'], stream_d2h_bytes=b['total_selected_d2h_bytes']))
    label_gate = all(v <= THRESHOLDS['flip_fraction'] for r in rows for v in r['label_flip_fraction'].values())
    native_total = sum(r['native_wall_s'] for r in rows)
    stream_total = sum(r['stream_wall_s'] for r in rows)
    out.mkdir(mode=0o700)
    result = out / 'stream_independent_comparison.json'
    write_json(result, dict(experiment=EXPERIMENT, phase=n['phase'], native_seal_sha256=native_sha,
                            folded_stream_seal_sha256=stream_sha, scene_order=n['scene_order'],
                            same_physical_gpu=same_device, label_bounds_passed=label_gate, query_gt_read=False,
                            numeric_margin_validation='separate same-forward three-room gate; not inferred from labels',
                            time_ratio_native_over_stream=native_total / stream_total if same_device else None,
                            timing_note='ratio omitted across different physical device UUIDs',
                            native_budget=n['budget'], stream_budget=s['budget'], rooms=rows))
    print(f'{result} sha256={file_sha(result)} label_bounds_passed={label_gate}', flush=True)
    return 0 if label_gate else 4


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['compare']:
        parser = argparse.ArgumentParser(description='CPU comparison of two sealed independent arms; no query labels.')
        parser.add_argument('--native', nargs=2, required=True, metavar=('DIR', 'SHA256'))
        parser.add_argument('--stream', nargs=2, required=True, metavar=('DIR', 'SHA256'))
        parser.add_argument('--out', type=Path, required=True)
        args = parser.parse_args(argv[1:])
        return compare_runs(Path(args.native[0]), args.native[1], Path(args.stream[0]), args.stream[1], args.out)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--phase', choices=('gate', 'bench', 'full'), required=True)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--gate', type=Path)
    parser.add_argument('--gate-sha256')
    parser.add_argument('--warmup', choices=('auto', 'one', 'all'), default='auto')
    args = parser.parse_args(argv)
    supplied = [args.arm is not None, args.gate is not None, args.gate_sha256 is not None]
    if args.phase == 'gate' and (any(supplied) or args.warmup != 'auto'):
        parser.error('gate is a shared-forward check; do not supply an arm, gate receipt or warmup')
    if args.phase != 'gate' and not all(supplied):
        parser.error('bench/full needs --arm, --gate and --gate-sha256')
    return run_worker(args)


if __name__ == '__main__':
    if not (sys.flags.isolated and sys.dont_write_bytecode):
        raise SystemExit('Invoke with Python -I -B.')
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, EOFError, zipfile.BadZipFile) as error:
        print(f'ScanNet++ stream failed: {error}', file=sys.stderr)
        raise SystemExit(1)
