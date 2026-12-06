#!/usr/bin/env python3
"""Trace four label-free source extractions on one fixed validation scene."""
import time

_ENTRY = time.monotonic()
import _thread
import argparse
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import random
import sys
import threading
import traceback

sys.dont_write_bytecode = True
import numpy as np

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
REFERENCE = BASE / 'work2_score_full_20261108/runs/full_seed20261106_attempt1'
PATHS = dict(full=BASE/'work2_score_full_20261108/code_v1/run.py',
    cache=BASE/'work2_frozen_cache_20261108/code_v1/run.py',
    extractor=BASE/'work2_joint_20261106/code/feature_io.py',
    fee=BASE/'work2_score_cost_20261108/code_v1/operators.py',
    config=BASE/'work2/cfg_regis1.py',
    checkpoint=Path('/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth'),
    plan=BASE/'work2_score_full_20261108/plans_v1/scene_plan.json')
HASHES = dict(full='dc5a446d9a3485c8dba7fa1db3c7402aacd26ddf87b0a01391411a133b481ae9',
    cache='6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
    extractor='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
    fee='33c7346440906d3cfade901a53de46ebe40e182a303d505420eca3aacc0a694b',
    config='4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2',
    checkpoint='9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65',
    plan='ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23')
REFERENCE_SHA = '4dd3faf4302d65e838e77b86dbcdb844275fed5cdf4b6ab059bd3261908e4d12'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
REGISTRATION_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
SCENE, SEED, POINTS, CLASSES = 'scene0552_01', 20261106, 91978, 57
ORDER = ('A1', 'B1', 'A2', 'B2')
BRANCHES = ('source', 'zero_update', 'linear', 'random_linear', 'random_relu')
INNER, OUTER = 300, 330


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def write_json(path, value, replace=False):
    path = Path(path); target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('w' if replace else 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace:
        os.replace(target, path)


def write_npz(path, arrays):
    need(all(isinstance(value, np.ndarray) and value.dtype.kind != 'O' for value in arrays.values()), 'unsafe NPZ')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays); stream.flush(); os.fsync(stream.fileno())


def module_at(path, expected, name):
    need(sha(path) == expected, 'dependency SHA mismatch: ' + str(path))
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'cannot import dependency')
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    need(sha(path) == expected, 'dependency changed during import: ' + str(path))
    return result


def tensor_fingerprint(value, torch):
    need(isinstance(value, torch.Tensor), 'trace value must be tensor')
    array = value.detach().cpu().contiguous().numpy()
    return dict(dtype=str(value.dtype), shape=list(value.shape),
                sha256=hashlib.sha256(array.tobytes(order='C')).hexdigest())


def rng_fingerprint(torch, cuda=True):
    state = np.random.get_state()
    return dict(python=hashlib.sha256(repr(random.getstate()).encode('ascii')).hexdigest(),
                numpy=hashlib.sha256(state[0].encode('ascii') + state[1].tobytes() + repr(state[2:]).encode('ascii')).hexdigest(),
                torch_cpu=hashlib.sha256(torch.get_rng_state().cpu().numpy().tobytes()).hexdigest(),
                torch_cuda=hashlib.sha256(torch.cuda.get_rng_state(0).cpu().numpy().tobytes()).hexdigest() if cuda else None)


def backend_state(torch):
    return dict(torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                default_dtype=str(torch.get_default_dtype()), matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32, cudnn_enabled=torch.backends.cudnn.enabled,
                cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
                deterministic=torch.are_deterministic_algorithms_enabled(),
                float32_matmul_precision=torch.get_float32_matmul_precision())


class Trace:
    def __init__(self, torch, check, cuda=True):
        self.torch, self.check, self.cuda = torch, check, cuda
        self.fragments = []

    def before(self, _module, args):
        self.check()
        need(len(args) == 1 and isinstance(args[0], dict), 'source model input schema')
        batch = args[0]; rng_before = rng_fingerprint(self.torch, self.cuda)
        entries = {name: tensor_fingerprint(batch[name], self.torch)
                   for name in ('index', 'coord', 'grid_coord', 'feat', 'offset')}
        rng_after = rng_fingerprint(self.torch, self.cuda)
        need(rng_before == rng_after, 'input trace consumed RNG')
        self.fragments.append(dict(index=len(self.fragments)+1, inputs=entries, rng_before_forward=rng_before,
                                   input_trace_rng_unchanged=True))

    def after(self, _module, _args, output):
        self.check(); need(self.fragments and 'outputs' not in self.fragments[-1], 'trace hook order')
        need(isinstance(output, dict) and isinstance(output.get('seg_logits'), self.torch.Tensor), 'source logits schema')
        rng_before = rng_fingerprint(self.torch, self.cuda)
        logits = output['seg_logits']
        with self.torch.no_grad():
            probability = self.torch.softmax(logits, dim=-1).float()
            outputs = dict(logits=tensor_fingerprint(logits, self.torch),
                           softmax=tensor_fingerprint(probability, self.torch))
        rng_after = rng_fingerprint(self.torch, self.cuda)
        need(rng_before == rng_after, 'output trace consumed RNG')
        self.fragments[-1].update(outputs=outputs, rng_after_forward=rng_before, output_trace_rng_unchanged=True)


def probability_sha(prob):
    need(sys.byteorder == 'little' and isinstance(prob, np.ndarray) and prob.dtype == np.float32
         and prob.ndim == 2 and prob.shape[1] == CLASSES and prob.flags.c_contiguous, 'probability byte schema')
    return hashlib.sha256(memoryview(prob).cast('B')).hexdigest()


def compare_probabilities(a, b):
    need(a.shape == b.shape and a.dtype == b.dtype == np.float32, 'comparison axes')
    maximum = total = 0.0; changed = 0
    for start in range(0, len(a), 1024):
        x, y = a[start:start+1024], b[start:start+1024]
        delta = np.abs(x.astype(np.float64)-y.astype(np.float64))
        maximum = max(maximum, float(delta.max()))
        total += float(delta.sum(dtype=np.float64))
        changed += int(np.count_nonzero(x != y))
    left, right = a.argmax(1), b.argmax(1)
    mismatch = np.flatnonzero(left != right)
    return dict(probability_max_abs=maximum, probability_mean_abs=total/a.size,
                probability_differing_values=changed, prediction_difference_count=len(mismatch),
                first_prediction_differences=[dict(point_id=int(i), left=int(left[i]), right=int(right[i])) for i in mismatch[:32]])


def compare_reference(prob, pred, ref_pred, ref_sample, expected_sha):
    mismatch = np.flatnonzero(pred != ref_pred)
    sample = prob[:len(ref_sample)].astype(np.float64) - ref_sample.astype(np.float64)
    return dict(probability_sha256=probability_sha(prob), sealed_probability_sha256=expected_sha,
                probability_sha_exact=probability_sha(prob) == expected_sha,
                prediction_difference_count=len(mismatch),
                first_prediction_differences=[dict(point_id=int(i), probe=int(pred[i]), sealed=int(ref_pred[i])) for i in mismatch[:32]],
                first16_probability_max_abs=float(np.max(np.abs(sample))),
                first16_probability_mean_abs=float(np.mean(np.abs(sample))),
                sealed_full_probability_available=False, sealed_full_probability_numeric_comparison=None)


def trace_comparison(left, right):
    pairs = []
    for a, b in zip(left, right):
        keys = ('index', 'coord', 'grid_coord', 'feat', 'offset')
        changed = [key for key in keys if a['inputs'][key] != b['inputs'][key]]
        outputs = [key for key in ('logits', 'softmax') if a['outputs'][key] != b['outputs'][key]]
        if changed or outputs:
            pairs.append(dict(fragment=a['index'], differing_inputs=changed, differing_outputs=outputs))
    return dict(left_fragment_count=len(left), right_fragment_count=len(right),
                fragment_count_equal=len(left) == len(right), differing_fragments=pairs)


def load_reference(ref, plan, check):
    path = ref.safe_path(REFERENCE, 'prediction_seal.json'); ref.bind(path, REFERENCE_SHA)
    seal = read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'full'
         and seal.get('seed') == SEED and seal.get('query_labels_read') is False
         and seal.get('evaluation_performed') is False and seal.get('no_full_probability_saved') is True
         and seal['inputs']['plan'] == HASHES['plan'] and tuple(seal['branches']) == BRANCHES,
         'reference seal identity')
    rows = [row for row in seal['scene_predictions'] if row['scene'] == SCENE]
    need(len(rows) == 1 and rows[0]['points'] == POINTS, 'reference scene identity')
    row = rows[0]
    need(row['paths'] == dict(prediction='predictions_'+SCENE+'.npz', sample='sample_'+SCENE+'.npz',
                              checks='checks_'+SCENE+'.json'), 'reference scene file names')
    for key, name in row['paths'].items():
        check(); need(seal['files'][name] == row['sha256'][key], 'reference file binding')
        ref.bind(ref.safe_path(REFERENCE, name), row['sha256'][key])
    with np.load(str(ref.safe_path(REFERENCE, row['paths']['prediction'])), allow_pickle=False) as data:
        need(set(data.files) == {'scene', 'point_id', 'pred', 'branches'} and str(data['scene']) == SCENE
             and tuple(data['branches']) == BRANCHES and data['pred'].dtype == np.uint8
             and data['pred'].shape == (5, POINTS) and data['point_id'].dtype == np.int64
             and np.array_equal(data['point_id'], np.arange(POINTS, dtype=np.int64)), 'reference prediction schema')
        pred = data['pred'][0].copy()
    with np.load(str(ref.safe_path(REFERENCE, row['paths']['sample'])), allow_pickle=False) as data:
        need(set(data.files) == {'scene', 'point_id', 'prob', 'branches'} and str(data['scene']) == SCENE
             and tuple(data['branches']) == BRANCHES and data['prob'].dtype == np.float32
             and data['prob'].shape == (5, 16, CLASSES)
             and np.array_equal(data['point_id'], np.arange(16, dtype=np.int64)), 'reference sample schema')
        sample = data['prob'][0].copy()
    checks = read_json(ref.safe_path(REFERENCE, row['paths']['checks']))
    digest = checks['probability_sha256']['source']
    need(isinstance(digest, str) and len(digest) == 64 and checks['full_probability_saved'] is False,
         'reference source probability hash')
    ref.bind(path, REFERENCE_SHA)
    return row, pred, sample, digest


class Terminal:
    def __init__(self, out):
        self.out = Path(out); self.started = _ENTRY
        self.expired, self.finished = threading.Event(), threading.Event()
        self.runtime, self.cost, self.secondary = {}, {}, []

    def check(self):
        if self.expired.is_set() or time.monotonic()-self.started >= INNER:
            self.expired.set(); raise TimeoutError('parity probe inner budget exceeded')

    def progress(self, phase, label=None):
        self.check(); value = dict(status='running', phase=phase, label=label, scene=SCENE,
                                   elapsed_seconds=time.monotonic()-self.started, query_labels_read=False)
        write_json(self.out/'progress.json', value, replace=True)
        print('[PARITY]', phase, label or '', flush=True)

    def expire(self):
        if self.finished.is_set():
            return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            try:
                write_json(self.out/'timeout.json', dict(status='timeout', cleanup_incomplete=True,
                           elapsed_seconds=time.monotonic()-self.started))
            finally:
                os._exit(2)


def extract_traced(label, extractor, io, fee, torch, terminal):
    terminal.progress('extract', label)
    before_model = extractor.sha256_model(); need(before_model == MODEL_SHA, 'model SHA before extraction')
    before_rng = rng_fingerprint(torch); before_backend = backend_state(torch)
    trace = Trace(torch, terminal.check)
    pre = extractor.model.register_forward_pre_hook(trace.before)
    post = extractor.model.register_forward_hook(trace.after)
    error = None; value = None
    try:
        value = (extractor.extract_scene(SCENE, split='val') if label.startswith('A') else
                 fee.extract_probability(extractor, io, SCENE, split='val'))
    except BaseException as problem:
        error = problem
    finally:
        pre.remove(); post.remove()
        try:
            after_model = extractor.sha256_model()
        except BaseException as problem:
            after_model = None
            terminal.secondary.append('model SHA after ' + label + ': ' + repr(problem))
        if after_model != before_model:
            terminal.secondary.append('model changed during ' + label)
        trace_info = dict(label=label, mode='feature' if label.startswith('A') else 'pure_probability',
                          scene=SCENE, seed=SEED, scene_seed=io.stable_seed(SEED, 'val', SCENE),
                          model_sha_before=before_model, model_sha_after=after_model,
                          outer_rng_before=before_rng, outer_rng_after=rng_fingerprint(torch),
                          backend_before=before_backend, backend_after=backend_state(torch),
                          fragments=trace.fragments, query_labels_read=False,
                          instrumentation_sync_and_allocations=True)
        if error is not None:
            trace_info['error'] = dict(type=type(error).__name__, message=str(error),
                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        try:
            write_json(terminal.out/('trace_'+label+'.json'), trace_info)
        except BaseException as problem:
            terminal.secondary.append('trace write ' + label + ': ' + repr(problem))
            if error is None:
                raise
    if error is not None:
        raise error
    need(after_model == MODEL_SHA and trace_info['outer_rng_before'] == trace_info['outer_rng_after']
         and trace_info['backend_before'] == trace_info['backend_after'], 'source state changed during extraction')
    ids, prob = value['point_id'], value['prob']; checks, timings = value['checks'], value['timings']
    need(ids.dtype == np.int64 and np.array_equal(ids, np.arange(POINTS, dtype=np.int64))
         and prob.dtype == np.float32 and prob.shape == (POINTS, CLASSES) and np.isfinite(prob).all()
         and np.all((prob >= 0) & (prob <= 1)) and np.allclose(prob.sum(1, dtype=np.float64), 1., rtol=0, atol=1e-5)
         and checks['query_gt_loaded'] is False and checks['scene_seed'] == io.stable_seed(SEED, 'val', SCENE)
         and len(trace.fragments) == timings['fragments'] > 0
         and all('outputs' in row for row in trace.fragments), 'traced extraction schema')
    pred = prob.argmax(1).astype(np.uint8)
    write_npz(terminal.out/('probability_'+label+'.npz'), dict(scene=np.asarray(SCENE), point_id=ids.copy(),
                                                               prob=prob, pred=pred))
    return dict(prob=prob, pred=pred, trace=trace.fragments, checks=checks, timings=timings,
                model_sha_before=before_model, model_sha_after=after_model)


def execute(args, terminal):
    out = terminal.out
    need(not any(out.resolve() == path.resolve() or out.resolve() in path.resolve().parents
                 or path.resolve() in out.resolve().parents for path in list(PATHS.values())+[REFERENCE]),
         'output overlaps fixed input')
    for key, path in PATHS.items():
        terminal.check(); need(sha(path) == HASHES[key], 'fixed input SHA mismatch: ' + key)
    need(sha(Path(__file__)) == args.worker_sha256, 'probe worker SHA mismatch')
    full = module_at(PATHS['full'], HASHES['full'], '_parity_full')
    ref = module_at(PATHS['cache'], HASHES['cache'], '_parity_cache')
    fee = module_at(PATHS['fee'], HASHES['fee'], '_parity_fee')
    io = module_at(PATHS['extractor'], HASHES['extractor'], '_parity_io')
    plan = read_json(PATHS['plan']); rows = full.validate_plan(plan)
    chosen = [row for row in rows if row['scene'] == SCENE]
    need(len(chosen) == 1 and chosen[0]['points'] == POINTS, 'fixed plan scene')
    need(not full.overlaps(out, plan['data_root']), 'output overlaps raw data')
    reference_row, reference_pred, reference_sample, reference_hash = load_reference(ref, plan, terminal.check)
    geometry = full.verify_geometry(chosen[0], ref, terminal.check)
    import torch
    results = {}; diagnostics = {}
    caller_before = dict(rng=rng_fingerprint(torch), backend=backend_state(torch))
    with full.preserve_runtime(torch, terminal):
        with ref.runtime_scope(torch, terminal):
            runtime_before = dict(rng=rng_fingerprint(torch), backend=backend_state(torch))
            extractor = io.FrozenExtractor(str(PATHS['config']), str(PATHS['checkpoint']), device='cuda:0', seed=SEED)
            need(extractor.support_manifest['sha256'] == REGISTRATION_SHA, 'registration SHA')
            extractor._ensure_model(); need(extractor.sha256_model() == MODEL_SHA, 'fixed model SHA')
            actual_scene_seed = io.stable_seed(SEED, 'val', SCENE)
            terminal.progress('dataset_preconstruct')
            before = rng_fingerprint(torch)
            with extractor._rng(actual_scene_seed):
                dataset = extractor._dataset('val')
                need(SCENE in dataset.scene_to_idx, 'scene missing from dataset')
            after = rng_fingerprint(torch)
            need(before == after, 'dataset construction changed caller RNG')
            preconstruction = dict(happened_before_extractions=True, within_scene_rng_scope=True,
                                   outer_rng_before=before, outer_rng_after=after,
                                   does_not_reproduce_first_scene_cold_path=True)
            for label in ORDER:
                results[label] = extract_traced(label, extractor, io, fee, torch, terminal)
                item = results[label]
                diagnostics[label] = dict(checks=item['checks'], timings=item['timings'],
                    model_sha_before=item['model_sha_before'], model_sha_after=item['model_sha_after'],
                    versus_sealed=compare_reference(item['prob'], item['pred'], reference_pred, reference_sample, reference_hash))
                write_json(out/('result_'+label+'.json'), diagnostics[label])
            comparisons = {}
            for left, right in itertools.combinations(ORDER, 2):
                comparisons[left+'_vs_'+right] = dict(
                    values=compare_probabilities(results[left]['prob'], results[right]['prob']),
                    trace=trace_comparison(results[left]['trace'], results[right]['trace']))
            need(extractor.sha256_model() == MODEL_SHA, 'fixed model changed')
    need(not terminal.secondary, 'runtime restore error')
    runtime_after = dict(rng=rng_fingerprint(torch), backend=backend_state(torch))
    need(runtime_after == caller_before, 'caller RNG/backend not restored')
    need(full.verify_geometry(chosen[0], ref, terminal.check) == geometry, 'geometry changed')
    for key, path in PATHS.items():
        terminal.check(); need(sha(path) == HASHES[key], 'input changed: ' + key)
    ref.bind(ref.safe_path(REFERENCE, 'prediction_seal.json'), REFERENCE_SHA)
    for key, name in reference_row['paths'].items():
        ref.bind(ref.safe_path(REFERENCE, name), reference_row['sha256'][key])
    need(sha(Path(__file__)) == args.worker_sha256, 'probe changed during run')
    report = dict(scene=SCENE, inference_seed=SEED, scene_seed=actual_scene_seed, order=list(ORDER),
        query_labels_read=False, support_point_labels_read=False, support_registration_metadata_read=True,
        reference_seal_sha256=REFERENCE_SHA, source_model_state_sha256=MODEL_SHA,
        constructor=preconstruction, geometry_sha256=geometry, results=diagnostics, pairwise=comparisons,
        trace_instrumentation_changes_sync_and_allocation=True, timing_is_not_cost_measurement=True,
        sealed_full_probability_available=False, no_sealed_full_probability_numeric_error=True,
        source_difference_is_not_a_causal_conclusion=True, runtime=terminal.runtime, cost=terminal.cost,
        runtime_scope_before=runtime_before, caller_runtime_before=caller_before, caller_runtime_restored=runtime_after)
    write_json(out/'comparison.json', report)
    files = {path.name: sha(path) for path in sorted(out.iterdir()) if path.is_file()
             and path.name not in ('progress.json', 'run.json', 'summary.json', 'probe_seal.json', 'timeout.json')}
    seal = dict(schema_version=1, status='sealed', scene=SCENE, inference_seed=SEED,
                reference_prediction_seal_sha256=REFERENCE_SHA, worker_sha256=args.worker_sha256,
                dependencies=HASHES, files=files, query_labels_read=False, evaluation_performed=False,
                trace_is_not_cost_measurement=True)
    write_json(out/'probe_seal.json', seal)
    return dict(completed_calls=len(results), probe_seal_sha256=sha(out/'probe_seal.json'),
                comparison_sha256=files['comparison.json'])


def self_test(torch):
    """Small CPU-only check that tracing preserves input, output and RNG."""
    class Model(torch.nn.Module):
        def forward(self, batch):
            return {'seg_logits': batch['feat'][:, :3] * 2}
    model = Model(); trace = Trace(torch, lambda: None, cuda=False)
    batch = dict(index=torch.tensor([0, 1]), coord=torch.ones(2, 3), grid_coord=torch.zeros(2, 3, dtype=torch.int32),
                 feat=torch.arange(12, dtype=torch.float32).reshape(2, 6), offset=torch.tensor([2]))
    snapshot = {key: value.clone() for key, value in batch.items()}
    baseline = model(batch)['seg_logits'].clone(); rng = rng_fingerprint(torch, cuda=False)
    pre = model.register_forward_pre_hook(trace.before); post = model.register_forward_hook(trace.after)
    try:
        result = model(batch)['seg_logits']
    finally:
        pre.remove(); post.remove()
    need(all(torch.equal(batch[key], snapshot[key]) for key in batch) and torch.equal(result, baseline), 'trace mutated tensors')
    need(rng == rng_fingerprint(torch, cuda=False) and len(trace.fragments) == 1
         and trace.fragments[0]['inputs']['feat'] == tensor_fingerprint(batch['feat'], torch)
         and trace.fragments[0]['outputs']['logits'] == tensor_fingerprint(result, torch)
         and trace.fragments[0]['outputs']['softmax'] == tensor_fingerprint(torch.softmax(result, dim=-1).float(), torch),
         'trace metadata mismatch')
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', required=True); parser.add_argument('--worker-sha256', required=True)
    args = parser.parse_args(argv); out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required'); out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out)
    timer = threading.Timer(max(.001, INNER-(time.monotonic()-terminal.started)), terminal.expire)
    timer.daemon = True; timer.start(); result = {}; error = None
    try:
        terminal.check(); result = execute(args, terminal); terminal.check()
    except BaseException as problem:
        error = TimeoutError('parity probe inner budget exceeded') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem:
            error.__traceback__ = problem.__traceback__
    finally:
        timer.cancel()
        ok = error is None and not terminal.secondary
        summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                       completed=ok, scene=SCENE, seed=SEED, query_labels_read=False, evaluation_performed=False,
                       elapsed_seconds=time.monotonic()-terminal.started, secondary_errors=terminal.secondary)
        if error is not None:
            summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        try:
            write_json(out/'summary.json', summary, replace=True)
            write_json(out/'progress.json', summary, replace=True)
        finally:
            terminal.finished.set()
    return 0 if ok else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
