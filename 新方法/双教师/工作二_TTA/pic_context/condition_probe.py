#!/usr/bin/env python3
"""N14-B fixed five-condition PIC probe; no query labels or semantic accuracy."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '4'
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import threading
import time
from types import ModuleType
import numpy as np
sys.dont_write_bytecode = True

HELPER_SHA = '3d8c227e283cc0e3a4974adcd0b534f2e64031b6abfa50c2b8fece318b75081d'
BASELINE_SUMMARY_SHA = 'fc3713e2ff403bb9cb957d42447b3bd2fb6e7fa47589000b82ab86ede5c52b44'
BASELINE_SEAL_SHA = 'bdfb53d70b8990d2f230a76f47d5dd8ff7996c7934e100f8d503d4eb776456bb'
BRANCHES = ('original', 'label_cycle', 'label_shuffle', 'geometry_shuffle', 'constant_label')
INNER = 120


def need(ok, message):
    if not bool(ok): raise ValueError(message)


def load_helper(path, expected):
    raw = Path(path).read_bytes()
    need(expected == HELPER_SHA and hashlib.sha256(raw).hexdigest() == HELPER_SHA, 'fixed smoke helper SHA mismatch')
    helper = ModuleType('_n14_a_fixed_helpers'); helper.__file__ = str(Path(path).resolve())
    exec(compile(raw, helper.__file__, 'exec'), helper.__dict__)
    return helper


def sealed_files(helper, root, seal):
    need(seal['status'] == 'sealed' and seal['query_labels_read'] is False, 'sealed GT-free evidence required')
    for name, digest in seal['files'].items():
        need(isinstance(name, str) and name not in ('.', '..') and
             not any(c in name for c in ('/', '\\', ':')), 'unsafe sealed path')
        path = Path(root) / name
        need(not path.is_symlink() and helper.sha(path) == digest, 'sealed evidence changed: ' + name)


def bind_baseline(a, helper, data=None):
    root = Path(a.baseline_dir)
    need(a.baseline_summary_sha256 == BASELINE_SUMMARY_SHA and a.baseline_seal_sha256 == BASELINE_SEAL_SHA,
         'fixed baseline hash arguments required')
    need(helper.sha(root / 'summary.json') == BASELINE_SUMMARY_SHA and
         helper.sha(root / 'smoke_seal.json') == BASELINE_SEAL_SHA, 'baseline double SHA mismatch')
    summary = json.loads((root / 'summary.json').read_text()); seal = json.loads((root / 'smoke_seal.json').read_text())
    need(summary['status'] == 'completed' and summary['completed'] is True and summary['engineering_passed'] is True
         and summary['query_labels_read'] is False and summary['isolation']['passed'] is True
         and summary['smoke_seal_sha256'] == BASELINE_SEAL_SHA and seal['worker_sha256'] == HELPER_SHA,
         'successful pinned A baseline required')
    sealed_files(helper, root, seal)
    need(seal['support_label_rows'] == 379 and seal['full57'] is False, 'baseline protocol identity')
    if data is not None:
        need(data['identity'] == seal['inputs'], 'A/B input/checkpoint/adapter identity mismatch')
        with np.load(root / 'inputs.npz', allow_pickle=False) as saved:
            for key, live in (('support_xyz', data['support']), ('query_xyz', data['query']),
                              ('support_target', data['target']), ('palette', data['palette'])):
                need(saved[key].dtype == live.dtype and np.array_equal(saved[key], live), 'A/B input array mismatch: ' + key)
    return dict(summary_sha256=BASELINE_SUMMARY_SHA, seal_sha256=BASELINE_SEAL_SHA, inputs=seal['inputs'],
                initial_process_rng_compared=False, verified_immutable_files=len(seal['files']))


def sattolo(count=379):
    rng = np.random.Generator(np.random.PCG64(20261107)); order = np.arange(count, dtype=np.int64)
    for i in range(count - 1, 0, -1):
        j = int(rng.integers(0, i)); order[i], order[j] = order[j], order[i]
    need(np.all(order != np.arange(count)), 'Sattolo fixed point')
    return order


def interventions(data):
    support, target, palette = (data[k] for k in ('support', 'target', 'palette'))
    need(support.shape == target.shape == (379, 3) and palette.shape == (6, 3), 'fixed support/palette shape')
    matched = (target[:, None] == palette[None]).all(-1)
    need(np.all(matched.sum(1) == 1), 'exact authorized palette targets required')
    code = matched.argmax(1); order = sattolo()
    supports = np.repeat(support[None], 5, axis=0); supports[3] = support[order]
    codes = np.stack([code, (code + 1) % 6, code[order], code, np.zeros_like(code)])
    return dict(branch=np.asarray(BRANCHES), support_xyz=supports, support_palette_index=codes,
                support_target=palette[codes], sattolo_permutation=order)


def evaluate_arrays(pred):
    need(tuple(pred['branch']) == BRANCHES, 'all five fixed conditions required')
    colors, distance, center, loss = (pred[k] for k in ('rebuild', 'distance', 'center', 'loss'))
    need(colors.shape == (5, 1, 2048, 3) and colors.dtype == np.float32 and distance.shape == (5, 64, 6)
         and center.shape == (5, 64) and pred['sample'].shape == (5, 1024) and loss.shape == (5,), 'five-condition schema')
    need(all(np.isfinite(x).all() for x in (colors, distance, loss)) and
         center.dtype.kind in 'iu' and np.all((center >= 0) & (center < 6)) and
         np.array_equal(center, distance.argmin(-1)), 'finite/decoded condition evidence')
    phase = np.array([np.mean((center[1] - s) % 6 == center[0]) for s in range(6)])
    need(float(phase.sum()) == 1., 'six phase fractions must sum to one')
    others = np.delete(phase, 1); equivariant = bool(phase[1] > others.max())
    comparisons = {}
    for i, name in enumerate(BRANCHES):
        delta = colors[i].astype(np.float64) - colors[0].astype(np.float64)
        comparisons[name] = dict(allclose=bool(np.allclose(colors[i], colors[0], atol=1e-6, rtol=1e-6)),
            max_absolute_difference=float(np.abs(delta).max()), mean_slot_color_l2=float(np.linalg.norm(delta, axis=-1).mean()),
            decoded_center_agreement=float(np.mean(center[i] == center[0])))
    both = comparisons['label_shuffle']['allclose'] and comparisons['geometry_shuffle']['allclose']
    ordered = np.sort(distance[0], axis=-1)
    return dict(phase_A=phase.tolist(), phase_sum=float(phase.sum()), correct_phase=1,
        cycle_inverse_decoded_agreement=float(phase[1]), code_equivariance_passed=equivariant,
        both_correspondence_controls_allclose=both, input_effect_passed=not both,
        original_margin_mean=float((ordered[:, 1] - ordered[:, 0]).mean()), comparisons=comparisons,
        conditions_passed=bool(equivariant and not both), phase_average_not_classifier_chance=1 / 6,
        slot_color_distance_descriptive_only=True, input_sensitivity_is_not_semantic_accuracy=True,
        correspondence_controls_not_independent=True, arbitrary57_encoding_demonstrated=False)


def evaluate_conditions(helper, out):
    seal = json.loads((out / 'prediction_seal.json').read_text()); sealed_files(helper, out, seal)
    need(seal['all_five_predictions_saved'] is True, 'five predictions must be sealed before gates')
    with np.load(out / 'predictions.npz', allow_pickle=False) as saved:
        return evaluate_arrays({key: saved[key] for key in saved.files})


def backend_state(torch):
    return dict(threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        dtype=torch.get_default_dtype(), matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32)


def run_conditions(a, data, terminal, helper):
    import torch  # No torch dependency for CLI/help or synthetic tests.
    need(os.environ.get('CUDA_VISIBLE_DEVICES') == '7' and torch.cuda.is_available() and
         torch.cuda.device_count() == 1, 'GPU7 only required')
    backend = backend_state(torch); initial = None; before = None; model = None; primary = None
    arms = interventions(data); terminal.put('interventions.npz', arms, True)
    try:
        torch.set_num_threads(4); torch.set_default_dtype(torch.float32)
        torch.cuda.set_device(0); torch.cuda.init(); torch.cuda.reset_peak_memory_stats(0)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        initial = helper.rng_capture(torch); terminal.put('rng_before.npz', helper.rng_arrays(initial), True)
        random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed(42)
        raw = Path(a.adapter).read_bytes(); need(hashlib.sha256(raw).hexdigest() == a.adapter_sha256, 'adapter SHA changed')
        adapter = ModuleType('_n14_b_verified_adapter'); adapter.__file__ = str(Path(a.adapter).resolve())
        exec(compile(raw, adapter.__file__, 'exec'), adapter.__dict__)
        tick = time.perf_counter(); model = adapter.build_model(a.source_model)
        loaded = adapter.strict_load(model, a.checkpoint, expected_sha256=a.checkpoint_sha256,
            state_key=a.checkpoint_key, strip_module_prefix=a.strip_module_prefix)
        need(not loaded.missing_keys and not loaded.unexpected_keys, 'strict load result')
        model = model.to(device='cuda:0', dtype=torch.float32).eval()
        need(all(not m.training for m in model.modules()) and all(p.dtype == torch.float32 for p in model.parameters()), 'FP32/eval model')
        torch.cuda.synchronize(); terminal.timings['construct_strictload_to_eval_seconds'] = time.perf_counter() - tick
        before = helper.state_snapshot(model, torch); terminal.put('state_before.json', before)
        need(before == json.loads((Path(a.baseline_dir) / 'state_before.json').read_text()), 'A/B frozen model state mismatch')
        terminal.put('runtime.json', dict(torch=str(torch.__version__), cuda=torch.version.cuda, gpu_physical=7,
            cpu_threads=4, device=torch.cuda.get_device_name(0), fp32=True, amp=False, seed=42,
            checkpoint_key=a.checkpoint_key, strip_module_prefix=a.strip_module_prefix, strict_load_count=1,
            query_target='zeros', no_auto_next_stage=True, full57=False))
        tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device='cuda:0').unsqueeze(0)
        query = tensor(data['query']); placeholder = torch.zeros_like(query)
        random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed(42)
        fixed_rng = helper.rng_capture(torch); terminal.put('rng_forward_start.npz', helper.rng_arrays(fixed_rng), True)
        colors, losses, distances, centers_out, samples = [], [], [], [], []
        with torch.inference_mode():
            centers, ci = adapter.sample_farthest_points(query, K=64)
            _, ni, _ = adapter.knn_points(centers, query, K=32, return_nn=False)
            center_xyz, center_idx, neighbor_idx = centers[0].cpu().numpy(), ci[0].cpu().numpy(), ni[0].cpu().numpy()
            geometry = dict(center_sample_index=center_idx, center_raw_id=data['ids'][center_idx], center_xyz=center_xyz,
                geometry_knn_sample_index=neighbor_idx, geometry_knn_raw_id=data['ids'][neighbor_idx])
            with np.load(Path(a.baseline_dir) / 'geometry.npz', allow_pickle=False) as saved:
                need(all(np.array_equal(saved[k], v) for k, v in geometry.items()), 'A/B fixed query FPS/KNN identity')
            terminal.put('geometry.npz', geometry, True)
            for i, name in enumerate(BRANCHES):
                terminal.check(); helper.rng_restore(torch, fixed_rng)
                support, target = tensor(arms['support_xyz'][i]), tensor(arms['support_target'][i])
                torch.cuda.synchronize(); tick = time.perf_counter()
                unused, rebuilt, loss = model(support, query, target, placeholder)
                torch.cuda.synchronize(); terminal.timings['forward_' + name + '_seconds'] = time.perf_counter() - tick
                need(rebuilt.dtype == torch.float32 and tuple(rebuilt.shape) == (1, 2048, 3) and loss.numel() == 1, 'FP32 rebuild/scalar loss')
                output, value = rebuilt.detach().cpu().numpy(), float(loss.detach().cpu().item())
                need(np.isfinite(output).all() and np.isfinite(value), 'finite rebuild/loss')
                terminal.put('prediction_' + name + '.npz', dict(rebuild=output, loss=np.asarray(value)), True)
                tick = time.perf_counter(); mapped = helper.decode(output, data['palette'], center_xyz, data['query'])
                colors.append(output); losses.append(value); distances.append(mapped['mean_palette_squared_distance'])
                centers_out.append(mapped['center_palette_index']); samples.append(mapped['center_palette_index'][mapped['sample_center_index']])
                terminal.timings['decode_' + name + '_seconds'] = time.perf_counter() - tick
                after = helper.state_snapshot(model, torch); terminal.put('state_after_' + name + '.json', after)
                need(after == before and all(not m.training for m in model.modules()), 'frozen parameters/buffers/eval changed')
                need(np.array_equal(query[0].cpu().numpy(), data['query']) and bool(torch.count_nonzero(placeholder) == 0), 'query input changed')
                terminal.put('rng_after_' + name + '.npz', helper.rng_arrays(helper.rng_capture(torch)), True)
                terminal.progress(name + '_saved', i + 1, 5); del unused, rebuilt, loss
        terminal.put('predictions.npz', dict(branch=np.asarray(BRANCHES), rebuild=np.stack(colors), loss=np.asarray(losses),
            distance=np.stack(distances), center=np.stack(centers_out), sample=np.stack(samples),
            center_class=np.asarray(helper.CLASSES)[np.stack(centers_out)], sample_class=np.asarray(helper.CLASSES)[np.stack(samples)],
            center_sample_index=center_idx, center_raw_id=data['ids'][center_idx], sample_raw_id=data['ids']), True)
        return dict(all_five_predictions_saved=True, forward_count=5, strict_load_count=1)
    except BaseException as problem:
        primary = problem; raise
    finally:
        for action in ('state', 'rng', 'backend', 'memory'):
            try:
                if action == 'state' and before is not None:
                    after = helper.state_snapshot(model, torch); terminal.put('state_after.json', after)
                    terminal.put('state_check.json', dict(byte_identical=before == after, tensor_count=len(before)))
                    need(before == after, 'final state mutation')
                if action == 'rng' and initial is not None:
                    helper.rng_restore(torch, initial); restored = helper.rng_arrays(helper.rng_capture(torch))
                    need(all(np.array_equal(v, restored[k]) for k, v in helper.rng_arrays(initial).items()), 'RNG restore failed')
                    terminal.put('rng_restored.npz', restored, True)
                if action == 'backend':
                    torch.set_num_threads(backend['threads']); torch.set_default_dtype(backend['dtype'])
                    torch.backends.cuda.matmul.allow_tf32 = backend['matmul_tf32']; torch.backends.cudnn.allow_tf32 = backend['cudnn_tf32']
                    after = backend_state(torch)
                    terminal.put('backend_check.json', dict(restored=after == backend,
                        before={k: str(v) if k == 'dtype' else v for k, v in backend.items()},
                        after={k: str(v) if k == 'dtype' else v for k, v in after.items()}))
                    need(after == backend, 'backend restore failed')
                if action == 'memory':
                    terminal.timings.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(0), peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
            except BaseException as problem:
                if primary is None: primary = problem
                terminal.secondary.append(action + ': ' + repr(problem))
        if primary is not None and sys.exc_info()[0] is None: raise primary


def execute(a, terminal, helper):
    data = None; primary = None; started = time.perf_counter()
    try:
        need(not a.map_full_raw, 'N14-B fixes only 1024 query-sample mapping')
        baseline = bind_baseline(a, helper)
        data = helper.prepare(a, terminal); bind_baseline(a, helper, data)
        terminal.put('baseline_binding.json', baseline); terminal.timings['baseline_prepare_seconds'] = time.perf_counter() - started
        result = run_conditions(a, data, terminal, helper); terminal.check()
        need(all(helper.sha(path) == data['identity'][k] for k, path in data['paths'].items()), 'input changed during conditions')
        bind_baseline(a, helper, data)
        need(helper.sha(a.smoke_helper) == HELPER_SHA, 'helper changed during conditions')
        terminal.timings['total_before_prediction_seal_seconds'] = time.perf_counter() - started
        terminal.put('cost.json', terminal.timings)
        excluded = {'summary.json', 'run.json', 'progress.json', 'launch.json', 'prediction_seal.json'}
        names = sorted(p.name for p in terminal.out.iterdir() if p.is_file() and p.name not in excluded)
        terminal.put('prediction_seal.json', dict(status='sealed', query_labels_read=False, inputs=data['identity'],
            helper_sha256=HELPER_SHA, worker_sha256=helper.sha(__file__), baseline=baseline,
            all_five_predictions_saved=result['all_five_predictions_saved'], files={n: helper.sha(terminal.out / n) for n in names}))
        tick = time.perf_counter(); metrics = evaluate_conditions(helper, terminal.out); terminal.check()
        terminal.put('condition_metrics.json', metrics)
        terminal.put('evaluation_cost.json', dict(evaluation_seconds=time.perf_counter() - tick,
            total_before_terminal_seconds=time.perf_counter() - started, inner_budget_seconds=INNER))
        terminal.put('condition_seal.json', dict(status='sealed', query_labels_read=False,
            prediction_seal_sha256=helper.sha(terminal.out / 'prediction_seal.json'),
            files={n: helper.sha(terminal.out / n) for n in ('condition_metrics.json', 'evaluation_cost.json')}))
        result.update(engineering_passed=True, method_success=False, full57=False, all57_deployed=False,
            decision='conditions_pass' if metrics['conditions_passed'] else 'stop', conditions=metrics,
            prediction_seal_sha256=helper.sha(terminal.out / 'prediction_seal.json'),
            condition_seal_sha256=helper.sha(terminal.out / 'condition_seal.json'),
            phase='complete', index=5, total=5, automatic_next_stage=False)
        return result
    except BaseException as problem:
        primary = problem; raise
    finally:
        if data is not None and getattr(data['raw'], '_mmap', None) is not None:
            try: data['raw']._mmap.close()
            except Exception as problem:
                terminal.secondary.append('raw close: ' + repr(problem))
                if primary is None: raise
        if primary is not None:
            try: terminal.put('failure_cost.json', dict(terminal.timings, elapsed_seconds=time.perf_counter() - started))
            except Exception as problem: terminal.secondary.append('failure cost: ' + repr(problem))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('bank', 'bank-manifest', 'query-coord', 'palette', 'source-model', 'adapter', 'checkpoint',
                'checkpoint-sha256', 'out-dir', 'smoke-helper', 'smoke-helper-sha256', 'baseline-dir',
                'baseline-summary-sha256', 'baseline-seal-sha256'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--adapter-sha256', default=os.environ.get('PIC_ADAPTER_SHA256'))
    p.add_argument('--checkpoint-key', choices=('model', 'base_model'), required=True)
    p.add_argument('--strip-module-prefix', action=argparse.BooleanOptionalAction, required=True)
    p.add_argument('--map-full-raw', action='store_true')
    return p


def main(argv=None):
    a = parser().parse_args(argv); helper = load_helper(a.smoke_helper, a.smoke_helper_sha256)
    out = Path(a.out_dir).resolve(); need(not out.exists(), 'fresh output required'); out.mkdir(parents=True)
    terminal = helper.Terminal(out); timer = threading.Timer(INNER, terminal.expire); timer.daemon = True; timer.start()
    result, error = dict(engineering_passed=False, method_success=False, full57=False, decision='stop'), None
    try:
        terminal.progress('baseline_identity_before_support_labels', 0, 5)
        result = execute(a, terminal, helper); terminal.check()
    except BaseException as problem: error = problem
    finally:
        timer.cancel(); terminal.finish(result, error)
    return 2 if isinstance(error, TimeoutError) else 1 if error is not None or terminal.secondary else 0


if __name__ == '__main__':
    raise SystemExit(main())
