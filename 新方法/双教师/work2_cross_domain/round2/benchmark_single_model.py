"""Measure one deployed head on three fixed original scenes, without GT.

Run only after formal registry predictions complete. Each invocation measures a
single head with a fresh source process; it never reports multi-head sharing as
single-model latency. The first three fixed val scenes are preselected by order,
not by labels, predictions or runtime. Their raw predictions must exactly match
the frozen formal artifacts. Timings retain validation overhead and describe a
warm process, not cold-start loading or all-50-scene deployment performance.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch


MODEL_IDS = (
    'B2_ORTH_k5_trial1_seed20261106',
    'LF0_k5_trial1_seed20261106',
    'LF01_k5_trial1_seed20261106',
)
SCENE_INDICES = (0, 1, 2)
EXPECTED_MODEL_IDS = {
    '%s_k%d_trial%d_seed%d' % (candidate, shot, trial, seed)
    for candidate in ('B2_ORTH', 'LF0', 'LF01')
    for shot in (1, 5) for trial in range(1, 6) for seed in (20261106, 20261107)
} | {'%s_k5_trial1_seed%d' % (candidate, seed)
     for candidate in ('B1', 'A1', 'LR0', 'LF1') for seed in (20261106, 20261107)}


def load_prediction_code(root):
    path = Path(root).resolve() / 'run_frozen_head_predictions.py'
    spec = importlib.util.spec_from_file_location('_single_model_prediction', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gpu_snapshot():
    try:
        text = subprocess.check_output([
            'nvidia-smi', '-i', '7',
            '--query-gpu=name,utilization.gpu,memory.used,memory.total,memory.free',
            '--format=csv,noheader,nounits',
        ], text=True, timeout=20).strip()
        name, utilization, used, total, free = [x.strip() for x in text.split(',')]
        return dict(gpu=7, name=name, utilization_percent=int(utilization),
                    used_mib=int(used), total_mib=int(total), free_mib=int(free),
                    scope='whole GPU7, not this process')
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return dict(gpu=7, available=False, reason=str(error))


def run(args):
    pred = load_prediction_code(args.prediction_code_root)
    old = pred.old_code(args.code_root)
    require = pred.require
    output = Path(args.out).resolve()
    require(not output.exists(), 'Refuse to overwrite a prior benchmark')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '7', 'Only GPU7 is authorized')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.35, 0)
    before_gpu = gpu_snapshot()
    if before_gpu.get('free_mib') is not None:
        require(before_gpu['free_mib'] >= 33000, 'Need the same 33000 MiB free-memory gate')

    prediction_dir = Path(args.predictions).resolve()
    manifest_path = prediction_dir / 'manifest.json'
    manifest_file_sha = old.p.sha256_file(manifest_path)
    manifest = old.p.read_json(manifest_path)
    old.p.self_digest(manifest, 'manifest_sha256')
    identity = manifest['identity']
    require(manifest.get('schema') == pred.SCHEMA and manifest.get('status') == 'complete'
            and manifest.get('query_gt_loaded') is False and manifest.get('frozen_verified') is True,
            'Benchmark requires complete, frozen, GT-free formal predictions')
    require(manifest.get('identity_sha256') == old.p.digest_json(identity), 'Prediction identity changed')
    protocol = old.p.read_json(old.root / 'evidence/protocol_7plus18_candidate.json')
    old.p.validate_protocol(protocol)
    require(identity['protocol_file_sha256'] == old.p.sha256_file(old.root / 'evidence/protocol_7plus18_candidate.json'),
            'Protocol file differs from formal prediction')
    require(identity['code_sha256'] == pred.code_hashes(old) and identity['numerics'] == pred.NUMERICS,
            'Formal prediction source or numerics changed')
    require(identity['registry_sha256'] == old.p.digest_json(identity['registry']), 'Registry digest changed')
    pred.validate_registry(identity['registry'], protocol, old)
    require({r['id'] for r in identity['registry']['models']} == EXPECTED_MODEL_IDS
            and len(identity['registry']['models']) == 68, 'Require exactly the fixed 68-model registry')
    pred.validate_linear_binding(identity, old)
    pred.validate_execution_variant(identity, old)
    require(identity['gate'].get('source_geometry_verified') is True
            and identity['gate'].get('new_methods_verified_by_old_gate') is False, 'Source geometry gate missing')
    require(str(Path(args.target_root).resolve()) == identity['target_root'], 'Target geometry root changed')
    registration = identity['registration']
    old.p.self_digest(registration, 'manifest_sha256')
    train, scenes = old.p.read_splits(args.target_root, registration)
    require(scenes == identity['scenes'] and len(scenes) == 50, 'Fixed original val order changed')
    records = manifest['scenes']
    require([r['scene'] for r in records] == scenes and
            [r['scene_index'] for r in records] == list(range(50)), 'Formal commits incomplete')
    selected = [scenes[i] for i in SCENE_INDICES]
    recipes = old.adapter.recipes_from_snapshots(
        old.root / 'evidence/source_snapshot_20261106/source_phase1.py',
        old.root / 'evidence/source_snapshot_20261106/pp_phase2.py')
    require(old.p.digest_json(recipes['test_recipe']) == identity['recipe_sha256'], 'Query recipe changed')
    args.protocol = str(old.root / 'evidence/protocol_7plus18_candidate.json')
    args.registration = str(old.root / 'evidence/target_k5_trial1_manifest.json')
    args.snapshot_dir = str(old.root / 'evidence/source_snapshot_20261106')
    args.execution_spec = str(old.root / 'execution_spec_gpu.json')
    spec = old.p.read_json(args.execution_spec)
    old.p.validate_spec(spec, protocol)
    require(old.p.read_json(args.registration) == registration, 'Gate registration differs from formal run')
    gate = old.p.validate_live_report(args.live_verification, args, protocol, registration, spec, recipes)
    require(gate['report_sha256'] == identity['gate']['report_sha256'] and
            old.p.sha256_file(args.execution_spec) == identity['gate']['gate_spec_sha256'], 'Source live gate changed')
    require(gate['environment']['torch'] == str(torch.__version__) and
            gate['environment']['numpy'] == np.__version__ and gate['environment']['python'] == sys.version and
            Path(gate['environment']['executable']).resolve() == Path(sys.executable).resolve(),
            'Benchmark environment differs from the live gate')
    tick = time.perf_counter()
    checked_manifest, checked_markers = pred.validate_complete(prediction_dir, protocol, old,
        expected_scenes=scenes, geometry_root=args.target_root)
    full_preflight_seconds = time.perf_counter() - tick
    require(checked_manifest == manifest and len(checked_markers) == 50,
            'Formal prediction manifest changed during complete preflight')
    del checked_manifest, checked_markers

    tick = time.perf_counter()
    heads, binding = pred.load_heads(identity['registry'], args.source_head,
        args.source_head_sha256, protocol, old, linear_code_root=args.linear_code_root)
    require(binding == identity['head_binding'], 'Head/source binding differs from formal run')
    head = heads.pop(args.model_id)
    del heads
    gc.collect()
    head_load_seconds = time.perf_counter() - tick
    row = next(r for r in identity['registry']['models'] if r['id'] == args.model_id)
    old.live.activate_repository(args.repository)
    tick = time.perf_counter()
    source = old.live.FrozenSource(args.source_config, args.source_weight,
                                  identity['registry']['feature_seed'], device='cuda:0')
    torch.cuda.synchronize()
    source_load_seconds = time.perf_counter() - tick
    require(source.state_hash() == identity['source_state_sha256'] and
            source.backbone_hash() == identity['source_backbone_sha256'], 'Source state changed')
    require(old.train.tensor_state_hash(source.make_head(), ('base_proto', 'classifier')) ==
            binding['frozen_base_sha256'], 'Live source head differs from registered source')
    head = head.to('cuda:0').requires_grad_(False).eval()
    require(old.train.tensor_state_hash(head) == row['head_sha256'], 'Head changed on device transfer')
    adapter = old.adapter.TargetSceneAdapter(args.target_root, protocol, registration, train, scenes,
        seed=identity['registry']['feature_seed'], **recipes)
    code_sha = dict(pred.code_hashes(old), benchmark=old.p.sha256_file(__file__))
    results = []
    warmup_seconds = None

    for index in SCENE_INDICES:
        scene = scenes[index]
        record = records[index]
        marker_path = prediction_dir / record['file']
        require(record['file'] == 'scenes/' + scene + '.complete.json' and
                old.p.sha256_file(marker_path) == record['sha256'], 'Scene marker file changed')
        marker = old.p.read_json(marker_path)
        old.p.self_digest(marker, 'marker_sha256')
        require(marker['identity_sha256'] == manifest['identity_sha256'] and
                marker['scene'] == scene and marker['scene_index'] == index and
                marker['complete'] is True and marker['coverage_complete'] is True and
                marker['query_gt_loaded'] is False, 'Scene commit is not complete and GT-free')
        geometry = old.p.geometry_hashes(args.target_root, scene)
        require(geometry == marker['geometry_sha256'], 'Query geometry changed')
        prediction_record = marker['predictions'][args.model_id]
        relative = pred.relative_prediction(scene, args.model_id)
        require(prediction_record['file'] == relative, 'Prediction record path changed')
        # Read only this model/scene artifact, outside all timing intervals.
        reference = old.p.read_prediction(old.p.safe_child(prediction_dir, relative),
                                         prediction_record, marker['num_raw_points'])
        gc.collect()
        torch.cuda.empty_cache()
        print(json.dumps(dict(stage='single_model_cost_start', model=args.model_id,
            scene=scene, scene_index=len(results) + 1, total=len(SCENE_INDICES))), flush=True)
        tick = time.perf_counter()
        query = adapter.prepare_query(scene, seed=identity['registry']['feature_seed'], formal_eval=False)
        preparation_seconds = time.perf_counter() - tick
        require(query['num_raw_points'] == marker['num_raw_points'], 'Raw point count changed')
        if warmup_seconds is None:
            tick = time.perf_counter()
            with torch.inference_mode():
                warm = source.infer_fragment(query['fragment_list'][0]['model_input'])
                warm_logits = pred.fragment_logits_cpu(head, warm['features'])
                warm_logits.softmax(-1)
                torch.cuda.synchronize()
            warmup_seconds = time.perf_counter() - tick
            del warm, warm_logits
            gc.collect()
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.synchronize()
        tick = time.perf_counter()
        accumulators, stats = pred.infer_query(query, source, {args.model_id: head}, old, scene, shared=None)
        arrays = accumulators[args.model_id].finalize()
        torch.cuda.synchronize()
        inference_seconds = time.perf_counter() - tick
        require(np.array_equal(arrays['pred_internal'], reference),
                'Single-model raw predictions differ from formal shared predictions')
        require(stats['shared_head_seconds'] == 0. and stats['shared_first_query_check'] is None,
                'Single-model measurement unexpectedly shared heads')
        require(old.p.geometry_hashes(args.target_root, scene) == geometry, 'Query geometry changed during timing')
        result = dict(scene=scene, scene_index=index, raw_points=query['num_raw_points'],
            prepared_points=query['num_points'], fragments=len(query['fragment_list']),
            preparation_seconds=preparation_seconds, inference_and_finalize_seconds=inference_seconds,
            warm_pipeline_seconds=preparation_seconds + inference_seconds,
            raw_points_per_warm_pipeline_second=query['num_raw_points'] / (preparation_seconds + inference_seconds),
            statistics=stats, predictions_exact=True, reference_file_sha256=prediction_record['sha256'],
            peak_memory=dict(cuda_allocated_bytes=int(torch.cuda.max_memory_allocated(0)),
                             cuda_reserved_bytes=int(torch.cuda.max_memory_reserved(0)),
                             **old.p.process_peak_memory()))
        results.append(result)
        print(json.dumps(dict(stage='single_model_cost', model=args.model_id, scene=scene,
            completed=len(results), total=len(SCENE_INDICES),
            warm_pipeline_seconds=result['warm_pipeline_seconds'], predictions_exact=True)), flush=True)
        del query, accumulators, arrays, reference

    source.assert_frozen(check_hash=True)
    require(old.train.tensor_state_hash(head) == row['head_sha256'], 'Head changed during cost measurement')
    require(manifest_file_sha == old.p.sha256_file(manifest_path), 'Formal manifest changed during measurement')
    require(code_sha == dict(pred.code_hashes(old), benchmark=old.p.sha256_file(__file__)), 'Benchmark source changed')
    pred.validate_linear_binding(identity, old)
    pred.validate_execution_variant(identity, old)
    gate_after = old.p.validate_live_report(args.live_verification, args, protocol, registration, spec, recipes)
    require(gate_after == gate, 'Live source gate changed during benchmark')
    elapsed = sum(r['warm_pipeline_seconds'] for r in results)
    raw_points = sum(r['raw_points'] for r in results)
    report = dict(schema='cross_domain_single_model_cost_v1', complete=True, query_gt_loaded=False,
        model=row, scene_indices=list(SCENE_INDICES), scenes=selected, records=results,
        formal_prediction_manifest_file_sha256=manifest_file_sha,
        formal_prediction_identity_sha256=manifest['identity_sha256'], code_sha256=code_sha,
        complete_preflight=dict(models=68, scenes=50, predictions=3400, seconds=full_preflight_seconds),
        live_gate_report_sha256=gate['report_sha256'],
        initialization=dict(head_loading_and_other_head_release_seconds=head_load_seconds,
                            source_loading_seconds=source_load_seconds, first_fragment_warmup_seconds=warmup_seconds),
        aggregate=dict(raw_points=raw_points, warm_pipeline_seconds=elapsed,
                       raw_points_per_second=raw_points / elapsed,
                       mean_scene_seconds=elapsed / len(results),
                       peak_cuda_allocated_bytes=max(r['peak_memory']['cuda_allocated_bytes'] for r in results),
                       peak_cuda_reserved_bytes=max(r['peak_memory']['cuda_reserved_bytes'] for r in results)),
        environment=dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
                         cuda=torch.version.cuda, device=torch.cuda.get_device_name(0),
                         visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), cpu_threads=torch.get_num_threads()),
        gpu_before=before_gpu, gpu_after=gpu_snapshot(),
        scope=['single head on GPU per fresh process; source model also computes original source logits',
               'three preselected original val scenes in fixed list order, not the full 50-scene latency',
               'same fragment seed, head chunk4096, CPU float32 probabilities and original point restoration',
               'warm_pipeline includes geometry preparation, model forward, validation and probability aggregation/finalize',
               'excludes source/head loading, first-fragment warmup, reference-file I/O and hash checks outside timing',
               'OS file cache is uncontrolled; GPU whole-card snapshots may include other workloads',
               'process peak RSS includes initialization and is not an isolated inference-only peak',
               'not an accuracy evaluation; no query GT access; each raw prediction exactly matches formal artifact'])
    report['report_sha256'] = old.p.digest_json(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(dict(complete=True, model=args.model_id, scenes=len(results),
        mean_scene_seconds=report['aggregate']['mean_scene_seconds'],
        peak_cuda_allocated_bytes=report['aggregate']['peak_cuda_allocated_bytes'],
        predictions_exact=True, report_sha256=report['report_sha256']), ensure_ascii=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('code-root', 'prediction-code-root', 'linear-code-root', 'predictions',
                 'repository', 'source-config', 'source-weight', 'source-head',
                 'source-head-sha256', 'target-root', 'live-verification', 'out'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--model-id', required=True, choices=MODEL_IDS)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
