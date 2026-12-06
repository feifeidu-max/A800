#!/usr/bin/env python3
"""Evaluate all registered sealed component views on CPU, then summarize."""
import argparse
import io
import json
import os
from pathlib import Path
import sys

for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import component_core as core
import component_run as run


def verify_all(plan, plan_sha):
    """Complete global barrier: validate every seed/view/member before opening any GT."""
    ctxs, seals = {}, {}
    for key in run.KEYS:
        ctx, cm, adapter, _ = run.base_context(key, run.SEEDS[0], 'evaluate', HERE, full_verify=False)
        core.need(ctx['manifest_sha256'] == plan['source_manifest_sha256'], 'source manifest changed')
        ctxs[key] = ctx
        for seed in run.SEEDS:
            group = HERE / 'query' / (key + '_s%d' % seed)
            root_seal = cm.read_json(group / 'seal.json')
            core.need(root_seal.get('schema_version') == 1 and root_seal.get('status') == 'complete'
                      and root_seal.get('stage') == 'component_query' and root_seal.get('key') == key
                      and root_seal.get('seed') == seed and root_seal.get('plan_sha256') == plan_sha
                      and root_seal.get('query_gt_loaded') is False
                      and root_seal.get('source_and_full_pointwise_verified') is True
                      and set(root_seal['variant_seals']) == set(core.VARIANTS), 'incomplete query group')
            cm.bind(group / 'audit.json', root_seal['audit_sha256'])
            cm.bind(group / 'bootstrap.json', root_seal['bootstrap_sha256'])
            audit = cm.read_json(group / 'audit.json')
            core.need(audit['query_gt_loaded'] is False and audit['model_state_sha256'] == plan['entries'][key]['source_model_state_sha256']
                      and [r['scene'] for r in audit['scenes']] == ctx['entry']['query_scenes']
                      and all(r['query_gt_loaded'] is False and r['one_frozen_forward'] is True
                              and r['full_source_pointwise_match'] is True and r['full_raw_pointwise_match'] is True
                              and r['invalid_nonfinite'] == 0 and r['invalid_zero'] == 0 for r in audit['scenes']), 'query audit mismatch')
            for variant in core.VARIANTS:
                folder = group / variant
                seal = run.verify_stage(cm, adapter, ctx, folder, root_seal['variant_seals'][variant], 'query', seed)
                core.need(seal['extra']['plan_sha256'] == plan_sha and seal['extra']['variant'] == variant
                          and seal['extra']['query_gt_loaded'] is False
                          and seal['extra']['query_group_audit_sha256'] == root_seal['audit_sha256']
                          and seal['extra']['model_state_sha256'] == plan['entries'][key]['source_model_state_sha256'], 'variant seal identity')
                core.need(set(seal['files']) == {'predictions/' + s + '.npz' for s in ctx['entry']['query_scenes']}, 'variant scene inventory')
                seals[(key, seed, variant)] = (folder, seal)
    core.need(len(seals) == 20 * 2 * len(core.VARIANTS), 'global barrier incomplete')
    return ctxs, seals


def evaluate(plan_path, digest):
    core.need(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU evaluation requires hidden CUDA')
    plan = run.get_plan(plan_path, digest)
    out = HERE / 'evaluation' / 'all20'
    core.need(not out.exists() and not out.is_symlink(), 'fresh evaluation directory required')
    ctxs, seals = verify_all(plan, digest)
    # No query target is opened above this line, including during partial batches.
    evaluator = core.load(run.SOURCE / 'bundle_v1/scannetpp_raw/evaluate.py', '_component_evaluator')
    out.parent.mkdir(exist_ok=True)
    out.mkdir(exist_ok=False)
    all_results, all_files = {}, []
    for key in run.KEYS:
        ctx = ctxs[key]
        dataset, classes = ctx['entry']['dataset'], ctx['entry']['num_classes']
        matrices = np.zeros((len(core.VARIANTS), 2, 3, classes, classes), dtype=np.int64)
        gt = {}
        for scene in ctx['entry']['query_scenes']:
            raw_name = 'segment200.npy' if dataset == 'sc200' else 'segment.npy'
            target_path = Path(ctx['entry']['data_root']) / 'val' / scene / raw_name
            raw_bytes = target_path.read_bytes()
            target = evaluator._map_target(dataset, np.load(io.BytesIO(raw_bytes), allow_pickle=False))
            gt[scene] = {'path': str(target_path.resolve()), 'sha256': evaluator._sha256_bytes(raw_bytes),
                         'raw_points': len(target), 'evaluated_points': int(np.count_nonzero(target >= 0))}
            first_ids = None
            source_per_seed = {}
            for vi, variant in enumerate(core.VARIANTS):
                for si, seed in enumerate(run.SEEDS):
                    folder, seal = seals[(key, seed, variant)]
                    rel = 'predictions/' + scene + '.npz'
                    payload = (folder / rel).read_bytes()
                    core.need(evaluator._sha256_bytes(payload) == seal['files'][rel], 'prediction changed after global verification')
                    pred, ids = evaluator._prediction_arrays(io.BytesIO(payload), classes)
                    if first_ids is None:
                        first_ids = ids
                    else:
                        core.need(np.array_equal(ids, first_ids), 'raw point identity differs across variants or seeds')
                    core.need(target.shape == ids.shape, 'target point identity differs')
                    if seed not in source_per_seed:
                        source_per_seed[seed] = pred[0].copy()
                    else:
                        core.need(np.array_equal(pred[0], source_per_seed[seed]), 'source branch differs across variants')
                    for branch in range(3):
                        matrices[vi, si, branch] += evaluator.confusion(target, pred[branch], classes)
        core.need(np.all(matrices[:, :, 0].sum(axis=(-2, -1)) > 0), 'no evaluable labels')
        results = {variant: evaluator.metric_results(matrices[i]) for i, variant in enumerate(core.VARIANTS)}
        folder = out / key
        folder.mkdir(exist_ok=False)
        with (folder / 'confusion.npz').open('xb') as f:
            np.savez_compressed(f, confusion=matrices, seeds=np.asarray(run.SEEDS, dtype=np.int64),
                                variants=np.asarray(core.VARIANTS), branches=np.asarray(evaluator.BRANCHES))
        with np.load(folder / 'confusion.npz', allow_pickle=False) as z:
            core.need(np.array_equal(z['confusion'], matrices), 'saved confusion mismatch')
        run.write(folder / 'metrics.json', {'key': key, 'dataset': dataset, 'variants': results,
                  'seeds': list(run.SEEDS), 'metric_definition': 'original pooled confusion per RNG; equal RNG mean'})
        run.write(folder / 'gt_identity.json', gt)
        all_results[key] = results
        all_files.extend([key + '/confusion.npz', key + '/metrics.json', key + '/gt_identity.json'])
        print(json.dumps({'stage': 'evaluation', 'key': key, 'status': 'complete'}), flush=True)
    summary = {}
    metric_names = ('base_iou', 'novel_iou', 'hm', 'miou', 'accuracy')
    for dataset in ('sc200', 'scpp'):
        for shot in (1, 5):
            setting = '%s_k%d' % (dataset, shot)
            members = [setting + '_r%d' % r for r in range(1, 6)]
            summary[setting] = {}
            for variant in core.VARIANTS:
                branch = 'source' if variant == 'source' else 'raw'
                rows = [all_results[k][variant]['equal_seed_mean'][branch] for k in members]
                summary[setting][variant] = {'equal_registration_mean': {m: float(np.mean([r[m] for r in rows])) for m in metric_names},
                                             'per_registration': [{m: r[m] for m in metric_names} for r in rows]}
    run.write(out / 'summary.json', {'settings': summary, 'registration_seeds': [1, 2, 3, 4, 5],
              'query_rng_seeds': list(run.SEEDS), 'query_rng_policy': 'equal mean; no best-seed selection',
              'selection_weights': 'original class/physical scene/point for every variant'})
    all_files.append('summary.json')
    run.write(out / 'seal.json', {'schema_version': 1, 'status': 'complete', 'stage': 'component_evaluate',
              'plan_sha256': digest, 'both_seeds_all_variants_all_20_verified_before_any_query_gt': True,
              'files': {name: run.sha(out / name) for name in all_files}})
    print(json.dumps({'stage': 'evaluation', 'status': 'complete', 'path': str(out), 'seal_sha256': run.sha(out / 'seal.json')}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', required=True)
    p.add_argument('--plan-sha256', required=True)
    a = p.parse_args()
    evaluate(a.plan, a.plan_sha256)


if __name__ == '__main__':
    main()
