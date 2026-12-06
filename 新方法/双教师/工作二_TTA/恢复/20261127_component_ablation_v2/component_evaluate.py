#!/usr/bin/env python3
"""Evaluate sealed v2 component views against hash-bound native HOP3D evidence."""
import argparse
import hashlib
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


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def bound_bytes(path, expected):
    path = Path(path)
    core.need(path.is_file() and not path.is_symlink(), 'missing or linked sealed input: ' + str(path))
    data = path.read_bytes()
    core.need(digest_bytes(data) == expected, 'sealed input changed: ' + str(path))
    return data


def native_evidence(plan, key, ctx, cm, adapter):
    row = plan['entries'][key]
    folder = run.native_evaluation_dir(key)
    seal = run.verify_stage(cm, adapter, ctx, folder, row['native_evaluation_seal_sha256'], 'evaluate', run.SEEDS[0])
    expected_queries = [row['query_seal_sha256'][str(seed)] for seed in run.SEEDS]
    core.need(seal['files'] == row['native_evaluation_files_sha256']
              and seal['extra']['prediction_seals'] == expected_queries
              and seal['extra']['inference_seeds'] == list(run.SEEDS)
              and seal['extra']['metric_recomputation_match'] is True, 'native evaluation seal differs')
    inputs = json.loads(bound_bytes(folder / 'input_identity.json', seal['files']['input_identity.json']))
    core.need(inputs['prediction_seals'] == expected_queries and inputs['identity'] == adapter.input_identity(ctx)
              and inputs['query_scenes'] == ctx['entry']['query_scenes']
              and inputs['query_geometry'] == ctx['entry']['query_geometry'], 'native evaluation input identity differs')
    return folder, seal


def batch_evidence(plan_path, plan_sha, batch_path, batch_sha, done_path, done_sha):
    batch_path = Path(batch_path).resolve()
    core.need(batch_path.parent == HERE, 'batch plan must be inside v2 root')
    batch = json.loads(bound_bytes(batch_path, batch_sha))
    pairs = [(key, seed) for seed in run.SEEDS for key in run.KEYS]
    core.need(batch['kind'] == 'component_query_batch' and batch['parent_plan'] == str(Path(plan_path).resolve())
              and batch['parent_plan_sha256'] == plan_sha and batch['batch_script_sha256'] == run.sha(HERE / 'component_batch.py')
              and batch['gpu'] == 7 and batch['maximum_preexisting_mib'] == 1024 and batch['minimum_free_mib'] == 24000
              and batch['snapshot_count'] == 2 and batch['snapshot_interval_seconds'] == 3
              and batch['automatic_evaluation'] is False and batch['query_gt_read'] is False
              and [(i['key'], i['seed']) for i in batch['items']] == pairs, 'batch plan identity mismatch')
    done_path = Path(done_path).resolve()
    core.need(done_path.name == 'done.json' and done_path.parent.parent == (HERE / 'jobs').resolve(),
              'batch done receipt must belong to v2 jobs')
    done = json.loads(bound_bytes(done_path, done_sha))
    core.need(done['status'] == 'complete' and done['plan_sha256'] == batch_sha
              and done['total'] == done['completed'] == 40 and done['automatic_evaluation'] is False
              and len(done['results']) == 40, 'batch completion receipt mismatch')
    group_digests, selection_digests = {}, {}
    for item, result in zip(batch['items'], done['results']):
        key, seed = item['key'], item['seed']
        core.need((result['key'], result['seed']) == (key, seed) and result['returncode'] == 0
                  and isinstance(result.get('query_seal_sha256'), str)
                  and len(result['query_seal_sha256']) == 64, 'query batch receipt mismatch')
        if key in selection_digests:
            core.need(selection_digests[key] == item['selection_sha256'], 'selection differs across seeds')
        selection_digests[key] = item['selection_sha256']
        group_digests[(key, seed)] = result['query_seal_sha256']
    return batch, done, group_digests, selection_digests


def preparse_predictions(ctxs, seals, evaluator):
    """Validate all NPZ arrays/point axes before opening any query GT file."""
    count = 0
    for key, ctx in ctxs.items():
        classes = ctx['entry']['num_classes']
        for scene in ctx['entry']['query_scenes']:
            ids_reference, source_per_seed = None, {}
            for seed in run.SEEDS:
                for variant in core.VARIANTS:
                    folder, seal = seals[(key, seed, variant)]
                    rel = 'predictions/' + scene + '.npz'
                    data = bound_bytes(folder / rel, seal['files'][rel])
                    pred, ids = evaluator._prediction_arrays(io.BytesIO(data), classes)
                    if ids_reference is None:
                        ids_reference = ids
                    else:
                        core.need(np.array_equal(ids, ids_reference), 'point axis differs across variants or RNG seeds')
                    if seed not in source_per_seed:
                        source_per_seed[seed] = pred[0].copy()
                    else:
                        core.need(np.array_equal(pred[0], source_per_seed[seed]), 'source branch differs across variants')
                    count += 1
    return count


def verify_all(plan, plan_sha, batch_path, batch_sha, done_path, done_sha, evaluator):
    """Hash every seal/member, then parse every prediction before any GT access."""
    batch, done, group_digests, selection_digests = batch_evidence(
        HERE / 'plan.json', plan_sha, batch_path, batch_sha, done_path, done_sha)
    ctxs, seals, selections, native = {}, {}, {}, {}
    query_groups = {}
    for key in run.KEYS:
        ctx, cm, adapter, _ = run.base_context(key, run.SEEDS[0], 'evaluate', HERE, full_verify=False)
        core.need(ctx['manifest_sha256'] == plan['source_manifest_sha256'], 'source manifest changed')
        ctxs[key] = ctx
        _, old_select = run.original_inputs(plan, key, ctx, cm, adapter)
        old_select_seal = cm.verify_seal(old_select, plan['entries'][key]['selection_seal_sha256'])
        folder = HERE / 'selection' / key
        selection = run.verify_stage(cm, adapter, ctx, folder, selection_digests[key], 'select', run.SEEDS[0])
        core.need(selection['extra']['plan_sha256'] == plan_sha and selection['extra']['query_gt_loaded'] is False
                  and selection['extra']['model_state_sha256'] == plan['entries'][key]['source_model_state_sha256'], 'selection seal differs')
        files = selection['files']
        core.need(all(mode + '/' + name in files for mode in run.FIT_VARIANTS for name in ('selection.json', 'models.npz')),
                  'selection/model file missing from seal')
        selections[key] = {'selection_seal_sha256': selection_digests[key], 'files_sha256': files,
                           'source_model_state_sha256': plan['entries'][key]['source_model_state_sha256'],
                           'full_original_selection_seal_sha256': plan['entries'][key]['selection_seal_sha256'],
                           'full_selection_json_sha256': old_select_seal['files']['selection.json'],
                           'full_model_npz_sha256': old_select_seal['files']['models.npz']}
        native[key] = native_evidence(plan, key, ctx, cm, adapter)
        for seed in run.SEEDS:
            group = HERE / 'query' / (key + '_s%d' % seed)
            group_sha = group_digests[(key, seed)]
            root_seal = json.loads(bound_bytes(group / 'seal.json', group_sha))
            core.need(root_seal.get('schema_version') == 1 and root_seal.get('status') == 'complete'
                      and root_seal.get('stage') == 'component_query' and root_seal.get('key') == key
                      and root_seal.get('seed') == seed and root_seal.get('plan_sha256') == plan_sha
                      and root_seal.get('query_gt_loaded') is False
                      and root_seal.get('source_and_full_pointwise_verified') is True
                      and set(root_seal['variant_seals']) == set(core.VARIANTS), 'incomplete query group')
            cm.bind(group / 'audit.json', root_seal['audit_sha256'])
            cm.bind(group / 'bootstrap.json', root_seal['bootstrap_sha256'])
            audit = cm.read_json(group / 'audit.json')
            core.need(audit['query_gt_loaded'] is False
                      and audit['selection_seal_sha256'] == selection_digests[key]
                      and audit['source_query_seal_sha256'] == plan['entries'][key]['query_seal_sha256'][str(seed)]
                      and audit['model_state_sha256'] == plan['entries'][key]['source_model_state_sha256']
                      and [r['scene'] for r in audit['scenes']] == ctx['entry']['query_scenes']
                      and all(r['query_gt_loaded'] is False and r['one_frozen_forward'] is True
                              and r['full_source_pointwise_match'] is True and r['full_raw_pointwise_match'] is True
                              and r['invalid_nonfinite'] == 0 and r['invalid_zero'] == 0 for r in audit['scenes']), 'query audit mismatch')
            query_groups[key + '_s%d' % seed] = {'group_seal_sha256': group_sha,
                                                 'variant_seal_sha256': dict(root_seal['variant_seals'])}
            for variant in core.VARIANTS:
                view = group / variant
                seal = run.verify_stage(cm, adapter, ctx, view, root_seal['variant_seals'][variant], 'query', seed)
                core.need(seal['extra']['plan_sha256'] == plan_sha and seal['extra']['variant'] == variant
                          and seal['extra']['query_gt_loaded'] is False
                          and seal['extra']['selection_seal_sha256'] == selection_digests[key]
                          and seal['extra']['query_group_audit_sha256'] == root_seal['audit_sha256']
                          and seal['extra']['model_state_sha256'] == plan['entries'][key]['source_model_state_sha256'], 'variant seal identity')
                core.need(set(seal['files']) == {'predictions/' + s + '.npz' for s in ctx['entry']['query_scenes']}, 'variant scene inventory')
                seals[(key, seed, variant)] = (view, seal)
    core.need(len(seals) == 20 * 2 * len(core.VARIANTS) and len(query_groups) == 40, 'global seal barrier incomplete')
    count = preparse_predictions(ctxs, seals, evaluator)
    expected_count = sum(len(ctx['entry']['query_scenes']) for ctx in ctxs.values()) * len(run.SEEDS) * len(core.VARIANTS)
    core.need(count == expected_count, 'global prediction parse incomplete')
    return ctxs, seals, selections, native, query_groups, count


def check_native_confusion(matrices, native_cm, classes):
    core.need(native_cm.dtype == np.int64 and native_cm.shape == (2, 3, classes, classes), 'native confusion schema')
    full_i, source_i = core.VARIANTS.index('full'), core.VARIANTS.index('source')
    core.need(np.array_equal(matrices[source_i, :, 0], native_cm[:, 0])
              and np.array_equal(matrices[full_i, :, 0], native_cm[:, 0])
              and np.array_equal(matrices[full_i, :, 2], native_cm[:, 2]),
              'source/FULL confusion differs from native per RNG')


def evaluate(plan_path, digest, batch_path, batch_sha, done_path, done_sha):
    core.need(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU evaluation requires hidden CUDA')
    plan = run.get_plan(plan_path, digest)
    core.need(Path(plan_path).resolve() == HERE / 'plan.json', 'fixed v2 plan path required for batch binding')
    out = HERE / 'evaluation' / 'all20'
    core.need(not out.exists() and not out.is_symlink(), 'fresh evaluation directory required')
    evaluator = core.load(run.SOURCE / 'bundle_v1/scannetpp_raw/evaluate.py', '_component_evaluator')
    ctxs, seals, selections, native, query_groups, parsed_count = verify_all(
        plan, digest, batch_path, batch_sha, done_path, done_sha, evaluator)
    # No dataset query target is opened above this line.
    out.parent.mkdir(exist_ok=True)
    out.mkdir(exist_ok=False)
    all_results, all_files, native_checks = {}, [], {}
    for key in run.KEYS:
        ctx = ctxs[key]
        dataset, classes = ctx['entry']['dataset'], ctx['entry']['num_classes']
        native_dir, native_seal = native[key]
        old_gt = json.loads(bound_bytes(native_dir / 'gt_identity.json', native_seal['files']['gt_identity.json']))
        core.need(set(old_gt) == set(ctx['entry']['query_scenes']), 'native GT identity scene inventory differs')
        cm_bytes = bound_bytes(native_dir / 'confusion.npz', native_seal['files']['confusion.npz'])
        with np.load(io.BytesIO(cm_bytes), allow_pickle=False) as z:
            core.need(set(z.files) == {'confusion', 'seeds', 'branches'}
                      and np.array_equal(z['seeds'], run.SEEDS)
                      and np.array_equal(z['branches'], evaluator.BRANCHES), 'native confusion axis differs')
            native_cm = z['confusion'].copy()
        matrices = np.zeros((len(core.VARIANTS), 2, 3, classes, classes), dtype=np.int64)
        gt = {}
        for scene in ctx['entry']['query_scenes']:
            raw_name = 'segment200.npy' if dataset == 'sc200' else 'segment.npy'
            target_path = Path(ctx['entry']['data_root']) / 'val' / scene / raw_name
            expected_gt = old_gt[scene]
            core.need(str(target_path.resolve()) == expected_gt['path'], 'query GT path changed from native identity')
            raw_bytes = target_path.read_bytes()
            core.need(digest_bytes(raw_bytes) == expected_gt['sha256'], 'query GT bytes changed from native identity')
            target = evaluator._map_target(dataset, np.load(io.BytesIO(raw_bytes), allow_pickle=False))
            gt[scene] = {'path': str(target_path.resolve()), 'sha256': digest_bytes(raw_bytes),
                         'raw_points': len(target), 'evaluated_points': int(np.count_nonzero(target >= 0))}
            core.need(gt[scene] == expected_gt, 'query GT shape or mapping differs from native identity')
            first_ids, source_per_seed = None, {}
            for vi, variant in enumerate(core.VARIANTS):
                for si, seed in enumerate(run.SEEDS):
                    folder, seal = seals[(key, seed, variant)]
                    rel = 'predictions/' + scene + '.npz'
                    payload = bound_bytes(folder / rel, seal['files'][rel])
                    pred, ids = evaluator._prediction_arrays(io.BytesIO(payload), classes)
                    if first_ids is None:
                        first_ids = ids
                    else:
                        core.need(np.array_equal(ids, first_ids), 'point ID changed after prevalidation')
                    core.need(target.shape == ids.shape, 'target point identity differs')
                    if seed not in source_per_seed:
                        source_per_seed[seed] = pred[0].copy()
                    else:
                        core.need(np.array_equal(pred[0], source_per_seed[seed]), 'source branch changed')
                    for branch in range(3):
                        matrices[vi, si, branch] += evaluator.confusion(target, pred[branch], classes)
        core.need(np.all(matrices[:, :, 0].sum(axis=(-2, -1)) > 0), 'no evaluable labels')
        check_native_confusion(matrices, native_cm, classes)
        native_checks[key] = {'native_evaluation_seal_sha256': plan['entries'][key]['native_evaluation_seal_sha256'],
                              'native_files_sha256': native_seal['files'],
                              'native_prediction_seals': native_seal['extra']['prediction_seals'],
                              'gt_identity_exact': True, 'source_and_full_confusion_per_seed_exact': True}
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
    provenance = {'kind': 'component_evaluation_v2_provenance', 'plan_sha256': digest,
                  'batch_plan_sha256': batch_sha, 'batch_done_sha256': done_sha,
                  'source_manifest_sha256': plan['source_manifest_sha256'],
                  'source_code_sha256': plan['source_code_sha256'], 'source_tools_sha256': plan['source_tools_sha256'],
                  'component_code_sha256': plan['code_sha256'], 'selections': selections,
                  'query_groups': query_groups, 'native_evaluation_checks': native_checks,
                  'all_prediction_arrays_preparsed_before_any_gt': True, 'preparsed_prediction_files': parsed_count,
                  'all_native_gt_identities_and_source_full_confusions_match': True}
    run.write(out / 'provenance.json', provenance)
    all_files.append('provenance.json')
    run.write(out / 'seal.json', {'schema_version': 2, 'status': 'complete', 'stage': 'component_evaluate_v2',
              'plan_sha256': digest, 'inputs': provenance, 'files': {name: run.sha(out / name) for name in all_files}})
    print(json.dumps({'stage': 'evaluation', 'status': 'complete', 'path': str(out), 'seal_sha256': run.sha(out / 'seal.json')}), flush=True)


def main():
    p = argparse.ArgumentParser()
    for flag in ('plan', 'plan-sha256', 'batch-plan', 'batch-plan-sha256', 'batch-done', 'batch-done-sha256'):
        p.add_argument('--' + flag, required=True)
    a = p.parse_args()
    evaluate(a.plan, a.plan_sha256, a.batch_plan, a.batch_plan_sha256, a.batch_done, a.batch_done_sha256)


if __name__ == '__main__':
    main()
