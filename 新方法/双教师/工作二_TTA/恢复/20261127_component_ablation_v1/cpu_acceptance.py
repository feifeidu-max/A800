#!/usr/bin/env python3
"""Create a fresh, repeatable CPU-only acceptance receipt for the component batch."""
import argparse
import json
import os
from pathlib import Path
import pickle
import random
import sys

for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import torch
import component_core as core
import component_run as run
import component_evaluate as evaluator


def acceptance(plan_path, digest, out):
    out = Path(out).resolve()
    core.need(out.parent == HERE and not out.exists() and not out.is_symlink(), 'fresh receipt required')
    plan = run.get_plan(plan_path, digest)
    synthetic = core.self_test(run.SOURCE)
    op = core.load(run.SOURCE / 'bundle_v1/scannetpp_raw/operators.py', '_receipt_ops')
    raw = core.load(run.SOURCE / 'bundle_v1/scannetpp_raw/run.py', '_receipt_run')
    sup = core.load(run.SOURCE / 'bundle_v1/scannetpp_raw/support.py', '_receipt_support')
    cm, adapter, _ = run.modules()
    rows = {}
    for key in run.KEYS:
        ctx, cm, adapter, _ = run.base_context(key, run.SEEDS[0], 'select', HERE, full_verify=False)
        support_dir, original_dir = run.original_inputs(plan, key, ctx, cm, adapter)
        folder = HERE / 'selection' / key
        seal_sha = run.sha(folder / 'seal.json')
        seal = run.verify_stage(cm, adapter, ctx, folder, seal_sha, 'select', run.SEEDS[0])
        core.need(seal['extra']['plan_sha256'] == digest and seal['extra']['query_gt_loaded'] is False, 'selection seal mismatch')
        support_seal = cm.read_json(support_dir / 'seal.json')
        bank = raw._read_bank(support_dir, support_seal)
        classes = ctx['entry']['num_classes']
        folds = sup.make_fold_ids(bank, ctx['entry']['shot'])
        effective = folds if folds is not None else bank['room']
        with np.load(original_dir / 'oof.npz', allow_pickle=False) as old:
            core.need(np.array_equal(old['fold_ids'], effective), 'original OOF folds differ')
        audit = run.read(folder / 'audit.json')
        selection_w = op.training_weights(bank['label'], bank['room'], classes)
        sel_sha = core.array_sha(selection_w)
        core.need(audit['selection_weights_sha256'] == sel_sha and audit['fold_ids_sha256'] == core.array_sha(effective), 'selection/fold identity')
        variants = {}
        for mode in run.FIT_VARIANTS:
            item = run.read(folder / mode / 'selection.json')
            core.need(item['selection_weights_sha256'] == sel_sha and item['fold_ids_sha256'] == audit['fold_ids_sha256'], 'variant selection/fold changed')
            result = {'alpha': item['alpha'], 'gamma_rel': item['lambda_rel'], 'temperature': item['temperature'],
                      'selection_weights_match_full': True, 'folds_match_original': True}
            if mode in ('point_uniform', 'class_only'):
                w = core.fit_weights(op, bank['label'], bank['room'], classes, mode)
                core.need(abs(float(w.sum(dtype=np.float64)) - 1.0) <= 1e-12
                          and core.array_sha(w) == item['fit_weights_sha256'], 'fit weights mismatch')
                result['fit_weight_sum'] = float(w.sum(dtype=np.float64))
                if mode == 'point_uniform':
                    core.need(np.all(w == 1 / len(w)), 'uniform fit weights differ')
                else:
                    class_mass = np.asarray([w[bank['label'] == c].sum(dtype=np.float64) for c in range(classes)])
                    error = float(np.max(np.abs(class_mass - 1 / classes)))
                    core.need(error <= 1e-12, 'class mass mismatch')
                    result['max_class_mass_abs_error'] = error
            elif mode == 'no_temperature':
                core.need(item['temperature'] == 1.0 and all(v['temperature'] == 1.0 for v in item['grid']), 'T1 mismatch')
            else:
                core.need(item['alpha'] == 1.0 and all(v['alpha'] == 1.0 for v in item['grid'])
                          and item['source_fallback_allowed'] is False, 'pure alpha/fallback mismatch')
            variants[mode] = result
        rows[key] = {'selection_seal_sha256': seal_sha, 'support_seal_sha256': plan['entries'][key]['support_seal_sha256'],
                     'bank_sha256': plan['entries'][key]['bank_sha256'], 'source_model_state_sha256': plan['entries'][key]['source_model_state_sha256'],
                     'fold_ids_sha256': audit['fold_ids_sha256'], 'variants': variants}
    key = 'scpp_k1_r1'
    ctx, cm, adapter, _ = run.base_context(key, run.SEEDS[0], 'select', HERE, full_verify=False)
    support_dir, original_dir = run.original_inputs(plan, key, ctx, cm, adapter)
    bank = raw._read_bank(support_dir, cm.read_json(support_dir / 'seal.json'))
    folds = sup.make_fold_ids(bank, 1)
    result, B, fit = core.fit_support(op, bank, ctx['entry']['num_classes'], folds, 'full')
    old_sel = run.read(original_dir / 'selection.json')
    with np.load(original_dir / 'models.npz', allow_pickle=False) as z:
        B_error = float(np.max(np.abs(B - z['B'])))
    with np.load(original_dir / 'oof.npz', allow_pickle=False) as z:
        errors = {str(g): float(np.max(np.abs(fit['scores_by_lambda'][g] - z[n])))
                  for g, n in ((0.01, 'score_001'), (0.1, 'score_01'), (1.0, 'score_1'))}
    temperature_error = abs(float(result['temperature']) - float(old_sel['temperature']))
    core.need(max(errors.values()) <= 1e-10 and B_error <= 1e-10 and temperature_error <= 1e-10
              and result['alpha'] == old_sel['alpha'] and result['lambda_rel'] == old_sel['lambda_rel']
              and result['fold_groups'] == old_sel['fold_groups'], 'real FULL parity mismatch')
    real_full = {'key': key, 'scores_max_abs': errors, 'model_B_max_abs': B_error,
                 'temperature_abs': temperature_error, 'gamma_exact': True, 'alpha_exact': True, 'folds_exact': True}
    # Exercise real selection/model loading and the unmodified prediction routine on synthetic query arrays.
    g = np.random.default_rng(19)
    feat = g.normal(size=(32, 256)).astype(np.float32)
    p = g.random((32, 30)); p = (p / p.sum(axis=1, keepdims=True)).astype(np.float32)
    extracted = {'point_id': np.arange(32), 'feat': feat, 'prob': p,
                 'checks': {'same_forward': True, 'point_id_is_raw_row': True, 'query_gt_loaded': False, 'raw_points': 32}}
    before = (pickle.dumps(random.getstate()), pickle.dumps(np.random.get_state()), torch.get_rng_state().clone())
    paths = [original_dir] + [HERE / 'selection' / key / mode for mode in run.FIT_VARIANTS]
    preds = []
    for folder in paths:
        selected = run.read(folder / 'selection.json')
        with np.load(folder / 'models.npz', allow_pickle=False) as z:
            model = z['B'].copy()
        _, pred, _, checks = raw._predict(extracted, 30, selected, model, op, 'cpu')
        core.need(checks['invalid_feature_count'] == 0 and checks['query_gt_loaded'] is False, 'synthetic query audit')
        preds.append(pred)
    core.need(before[0] == pickle.dumps(random.getstate()) and before[1] == pickle.dumps(np.random.get_state())
              and torch.equal(before[2], torch.get_rng_state())
              and all(np.array_equal(pred[0], preds[0][0]) for pred in preds)
              and not torch.cuda.is_initialized(), 'query scoring consumed RNG or initialized CUDA')
    rng_check = {'python_numpy_torch_cpu_rng_unchanged': True, 'real_selections_loaded': len(paths),
                 'source_branches_identical': True, 'cuda_initialized': False}
    # Running evaluation with absent query seals must stop before the GT reader.
    original_read_bytes = Path.read_bytes
    touched = []
    def guarded(path):
        if path.name in ('segment.npy', 'segment200.npy'):
            touched.append(str(path))
            raise AssertionError('query GT read before global seal barrier')
        return original_read_bytes(path)
    Path.read_bytes = guarded
    try:
        try:
            evaluator.evaluate(plan_path, digest)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError('incomplete query set was accepted')
    finally:
        Path.read_bytes = original_read_bytes
    core.need(not touched and not (HERE / 'evaluation/all20').exists(), 'evaluation barrier failed')
    receipt = {'schema_version': 1, 'status': 'pass', 'stage': 'cpu_acceptance',
               'plan_sha256': digest, 'receipt_code_sha256': run.sha(__file__), 'source_manifest_sha256': plan['source_manifest_sha256'],
               'environment': {'python': sys.version, 'numpy': np.__version__, 'torch': str(torch.__version__),
                               'cpu_threads': torch.get_num_threads(), 'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
                               'cuda_initialized': torch.cuda.is_initialized()},
               'synthetic': synthetic, 'real_full_refit': real_full, 'rng_and_query_interface': rng_check,
               'evaluation_barrier': {'all_queries_absent': True, 'ground_truth_files_opened': len(touched), 'evaluation_output_created': False},
               'selection_count': len(rows), 'selections': rows}
    core.need(receipt['environment']['cpu_threads'] == 4 and receipt['environment']['cuda_initialized'] is False, 'CPU isolation mismatch')
    run.write(out, receipt)
    print(json.dumps({'stage': 'cpu_acceptance', 'status': 'pass', 'path': str(out), 'sha256': run.sha(out),
                      'selection_count': len(rows), 'real_full_refit': real_full}, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    acceptance(a.plan, a.plan_sha256, a.out)


if __name__ == '__main__':
    main()
