#!/usr/bin/env python3
"""Summarize existing sealed support OOF selection objectives; never open query labels."""
import json
import math
import os
from pathlib import Path
import statistics
import sys

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
V1 = Path('/chencen005/users/duqifei/work2_readout_component_ablation_20261127_v1')
PLAN_SHA = '4eacc170ca645cecebd406fd8ff4853ced3d68be89c52a772e5c0befdb23e992'
BATCH_SHA = 'ea3a64ed81276bb32a2ead89783014852c5f60ae600245105a476d18dd978a14'
sys.path.insert(0, str(V1))
import component_run as run

ROWS = ('source', 'uniform_fit', 'class_fit', 'no_temperature', 'no_source_fusion', 'full')
MAP = {'uniform_fit': 'point_uniform', 'class_fit': 'class_only',
       'no_temperature': 'no_temperature', 'no_source_fusion': 'no_source_fusion'}


def selected(row):
    value = float(row['selected_nll'])
    baseline = float(row['baseline_nll'])
    run.core.need(math.isfinite(value) and math.isfinite(baseline), 'nonfinite selection NLL')
    return {'baseline_nll': baseline, 'selected_nll': value,
            'alpha': row['alpha'], 'temperature': row['temperature'], 'gamma_rel': row['lambda_rel']}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    run.core.need(not out.exists() and not out.is_symlink(), 'fresh output required')
    plan = run.get_plan(V1 / 'plan.json', PLAN_SHA)
    run.core.need(run.sha(V1 / 'query_batch_plan.json') == BATCH_SHA, 'batch plan hash mismatch')
    batch = run.read(V1 / 'query_batch_plan.json')
    run.core.need(batch['parent_plan_sha256'] == PLAN_SHA and batch['query_gt_read'] is False, 'batch plan identity')
    selection_shas = {}
    for item in batch['items']:
        key = item['key']
        if key in selection_shas:
            run.core.need(selection_shas[key] == item['selection_sha256'], 'selection differs by RNG')
        selection_shas[key] = item['selection_sha256']
    run.core.need(set(selection_shas) == set(run.KEYS), 'missing registered selections')
    per_registration = {}
    for key in run.KEYS:
        ctx, cm, adapter, _ = run.base_context(key, run.SEEDS[0], 'select', out.parent, full_verify=False)
        _, original = run.original_inputs(plan, key, ctx, cm, adapter)
        original_sel = run.read(original / 'selection.json')
        full = selected(original_sel)
        source = {'baseline_nll': full['baseline_nll'], 'selected_nll': full['baseline_nll'],
                  'alpha': 0.0, 'temperature': None, 'gamma_rel': None}
        new = V1 / 'selection' / key
        seal = run.verify_stage(cm, adapter, ctx, new, selection_shas[key], 'select', run.SEEDS[0])
        run.core.need(seal['extra']['plan_sha256'] == PLAN_SHA and seal['extra']['query_gt_loaded'] is False,
                      'selection seal mismatch')
        audit = run.read(new / 'audit.json')
        run.core.need(audit['query_gt_loaded'] is False, 'query label audit mismatch')
        variants = {'source': source, 'full': full}
        for row_name, mode in MAP.items():
            value = run.read(new / mode / 'selection.json')
            result = selected(value)
            run.core.need(abs(result['baseline_nll'] - source['baseline_nll']) <= 1e-12
                          and value['selection_weights_sha256'] == audit['selection_weights_sha256']
                          and value['fold_ids_sha256'] == audit['fold_ids_sha256']
                          and value['fold_groups'] == original_sel['fold_groups']
                          and value['fold_strategy'] == original_sel['fold_strategy'], 'OOF objective or fold mismatch')
            if mode == 'no_temperature':
                run.core.need(result['temperature'] == 1.0, 'no-temperature constraint')
            if mode == 'no_source_fusion':
                run.core.need(result['alpha'] == 1.0 and value['source_fallback_allowed'] is False,
                              'pure readout constraint')
            variants[row_name] = result
        per_registration[key] = {'support_seed': run.SEEDS[0], 'fold_strategy': original_sel['fold_strategy'],
                                 'selection_weights_sha256': audit['selection_weights_sha256'],
                                 'original_selection_seal_sha256': plan['entries'][key]['selection_seal_sha256'],
                                 'new_selection_seal_sha256': selection_shas[key], 'rows': variants}
    summary = {}
    for setting in ('sc200_k1', 'sc200_k5', 'scpp_k1', 'scpp_k5'):
        members = [setting + '_r%d' % i for i in range(1, 6)]
        summary[setting] = {}
        for name in ROWS:
            entries = [per_registration[key]['rows'][name] for key in members]
            nll = [entry['selected_nll'] for entry in entries]
            temps = [entry['temperature'] for entry in entries if entry['temperature'] is not None]
            gammas = [entry['gamma_rel'] for entry in entries]
            summary[setting][name] = {'selected_nll_mean': statistics.fmean(nll),
                                      'selected_nll_sample_sd': statistics.stdev(nll),
                                      'selected_nll_by_registration': nll,
                                      'alpha_mean': statistics.fmean(entry['alpha'] for entry in entries),
                                      'alpha_by_registration': [entry['alpha'] for entry in entries],
                                      'temperature_mean_when_defined': statistics.fmean(temps) if temps else None,
                                      'temperature_by_registration': [entry['temperature'] for entry in entries],
                                      'gamma_rel_by_registration': gammas}
    result = {'schema_version': 1, 'kind': 'support_oof_selection_objective_summary',
              'status': 'complete', 'source_model': 'HOP3D_same_protocol_reproduction',
              'source_plan_sha256': PLAN_SHA, 'source_batch_plan_sha256': BATCH_SHA,
              'summary_script_sha256': run.sha(__file__), 'settings': list(summary), 'rows': list(ROWS),
              'metric': 'support-only weighted out-of-fold NLL at support-selected hyperparameters; lower is better',
              'weighting': 'original class/physical-scene/point weights for all six rows',
              'averaging': 'arithmetic mean of five registrations; sample SD across registrations',
              'source_and_full': 'original archived support selection; FULL is not re-fitted',
              'fit_weighting': {'uniform_fit': '1/N for fitting only', 'class_fit': '1/(C*n_c) for fitting only'},
              'fold_policy': {'k1': 'deterministic support-point folds; same scene, not independent physical-room holdout',
                              'k5': 'physical-scene leave-one-group-out'},
              'query_gt_opened': False, 'gpu_launched': False, 'is_query_hm': False,
              'summary': summary, 'per_registration': per_registration}
    run.write(out, result)
    compact = {name: [round(summary[s][name]['selected_nll_mean'], 3) for s in summary] for name in ROWS}
    print(json.dumps({'status': 'complete', 'path': str(out), 'sha256': run.sha(out), 'table': compact}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
