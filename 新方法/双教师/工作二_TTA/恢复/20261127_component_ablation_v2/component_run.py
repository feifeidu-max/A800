#!/usr/bin/env python3
"""Register or run isolated HOP3D component-ablation stages; never auto-launch GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

# Set before NumPy/Torch imports. Query execution is only entered via the guarded batch.
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '4'
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import component_core as core

SOURCE = Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
REPO = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1/repo')
RUNS = SOURCE / 'runs'
SEEDS = (20261106, 20261107)
KEYS = tuple('%s_k%d_r%d' % (d, k, r) for d in ('sc200', 'scpp') for k in (1, 5) for r in range(1, 6))
FIT_VARIANTS = ('point_uniform', 'class_only', 'no_temperature', 'no_source_fusion')
SCRIPTS = ('component_core.py', 'component_run.py', 'component_evaluate.py', 'component_batch.py')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, obj):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def read(path):
    with Path(path).open(encoding='utf-8') as f:
        return json.load(f)


def modules():
    cm = core.load(SOURCE / 'bundle_v1/scannetpp_raw/common.py', '_component_common')
    adapter_mod = core.load(SOURCE / 'tools_v1/hop3d_readout_run.py', '_component_adapter')
    original_runner = core.load(SOURCE / 'bundle_v1/scannetpp_raw/run.py', '_component_raw_runner')
    adapter = adapter_mod.Hop3DCommon(cm, sha(SOURCE / 'tools_v1/hop3d_readout_run.py'), SOURCE / 'tools_v1')
    return cm, adapter, original_runner


def base_context(key, seed, stage, out, full_verify=True):
    cm, adapter, runner = modules()
    manifest, manifest_sha = adapter._load_manifest()
    adapter._verify_code_and_tools(manifest)
    inv = adapter._verify_inventory(manifest)
    ledger = adapter._verify_ledger(manifest, inv)
    core.need(key in KEYS and key in ledger['entries'], 'unregistered key')
    core.need(seed in SEEDS and stage in ('select', 'query', 'evaluate'), 'unregistered stage/seed')
    e = ledger['entries'][key]
    core.need((e['dataset'], e['shot'], e['regis']) == (key.split('_')[0], int(key.split('_')[1][1:]), int(key.split('_')[2][1:])), 'ledger identity')
    core.need(e['teacher_control'] == 'no_extra_dualteacher_anchor' and e['dual_teacher_strict'] is False and e['anchor_path'] is None, 'source identity')
    ctx = dict(entry=e, key=key, root=SOURCE, out=Path(out), stage=stage, seed=seed,
               physical_gpu=7 if stage == 'query' else None, manifest=manifest,
               manifest_sha256=manifest_sha, ledger_sha256=manifest['ledger_sha256'],
               protocol_sha256=manifest['protocol_sha256'], source_inventory_sha256=manifest['source_inventory_sha256'],
               source_root=manifest['source_root'], data_root_resolved=adapter._verify_data_roots(manifest, e['dataset']))
    if full_verify:
        for name in ('config', 'checkpoint', 'support', 'original_config'):
            cm.bind(e[name + '_path'], e[name + '_sha256'])
        core.need(Path(e['checkpoint_path']).stat().st_size == e['checkpoint_bytes'], 'checkpoint size')
        for scene in e['query_scenes']:
            cm.verify_geometry(e, scene)
    return ctx, cm, adapter, runner


def source_dirs(key, seed=SEEDS[0]):
    return (RUNS / (key + '_support_s20261106_a1'), RUNS / (key + '_select_s20261106_a1'),
            RUNS / (key + '_query_s%d_a1' % seed))


def native_evaluation_dir(key):
    return RUNS / (key + '_evaluate_s20261106_a1')


def verify_stage(cm, adapter, ctx, folder, digest, stage, seed):
    seal = cm.verify_seal(folder, digest)
    core.need(seal['stage'] == stage and seal['key'] == ctx['key'] and seal['seed'] == seed
              and seal['inputs'] == adapter.input_identity(ctx), 'sealed input identity mismatch: ' + str(folder))
    return seal


def register(out):
    core.need(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU registration requires CUDA hidden')
    out = Path(out).resolve()
    core.need(out.parent == HERE and not out.exists() and not out.is_symlink(), 'plan must be a fresh file in code root')
    ctx, cm, adapter, _ = base_context(KEYS[0], SEEDS[0], 'select', HERE, full_verify=False)
    entries = {}
    for key in KEYS:
        support, selected, _ = source_dirs(key)
        ss, sel = sha(support / 'seal.json'), sha(selected / 'seal.json')
        sseal = cm.verify_seal(support, ss)
        xseal = cm.verify_seal(selected, sel)
        core.need(sseal['stage'] == 'support' and xseal['stage'] == 'select' and sseal['key'] == xseal['key'] == key,
                  'input seal stage/key')
        core.need(sseal['seed'] == xseal['seed'] == SEEDS[0] and xseal['extra']['support_seal_sha256'] == ss,
                  'selection/support seal relation')
        state = sseal['extra']['model_state_sha256']
        core.need(state == xseal['extra']['model_state_sha256'], 'model state changed')
        queries = {}
        for seed in SEEDS:
            q = source_dirs(key, seed)[2]
            qsha = sha(q / 'seal.json')
            qs = cm.read_json(q / 'seal.json')
            core.need(qs['stage'] == 'query' and qs['key'] == key and qs['seed'] == seed
                      and qs['status'] == 'complete' and qs['inputs'] == sseal['inputs']
                      and qs['extra']['model_state_sha256'] == state
                      and qs['extra']['selection_seal_sha256'] == sel
                      and qs['extra']['query_gt_loaded'] is False, 'original query seal identity')
            queries[str(seed)] = qsha
        # Read/hash only the sealed native evaluation artifacts and metadata;
        # never open the dataset query-label files during registration.
        native_dir = native_evaluation_dir(key)
        native_sha = sha(native_dir / 'seal.json')
        native = cm.verify_seal(native_dir, native_sha)
        old_inputs = cm.read_json(native_dir / 'input_identity.json')
        query_shas = [queries[str(seed)] for seed in SEEDS]
        entry = adapter.ledger['entries'][key]
        core.need(native['stage'] == 'evaluate' and native['key'] == key and native['seed'] == SEEDS[0]
                  and native['inputs'] == sseal['inputs']
                  and native['extra']['prediction_seals'] == query_shas
                  and native['extra']['inference_seeds'] == list(SEEDS)
                  and native['extra']['metric_recomputation_match'] is True
                  and old_inputs['prediction_seals'] == query_shas
                  and old_inputs['identity'] == sseal['inputs']
                  and old_inputs['query_scenes'] == entry['query_scenes']
                  and old_inputs['query_geometry'] == entry['query_geometry']
                  and all(n in native['files'] for n in ('gt_identity.json', 'confusion.npz', 'input_identity.json')),
                  'native evaluation seal / prediction / source identity mismatch')
        entries[key] = {'support_seal_sha256': ss, 'selection_seal_sha256': sel,
                        'bank_sha256': sseal['files']['bank.npz'],
                        'model_sha256': xseal['files']['models.npz'],
                        'source_model_state_sha256': state, 'query_seal_sha256': queries,
                        'native_evaluation_seal_sha256': native_sha,
                        'native_evaluation_files_sha256': native['files']}
    plan = {'schema_version': 2, 'kind': 'hop3d_component_ablation_v2', 'source_root': str(SOURCE),
            'output_root': str(HERE), 'source_manifest_sha256': ctx['manifest_sha256'],
            'source_code_sha256': ctx['manifest']['code'], 'source_tools_sha256': ctx['manifest']['tools'],
            'source_ledger_sha256': ctx['ledger_sha256'], 'source_inventory_sha256': ctx['source_inventory_sha256'],
            'code_sha256': {name: sha(HERE / name) for name in SCRIPTS},
            'keys': list(KEYS), 'seeds': list(SEEDS), 'variants': list(core.VARIANTS), 'entries': entries,
            'fit_weights': {'point_uniform': '1/N', 'class_only': '1/(C*n_c)', 'full': 'class/physical scene/point'},
            'selection_weighting': 'original class/physical scene/point for every variant',
            'gammas': list(core.LAMBDAS), 'alphas': list(core.ALPHAS), 'pure_alpha': 1.0,
            'temperature_inverse_bounds': [1e-4, 1e4], 'temperature_bisections': 80, 'tie_tol': 1e-12,
            'pure_nll': 'original fit_temperature nll_after, stable logsumexp',
            'native_gt_identity_and_confusion_sealed': True,
            'all_prediction_arrays_prevalidated_before_any_query_gt': True,
            'query_gt_loaded_during_registration_selection_query': False,
            'automatic_query_or_evaluation': False, 'select_best_rng': False}
    write(out, plan)
    print(json.dumps({'stage': 'plan', 'path': str(out), 'sha256': sha(out), 'keys': len(entries), 'query_runs': 40}), flush=True)


def get_plan(path, digest):
    path = Path(path).resolve()
    core.need(path.parent == HERE and sha(path) == digest, 'plan SHA mismatch')
    plan = read(path)
    core.need(plan['schema_version'] == 2 and plan['kind'] == 'hop3d_component_ablation_v2' and plan['output_root'] == str(HERE)
              and plan['source_root'] == str(SOURCE) and plan['keys'] == list(KEYS)
              and plan['seeds'] == list(SEEDS) and plan['variants'] == list(core.VARIANTS), 'plan identity')
    for name, expected in plan['code_sha256'].items():
        core.need(name in SCRIPTS and sha(HERE / name) == expected, 'code differs from registered plan: ' + name)
    core.need(set(plan['code_sha256']) == set(SCRIPTS), 'incomplete code identity')
    return plan


def original_inputs(plan, key, ctx, cm, adapter):
    core.need(ctx['manifest_sha256'] == plan['source_manifest_sha256'], 'source manifest changed')
    support, selected, _ = source_dirs(key)
    row = plan['entries'][key]
    sseal = verify_stage(cm, adapter, ctx, support, row['support_seal_sha256'], 'support', SEEDS[0])
    xseal = verify_stage(cm, adapter, ctx, selected, row['selection_seal_sha256'], 'select', SEEDS[0])
    core.need(sseal['files']['bank.npz'] == row['bank_sha256'] and xseal['files']['models.npz'] == row['model_sha256']
              and sseal['extra']['model_state_sha256'] == xseal['extra']['model_state_sha256'] == row['source_model_state_sha256']
              and xseal['extra']['support_seal_sha256'] == row['support_seal_sha256'], 'bound input mismatch')
    return support, selected


def select_one(plan_path, digest, key, compare=False):
    core.need(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU selection requires CUDA hidden')
    plan = get_plan(plan_path, digest)
    out = HERE / 'selection' / key
    core.need(not out.exists() and not out.is_symlink(), 'fresh select output required')
    out.parent.mkdir(exist_ok=True)
    ctx, cm, adapter, runner = base_context(key, SEEDS[0], 'select', out, full_verify=False)
    support_dir, selection_dir = original_inputs(plan, key, ctx, cm, adapter)
    bank = runner._read_bank(support_dir, cm.read_json(support_dir / 'seal.json'))
    sup = core.load(SOURCE / 'bundle_v1/scannetpp_raw/support.py', '_component_support')
    op = core.load(SOURCE / 'bundle_v1/scannetpp_raw/operators.py', '_component_ops')
    fold = sup.make_fold_ids(bank, ctx['entry']['shot'])
    effective_fold = fold if fold is not None else bank['room']
    with np.load(selection_dir / 'oof.npz', allow_pickle=False) as data:
        for name in ('scene', 'point_id', 'coord', 'feat', 'label', 'room', 'p0'):
            core.need(np.array_equal(data[name], bank[name]), 'sealed OOF and support identity mismatch: ' + name)
        core.need(np.array_equal(data['fold_ids'], effective_fold), 'sealed OOF fold identity mismatch')
        scores = {0.01: data['score_001'].copy(), 0.1: data['score_01'].copy(), 1.0: data['score_1'].copy()}
        core.need(np.array_equal(data['weights'], op.training_weights(bank['label'], bank['room'], ctx['entry']['num_classes'])), 'original selection weights mismatch')
    original = cm.read_json(selection_dir / 'selection.json')
    classes = ctx['entry']['num_classes']
    audit = {'full_refit': None, 'fold_ids_sha256': core.array_sha(effective_fold),
             'bank_sha256': plan['entries'][key]['bank_sha256'], 'query_gt_loaded': False,
             'selection_weights_sha256': core.array_sha(op.training_weights(bank['label'], bank['room'], classes))}
    if compare:
        full_sel, full_B, full_fit = core.fit_support(op, bank, classes, fold, 'full')
        with np.load(selection_dir / 'models.npz', allow_pickle=False) as z:
            archived_B = z['B'].copy()
        score_err = {str(g): float(np.max(np.abs(full_fit['scores_by_lambda'][g] - scores[g]))) for g in core.LAMBDAS}
        B_err = float(np.max(np.abs(full_B - archived_B)))
        t_err = abs(float(full_sel['temperature']) - float(original['temperature'])) if original['temperature'] is not None else 0.0
        core.need(full_sel['lambda_rel'] == original['lambda_rel'] and full_sel['alpha'] == original['alpha']
                  and full_sel['fold_groups'] == original['fold_groups']
                  and max(score_err.values()) <= 1e-10 and B_err <= 1e-10 and t_err <= 1e-10, 'FULL re-fit differs from archived anchor')
        audit['full_refit'] = {'score_max_abs': score_err, 'B_max_abs': B_err, 'temperature_abs': t_err,
                               'selected_gamma': original['lambda_rel'], 'selected_alpha': original['alpha'],
                               'folds_exact': True, 'archived_model_used_for_query': True}
    out.mkdir(exist_ok=False)
    files = []
    for mode in FIT_VARIANTS:
        if mode in ('point_uniform', 'class_only'):
            result, B, fit = core.fit_support(op, bank, classes, fold, mode)
            core.need(fit['fold_groups'] == original['fold_groups'] and fit['fold_strategy'] == original['fold_strategy']
                      and [(f['traincount'], f['heldcount']) for f in fit['folds']] ==
                          [(f['traincount'], f['heldcount']) for f in original['folds']], 'OOF fold identity changed')
            result['oof_score_sha256'] = {str(g): core.array_sha(fit['scores_by_lambda'][g]) for g in core.LAMBDAS}
        else:
            result = core.select_fixed(op, bank, classes, scores, mode)
            if result['alpha'] > 0:
                final = op.fit_final(bank['feat'], bank['label'], bank['room'], classes, result['lambda_rel'])
                B = final['B']
                result['final'] = {'lambda_abs': final['lambda_abs'], 'residual': final['residual'], 'fit_count': 1}
            else:
                B = np.zeros((256, classes), dtype=np.float64)
                result['final'] = {'lambda_abs': None, 'residual': None, 'fit_count': 0}
            result.update(fold_strategy=original['fold_strategy'], fold_groups=original['fold_groups'],
                          fold_count=original['fold_count'], oof_source='sealed original FULL OOF',
                          selection_weights_sha256=audit['selection_weights_sha256'])
        core.need(result['selection_weights_sha256'] == audit['selection_weights_sha256'], 'selection weight changed')
        result.update(fold_ids_sha256=audit['fold_ids_sha256'], support_seal_sha256=plan['entries'][key]['support_seal_sha256'],
                      source_model_state_sha256=plan['entries'][key]['source_model_state_sha256'])
        folder = out / mode
        folder.mkdir(exist_ok=False)
        cm.write_json(folder / 'selection.json', result)
        cm.write_npz(folder / 'models.npz', {'B': B})
        files.extend([mode + '/selection.json', mode + '/models.npz'])
    cm.write_json(out / 'audit.json', audit)
    files.append('audit.json')
    adapter.seal_result(ctx, files, {'plan_sha256': digest, 'model_state_sha256': plan['entries'][key]['source_model_state_sha256'],
                                    'support_seal_sha256': plan['entries'][key]['support_seal_sha256'],
                                    'original_selection_seal_sha256': plan['entries'][key]['selection_seal_sha256'],
                                    'query_gt_loaded': False})
    print(json.dumps({'stage': 'select', 'key': key, 'seal_sha256': sha(out / 'seal.json'), 'audit': audit}, ensure_ascii=False), flush=True)


def select_all(plan, digest):
    for key in KEYS:
        argv = [sys.executable, '-I', '-B', str(HERE / 'component_run.py'), 'select', '--plan', str(plan), '--plan-sha256', digest, '--key', key]
        if key == 'scpp_k1_r1':
            argv.append('--compare-full')
        subprocess.run(argv, check=True, env=os.environ.copy())


def verify_guard_fds(fds):
    import fcntl
    import stat
    paths = (REPO.parent / 'resource_locks/gpu7.lock',
             REPO / 'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock')
    core.need(len(fds) == len(paths), 'both shared GPU locks are required')
    for fd, path in zip(fds, paths):
        held = os.fstat(fd)
        actual = path.stat()
        core.need(stat.S_ISREG(actual.st_mode) and not path.is_symlink()
                  and (held.st_dev, held.st_ino) == (actual.st_dev, actual.st_ino), 'wrong GPU lock descriptor')
        with path.open('r+') as probe:
            try:
                fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            raise ValueError('shared GPU lock is not held')


def query_one(plan_path, digest, key, seed, guard_fds, expected_selection_sha):
    core.need(os.environ.get('CUDA_VISIBLE_DEVICES') == '7', 'query requires guarded physical GPU 7')
    verify_guard_fds(guard_fds)
    plan = get_plan(plan_path, digest)
    core.need(seed in SEEDS, 'invalid query seed')
    out = HERE / 'query' / (key + '_s%d' % seed)
    core.need(not out.exists() and not out.is_symlink(), 'fresh query output required')
    ctx, cm, adapter, runner = base_context(key, seed, 'query', out, full_verify=True)
    _, old_select = original_inputs(plan, key, ctx, cm, adapter)
    old_query = source_dirs(key, seed)[2]
    old_seal = verify_stage(cm, adapter, ctx, old_query, plan['entries'][key]['query_seal_sha256'][str(seed)], 'query', seed)
    core.need(old_seal['extra']['query_gt_loaded'] is False and old_seal['extra']['model_state_sha256'] == plan['entries'][key]['source_model_state_sha256'], 'old query identity')
    new_select = HERE / 'selection' / key
    selection_sha = sha(new_select / 'seal.json')
    core.need(selection_sha == expected_selection_sha, 'selection differs from registered query batch')
    new_seal = verify_stage(cm, adapter, ctx, new_select, selection_sha, 'select', SEEDS[0])
    core.need(new_seal['extra']['plan_sha256'] == digest and new_seal['extra']['model_state_sha256'] == plan['entries'][key]['source_model_state_sha256'], 'new selection plan/model mismatch')
    variants = {}
    for mode in ('full',) + FIT_VARIANTS:
        folder = old_select if mode == 'full' else new_select / mode
        selected = cm.read_json(folder / 'selection.json')
        with np.load(folder / 'models.npz', allow_pickle=False) as z:
            core.need(z.files == ['B'], 'unexpected model members')
            B = z['B'].copy()
        core.need(B.dtype == np.float64 and B.shape == (256, ctx['entry']['num_classes']) and np.isfinite(B).all(), 'invalid model')
        variants[mode] = (selected, B)
    core.need(variants['no_temperature'][0]['temperature'] == 1.0 and
              variants['no_source_fusion'][0]['alpha'] == 1.0 and
              variants['no_source_fusion'][0]['source_fallback_allowed'] is False, 'ablation constraints')
    out.parent.mkdir(exist_ok=True)
    out.mkdir(exist_ok=False)
    for variant in core.VARIANTS:
        (out / variant / 'predictions').mkdir(parents=True, exist_ok=False)
    boot = core.load(SOURCE / 'tools_v1/bootstrap_pointcept.py', '_component_bootstrap')
    report = boot.bootstrap(ctx['source_root'])
    adapter._verify_bootstrap(report, adapter.inventory)
    cm.write_json(out / 'bootstrap.json', report)
    terminal = runner.Terminal(ctx)
    runtime = core.load(SOURCE / 'bundle_v1/scannetpp_raw/runtime.py', '_component_runtime')
    op = core.load(SOURCE / 'bundle_v1/scannetpp_raw/operators.py', '_component_query_ops')
    import torch
    records, inventories = [], {v: [] for v in core.VARIANTS}
    with runtime.runtime_scope(torch, terminal, physical_gpu=7):
        ex, _ = runner._extractor(ctx)
        state = runner._model_hash(ex)
        core.need(state == plan['entries'][key]['source_model_state_sha256'], 'model state differs from bank')
        for scene in ctx['entry']['query_scenes']:
            geom = runner._geometry(ctx, scene, cm)
            runner._check_frozen(ex)
            extracted = ex.extract_scene(scene, split='val')
            runner._check_frozen(ex)
            core.need(runner._geometry(ctx, scene, cm) == geom, 'geometry changed during extraction')
            ids, feat, p0 = runner._query_arrays(extracted, ctx['entry']['num_classes'])
            finite = np.isfinite(feat).all(axis=1)
            norms_ok = np.zeros(len(ids), dtype=bool)
            ix = np.flatnonzero(finite)
            norms_ok[ix] = np.linalg.norm(feat[ix].astype(np.float64), axis=1) > 0
            core.need(bool(np.all(finite)) and bool(np.all(norms_ok)), 'pure readout refuses invalid/zero features; no source fallback')
            old_path = old_query / 'predictions' / (scene + '.npz')
            rel = 'predictions/' + scene + '.npz'
            cm.bind(old_path, old_seal['files'][rel])
            with np.load(old_path, allow_pickle=False) as z:
                old_pred, old_ids = z['pred'].copy(), z['point_id'].copy()
            core.need(np.array_equal(ids, old_ids), 'source point identity differs from archived query')
            record = {'scene': scene, 'points': len(ids), 'invalid_nonfinite': int((~finite).sum()),
                      'invalid_zero': int((finite & ~norms_ok).sum()), 'one_frozen_forward': True,
                      'query_gt_loaded': False, 'original_prediction_sha256': old_seal['files'][rel]}
            for mode in core.VARIANTS:
                if mode == 'source':
                    pred = np.broadcast_to(p0.argmax(1).astype(np.int16), (3, len(ids))).copy()
                else:
                    selected, B = variants[mode]
                    _, pred, _, checks = runner._predict(extracted, ctx['entry']['num_classes'], selected, B, op, 'cuda:0')
                    core.need(checks['invalid_feature_count'] == 0 and checks['query_gt_loaded'] is False, 'invalid query prediction audit')
                    if mode == 'full':
                        core.need(np.array_equal(pred[0], old_pred[0]) and np.array_equal(pred[2], old_pred[2]), 'FULL/source point prediction mismatch against archived query')
                        old_checks = cm.read_json(old_query / 'checks' / (scene + '.json'))
                        record.update(full_source_pointwise_match=True, full_raw_pointwise_match=True,
                                      source_probability_sha256=checks['source_sha256'], full_probability_sha256=checks['raw_sha256'],
                                      source_probability_hash_matches_archive=checks['source_sha256'] == old_checks['source_sha256'],
                                      full_probability_hash_matches_archive=checks['raw_sha256'] == old_checks['raw_sha256'])
                core.need(np.array_equal(pred[0], old_pred[0]) and np.array_equal(pred[0], pred[1]), 'source branch differs')
                cm.write_npz(out / mode / rel, {'pred': pred, 'point_id': ids})
                inventories[mode].append(rel)
            records.append(record)
            print(json.dumps({'key': key, 'seed': seed, 'scene': scene, 'completed': len(records),
                              'total': len(ctx['entry']['query_scenes'])}), flush=True)
        core.need(runner._model_hash(ex) == state, 'frozen model changed')
    core.need(not terminal.secondary, 'runtime restore failed')
    cm.write_json(out / 'audit.json', {'scenes': records, 'query_gt_loaded': False, 'model_state_sha256': state,
                                      'source_query_seal_sha256': plan['entries'][key]['query_seal_sha256'][str(seed)],
                                      'selection_seal_sha256': selection_sha, 'runtime': terminal.runtime})
    view_shas = {}
    for variant in core.VARIANTS:
        view_ctx = dict(ctx, out=out / variant)
        adapter.seal_result(view_ctx, inventories[variant], {'plan_sha256': digest, 'variant': variant,
                            'query_gt_loaded': False, 'model_state_sha256': state,
                            'selection_seal_sha256': selection_sha, 'query_group_audit_sha256': sha(out / 'audit.json')})
        view_shas[variant] = sha(out / variant / 'seal.json')
    write(out / 'seal.json', {'schema_version': 1, 'status': 'complete', 'stage': 'component_query',
          'key': key, 'seed': seed, 'plan_sha256': digest, 'audit_sha256': sha(out / 'audit.json'),
          'bootstrap_sha256': sha(out / 'bootstrap.json'), 'variant_seals': view_shas,
          'query_gt_loaded': False, 'source_and_full_pointwise_verified': True})
    print(json.dumps({'stage': 'query', 'key': key, 'seed': seed, 'seal_sha256': sha(out / 'seal.json')}), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('self-test'); s.add_argument('--source-root', default=str(SOURCE))
    s = sub.add_parser('plan'); s.add_argument('--out', required=True)
    for name in ('select', 'select-all', 'query'):
        s = sub.add_parser(name); s.add_argument('--plan', required=True); s.add_argument('--plan-sha256', required=True)
        if name != 'select-all': s.add_argument('--key', choices=KEYS, required=True)
        if name == 'select': s.add_argument('--compare-full', action='store_true')
        if name == 'query':
            s.add_argument('--seed', type=int, choices=SEEDS, required=True)
            s.add_argument('--guard-fds', type=int, nargs=2, required=True)
            s.add_argument('--selection-sha256', required=True)
    a = p.parse_args()
    if a.cmd != 'query':
        core.need(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU stages require CUDA_VISIBLE_DEVICES empty')
    if a.cmd == 'self-test': print(json.dumps(core.self_test(a.source_root), ensure_ascii=False))
    elif a.cmd == 'plan': register(a.out)
    elif a.cmd == 'select': select_one(a.plan, a.plan_sha256, a.key, a.compare_full)
    elif a.cmd == 'select-all': select_all(a.plan, a.plan_sha256)
    elif a.cmd == 'query': query_one(a.plan, a.plan_sha256, a.key, a.seed, a.guard_fds, a.selection_sha256)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
