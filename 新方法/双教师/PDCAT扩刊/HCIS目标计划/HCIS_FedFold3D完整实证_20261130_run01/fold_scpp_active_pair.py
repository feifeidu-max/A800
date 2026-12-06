#!/usr/bin/env python3
"""E1 ScanNet++ active, same-forward fold equivalence; no old gate is rerun.

Inference uses the guarded launcher. The separate `score` process validates a
complete prediction snapshot before opening evaluation targets and never loads
PyTorch or a model. No GPU or scoring is started at import time.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import types
import zipfile


HERE = Path(__file__).resolve().parent
POOL_SHA = '557b5fbf1f313d5c9618dc6a56f71ab1ee1bd69f08d0de6278c11c88d154ba58'
CORE_SHA = '214cdfc8901fb2b663157457df252cca62ba59eb0d5b41ff42630654892aae75'
EVALUATOR_SHA = '6d7e05d213819395c835bbcde90008a23ddf0381a28c94bfe044483bd9546096'
STATE_SHA = 'bd0a29eddaa99e35c1abc6f819d60538f04ae6909c352cb7c9743841261c71ac'
CHECKPOINT_SHA = 'eb87de929c9733c1a054d7669d19f688d8e65ddcd2a206e4f4dab2f00d84e707'
GEOMETRY_SHA = 'f01e5eb4d33654d94ddee806a6d1edce778bce6150659e5abfbf193887017172'
HISTORY_SHA = 'c7fd60ace2ebfcd24fa7b9594057f73826b2b446f8340ad5af7b0359adff4d83'
MATRIX_SHA = 'c40c7138030a9299a718496b3702a9011db860f5cc57bc8772769cee4bb32648'
EXPERIMENT = 'e1_scpp_active_pair_k5_r1_20261106'
GATE_SCHEMA = 'hcis_e1_scpp_active_pair_gate_v1'
PRED_SCHEMA = 'hcis_e1_scpp_active_pair_prediction_seal_v1'
GATE_FILE = 'active_pair_gate.json'
PRED_FILE = 'active_pair_prediction_seal.json'
KEY, SEED, SHOT, REGISTRATION = 'scpp_k5_r1', 20261106, 5, 1
GATE_SCENES = ('f9f95681fd', 'acd95847c5', '578511c8a9')
STAGES = ('source', 'b0', 'a075')
ARCHIVE_STAGES = ('b0', 'a075')
BRANCHES = STAGES + tuple('folded_' + k for k in STAGES) + tuple('archive_' + k for k in ARCHIVE_STAGES)
PROBABILITY_ATOL, MAX_FLIP_FRACTION = 5e-4, 1e-4
THRESHOLDS = dict(probability_max_abs=PROBABILITY_ATOL, flip_fraction=MAX_FLIP_FRACTION,
                  flips_outside_2x_row_abs_bound=0)
COMPARISONS = {
    'same_forward_fold_minus_native': tuple((k, 'folded_' + k, k) for k in STAGES),
    'historical_native_minus_archive': tuple((k, k, 'archive_' + k) for k in ARCHIVE_STAGES),
}
CPU_ANCHOR = dict(
    kind='separate read-only CPU replay from the frozen GPU7 cache', scene=GATE_SCENES[0],
    cache_sha256='b9ac798ce4b6c2779e541254adf3dd3a3186c9dbd765e19a67ffdfec65fbd3cc',
    inverse_sha256='e94b7f5e177e74cc4884042923d7920f0ea84dc1a780c90a8b30548588feeb66',
    labels_sha256={
        'source': '4145d3d042e4bca8813c1f45e242e32de36c2aed4f316eee2b42f9ecc84f4963',
        'b0': 'b8ba17b89b22c1e5ce997e80308e099253b2b71163753961dbeaeb5f3d881744',
        'a075': '8ca8c6914959c5639dcaafecd668ebba67363f87ea8ab6db2d35dbc55795ae81',
    }, archive_label_mismatches={'b0': 51, 'a075': 55}, enters_pass_rule=False)


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    return sha(path.read_bytes())


def index_sha(rows):
    return sha(''.join(f'{key}:{rows[key]}\n' for key in sorted(rows)).encode('ascii'))


def module_with_sha(path, expected, name):
    need(path.is_file() and not path.is_symlink(), f'missing or redirected source: {path}')
    raw = path.read_bytes()
    need(sha(raw) == expected, f'dependency SHA mismatch: {path}')
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    return module


def active_ok(row):
    n = row['raw_points']
    for key in STAGES:
        m = row['numeric'][key]
        if (type(n) is not int or n < 1 or m['points'] != n or type(m['flips']) is not int
                or not 0 <= m['flips'] <= n or not 0.0 <= m['max_abs'] <= PROBABILITY_ATOL
                or m['flip_fraction'] != m['flips'] / n or m['flip_fraction'] > MAX_FLIP_FRACTION
                or m['flips_outside_2x_row_abs_bound'] != 0):
            return False
    return True


def identity(worker_sha):
    return dict(experiment=EXPERIMENT, key=KEY, seed=SEED, shot=SHOT, registration=REGISTRATION,
                worker_sha256=worker_sha, pool_sha256=POOL_SHA, legacy_core_sha256=CORE_SHA,
                model_state_sha256=STATE_SHA, checkpoint_sha256=CHECKPOINT_SHA,
                geometry_inventory_sha256=GEOMETRY_SHA, readout_sha256=MATRIX_SHA,
                history_index_sha256=HISTORY_SHA, active_thresholds=THRESHOLDS,
                historical_gate_status='not run; original failed receipt is unchanged',
                historical_equality_required=False, query_gt_read=False)


def verify_gate(path, expected_sha, worker_sha):
    need(path.name == GATE_FILE and re.fullmatch('[0-9a-f]{64}', expected_sha), 'expected active gate and its SHA')
    data = path.read_bytes()
    need(sha(data) == expected_sha, 'active gate SHA mismatch')
    gate = json.loads(data)
    need(gate.get('schema') == GATE_SCHEMA and gate.get('status') == 'passed'
         and gate.get('phase') == 'active-gate' and all(gate.get(k) == v for k, v in identity(worker_sha).items())
         and gate.get('scene_order') == list(GATE_SCENES)
         and [r['scene'] for r in gate['rooms']] == list(GATE_SCENES)
         and all(active_ok(r) for r in gate['rooms']), 'active-full requires this experiment\'s passed active gate')


def legacy_readout_pair(core, sums, visits, a, b, weight, temperature, alpha):
    import numpy as np

    need(np.all(visits > 0), 'unvisited representative in paired legacy readout')
    mean = sums.astype(np.float64) / visits[:, None]
    valid = np.isfinite(mean).all(1) & np.any(mean != 0, axis=1)
    # Same frozen scores for both arms. Only their source probabilities can differ.
    scores = (mean if valid.all() else mean[valid]) @ weight
    outputs = []
    for values in (a, b):
        result = values.astype(np.float64)
        if valid.any():
            result[valid] = core.mix(result[valid], scores, temperature, alpha)
        outputs.append(result)
    return (*outputs, int(len(valid) - valid.sum()))


def finish_pair(pool, core, scene, acc, folded, coord, inverse, first, weight, row, archive_sha):
    import numpy as np

    started = time.perf_counter()
    original, adjusted = (np.empty_like(acc.prob, dtype=np.float64) for _ in range(2))
    invalid = 0
    for span in pool.slices(len(acc.count)):
        a, b, bad = legacy_readout_pair(core, acc.feat[span], acc.count[span], acc.prob[span], folded[span],
                                        weight, pool.TEMPERATURE, pool.ALPHA)
        original[span], adjusted[span] = a, b
        invalid += bad
    acc.feat = None
    row['invalid_feature_representatives'] = invalid
    row['timing']['legacy_readout_pair_s'] = time.perf_counter() - started
    root = pool.DATA / 'val' / scene
    started = time.perf_counter()
    geometry = pool.Reconstruct(coord, np.load(root / 'color.npy', allow_pickle=False),
                                np.load(root / 'normal.npy', allow_pickle=False), first)
    row['timing']['geometry_and_tree_s'] = time.perf_counter() - started
    started = time.perf_counter()
    predictions = {k: np.empty(len(inverse), dtype=np.uint8) for k in BRANCHES[:6]}
    comparisons = {k: pool.Compare() for k in STAGES}
    applied = 0
    for span in pool.slices(len(inverse)):
        back = inverse[span]
        neighbors, weights = geometry.neighbors(span)
        applied += int(np.any(weights > 0, axis=1).sum())
        values = ((acc.prob[back], folded[back]), (original[back], adjusted[back]),
                  (geometry.mix(original, back, neighbors, weights), geometry.mix(adjusted, back, neighbors, weights)))
        for key, (native, candidate) in zip(STAGES, values):
            predictions[key][span], predictions['folded_' + key][span] = comparisons[key].add(native, candidate)
    row['timing']['inverse_reconstruction_and_numeric_checks_s'] = time.perf_counter() - started
    row.update(numeric={k: cmp.result() for k, cmp in comparisons.items()}, reconstruction_applied_points=applied)
    started = time.perf_counter()
    archive = pool.HISTORY / (scene + '.npz')
    need(pool.sha_file(archive) == archive_sha, 'archive prediction hash changed')
    row['historical'] = {'archive_sha256': archive_sha}
    with np.load(archive, allow_pickle=False) as pack:
        need(set(pack.files) == {'b0', 'a050', 'a075', 'a100'}, 'unexpected archived prediction schema')
        for k in ARCHIVE_STAGES:
            labels = pack[k]
            need(labels.shape == (len(inverse),) and labels.dtype == np.int8
                 and 0 <= int(labels.min()) and int(labels.max()) < pool.CLASSES, 'invalid archived label axis')
            predictions['archive_' + k] = labels.astype(np.uint8)
            row['historical'][k] = dict(labels_sha256=pool.sha_array(labels, 'u1'),
                                        native_mismatches=int((predictions[k] != labels).sum()),
                                        folded_mismatches=int((predictions['folded_' + k] != labels).sum()))
    row['timing']['history_verification_s'] = time.perf_counter() - started
    row['labels_sha256'] = {k: pool.sha_array(v, 'u1') for k, v in predictions.items()}
    if scene == CPU_ANCHOR['scene']:
        row['cpu_replay_corroboration'] = dict(
            CPU_ANCHOR, current_labels_match={k: row['labels_sha256'][k] == v for k, v in CPU_ANCHOR['labels_sha256'].items()},
            current_inverse_matches=row['inverse_sha256'] == CPU_ANCHOR['inverse_sha256'])
    return predictions


def difference_totals(rows):
    n = sum(r['raw_points'] for r in rows)
    counts = dict(same_forward_fold_minus_native={k: sum(r['numeric'][k]['flips'] for r in rows) for k in STAGES},
                  historical_native_minus_archive={k: sum(r['historical'][k]['native_mismatches'] for r in rows)
                                                   for k in ARCHIVE_STAGES})
    return {group: {k: dict(points=n, flips=x, flip_fraction=x / n) for k, x in values.items()}
            for group, values in counts.items()}


def infer(args):
    import resource

    started = time.perf_counter()
    pool = module_with_sha(HERE / 'fold_scpp_pool.py', POOL_SHA, '_scpp_active_pool')
    core = module_with_sha(pool.PIPELINE / 'code_v1/core.py', CORE_SHA, '_scpp_active_legacy_core')
    need(pool.KEY == KEY and pool.SEED == SEED and pool.GATE_ROOMS == GATE_SCENES
         and pool.PROBABILITY_ATOL == PROBABILITY_ATOL and pool.MAX_FLIP_FRACTION == MAX_FLIP_FRACTION
         and pool.MODEL_SHA == STATE_SHA and pool.ASSETS[pool.CHECKPOINT] == CHECKPOINT_SHA
         and pool.GEOMETRY_SHA == GEOMETRY_SHA and pool.MATRIX_SHA == MATRIX_SHA
         and pool.HISTORY_INDEX_SHA == HISTORY_SHA, 'unexpected frozen inference dependency contract')
    torch, np = pool.torch, pool.np
    worker_sha = file_sha(Path(__file__).resolve())
    full = args.phase == 'active-full'
    if full:
        verify_gate(pool.checked_stage_path(args.gate), args.gate_sha256, worker_sha)
    out = pool.checked_stage_path(args.out)
    need(out.parent.is_dir(), 'the guarded launcher must create the parent job directory')
    out.mkdir(mode=0o700)
    (out / 'predictions').mkdir()
    (out / 'scans').mkdir()
    access = pool.install_query_audit()
    try:
        entry, history, archives, weight = pool.load_assets()
        need(len(history) == 50 and pool.index_sha(archives) == HISTORY_SHA, 'archive scope differs')
        assets_seconds = time.perf_counter() - started
        runtime = pool.gpu_runtime()
        t = time.perf_counter()
        with torch.autocast(device_type='cuda', enabled=False):
            fio, ex, head = pool.setup_extractor(entry['query_scenes'])
        setup_s = time.perf_counter() - t
        scenes = entry['query_scenes'] if full else list(GATE_SCENES)
        receipt = dict(identity(worker_sha), phase=args.phase, parent_active_gate_sha256=args.gate_sha256,
                       scene_order=scenes, class_names=ex.class_names, raw_class_ids=ex.raw_class_ids,
                       prediction_keys=list(BRANCHES), raw_point_order='original NPY rows',
                       protocol='one shared backbone forward per fragment; native vs folded classifier only; '
                                'original FP32 fragment sums, sealed FP64 legacy readout and official inverse/SGCA',
                       measurements_scope='paired peak/wall time and GPU events, not standalone process speedup',
                       artifact_roles={'active_pair': 'same-forward contrast', 'archive': 'historical comparison only'},
                       runtime=runtime, asset_sha256={str(k): v for k, v in pool.ASSETS.items()},
                       source_sha256=entry['source_sha256'], cpu_replay_anchor=CPU_ANCHOR,
                       calibration=dict(temperature=pool.TEMPERATURE, alpha=pool.ALPHA, beta=pool.BETA,
                                        radius_m=pool.RADIUS, neighbors=3), rooms=[])
        pool.write_json(out / 'active_pair_started.json', receipt)
        for i, scene in enumerate(scenes, 1):
            t = time.perf_counter()
            print(f'[{args.phase}] start {i}/{len(scenes)} {scene}', flush=True)
            pool.verify_geometry(scene, entry['query_geometry'][scene])
            geometry_s = time.perf_counter() - t
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            acc, pf, xyz, inv, first, row = pool.forward_scene(scene, fio, ex, head, history[scene])
            row.update(scene=scene, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved())
            row['timing']['geometry_hash_s'] = geometry_s
            labels = finish_pair(pool, core, scene, acc, pf, xyz, inv, first, weight, row, archives[scene])
            del acc, pf, xyz, inv, first
            path = out / 'predictions' / (scene + '.npz')
            clock = time.perf_counter()
            with path.open('xb') as stream:
                np.savez_compressed(stream, **labels)
            del labels
            row.update(prediction_file='predictions/' + path.name, prediction_sha256=pool.sha_file(path),
                       prediction_bytes=path.stat().st_size, active_pair_passed=active_ok(row),
                       peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                       seconds=time.perf_counter() - t)
            row['timing']['prediction_write_and_hash_s'] = time.perf_counter() - clock
            pool.write_json(out / 'scans' / (scene + '.json'), row)
            receipt['rooms'].append(row)
            print(f'[{args.phase}] {scene}: active_pair_passed={row["active_pair_passed"]} '
                  f'historical_b0/a075={row["historical"]["b0"]["native_mismatches"]}/'
                  f'{row["historical"]["a075"]["native_mismatches"]}', flush=True)
            if not full:
                need(row['active_pair_passed'], 'same-forward active screen failed: ' + scene)
        need(ex.sha256_model() == STATE_SHA and not ex.model.training, 'frozen model changed')
        need(set(access) == {s + '/' + name + '.npy' for s in scenes for name in pool.GEOMETRY},
             'unexpected opened geometry inventory')
        rooms = receipt['rooms']
        passed = all(row['active_pair_passed'] for row in rooms)
        receipt.update(schema=PRED_SCHEMA if full else GATE_SCHEMA, status='sealed' if full else 'passed',
                       active_pair_thresholds_passed=passed, differences=difference_totals(rooms),
                       geometry_open_counts=dict(sorted(access.items())),
                       prediction_index_sha256=index_sha({r['scene']: r['prediction_sha256'] for r in rooms}),
                       budget=dict(wall_seconds=time.perf_counter() - started, assets_verified_s=assets_seconds,
                                   model_setup_s=setup_s, raw_points=sum(r['raw_points'] for r in rooms),
                                   output_prediction_bytes=sum(r['prediction_bytes'] for r in rooms),
                                   paired_peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in rooms),
                                   paired_peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in rooms),
                                   peak_rss_bytes=max(r['peak_rss_bytes'] for r in rooms)))
        result = out / (PRED_FILE if full else GATE_FILE)
        pool.write_json(result, receipt)
        print(f'{result} sha256={pool.sha_file(result)} active_pair_thresholds_passed={passed}', flush=True)
        # A complete negative equivalence result is still sealed and independently scoreable.
        return 0 if passed else 4
    except Exception as exc:
        pool.write_json(out / 'active_pair_failed.json', dict(experiment=EXPERIMENT, phase=args.phase, status='failed',
                                                               reason=str(exc), seconds=time.perf_counter() - started))
        raise


def score_input(e, path, seal_sha, dataset):
    need(e.is_sha(seal_sha), 'missing trusted active-pair prediction digest')
    raw = e.read_regular(path / PRED_FILE, e.SEAL_LIMIT)
    need(sha(raw) == seal_sha, 'active-pair prediction seal SHA mismatch')
    doc = e.decode_seal(raw)
    need(doc.get('schema') == PRED_SCHEMA and doc.get('status') == 'sealed' and doc.get('phase') == 'active-full'
         and e.is_sha(doc.get('parent_active_gate_sha256'))
         and all(doc.get(k) == v for k, v in identity(file_sha(Path(__file__).resolve())).items())
         and doc.get('prediction_keys') == list(BRANCHES) and doc.get('raw_point_order') == 'original NPY rows',
         'not a complete active-pair prediction seal')
    e.check_taxonomy(doc, dataset)
    axes = e.checked_axes(dataset, [{'scene': r['scene'], 'points': r['raw_points']} for r in doc['rooms']])
    need(doc['scene_order'] == [s for s, _ in axes], 'sealed scene order differs')
    rows = []
    for (scene, n), item in zip(axes, doc['rooms']):
        digest, size = item['prediction_sha256'], item['prediction_bytes']
        name = scene + '.npz'
        members = item['labels_sha256']
        need(item['prediction_file'] == 'predictions/' + name and e.is_sha(digest) and type(size) is int
             and 0 < size <= len(BRANCHES) * (n + n // 100 + 16384)
             and set(members) == set(BRANCHES) and all(e.is_sha(members[k]) for k in BRANCHES)
             and item.get('active_pair_passed') is active_ok(item)
             and e.is_sha(item['historical']['archive_sha256'])
             and all(members['archive_' + k] == item['historical'][k]['labels_sha256'] for k in ARCHIVE_STAGES),
             f'{scene}: invalid active prediction receipt')
        rows.append(e.Prediction(scene, n, name, digest, size, tuple(members[k] for k in BRANCHES)))
    need(doc['prediction_index_sha256'] == index_sha({r.scene: r.digest for r in rows})
         and index_sha({r['scene']: r['historical']['archive_sha256'] for r in doc['rooms']}) == HISTORY_SHA
         and doc['active_pair_thresholds_passed'] is all(active_ok(r) for r in doc['rooms'])
         and doc['budget']['raw_points'] == dataset.points
         and doc['budget']['output_prediction_bytes'] == sum(r.size for r in rows)
         and doc['differences'] == difference_totals(doc['rooms']), 'inconsistent full prediction inventory')
    run = e.Run(path, PRED_FILE, seal_sha, PRED_SCHEMA, EXPERIMENT, dataset, 'dualteacher', REGISTRATION,
                CHECKPOINT_SHA, STATE_SHA, BRANCHES, tuple(rows))
    return run, doc


def independent_score(e, prediction_dir, seal_sha, out, *, scratch=None, dataset=None):
    import numpy as np

    ds = e.DATASETS['scpp'] if dataset is None else dataset
    prediction_dir, out = e.absolute(prediction_dir), e.absolute(out)
    scratch = out.parent if scratch is None else e.absolute(scratch)
    e.regular_directory(out.parent)
    e.regular_directory(scratch)
    e.regular_directory(prediction_dir)
    need(not out.exists() and not out.is_symlink() and not e.overlap(out, prediction_dir)
         and not e.inside(scratch, prediction_dir), 'use a fresh independent evaluation directory and scratch')
    need(all(not e.overlap(prediction_dir, path) and not e.inside(out, path) and not e.inside(scratch, path)
             for path in {e.absolute(ds.root), ds.root.resolve()}), 'artifacts overlap the protected data root')
    run, doc = score_input(e, prediction_dir, seal_sha, ds)
    source = e.regular_directory(prediction_dir / 'predictions')
    names = {r.filename for r in run.rows}
    need({p.name for p in source.iterdir()} == names, 'prediction directory inventory changed')
    # No call can open a target before every active and archive array is snapshotted and verified.
    with tempfile.TemporaryDirectory(prefix='.active_pair_preflight_', dir=scratch) as temp:
        snap = Path(temp)
        for row, meta in zip(run.rows, doc['rooms']):
            payload = e.read_prediction(source, run, row)
            labels = dict(zip(BRANCHES, e.decode_predictions(run, row, payload)))
            for k in STAGES:
                need(int(np.count_nonzero(labels[k] != labels['folded_' + k])) == meta['numeric'][k]['flips'],
                     f'{row.scene}: active flip tally mismatch')
            for k in ARCHIVE_STAGES:
                for arm, key in (('native', k), ('folded', 'folded_' + k)):
                    need(int(np.count_nonzero(labels[key] != labels['archive_' + k]))
                         == meta['historical'][k][arm + '_mismatches'], f'{row.scene}: archive flip tally mismatch')
            e.write_exclusive(snap / row.filename, payload)
        need({p.name for p in source.iterdir()} == names, 'prediction inventory changed during preflight')
        coverage, (cm,) = e.score_verified([run], [snap])
    scores = {key: e.summarize(cm[i]) for i, key in enumerate(BRANCHES)}
    differences = {scope: {stage: dict(doc['differences'][scope][stage], minuend=a, subtrahend=b,
                                       metric_delta_percentage_points={
                                           k: scores[a][k] - scores[b][k]
                                           for k in ('base_iou', 'novel_iou', 'hm', 'miou', 'accuracy')})
                           for stage, a, b in comparisons} for scope, comparisons in COMPARISONS.items()}
    result = dict(schema='hcis_e1_scpp_active_pair_full_evaluation_v1', experiment=EXPERIMENT, status='completed',
                  prediction_seal_sha256=seal_sha, scoring_core_sha256=EVALUATOR_SHA,
                  active_pair_thresholds_passed=doc['active_pair_thresholds_passed'],
                  historical_gate_status=doc['historical_gate_status'], coverage=coverage['scpp'], scores=scores,
                  differences=differences, device='cpu', independent_of_inference=True,
                  all_predictions_verified_before_first_target=True, gt_files_opened=ds.scene_count,
                  protocol='pooled confusion, native 12+18 class axis, first semantic column, zero IoU for zero union',
                  confusion_axis=['branch', 'mapped_gt_class', 'predicted_class'], branches=list(BRANCHES))
    cm_file = io.BytesIO()
    np.savez_compressed(cm_file, confusion=cm)
    parts = {'active_pair_eval.json': e.json_bytes(result), 'active_pair_confusion.npz': cm_file.getvalue()}
    out.mkdir(mode=0o700)
    for name, payload in parts.items():
        e.write_exclusive(out / name, payload)
    seal = out / 'active_pair_evaluation_seal.json'
    e.write_exclusive(seal, e.json_bytes(dict(schema='hcis_e1_scpp_active_pair_full_evaluation_seal_v1',
                                             experiment=EXPERIMENT, status='sealed',
                                             prediction_seal_sha256=seal_sha,
                                             evaluator_sha256=file_sha(Path(__file__).resolve()),
                                             scoring_core_sha256=EVALUATOR_SHA,
                                             files={name: sha(raw) for name, raw in parts.items()})))
    return seal


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['score']:
        parser = argparse.ArgumentParser(description='Separate CPU inference-agnostic evaluation; only sealed active-full.')
        parser.add_argument('--pred', nargs=2, required=True, metavar=('DIR', 'SHA256'))
        parser.add_argument('--out', type=Path, required=True)
        parser.add_argument('--scratch-dir', type=Path)
        args = parser.parse_args(argv[1:])
        need(not os.environ.get('CUDA_VISIBLE_DEVICES') and 'torch' not in sys.modules, 'score requires a clean CPU process')
        scorer = module_with_sha(HERE / 'evaluate_multihead_matrix.py', EVALUATOR_SHA, '_scpp_active_cpu_scorer')
        seal = independent_score(scorer, Path(args.pred[0]), args.pred[1], args.out, scratch=args.scratch_dir)
        print(f'{seal} sha256={file_sha(seal)}', flush=True)
        return 0
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--phase', choices=('active-gate', 'active-full'), required=True)
    parser.add_argument('--gate', type=Path)
    parser.add_argument('--gate-sha256')
    args = parser.parse_args(argv)
    given = (args.gate is not None, args.gate_sha256 is not None)
    if given != ((True, True) if args.phase == 'active-full' else (False, False)):
        parser.error('--gate and --gate-sha256 are required only for active-full')
    return infer(args)


if __name__ == '__main__':
    if not (sys.flags.isolated and sys.dont_write_bytecode):
        raise SystemExit('Invoke with Python -I -B.')
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, EOFError, zipfile.BadZipFile) as err:
        print(f'Active pair failed: {err}', file=sys.stderr)
        raise SystemExit(1)
