#!/usr/bin/env python
"""Paired evaluation with prediction-before-GT and a base-only development stage."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
try:
    import resource
except ImportError:
    resource = None
import time

import numpy as np

ARMS = ('baseline', 'knn', 'graph', 'no_structure', 'fixed', 'joint', 'shuffled')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(str(tmp), str(path))


def arrays_sha(values):
    digest = hashlib.sha256()
    for key in sorted(values):
        val = np.ascontiguousarray(values[key])
        digest.update(key.encode())
        digest.update(str(val.dtype).encode())
        digest.update(str(val.shape).encode())
        digest.update(val.tobytes())
    return digest.hexdigest()


def confusion(pred, target, classes):
    pred, target = np.asarray(pred), np.asarray(target)
    if pred.shape != target.shape:
        raise AssertionError('Prediction/GT point count mismatch')
    if not np.all((pred >= 0) & (pred < classes)):
        raise AssertionError('Prediction out of range')
    valid = (target >= 0) & (target < classes)
    return np.bincount(target[valid] * classes + pred[valid],
                       minlength=classes * classes).reshape(classes, classes)


def summarize_confusion(cm, num_base):
    inter = np.diag(cm)
    target, output = cm.sum(1), cm.sum(0)
    union = target + output - inter
    iou = inter / np.maximum(union, 1e-10)
    base = float(iou[:num_base].mean())
    novel = float(iou[num_base:].mean()) if num_base < len(iou) else 0.0
    hm = 2 * base * novel / max(base + novel, 1e-10)
    return dict(base=100 * base, novel=100 * novel, hm=100 * hm,
                miou=100 * float(iou.mean()), iou=(100 * iou).tolist(),
                intersection=inter.tolist(), union=union.tolist(), target=target.tolist(),
                evaluated_points=int(cm.sum()))


def transition(pred, baseline, target, num_base, classes):
    valid = (target >= 0) & (target < classes)
    old, new, gt = baseline[valid], pred[valid], target[valid]
    changed = old != new
    groups = old >= num_base
    newgroups = new >= num_base
    return dict(corrected=int(((old != gt) & (new == gt)).sum()),
                damaged=int(((old == gt) & (new != gt)).sum()),
                changed=int(changed.sum()), valid_points=int(len(gt)),
                base_to_novel=int((changed & ~groups & newgroups).sum()),
                novel_to_base=int((changed & groups & ~newgroups).sum()),
                novel_to_novel=int((changed & groups & newgroups).sum()))


def record_result(outdir, scene, seed, tag, result, labels_loader, classes, num_base,
                  base_only=False, extraction=None):
    """Save predictions first. Only this evaluator invokes labels_loader afterwards."""
    safe_scene = scene.replace('/', '__')
    stem = '%s__seed%d__%s' % (safe_scene, seed, tag)
    predfile = Path(outdir) / 'predictions' / (stem + '.npz')
    predfile.parent.mkdir(parents=True, exist_ok=True)
    predictions = {k: np.asarray(v, dtype=np.int64)
                   for k, v in result['predictions'].items()}
    if 'baseline' not in predictions:
        raise AssertionError('Baseline missing')
    saved = {k: v.astype(np.uint8) for k, v in predictions.items()}
    masks = result.get('accept_masks', {})
    for arm, mask in masks.items():
        mask = np.asarray(mask, dtype=bool)
        if arm not in predictions or mask.shape != predictions[arm].shape:
            raise AssertionError('Acceptance mask alignment mismatch')
        saved['accepted__' + arm] = mask
    tmp = predfile.with_suffix('.tmp.npz')
    np.savez_compressed(str(tmp), **saved)
    os.replace(str(tmp), str(predfile))
    prediction_hash = sha256(predfile)
    target = np.asarray(labels_loader(), dtype=np.int64)
    if base_only:
        target = np.where((target >= 0) & (target < num_base), target, -1)
    cms = {a: confusion(p, target, classes) for a, p in predictions.items()}
    transitions = {a: transition(p, predictions['baseline'], target, num_base, classes)
                   for a, p in predictions.items()}
    accepted = {}
    valid = (target >= 0) & (target < classes)
    for arm, mask in masks.items():
        mask = np.asarray(mask, dtype=bool) & valid
        pred = predictions[arm]
        base = predictions['baseline']
        accepted[arm] = dict(valid_accepted_points=int(mask.sum()),
                            correct_before=int((mask & (base == target)).sum()),
                            correct_after=int((mask & (pred == target)).sum()),
                            corrected=int((mask & (base != target) & (pred == target)).sum()),
                            damaged=int((mask & (base == target) & (pred != target)).sum()))
    stats = dict(scene=scene, seed=seed, tag=tag, base_only=base_only,
                 n_points=int(len(target)), prediction_path=str(predfile),
                 prediction_sha256=prediction_hash, gt_loaded_after_prediction=True,
                 confusion={a: v.tolist() for a, v in cms.items()}, transitions=transitions,
                 acceptance_metrics=accepted,
                 diagnostics=result.get('diagnostics', {}), timings=result.get('timings', {}),
                 checks=result.get('checks', {}), extraction=extraction or {})
    atomic_json(Path(outdir) / 'scenes' / (stem + '.json'), stats)
    return stats


def aggregate(records, num_base):
    groups = {}
    for rec in records:
        key = '%s_seed%d' % (rec['tag'], rec['seed'])
        groups.setdefault(key, []).append(rec)
    summary = {}
    for key, rows in groups.items():
        arms = rows[0]['confusion']
        metrics = {}
        for arm in arms:
            cm = sum(np.asarray(row['confusion'][arm], dtype=np.int64) for row in rows)
            value = summarize_confusion(cm, num_base)
            value['transitions'] = {k: sum(row['transitions'][arm][k] for row in rows)
                                    for k in rows[0]['transitions'][arm]}
            overhead = [float(row['timings'].get(arm, 0.0)) for row in rows]
            value['module_seconds_total'] = float(sum(overhead))
            value['module_seconds_p50'] = float(np.percentile(overhead, 50))
            value['module_seconds_p95'] = float(np.percentile(overhead, 95))
            if arm in rows[0].get('acceptance_metrics', {}):
                value['acceptance_metrics'] = {
                    k: sum(row['acceptance_metrics'][arm][k] for row in rows)
                    for k in rows[0]['acceptance_metrics'][arm]}
            value['accepted_points'] = sum(int(row['diagnostics'].get(arm, {}).get(
                'accept_points', 0)) for row in rows)
            value['null_points'] = sum(int(row['diagnostics'].get(arm, {}).get(
                'null_points', 0)) for row in rows)
            metrics[arm] = value
        summary[key] = dict(scenes=len(rows), metrics=metrics)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config-file', required=True)
    ap.add_argument('--weight', required=True)
    ap.add_argument('--bank-dir', required=True)
    ap.add_argument('--settings', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--stage', choices=('dev', 'test', 'smoke'), required=True)
    ap.add_argument('--seeds', default='20261106,20261107')
    ap.add_argument('--max-scenes', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('7', 'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f'):
        raise RuntimeError('Run only on the authorized GPU 7')
    from feature_io import FrozenExtractor
    from joint_solver import infer_variants
    import torch
    torch.set_num_threads(4)
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(Path(args.bank_dir) / 'manifest.json', encoding='utf-8') as stream:
        manifest = json.load(stream)
    with open(args.settings, encoding='utf-8') as stream:
        specification = json.load(stream)
    if args.stage == 'test':
        for key, actual in (('bank_sha256', sha256(Path(args.bank_dir) / 'memory.npz')),
                            ('manifest_sha256', sha256(Path(args.bank_dir) / 'manifest.json')),
                            ('checkpoint_sha256', sha256(args.weight)),
                            ('config_sha256', sha256(args.config_file))):
            if specification.get(key) != actual:
                raise RuntimeError('Frozen development/test resource mismatch: ' + key)
    with np.load(Path(args.bank_dir) / 'memory.npz', allow_pickle=False) as data:
        memory = {k: data[k] for k in data.files}
    memory_before = arrays_sha(memory)
    seeds = [int(x) for x in args.seeds.split(',')]
    extractor = FrozenExtractor(args.config_file, args.weight, args.device, seed=seeds[0])
    initial_model_hash = extractor.sha256_model()
    classes, num_base = len(extractor.class_names), int(extractor.num_base)
    bindings = {
        'checkpoint_sha256': extractor.checkpoint_sha256,
        'config_sha256': extractor.config_sha256,
        'registration_sha256': extractor.support_manifest['sha256'],
        'class_names': extractor.class_names,
        'regis': extractor.regis,
        'shot': extractor.shot,
        'num_classes': classes,
        'num_base': num_base,
        'source_sha256': extractor.source_sha256,
        'model_sha256_before': initial_model_hash,
        'model_sha256_after': initial_model_hash,
    }
    for field, actual in bindings.items():
        if manifest.get(field) != actual:
            raise RuntimeError('Support bank/extractor mismatch: ' + field)
    if manifest.get('memory_sha256') != sha256(Path(args.bank_dir) / 'memory.npz'):
        raise RuntimeError('Support bank content does not match its manifest')
    if set(manifest['memory_scenes']) & set(manifest['dev_scenes']):
        raise RuntimeError('Memory/development scene overlap')
    if len(set(seeds)) != len(seeds):
        raise RuntimeError('Inference seeds must be distinct')
    if args.stage == 'dev':
        scenes = list(manifest['dev_scenes'])
        split = 'train'
        memory = {k: v[np.asarray(memory['label']) < num_base]
                  for k, v in memory.items()}
        configs = specification['candidates']
    elif args.stage == 'test':
        if not specification.get('frozen_before_test'):
            raise RuntimeError('Formal evaluation requires frozen base-development settings')
        scenes = list(extractor.list_scenes('val'))
        split = 'val'
        configs = specification['configs']
    else:
        scenes = list(manifest['dev_scenes'])[:1]
        split = 'train'
        configs = specification.get('candidates', specification.get('configs'))[:1]
    if args.max_scenes:
        scenes = scenes[:args.max_scenes]
    inference_memory_hash = arrays_sha(memory)
    started = time.time()
    runinfo = dict(stage=args.stage, config_sha256=sha256(args.config_file),
                   checkpoint_sha256=sha256(args.weight), settings_sha256=sha256(args.settings),
                   bank_sha256=sha256(Path(args.bank_dir) / 'memory.npz'),
                   manifest_sha256=sha256(Path(args.bank_dir) / 'manifest.json'),
                   model_before_sha256=initial_model_hash, class_names=extractor.class_names,
                   num_base=num_base, scenes=scenes, seeds=seeds, gpu='7',
                   started_unix=started, specification=specification)
    code_identity = ('feature_io.py', 'joint_solver.py', 'run_eval.py', 'build_memory.py')
    runinfo['source_sha256'] = {name: sha256(Path(__file__).parent / name) for name in code_identity}
    run_path = outdir / 'run.json'
    if run_path.exists():
        old = json.loads(run_path.read_text(encoding='utf-8'))
        for field in ('config_sha256', 'checkpoint_sha256', 'settings_sha256', 'bank_sha256',
                      'manifest_sha256', 'source_sha256', 'scenes', 'seeds'):
            if old[field] != runinfo[field]:
                raise RuntimeError('Refuse mixed resume: ' + field)
        runinfo['started_unix'] = old['started_unix']
    else:
        atomic_json(run_path, runinfo)
    records = []
    for seed in seeds:
        extractor.seed = seed
        for index, scene in enumerate(scenes):
            safe_scene = scene.replace('/', '__')
            paths = [outdir / 'scenes' / ('%s__seed%d__%s.json' %
                     (safe_scene, seed, item['name'])) for item in configs]
            if all(p.exists() for p in paths):
                rows = [json.loads(p.read_text(encoding='utf-8')) for p in paths]
                if all(sha256(row['prediction_path']) == row['prediction_sha256'] for row in rows):
                    records.extend(rows)
                    continue
                raise RuntimeError('Resume prediction hash mismatch')
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            features = extractor.extract_scene(scene, split=split)
            torch.cuda.synchronize()
            extraction_seconds = time.perf_counter() - t0
            extraction = dict(seconds=extraction_seconds, timings=features.get('timings', {}),
                              checks=features.get('checks', {}))
            clean = {key: features[key] for key in ('coord', 'feat', 'prob', 'point_id')}
            if set(clean) != {'coord', 'feat', 'prob', 'point_id'}:
                raise AssertionError('Query whitelist failed')
            if not np.array_equal(clean['point_id'], np.arange(len(clean['coord']))):
                raise AssertionError('Original point indexing required')
            inputs_before = arrays_sha(clean)
            for item in configs:
                setting = dict(item['settings'])
                if 'arms' in item:
                    setting['arms'] = list(item['arms'])
                setting['shuffle_seed'] = seed
                result = infer_variants(clean['coord'], clean['feat'], clean['prob'],
                                        memory, setting, device=args.device)
                if 'baseline' not in result['predictions']:
                    result['predictions']['baseline'] = clean['prob'].argmax(1)
                if not np.array_equal(result['predictions']['baseline'], clean['prob'].argmax(1)):
                    raise AssertionError('Baseline differs from shared forward')
                if arrays_sha(clean) != inputs_before:
                    raise AssertionError('Inference mutated source inputs')
                extraction['peak_gpu_bytes'] = int(torch.cuda.max_memory_allocated())
                extraction['max_rss_kb'] = (int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                                            if resource is not None else None)
                loader = (lambda sc=scene: extractor.load_authorized_support_labels(
                    sc, allowed_class_ids=[], allow_base=True)) if args.stage in ('dev', 'smoke') else (
                    lambda sc=scene: extractor.load_eval_labels(sc, split=split))
                row = record_result(outdir, scene, seed, item['name'], result, loader,
                                    classes, num_base, base_only=args.stage in ('dev', 'smoke'),
                                    extraction=extraction)
                records.append(row)
            atomic_json(outdir / 'summary.partial.json', aggregate(records, num_base))
            atomic_json(outdir / 'progress.json', dict(seed=seed, scene=scene, index=index + 1,
                        total=len(scenes), elapsed_seconds=time.time() - started, stage=args.stage))
            print('[%s] seed=%d scene=%d/%d %s encoding=%.2fs' %
                  (args.stage, seed, index + 1, len(scenes), scene, extraction_seconds), flush=True)
            del features, clean
    final_hash = extractor.sha256_model()
    if final_hash != initial_model_hash:
        raise AssertionError('Model or buffers changed during inference')
    if arrays_sha(memory) != inference_memory_hash:
        raise AssertionError('Memory mutated')
    runinfo.update(model_after_sha256=final_hash, model_unchanged=True,
                   completed_unix=time.time(), elapsed_seconds=time.time() - started,
                   records=len(records), status='completed')
    atomic_json(outdir / 'summary.json', aggregate(records, num_base))
    atomic_json(run_path, runinfo)
    print('[completed] %s %d records' % (args.stage, len(records)), flush=True)


if __name__ == '__main__':
    main()
