#!/usr/bin/env python
"""Post-evaluation diagnosis of saved decisions; never proposes new predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


ARMS = ('baseline', 'knn', 'no_structure', 'fixed', 'joint', 'shuffled')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def summarize(bucket):
    result = {k: int(v) for k, v in bucket.items()}
    n = result['points']
    result['baseline_accuracy'] = result['baseline_correct'] / n if n else None
    result['joint_accuracy'] = result['joint_correct'] / n if n else None
    result['net_correction'] = result['corrected'] - result['damaged']
    result['correction_precision'] = result['corrected'] / (result['corrected'] + result['damaged']) if result['corrected'] + result['damaged'] else None
    return result


def accumulate(bucket, mask, y, base, joint):
    bucket['points'] += np.count_nonzero(mask)
    bucket['baseline_correct'] += np.count_nonzero(mask & (base == y))
    bucket['joint_correct'] += np.count_nonzero(mask & (joint == y))
    bucket['corrected'] += np.count_nonzero(mask & (base != y) & (joint == y))
    bucket['damaged'] += np.count_nonzero(mask & (base == y) & (joint != y))
    bucket['wrong_to_wrong'] += np.count_nonzero(mask & (base != y) & (joint != y) & (base != joint))


def fresh_bucket():
    return dict(points=0, baseline_correct=0, joint_correct=0, corrected=0, damaged=0, wrong_to_wrong=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs-root', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root, data, out = Path(args.runs_root), Path(args.data_root), Path(args.out)
    if out.exists():
        raise FileExistsError(str(out))
    run, frozen, bank = load(root / 'test/run.json'), load(root / 'frozen_settings.json'), load(root / 'bank_k5r1/manifest.json')
    assert run['status'] == 'completed'
    names, seeds = run['class_names'], run['seeds']
    classes = len(names)
    lookup = np.full(201, -1, dtype=np.int64)
    for row in bank['classes']:
        lookup[row['raw_class_id']] = row['class_id']
    kinds = ('joint_changed', 'joint_changed_agrees_best_fixed', 'joint_changed_disagrees_best_fixed',
             'joint_changed_agrees_best_knn', 'joint_changed_disagrees_best_knn',
             'joint_changed_agrees_shuffled', 'joint_changed_disagrees_shuffled',
             'accepted_unchanged', 'joint_base_to_novel', 'joint_novel_to_base',
             'joint_novel_to_novel', 'joint_base_to_base')
    buckets = {sd: {name: fresh_bucket() for name in kinds} for sd in seeds}
    pair_tables = {sd: {kind: np.zeros((classes, classes), dtype=np.int64)
                        for kind in ('corrected', 'damaged', 'wrong_to_wrong')}
                   for sd in seeds}
    per_target = {sd: {kind: np.zeros(classes, dtype=np.int64)
                      for kind in ('points', 'corrected', 'damaged', 'baseline_correct', 'joint_correct')}
                  for sd in seeds}
    per_scene = []
    for index, scene in enumerate(run['scenes']):
        raw = np.load(data / 'val' / scene / 'segment200.npy', allow_pickle=False).reshape(-1)
        y = np.full(raw.shape, -1, dtype=np.int64)
        legal = (raw >= 0) & (raw < len(lookup))
        y[legal] = lookup[raw[legal].astype(np.int64)]
        valid = y >= 0
        for seed in seeds:
            records, arrays = {}, {}
            for tag in sorted(set(frozen['chosen'][arm] for arm in ARMS)):
                stem = '{}__seed{}__{}'.format(scene, seed, tag)
                row = load(root / 'test/scenes' / (stem + '.json'))
                assert sha(row['prediction_path']) == row['prediction_sha256']
                with np.load(row['prediction_path'], allow_pickle=False) as archive:
                    arrays[tag] = {k: archive[k] for k in archive.files}
                records[tag] = row
            preds = {arm: arrays[frozen['chosen'][arm]][arm].astype(np.int64) for arm in ARMS}
            base, joint = preds['baseline'], preds['joint']
            assert all(np.array_equal(z['baseline'], base) for z in arrays.values())
            accepted = arrays[frozen['chosen']['joint']]['accepted__joint'].astype(bool)
            changed = valid & (joint != base)
            masks = dict(joint_changed=changed,
                         accepted_unchanged=valid & accepted & (joint == base),
                         joint_base_to_novel=changed & (base < 12) & (joint >= 12),
                         joint_novel_to_base=changed & (base >= 12) & (joint < 12),
                         joint_novel_to_novel=changed & (base >= 12) & (joint >= 12),
                         joint_base_to_base=changed & (base < 12) & (joint < 12))
            for arm in ('fixed', 'knn', 'shuffled'):
                qualifier = 'best_' if arm != 'shuffled' else ''
                same = joint == preds[arm]
                masks['joint_changed_agrees_' + qualifier + arm] = changed & same
                masks['joint_changed_disagrees_' + qualifier + arm] = changed & ~same
            for name, mask in masks.items():
                accumulate(buckets[seed][name], mask, y, base, joint)
            truth_masks = dict(corrected=changed & (joint == y), damaged=changed & (base == y),
                               wrong_to_wrong=changed & (base != y) & (joint != y))
            for name, mask in truth_masks.items():
                pair_tables[seed][name] += np.bincount(base[mask] * classes + joint[mask], minlength=classes * classes).reshape(classes, classes)
            target_masks = dict(points=valid, corrected=truth_masks['corrected'], damaged=truth_masks['damaged'],
                                baseline_correct=valid & (base == y), joint_correct=valid & (joint == y))
            for name, mask in target_masks.items():
                per_target[seed][name] += np.bincount(y[mask], minlength=classes)
            diagnostic = fresh_bucket()
            accumulate(diagnostic, changed, y, base, joint)
            diagnostic.update(scene=scene, seed=seed)
            per_scene.append({k: int(v) if isinstance(v, np.integer) else v for k, v in diagnostic.items()})
        if (index + 1) % 50 == 0 or index + 1 == len(run['scenes']):
            print('diagnosed saved scenes: {}/{}'.format(index + 1, len(run['scenes'])), flush=True)
    transitions, byclass = {}, {}
    for seed in seeds:
        transitions[seed] = {}
        for kind, table in pair_tables[seed].items():
            order = np.argsort(-table.ravel(), kind='stable')
            transitions[seed][kind] = [dict(before=names[k // classes], after=names[k % classes], points=int(table.ravel()[k]))
                                       for k in order[:20] if table.ravel()[k] > 0]
        byclass[seed] = [dict(class_id=idx, name=name, is_base=idx < 12,
                              **{k: int(v[idx]) for k, v in per_target[seed].items()}) for idx, name in enumerate(names)]
    result = dict(created_unix=time.time(), script_sha256=sha(__file__),
                  source_run_sha256=sha(root / 'test/run.json'),
                  scope='Saved formal predictions only; best settings fixed before formal test.',
                  purpose='Descriptive failure analysis. No new prediction, threshold selection, oracle method or performance claim.',
                  checks=dict(prediction_hashes=True, shared_baselines=True, gpu_inference=False, parameters_changed=False),
                  bucket_definitions='All buckets use valid GT points. Agreement is equality of already frozen method predictions; diagnostic only.',
                  buckets={seed: {k: summarize(v) for k, v in group.items()} for seed, group in buckets.items()},
                  top_transitions=transitions, per_target_class=byclass, per_scene=per_scene,
                  limitations=['No candidate assignments, query probabilities or cross-scene support distances in saved predictions; their causal hypotheses remain untested.',
                               'Agreement-based subsets are correlated predictions, not independent support witnesses or a validated selector.',
                               'Ground truth used only after stored inference, for diagnosis, never as an input to the proposed deployable algorithm.'])
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(out=str(out), buckets=result['buckets'], top_harm={s: transitions[s]['damaged'][:5] for s in seeds}), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
