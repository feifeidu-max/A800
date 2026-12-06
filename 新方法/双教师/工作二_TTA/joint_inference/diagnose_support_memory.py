#!/usr/bin/env python
"""Inspect legal support-memory retrieval, excluding each query's physical room."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bank-dir', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    bank, out = Path(args.bank_dir), Path(args.out)
    if out.exists():
        raise FileExistsError(str(out))
    manifest = json.loads((bank / 'manifest.json').read_text())
    assert sha(bank / 'memory.npz') == manifest['memory_sha256']
    with np.load(bank / 'memory.npz', allow_pickle=False) as archive:
        memory = {k: archive[k] for k in archive.files}
    # Overlapping patches may contain the same raw point. Diagnose unique points.
    keys = np.asarray(['{}:{}:{}'.format(s, int(p), int(c)) for s, p, c in zip(memory['scene'], memory['point_id'], memory['label'])])
    _, keep = np.unique(keys, return_index=True)
    keep.sort()
    feature = memory['feat'][keep].astype(np.float32)
    feature /= np.maximum(np.linalg.norm(feature, axis=1, keepdims=True), 1e-12)
    label = memory['label'][keep].astype(np.int64)
    scene = memory['scene'][keep].astype(str)
    room = np.asarray([s.split('_')[0] for s in scene])
    classes = manifest['num_classes']
    names = manifest['class_names']
    counts = {key: np.zeros(classes, dtype=np.int64) for key in
              ('queries', 'positive_available', 'two_positive_rooms_available', 'nn_correct',
               'top6_node_trueclass', 'top6_distinct_trueclass', 'distinct_classes_in_top6',
               'negative_outranks_positive', 'same_scan_nn_correct', 'same_scan_valid',
               'second_positive_beats_best_negative', 'second_positive_valid')}
    cm = np.zeros((classes, classes), dtype=np.int64)
    true_margin = [[] for _ in range(classes)]
    room_counts = [len(np.unique(room[label == c])) for c in range(classes)]
    for start in range(0, len(keep), 128):
        stop = min(start + 128, len(keep))
        scores = feature[start:stop] @ feature.T
        scores[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        for rowidx, idx in enumerate(range(start, stop)):
            y = label[idx]
            counts['queries'][y] += 1
            values = scores[rowidx]
            not_scan = scene != scene[idx]
            if np.any(not_scan):
                scan_nn = np.argmax(np.where(not_scan, values, -np.inf))
                counts['same_scan_valid'][y] += 1
                counts['same_scan_nn_correct'][y] += int(label[scan_nn] == y)
            eligible = room != room[idx]
            values = np.where(eligible, values, -np.inf)
            pos = (label == y) & eligible
            if not pos.any():
                continue
            counts['positive_available'][y] += 1
            pred = int(label[np.argmax(values)])
            cm[y, pred] += 1
            counts['nn_correct'][y] += int(pred == y)
            top6 = np.argsort(-values, kind='stable')[:6]
            top_labels = label[top6]
            counts['top6_node_trueclass'][y] += int(y in top_labels)
            counts['distinct_classes_in_top6'][y] += len(np.unique(top_labels))
            class_best = np.asarray([np.max(values[label == c]) for c in range(classes)])
            top_classes = np.argsort(-class_best, kind='stable')[:6]
            counts['top6_distinct_trueclass'][y] += int(y in top_classes)
            p = float(np.max(values[pos]))
            n = float(np.max(values[(label != y) & eligible]))
            true_margin[y].append(p - n)
            counts['negative_outranks_positive'][y] += int(n > p)
            other_rooms = np.unique(room[pos])
            if len(other_rooms) >= 2:
                counts['two_positive_rooms_available'][y] += 1
                scene_best = sorted([float(np.max(values[pos & (room == rr)])) for rr in other_rooms], reverse=True)
                counts['second_positive_valid'][y] += 1
                counts['second_positive_beats_best_negative'][y] += int(scene_best[1] > n)
    result_classes = []
    for c in range(classes):
        row = dict(class_id=c, name=names[c], is_base=c < 12, independent_support_rooms=room_counts[c],
                   **{key: int(value[c]) for key, value in counts.items()})
        valid = counts['positive_available'][c]
        for key in ('nn_correct', 'top6_node_trueclass', 'top6_distinct_trueclass', 'negative_outranks_positive'):
            row[key + '_rate'] = float(counts[key][c] / valid) if valid else None
        row['mean_classes_in_top6_nodes'] = float(counts['distinct_classes_in_top6'][c] / valid) if valid else None
        row['true_positive_minus_best_negative_quantiles'] = np.quantile(true_margin[c], [.1, .5, .9]).tolist() if true_margin[c] else None
        row['common_wrong_classes'] = [dict(name=names[k], count=int(cm[c, k])) for k in np.argsort(-cm[c], kind='stable') if k != c and cm[c, k] > 0][:5]
        result_classes.append(row)
    macro = {}
    for group, ids in (('base', range(12)), ('novel', range(12, classes)), ('all', range(classes))):
        selected = [result_classes[c] for c in ids if result_classes[c]['positive_available'] > 0]
        macro[group] = {key: float(np.mean([r[key] for r in selected])) for key in
                        ('nn_correct_rate', 'top6_node_trueclass_rate', 'top6_distinct_trueclass_rate',
                         'mean_classes_in_top6_nodes', 'negative_outranks_positive_rate')}
    output = dict(created_unix=time.time(), script_sha256=sha(__file__), bank_sha256=sha(bank / 'memory.npz'),
                  stored_nodes=len(memory['label']), unique_scene_point_class_nodes=len(keep),
                  duplicate_patch_occurrences=len(memory['label']) - len(keep),
                  macro=macro, classes=result_classes, confusion=cm.tolist(),
                  limitation='Support-memory self-diagnosis with held-out physical room; encoder saw support during training and nodes were selected from these masks. This is neither query accuracy nor an unseen-encoder estimate. No new model, parameters or prediction method is selected.',
                  positive_and_negative_policy='Only actually authorized positive-class nodes; other known classes are negatives, ignore never becomes negative.',
                  no_gpu=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: output[k] for k in ('stored_nodes', 'unique_scene_point_class_nodes', 'duplicate_patch_occurrences', 'macro')}, indent=2))


if __name__ == '__main__':
    main()
