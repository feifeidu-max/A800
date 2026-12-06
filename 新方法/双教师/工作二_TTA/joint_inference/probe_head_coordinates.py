#!/usr/bin/env python
"""CPU-only diagnostic: frozen head coordinates, no model forward or tuning."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def measure(feature, labels, rooms, squared_distance):
    n, classes = len(labels), 57
    matrix = np.zeros((classes, classes), dtype=np.int64)
    total, top6, class6 = np.zeros(classes, dtype=np.int64), np.zeros(classes, dtype=np.int64), np.zeros(classes, dtype=np.int64)
    norms = (feature * feature).sum(1)
    for start in range(0, n, 128):
        stop = min(start + 128, n)
        scores = feature[start:stop] @ feature.T
        if squared_distance:
            scores = 2 * scores - norms[None, :] - norms[start:stop, None]
        for j, idx in enumerate(range(start, stop)):
            eligible = rooms != rooms[idx]
            if not np.any(eligible & (labels == labels[idx])):
                continue
            row = np.where(eligible, scores[j], -np.inf)
            target = labels[idx]
            matrix[target, labels[row.argmax()]] += 1
            total[target] += 1
            selected = np.argsort(-row, kind='stable')[:6]
            top6[target] += int(target in labels[selected])
            best = np.asarray([np.max(row[labels == c]) for c in range(classes)])
            class6[target] += int(target in np.argsort(-best, kind='stable')[:6])
    nn = np.divide(matrix.diagonal(), total, out=np.zeros(classes), where=total > 0)
    six = np.divide(top6, total, out=np.zeros(classes), where=total > 0)
    csix = np.divide(class6, total, out=np.zeros(classes), where=total > 0)
    macro = {name: dict(nn_accuracy=float(nn[idx].mean()), top6_node_recall=float(six[idx].mean()),
                        top6_distinct_class_recall=float(csix[idx].mean()))
             for name, idx in (('base', slice(0, 12)), ('novel', slice(12, 57)), ('all', slice(0, 57)))}
    return dict(macro=macro, class_nn_accuracy=nn.tolist(), class_top6_node_recall=six.tolist(),
                class_top6_distinct_class_recall=csix.tolist(), confusion=matrix.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bank-dir', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    bank, out = Path(args.bank_dir), Path(args.out)
    if out.exists():
        raise FileExistsError(str(out))
    manifest = json.loads((bank / 'manifest.json').read_text())
    assert sha(args.checkpoint) == manifest['checkpoint_sha256']
    assert sha(bank / 'memory.npz') == manifest['memory_sha256']
    with np.load(bank / 'memory.npz', allow_pickle=False) as archive:
        memory = {k: archive[k] for k in archive.files}
    key = np.asarray(['{}:{}:{}'.format(s, int(p), int(c)) for s, p, c in zip(memory['scene'], memory['point_id'], memory['label'])])
    _, keep = np.unique(key, return_index=True)
    keep.sort()
    f = memory['feat'][keep].astype(np.float32)
    y = memory['label'][keep].astype(np.int64)
    rooms = np.asarray([str(s).split('_')[0] for s in memory['scene'][keep]])
    payload = torch.load(args.checkpoint, map_location='cpu')
    state = payload['state_dict'] if 'state_dict' in payload else payload['model'] if 'model' in payload else payload
    def tensor(suffix):
        names = [k for k in state if k == suffix or k.endswith('.' + suffix)]
        assert len(names) == 1
        return state[names[0]].detach().float().numpy()
    b, n = tensor('base_proto'), tensor('novel_proto')
    assert b.shape == (12, 256) and n.shape == (45, 256)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    alpha_b = f @ b.T
    residual = f - alpha_b @ b
    alpha_n = residual @ n.T
    alpha = np.concatenate([alpha_b, alpha_n], axis=1)
    # Fixed formula: no search and no labels used to construct scales.
    center = np.median(alpha, axis=0)
    mad = np.median(np.abs(alpha - center), axis=0)
    floor = max(1e-6, float(np.median(mad)) * .01)
    scale = np.maximum(mad, floor)
    modes = dict(raw_cosine=(f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12), False),
                 signed_projection_cosine=(alpha / np.maximum(np.linalg.norm(alpha, axis=1, keepdims=True), 1e-12), False),
                 signed_projection_robust_distance=((alpha - center) / scale, True))
    results = {}
    for name, (values, distance) in modes.items():
        results[name] = measure(values.astype(np.float32), y, rooms, distance)
        print(name, json.dumps(results[name]['macro']), flush=True)
    output = dict(script_sha256=sha(__file__), checkpoint_sha256=manifest['checkpoint_sha256'],
                  memory_sha256=manifest['memory_sha256'], unique_points=len(keep),
                  projection='alpha_b=f*S_b^T; alpha_n=(f-alpha_b*S_b)*S_n^T; bases row-normalized, model untouched',
                  scaling='fixed label-free per-coordinate median/MAD over legal support bank; floor=max(1e-6,0.01*median(MAD))',
                  center=center.tolist(), scale=scale.tolist(), class_names=manifest['class_names'], results=results,
                  checks=dict(cpu_only=True, model_forward=False, parameters_modified=False, query_data_read=False),
                  limitation='Exploratory support-memory leave-physical-scene diagnostic. Selected support nodes and pretrained encoder exposure remain. These are not formal query segmentation scores and do not choose deployment parameters; robust scaling is only a fixed probe.')
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    torch.set_num_threads(4)
    main()
