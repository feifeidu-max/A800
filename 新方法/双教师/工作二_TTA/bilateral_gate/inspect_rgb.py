#!/usr/bin/env python3
"""Inspect only fixed-plan raw RGB schema and old graph member names."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene-plan', type=Path, required=True)
    parser.add_argument('--graph-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if sha(args.scene_plan) != 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a':
        raise ValueError('fixed scene plan changed')
    plan = json.loads(args.scene_plan.read_text(encoding='utf-8'))
    records = []
    for row in plan['scenes']:
        path = Path(row['geometry']['color']['path'])
        if sha(path) != row['geometry']['color']['sha256']:
            raise ValueError('fixed raw RGB identity changed')
        rgb = np.load(path, allow_pickle=False)
        if rgb.ndim != 2 or rgb.shape[1] != 3 or rgb.dtype not in (np.dtype('uint8'), np.dtype('float32')):
            raise ValueError('unexpected raw RGB schema')
        if not np.isfinite(rgb).all() or np.min(rgb) < 0 or np.max(rgb) > 255:
            raise ValueError('raw RGB outside fixed 0..255 scale')
        records.append(dict(scene=row['scene'], shape=list(rgb.shape), dtype=str(rgb.dtype),
                            minimum=float(rgb.min()), maximum=float(rgb.max()),
                            integer_values=bool(np.all(rgb == np.floor(rgb))), sha256=sha(path)))
    first = args.graph_root / ('graph_' + plan['scenes'][0]['scene'] + '.npz')
    with np.load(first, allow_pickle=False) as data:
        members = {name: dict(shape=list(data[name].shape), dtype=str(data[name].dtype))
                   for name in data.files if name in ('inverse', 'node_count', 'csr_indptr', 'csr_indices', 'csr_weight', 'isolated_mask')}
    result = dict(raw_rgb_scale='0..255 without NormalizeColor; divide by 255 once',
                  records=records, first_graph_members=members, labels_read=False)
    with args.out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
