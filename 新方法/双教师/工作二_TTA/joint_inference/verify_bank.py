#!/usr/bin/env python
"""Protocol lock and pre-GPU result-path checks for a completed support bank."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from run_eval import atomic_json, sha256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bank-dir', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    directory = Path(args.bank_dir)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    with np.load(directory / 'memory.npz', allow_pickle=False) as stored:
        memory = {k: stored[k] for k in stored.files}
    expected = set(range(manifest['num_classes']))
    assert set(memory['label'].tolist()) == expected
    assert sha256(directory / 'memory.npz') == manifest['memory_sha256']
    assert manifest['model_sha256_before'] == manifest['model_sha256_after']
    assert len(manifest['dev_scenes']) == 12
    assert set(manifest['memory_scenes']).isdisjoint(manifest['dev_scenes'])
    allowed = {}
    for entry in manifest['registration']['entries']:
        allowed.setdefault(entry['scene'], set()).add(entry['class_id'])
    class_records = []
    for c in range(manifest['num_classes']):
        mask = memory['label'] == c
        patches = np.unique(memory['patch'][mask])
        scenes = set(memory['scene'][mask].tolist())
        assert len(patches) <= 8 and int(mask.sum()) <= 128
        for p in patches:
            rows = memory['patch'] == p
            assert rows.sum() <= 16 and np.unique(memory['label'][rows]).size == 1
            assert np.unique(memory['scene'][rows]).size == 1
        if c >= manifest['num_base']:
            registered = {s for s in allowed if c in allowed[s]}
            assert scenes == registered and len(scenes) == manifest['shot']
        class_records.append(dict(class_id=c, name=manifest['class_names'][c],
                                  nodes=int(mask.sum()), patches=len(patches), scenes=sorted(scenes)))
    result = dict(status='passed', classes=class_records, nodes=len(memory['label']),
                  patches=len(np.unique(memory['patch'])), scene_count=len(manifest['memory_scenes']),
                  dev_scenes=manifest['dev_scenes'], file_sha256=manifest['memory_sha256'],
                  model_unchanged=True, regis=manifest['regis'], shot=manifest['shot'],
                  costs=manifest['timings'], memory_bytes=manifest['memory_bytes'],
                  scope='Checks completed bank artifact and provenance; does not establish method efficacy.')
    atomic_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
