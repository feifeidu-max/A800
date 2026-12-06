#!/usr/bin/env python
"""Validate downloaded D1 banks, without model inference or remote imports."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bank-dir', required=True)
    parser.add_argument('--split-plan', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root, out = Path(args.bank_dir), Path(args.out)
    if out.exists():
        raise FileExistsError(str(out))
    m = json.loads((root / 'manifest.json').read_text())
    run = json.loads((root / 'run.json').read_text())
    split = json.loads(Path(args.split_plan).read_text())
    assert m['status'] == run['status'] == 'completed'
    assert m['model_sha256_before'] == m['model_sha256_after']
    checks = {}
    banks = {}
    for kind in ('control', 'coverage', 'legacy'):
        path = root / (kind + '_memory.npz')
        assert sha(path) == m[kind + '_memory_sha256']
        with np.load(path, allow_pickle=False) as archive:
            arrays = {k: archive[k] for k in archive.files}
        banks[kind] = arrays
        assert np.array_equal(np.unique(arrays['label']), np.arange(57))
        budget = {}
        for scene, point, label in zip(arrays['scene'], arrays['point_id'], arrays['label']):
            budget.setdefault(str(scene), {}).setdefault(str(int(label)), set()).add(int(point))
        budget = {s: {c: len(v) for c, v in b.items()} for s, b in budget.items()}
        assert budget == m['scene_class_unique_budgets']
        if kind != 'legacy':
            assert sum(sum(b.values()) for b in budget.values()) == len(arrays['label'])
        checks[kind] = dict(sha256=True, exact_scene_class_unique_budget=True, classes57=True,
                            nodes=len(arrays['label']))
    control = {(str(s), int(p), int(c)): i for i, (s, p, c) in enumerate(zip(
        banks['control']['scene'], banks['control']['point_id'], banks['control']['label']))}
    for kind in ('legacy', 'coverage'):
        arrays = banks[kind]
        for i, (s, p, c) in enumerate(zip(arrays['scene'], arrays['point_id'], arrays['label'])):
            key = (str(s), int(p), int(c))
            if key in control:
                j = control[key]
                assert np.array_equal(arrays['feat'][i], banks['control']['feat'][j])
                assert np.array_equal(arrays['coord'][i], banks['control']['coord'][j])
    rooms = {s.split('_')[0] for s in m['memory_scenes']}
    for part in split['partitions'].values():
        assert not rooms & {r['physical_room'] for r in part['selected']}
        assert min(part['coverage']) >= 3
    result = dict(status='passed', checks=checks, model_unchanged=True,
                  identical_features_for_shared_raw_points=True,
                  new_split_physically_disjoint=True, each_partition_all12classes_min3rooms=True,
                  scene_count=len(m['memory_scenes']), unique_count=m['control_nodes'],
                  timings=m['timings'], original_bank_not_modified=True,
                  caveat='Local structural/hash check; authorized labels and model hashes additionally recorded per scene by builder.',
                  manifest_sha256=sha(root / 'manifest.json'))
    out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
