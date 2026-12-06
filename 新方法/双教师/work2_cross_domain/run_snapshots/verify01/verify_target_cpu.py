"""Read-only CPU smoke of target authorization boundary on real .npy files."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

import numpy as np

_spec = importlib.util.spec_from_file_location('target_boundary', Path(__file__).with_name('target_data.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--protocol', required=True)
    ap.add_argument('--registration', required=True)
    ap.add_argument('--train-split', required=True)
    ap.add_argument('--val-split', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    protocol = json.loads(Path(args.protocol).read_text(encoding='utf-8'))
    registration = json.loads(Path(args.registration).read_text(encoding='utf-8'))
    train = Path(args.train_split).read_text().splitlines()
    val = Path(args.val_split).read_text().splitlines()
    data = _mod.TargetDataBoundary(args.root, protocol, registration, train, val)
    selected = registration['entries'][0]
    opened = []
    original_load = np.load
    permitted_label = (Path(args.root) / selected['relative_path'] / 'segment.npy').resolve()
    allow_label = [False]
    def guarded_load(path, *pos, **kw):
        resolved = Path(path).resolve()
        opened.append(str(resolved))
        if resolved.name == 'segment.npy' and (not allow_label[0] or resolved != permitted_label):
            raise AssertionError('Unauthorized label read: ' + str(resolved))
        return original_load(path, *pos, **kw)
    np.load = guarded_load
    start = time.perf_counter()
    try:
        unlabelled = data.load_unlabelled_train(selected['relative_path'])
        geometry_hash = hashlib.sha256(unlabelled['coord'].tobytes()).hexdigest()
        n = len(unlabelled['coord'])
        del unlabelled
        allow_label[0] = True
        support = data.load_support(selected['relative_path'], selected['raw_class_id'])
        allow_label[0] = False
        target = support['support_target']
        assert set(np.unique(target).tolist()).issubset({-1, selected['internal_class_id']})
        assert len(target) == n
        assert geometry_hash == hashlib.sha256(support['coord'].tobytes()).hexdigest()
        assert np.array_equal(support['point_id'], np.arange(n))
        support_positive = int((target >= 0).sum())
        del target, support
        # Header-only metadata for one original evaluation scene; no GT read.
        query_scene = val[0]
        query_path = data._path('val/' + query_scene, 'val')
        query_shapes = {}
        for name in ('coord', 'color', 'normal'):
            values = np.load(query_path / (name + '.npy'), mmap_mode='r', allow_pickle=False)
            query_shapes[name] = dict(shape=list(values.shape), dtype=str(values.dtype))
            assert values.ndim == 2 and values.shape[1] == 3
            assert np.isfinite(values[:min(16, len(values))]).all()
            del values
    finally:
        np.load = original_load
    result = dict(status='passed', device='CPU only', model_forward=False,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        protocol_sha256=protocol['protocol_sha256'], registration_sha256=registration['manifest_sha256'],
        support_entry=selected, support_points=n, authorized_positive_points=support_positive,
        support_geometry_identical_to_unlabelled=True, support_only_registered_class=True,
        original_point_ids=True, query_scene=query_scene, query_geometry_header=query_shapes,
        query_gt_loaded=False, opened_paths=opened, elapsed_seconds=time.perf_counter()-start,
        limitation='One real support block fully checked; one query geometry header sampled. No model or performance evidence.')
    out = Path(args.out)
    if out.exists():
        raise FileExistsError('Refuse overwrite of CPU smoke evidence')
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
