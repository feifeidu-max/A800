#!/usr/bin/env python
"""Real-data P0 check: native geometry equivalence, label-free extraction and identity."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from feature_io import FrozenExtractor, query_model_input, stable_seed
from run_eval import atomic_json, arrays_sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config-file', required=True)
    ap.add_argument('--weight', required=True)
    ap.add_argument('--scene', default='scene0000_00')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '7'
    ex = FrozenExtractor(args.config_file, args.weight, seed=20261106)
    before = ex.sha256_model()
    from pointcept.datasets import build_dataset
    import torch
    torch.set_num_threads(4)
    import copy
    cfg = copy.deepcopy(dict(ex.cfg.data.test))
    cfg.update(split='train', cache=False, loop=1, data_root=str(ex.data_root))
    native = build_dataset(cfg)
    idx = [Path(p).name for p in native.data_list].index(args.scene)
    seed = stable_seed(ex.seed, 'train', args.scene)
    with ex._rng(seed):
        actual = native.prepare_test_data(idx)
    with ex._rng(seed):
        safe_ds = ex._dataset('train')
        clean = safe_ds.prepare_test_data(safe_ds.scene_to_idx[args.scene])
    assert len(actual['fragment_list']) == len(clean['fragment_list'])
    fields = ('coord', 'grid_coord', 'index', 'feat', 'offset', 'color')
    for native_frag, clean_frag in zip(actual['fragment_list'], clean['fragment_list']):
        for key in fields:
            if key in native_frag or key in clean_frag:
                a, b = native_frag[key], clean_frag[key]
                if isinstance(a, torch.Tensor):
                    assert torch.equal(a, b), key
                else:
                    assert np.array_equal(a, b), key
    assert np.all(np.asarray(clean['segment']) == -1)
    fragment_count = len(clean['fragment_list'])
    del actual, clean, native
    t0 = time.perf_counter()
    features = ex.extract_scene(args.scene, split='train')
    assert np.array_equal(features['point_id'], np.arange(len(features['coord'])))
    assert features['checks']['query_gt_loaded'] is False
    assert features['checks']['same_forward']
    assert np.allclose(features['prob'].sum(1), 1, atol=1e-5)
    assert np.isfinite(features['feat']).all()
    after = ex.sha256_model()
    assert before == after
    result = dict(status='passed', scene=args.scene, split='train',
                  official_realGT_vs_ignore_geometry_equal=True,
                  official_fragment_count=fragment_count,
                  model_before=before, model_after=after, model_unchanged=before == after,
                  raw_points=len(features['coord']), shape_feature=list(features['feat'].shape),
                  shape_probability=list(features['prob'].shape), checks=features['checks'],
                  timings=features['timings'], wall_seconds=time.perf_counter() - t0,
                  memory_peak_bytes=torch.cuda.max_memory_allocated(),
                  baseline_prediction_sha256=arrays_sha({'prediction': features['prob'].argmax(1)}),
                  feature_sha256=arrays_sha({k: features[k] for k in ('coord', 'feat', 'prob', 'point_id')}))
    atomic_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
