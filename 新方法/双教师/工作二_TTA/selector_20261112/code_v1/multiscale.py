"""Multi-scale frozen features: final backbone output plus a full-resolution early stage.

Both are captured in the SAME forward pass, so no extra inference cost and no
change to the source model. The early stage must be full resolution (no pooling),
otherwise per-point correspondence would need upsampling.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

BUNDLE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/bundle_v1')
RAW = BUNDLE / 'scannetpp_raw'
LEDGER = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/plans_v1/source_ledger.json')


def load_feature_io(dataset):
    base = BUNDLE / 'joint_inference' if dataset == 'sc200' else RAW
    spec = importlib.util.spec_from_file_location('_ms_fio_' + dataset, str(base / 'feature_io.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MeanAccumulator:
    """Mean over the official fragments, then map back to the original point axis."""

    def __init__(self, num_points, dims):
        self.dims = list(dims)
        self.sum = {d: np.zeros((num_points, d), dtype=np.float64) for d in self.dims}
        self.count = np.zeros(num_points, dtype=np.int64)

    def add(self, index, values):
        index = np.asarray(index)
        self.count[index] += 1
        for dim in self.dims:
            self.sum[dim][index] += np.asarray(values[dim], dtype=np.float64)

    def finish(self, restore, inverse, raw_count):
        count = np.maximum(self.count, 1)
        out = {}
        for dim in self.dims:
            mean = (self.sum[dim] / count[:, None]).astype(np.float32)
            out[dim] = restore(mean, inverse, raw_count)
        return out


def extract(extractor, scene_id, split, fio, early_stage='enc.enc0'):
    """Run one forward pass and return per-point features for every requested scale."""
    import torch
    from pointcept.datasets.utils import collate_fn

    extractor._scene_path(scene_id, split)
    extractor._ensure_model()
    query_model_input = fio.query_model_input
    restore_raw = fio.restore_raw
    ignore = fio.IGNORE_INDEX

    stage = extractor.model.backbone
    for name in early_stage.split('.'):
        stage = getattr(stage, name)

    with extractor._rng(fio.stable_seed(extractor.seed, split, scene_id)):
        dataset = extractor._dataset(split)
        prepared = dataset.prepare_test_data(dataset.scene_to_idx[str(scene_id)])
        raw_coord = dataset.raw_coord
        segment = np.asarray(prepared.pop('segment'))
        if np.any(segment != ignore):
            raise RuntimeError('non-placeholder labels reached test transforms')
        inverse = prepared.get('inverse')
        fragments = prepared.pop('fragment_list')
        accumulator = None
        captures = {'final': [], 'early': []}

        def hook_final(_module, _inputs, output):
            feature = output.feat if hasattr(output, 'feat') else output
            captures['final'].append(feature.detach())

        def hook_early(_module, _inputs, output):
            feature = output.feat if hasattr(output, 'feat') else output
            captures['early'].append(feature.detach())

        handles = [extractor.model.backbone.register_forward_hook(hook_final),
                   stage.register_forward_hook(hook_early)]
        shapes = []
        try:
            with torch.no_grad():
                for fragment in fragments:
                    batch = query_model_input(collate_fn([fragment]))
                    index = batch['index'].cpu().numpy()
                    captures['final'].clear()
                    captures['early'].clear()
                    batch = {key: value.to(extractor.device, non_blocking=True)
                             if isinstance(value, torch.Tensor) else value
                             for key, value in batch.items()}
                    _ = extractor.model(batch)
                    final = captures['final'][0].float().cpu().numpy()
                    early = captures['early'][0].float().cpu().numpy()
                    shapes.append((int(len(index)), int(final.shape[0]), int(final.shape[1]),
                                   int(early.shape[0]), int(early.shape[1])))
                    if final.shape[0] != len(index) or final.shape[1] != 256:
                        raise RuntimeError('final feature shape mismatch: %s' % (final.shape,))
                    if early.shape[0] != len(index):
                        raise RuntimeError('early stage is not full resolution: %s vs %s'
                                           % (early.shape[0], len(index)))
                    if accumulator is None:
                        accumulator = MeanAccumulator(len(segment), [256, early.shape[1]])
                    accumulator.add(index, {256: final, early.shape[1]: early})
                    del final, early
        finally:
            for handle in handles:
                handle.remove()
        out = accumulator.finish(restore_raw, inverse, len(raw_coord))
    dims = sorted(out)
    early_key = dims[0] if dims[0] != 256 else None
    return {'coord': raw_coord, 'final': out[256],
            'early': out[early_key] if early_key is not None else None,
            'shapes': shapes[:2], 'raw_points': len(raw_coord)}


OVERRIDES = Path('/chencen005/users/duqifei/work2_anchor_readout_20261111_v1/'
                  'plans_v1/source_overrides.json')


def build(dataset, key):
    import json
    ledger = json.loads(LEDGER.read_text())
    entry = dict(ledger['entries'][key])
    if OVERRIDES.is_file():
        overrides = json.loads(OVERRIDES.read_text())
        declared = overrides.get('entries', {}).get(key)
        if declared:
            entry['config_path'] = declared['set']['config_path']
    fio = load_feature_io(dataset)
    extractor = fio.FrozenExtractor(entry['config_path'], entry['checkpoint_path'],
                                    device='cuda:0', seed=20261106)
    return extractor, entry, fio


if __name__ == '__main__':
    import json
    key = sys.argv[1]
    scene = sys.argv[2]
    dataset = key.split('_')[0]
    extractor, entry, fio = build(dataset, key)
    stage = sys.argv[3] if len(sys.argv) > 3 else 'enc.enc0'
    result = extract(extractor, scene, 'val', fio, stage)
    print(json.dumps({'scene': scene, 'stage': stage, 'shapes': result['shapes'],
                      'final': list(result['final'].shape),
                      'early': list(result['early'].shape) if result['early'] is not None else None,
                      'raw_points': result['raw_points']}), flush=True)
