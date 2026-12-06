"""Dump frozen-student features and source probabilities for one key/scope/seed.

Mirrors the sealed dump semantics: per-original-point mean over the official
fragments for features, and the per-fragment softmax accumulated then normalised
for the source probability. Used to build query dumps for registrations whose
dumps were never made, and to verify parity on a registration that has one.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'code_v1'))
import multiscale

LISTS = Path('/chencen005/users/duqifei/work2_decision_repair_20261111_v2/'
             'plans_v3/dev_scene_lists.json')


def extract_scene(extractor, scene_id, split, fio):
    import torch
    from pointcept.datasets.utils import collate_fn

    extractor._scene_path(scene_id, split)
    extractor._ensure_model()
    with extractor._rng(fio.stable_seed(extractor.seed, split, scene_id)):
        dataset = extractor._dataset(split)
        prepared = dataset.prepare_test_data(dataset.scene_to_idx[str(scene_id)])
        raw_coord = dataset.raw_coord
        prepared.pop('segment')
        inverse = prepared.get('inverse')
        fragments = prepared.pop('fragment_list')
        acc = None
        captured = []

        def hook(_module, _inputs, output):
            feature = output.feat if hasattr(output, 'feat') else output
            captured.append(feature.detach())

        handle = extractor.model.backbone.register_forward_hook(hook)
        try:
            with torch.no_grad():
                for fragment in fragments:
                    batch = fio.query_model_input(collate_fn([fragment]))
                    index = batch['index'].cpu().numpy()
                    captured.clear()
                    batch = {k: v.to(extractor.device, non_blocking=True)
                             if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                    logits = extractor.model(batch)['seg_logits']
                    prob = torch.softmax(logits, dim=-1).float().cpu().numpy()
                    feat = captured[0].float().cpu().numpy()
                    if acc is None:
                        acc = (np.zeros((len(raw_coord), prob.shape[1])),
                               np.zeros((len(raw_coord), feat.shape[1])),
                               np.zeros(len(raw_coord), dtype=np.int64))
                    acc[0][index] += prob
                    acc[1][index] += feat
                    acc[2][index] += 1
                    del logits, prob, feat, batch
        finally:
            handle.remove()
        count = np.maximum(acc[2], 1)[:, None]
        prob = fio.restore_raw((acc[0] / count).astype(np.float32), inverse, len(raw_coord))
        feat = fio.restore_raw((acc[1] / count).astype(np.float32), inverse, len(raw_coord))
        mass = prob.sum(1, keepdims=True)
        prob = prob / np.maximum(mass, 1e-30)
        return feat, prob, raw_coord


def main():
    key, scope, seed, output = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
    if output.exists():
        raise RuntimeError('refuse existing output')
    dataset = key.split('_')[0]
    extractor, entry, fio = multiscale.build(dataset, key)
    extractor.seed = seed
    scenes = json.loads(LISTS.read_text(encoding='utf-8'))['datasets'][dataset][scope]
    output.mkdir(parents=True)
    records = []
    for index, scene in enumerate(scenes, start=1):
        feat, prob, coord = extract_scene(extractor, scene, 'val', fio)
        np.savez_compressed(str(output / (scene + '.npz')),
                            feat=np.asarray(feat, dtype=np.float32),
                            p0=np.asarray(prob, dtype=np.float32),
                            point_id=np.arange(len(feat), dtype=np.int64))
        records.append({'scene': scene, 'points': int(len(feat))})
        print('dumped %d/%d %s points=%d' % (index, len(scenes), scene, len(feat)), flush=True)
        with (output / 'progress.json').open('w', encoding='utf-8') as stream:
            json.dump({'done': index, 'total': len(scenes), 'last': scene}, stream)
    with (output / 'summary.json').open('x', encoding='utf-8') as stream:
        json.dump({'key': key, 'scope': scope, 'seed': seed, 'scenes': records}, stream, indent=2)
    print('dump complete', len(records), flush=True)


if __name__ == '__main__':
    main()
