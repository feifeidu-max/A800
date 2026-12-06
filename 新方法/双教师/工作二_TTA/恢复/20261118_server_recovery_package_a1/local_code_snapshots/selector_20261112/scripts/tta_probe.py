"""Feasibility probe: rotate the model input and check point-axis correspondence.

Rotation is applied to the fragment coordinates after the official test transform,
so the voxel/index bookkeeping is untouched and every view lands on the same
original point axis. If the axis survives and the model responds, multi-view TTA
can be scored; if not, the direction is closed.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'code_v1'))
import multiscale


def rotate_z(coord, degrees):
    angle = np.deg2rad(float(degrees))
    cos, sin = np.cos(angle), np.sin(angle)
    out = np.array(coord, dtype=np.float64, copy=True)
    x, y = out[:, 0].copy(), out[:, 1].copy()
    out[:, 0] = cos * x - sin * y
    out[:, 1] = sin * x + cos * y
    return out


def extract_view(extractor, scene_id, split, fio, degrees):
    import torch
    from pointcept.datasets.utils import collate_fn

    extractor._scene_path(scene_id, split)
    extractor._ensure_model()
    with extractor._rng(fio.stable_seed(extractor.seed, split, scene_id)):
        dataset = extractor._dataset(split)
        prepared = dataset.prepare_test_data(dataset.scene_to_idx[str(scene_id)])
        raw_coord = dataset.raw_coord
        segment = np.asarray(prepared.pop('segment'))
        inverse = prepared.get('inverse')
        fragments = prepared.pop('fragment_list')
        accumulator = None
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
                    if abs(degrees) > 1e-9:
                        batch['coord'] = torch.from_numpy(
                            rotate_z(batch['coord'].cpu().numpy(), degrees)).to(
                                extractor.device, torch.float32)
                        if 'grid_coord' in batch:
                            rotated = rotate_z(batch['grid_coord'].cpu().numpy().astype(np.float64),
                                               degrees)
                            batch['grid_coord'] = torch.from_numpy(
                                np.round(rotated).astype(np.int64)).to(extractor.device)
                    logits = extractor.model(batch)['seg_logits']
                    prob = torch.softmax(logits, dim=-1).float().cpu().numpy()
                    feat = captured[0].float().cpu().numpy()
                    if accumulator is None:
                        accumulator = _Acc(len(segment), prob.shape[1], feat.shape[1])
                    accumulator.add(index, prob, feat)
                    del logits, prob, feat, batch
        finally:
            handle.remove()
        return accumulator.finish(fio.restore_raw, inverse, len(raw_coord))


class _Acc:
    def __init__(self, n, classes, dim):
        self.prob = np.zeros((n, classes), dtype=np.float64)
        self.feat = np.zeros((n, dim), dtype=np.float64)
        self.count = np.zeros(n, dtype=np.int64)

    def add(self, index, prob, feat):
        self.prob[index] += prob
        self.feat[index] += feat
        self.count[index] += 1

    def finish(self, restore, inverse, raw_count):
        count = np.maximum(self.count, 1)[:, None]
        return (restore((self.prob / count).astype(np.float32), inverse, raw_count),
                restore((self.feat / count).astype(np.float32), inverse, raw_count))


def summarize(pred, truth, classes, num_base):
    valid = truth >= 0
    flat = truth[valid].astype(np.int64) * classes + pred[valid].astype(np.int64)
    cm = np.bincount(flat, minlength=classes * classes).reshape(classes, classes)
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(0, dtype=np.float64) + cm.sum(1, dtype=np.float64) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    base = float(iou[:num_base].mean() * 100)
    novel = float(iou[num_base:].mean() * 100)
    hm = 2 * base * novel / (base + novel) if base + novel else 0.0
    return base, novel, hm


def main():
    key, scene, output = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    if output.exists():
        raise RuntimeError('refuse existing output')
    dataset = key.split('_')[0]
    fio = multiscale.load_feature_io(dataset)
    extractor, entry, fio = multiscale.build(dataset, key)
    classes, num_base = entry['num_classes'], entry['num_base']
    label_name = 'segment200.npy' if dataset == 'sc200' else 'segment.npy'
    import io
    gt_path = Path(entry['data_root']) / 'val' / scene / label_name
    labels = fio.mask_raw_labels(np.load(io.BytesIO(gt_path.read_bytes()), allow_pickle=False),
                                 range(classes), fio.RAW_CLASS_IDS)
    probs = {}
    for degrees in (0.0, 30.0, 60.0, 90.0):
        prob, _ = extract_view(extractor, scene, 'val', fio, degrees)
        probs[degrees] = prob
        base, novel, hm = summarize(prob.argmax(1), labels, classes, num_base)
        print('view %5.1f deg: points=%d  B=%.3f N=%.3f HM=%.3f'
              % (degrees, len(prob), base, novel, hm), flush=True)
    axis_ok = all(len(probs[d]) == len(labels) for d in probs)
    disagree = {str(d): float(np.mean(probs[d].argmax(1) != probs[0.0].argmax(1)))
                for d in probs if d != 0.0}
    mean_prob = np.mean([probs[d] for d in probs], axis=0)
    base, novel, hm = summarize(mean_prob.argmax(1), labels, classes, num_base)
    print('4-view mean: B=%.3f N=%.3f HM=%.3f' % (base, novel, hm), flush=True)
    report = {'key': key, 'scene': scene, 'points': int(len(labels)),
              'axis_consistent': bool(axis_ok),
              'disagreement_vs_view0': disagree,
              'single': {str(d): summarize(probs[d].argmax(1), labels, classes, num_base)[2]
                         for d in probs},
              'mean4_hm': hm, 'query_gt_read': True}
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write(bytes([10]).decode())


if __name__ == '__main__':
    main()
