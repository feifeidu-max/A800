#!/usr/bin/env python3
"""Frozen SC200 k5/r1: compare native and algebraically folded inference."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


APPROVED = {
    '35': ('5', 'GPU-a9259000-9518-f407-b46e-d1331b8d7018'),
    '57': ('6', 'GPU-08c18383-d265-e4b2-8b59-0a3b4b7e836e'),
    '36': ('7', 'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f'),
}
RESERVATION = os.environ.get('HCIS_GPU_RESERVATION_ID', '')
GPU_INDEX, GPU = APPROVED.get(RESERVATION, ('', ''))
ROOT = Path('/chencen005/users/duqifei')
REPO = ROOT / 'work2_recovery_20261118_v1/repo'
EXTRACTOR = REPO / 'dual_teacher_v4/work2_raw_four_settings_20261109/bundle_v1/joint_inference/feature_io.py'
WEIGHT = ROOT / 'from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth'
DATA = Path('/chencen005/server_management/datasets/public/ScanNet200')
CONFIG_SHA = 'b13a3f4b4580af8d296c9a282b87ae241f605939ff7ee5bcb4e0382a6ace2b06'
PACK_SHA = '5f47cc5134a332266529fa311ce70637168fd22ac6ff964b41ffcbd7300798e5'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
WEIGHT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
HEAD_SHA = '1e3b44e4ffc9404e02cccd5999584ebac2997bd7e8a3574a48488d64fb90128b'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
INPUTS_SHA = '8363b43340e5323a2ec641dbf78ba3430e14583053b8264b98ee004bacf3ae43'
SCENES = ('scene0552_01', 'scene0088_01', 'scene0549_01')
ARMS = ('native', 'native_sgca', 'folded', 'folded_stream', 'parity')


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def file_sha(path):
    out = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            out.update(block)
    return out.hexdigest()


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def emit(path, obj):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(obj, handle, allow_nan=False, indent=2)
        handle.write('\n')


def load_extractor():
    check(file_sha(EXTRACTOR) == EXTRACTOR_SHA, 'extractor source changed')
    spec = importlib.util.spec_from_file_location('hcis_frozen_extractor', EXTRACTOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._find_root = lambda _: REPO
    return module


class FoldedHead:
    def __init__(self, model, readout):
        for head in (model.classifier, model.classifier_n):
            check(type(head) is nn.Sequential and [type(layer) for layer in head] ==
                  [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear] and
                  all(layer.bias is None for layer in head if type(layer) is nn.Linear),
                  'unrecognized classifier; positive homogeneity not established')
        self.s1 = F.normalize(model.base_proto.float(), dim=-1)
        self.s2 = F.normalize(model.novel_proto.float(), dim=-1)
        s1, s2 = self.s1.double(), self.s2.double()
        # Matches the implemented residual operator, even if S1 rows are not orthogonal.
        self.project = torch.cat((s1, s2 - (s2 @ s1.T) @ s1), dim=0).T.contiguous()
        self.combined = torch.cat((self.project, readout), dim=1)
        self.pos = torch.cat((model.classifier(self.s1), model.classifier_n(self.s2))).ravel().double()
        self.neg = torch.cat((model.classifier(-self.s1), model.classifier_n(-self.s2))).ravel().double()

    def logits(self, a):
        return (a.clamp_min(0) * self.pos + (-a).clamp_min(0) * self.neg).float()

    def forward(self, x, stream=False):
        x = x.float().double()
        raw = x @ (self.combined if stream else self.project)
        return self.logits(raw[:, :len(self.pos)]), raw[:, len(self.pos):] if stream else None


def reference_mix(raw, p0, w, temperature, alpha):
    valid = np.isfinite(raw).all(1)
    valid[valid] = np.linalg.norm(raw[valid].astype(np.float64), axis=1) > 0
    indices = np.flatnonzero(valid)
    result = p0.copy()
    for start in range(0, len(indices), 1024):
        take = indices[start:start + 1024]
        x = torch.as_tensor(raw[take], dtype=torch.float64, device=w.device)
        score = (x @ w).cpu().numpy()
        prob = np.exp((score - score.max(axis=1, keepdims=True)) / temperature)
        prob /= prob.sum(axis=1, keepdims=True, dtype=np.float64)
        mixed = (1 - alpha) * p0[take].astype(np.float64) + alpha * prob
        result[take] = (mixed / mixed.sum(axis=1, keepdims=True)).astype(np.float32)
    return result, int(len(valid) - len(indices))


@torch.no_grad()
def run_scene(io, ex, head, w, temperature, alpha, scene, arm):
    import resource
    from pointcept.datasets.utils import collate_fn
    from pointcept.models.default import Point

    capture, maximum_fragment = [], 0
    parity = arm == 'parity'
    stream = arm == 'folded_stream' or parity
    native = arm in {'native', 'native_sgca'} or parity
    need_feature = arm == 'native_sgca' or parity
    logit_max = logit_sum = 0.0
    logits_count = fragment_flips = from_gpu = 0
    hook = None

    def save_feature(_module, _args, output):
        capture.append(output.feat if hasattr(output, 'feat') else output)

    if need_feature:
        hook = ex.model.backbone.register_forward_hook(save_feature)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        with ex._rng(io.stable_seed(ex.seed, 'val', scene)):
            ds = ex._dataset('val')
            room = ds.prepare_test_data(ds.scene_to_idx[scene])
            n_raw = len(ds.raw_coord)
            gt_placeholder = np.asarray(room.pop('segment'))
            check(np.all(gt_placeholder == io.IGNORE_INDEX), 'found non-placeholder labels')
            check(np.all(np.asarray(room.get('origin_segment', [-1])) == io.IGNORE_INDEX),
                  'found non-placeholder origin labels')
            n = len(gt_placeholder)
            inv = room.get('inverse')
            check(n_raw == n and (inv is None or np.array_equal(inv, np.arange(n))),
                  'this probe requires SC200 original-point indexing')
            chunks = room.pop('fragment_list')
            host_prob = np.zeros((n, 57), dtype=np.float32) if not stream or parity else None
            feature_acc = io.FragmentAccumulator(n, 57) if need_feature else None
            if stream:
                tprob = torch.zeros((n, 57), device=w.device, dtype=torch.float32)
                score_sum = torch.zeros_like(tprob, dtype=torch.float64)
            visits = np.zeros(n, dtype=np.int32)
            for fragment in chunks:
                batch = io.query_model_input(collate_fn([fragment]))
                index = batch['index'].numpy()
                check(len(np.unique(index)) == len(index) and index.min() >= 0 and index.max() < n,
                      'unexpected fragment index')
                maximum_fragment = max(maximum_fragment, len(index))
                batch = {k: x.to(w.device, non_blocking=True) if isinstance(x, torch.Tensor) else x
                         for k, x in batch.items()}
                visits[index] += 1
                capture.clear()
                if native:
                    z = ex.model(batch)['seg_logits']
                    check(z.shape == (len(index), 57), 'unexpected class or fragment size')
                    p = torch.softmax(z, dim=-1).float().cpu().numpy()
                    from_gpu += p.nbytes
                    if need_feature:
                        check(len(capture) == 1 and capture[0].shape == (len(index), 256), 'backbone hook contract')
                        f = capture[0].float().cpu().numpy()
                        from_gpu += f.nbytes
                        feature_acc.add(index, p, f)
                        del f
                    else:
                        host_prob[index] += p
                    if parity:
                        z_fold, sg = head.forward(capture[0], stream=True)
                        diff = (z - z_fold).abs()
                        logit_max = max(logit_max, float(diff.max()))
                        logit_sum += float(diff.sum(dtype=torch.float64))
                        logits_count += diff.numel()
                        fragment_flips += int((z.argmax(1) != z_fold.argmax(1)).sum())
                        z = z_fold
                    del p
                else:
                    point = ex.model.backbone(Point(batch))
                    feature = point.feat if isinstance(point, Point) else point
                    z, sg = head.forward(feature, stream)
                    del point, feature
                    check(z.shape == (len(index), 57), 'unexpected class or fragment size')
                if stream:
                    tprob.index_add_(0, batch['index'], torch.softmax(z, dim=-1).float())
                    score_sum.index_add_(0, batch['index'], sg)
                    del sg
                elif not native:
                    p = torch.softmax(z, dim=-1).float().cpu().numpy()
                    from_gpu += p.nbytes
                    host_prob[index] += p
                    del p
                capture.clear()
                del z, batch
                if ex.cfg.get('empty_cache', False):
                    torch.cuda.empty_cache()
            check(len(chunks) and np.all(visits > 0), 'incomplete point coverage')
        p0 = adapted = folded_p0 = folded_adapt = None
        invalid_raw = None
        if native or not stream:
            if feature_acc is not None:
                p0, raw = feature_acc.finish(inv, n_raw)
                adapted, invalid_raw = reference_mix(raw, p0, w, temperature, alpha)
            else:
                p0 = host_prob / host_prob.sum(axis=1, keepdims=True)
        if stream:
            tprob /= tprob.sum(dim=1, keepdim=True)
            score_sum /= torch.as_tensor(visits, device=w.device).unsqueeze(1)
            # A head cannot distinguish feature-space zero from a readout null vector.
            # Abort rather than silently replace the native fallback in an untested case.
            check(bool(torch.isfinite(score_sum).all()) and not bool((score_sum == 0).all(1).any()),
                  'stream needs the reference fallback for degenerate readout rows')
            score_sum -= score_sum.amax(dim=1, keepdim=True)
            score_sum /= temperature
            mixed = (1 - alpha) * tprob.double() + alpha * torch.softmax(score_sum, dim=1)
            mixed = (mixed / mixed.sum(dim=1, keepdim=True)).float()
            pred = mixed.argmax(1).to(torch.uint8).cpu().numpy()
            from_gpu += pred.nbytes
            if parity:
                folded_p0, folded_adapt = tprob.cpu().numpy(), mixed.cpu().numpy()
        else:
            result = adapted if adapted is not None else p0
            check(np.isfinite(result).all(), 'invalid room probabilities')
            pred = result.argmax(1).astype(np.uint8)
        torch.cuda.synchronize()
        outcome = dict(scene=scene, points=n_raw, visits=int(visits.sum()), fragments=len(chunks),
                       largest_fragment=maximum_fragment, seconds=time.perf_counter() - started,
                       allocated_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved(),
                       process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                       selected_fragment_payload_d2h_bytes=from_gpu, invalid_raw_features=invalid_raw,
                       labels_sha256=digest(pred))
        if parity:
            check(invalid_raw == 0, 'native raw feature fallback was required; streaming not validated')
            for key, a, b in (('source', p0, folded_p0), ('sgca', adapted, folded_adapt)):
                err = np.abs(a - b)
                outcome[key + '_probability_max_abs'] = float(err.max())
                outcome[key + '_probability_mean_abs'] = float(err.mean(dtype=np.float64))
                outcome[key + '_label_flips'] = int((a.argmax(1) != b.argmax(1)).sum())
                outcome[key + '_reference_probability_sha256'] = digest(a.astype('<f4', copy=False))
                outcome[key + '_reference_label_sha256'] = digest(a.argmax(1).astype(np.uint8))
            outcome.update(logits_max_abs=logit_max, logits_mean_abs=logit_sum / logits_count,
                           fragment_argmax_flips=fragment_flips, logit_elements=logits_count)
        return outcome, pred
    finally:
        if hook is not None:
            hook.remove()


def guard_device():
    check(RESERVATION in APPROVED and os.environ.get('HCIS_GPU_INDEX') == GPU_INDEX and
          os.environ.get('CUDA_VISIBLE_DEVICES') == GPU and os.getuid() == int(os.environ['HCIS_OWNER_UID']),
          'wrong GPU/reservation/owner')
    check(os.readlink('/proc/self/ns/net') != os.environ['HCIS_ORIGINAL_NETNS'] and
          set(name for _, name in socket.if_nameindex()) <= {'lo', 'tunl0'} and
          not Path('/proc/net/route').read_text().splitlines()[1:], 'missing isolated network namespace')


def setup(args):
    guard_device()
    audit_paths = set()

    def audit(event, values):
        if event == 'open' and values and isinstance(values[0], (str, bytes)):
            name = os.fsdecode(values[0])
            basename = Path(name).name.lower()
            check(not (basename in {'segment.npy', 'segment200.npy', 'instance.npy', 'semantic.npy', 'labels.npy'} or
                       '/ScanNet200/train/' in name or '/open3dis_cache/' in name or 'f2_anchor_isb_' in name),
                  'query-side worker may not read labels or teacher assets')
            if '/ScanNet200/val/' in name and name.endswith(('.npy', '.npz')):
                check(basename in {'coord.npy', 'color.npy', 'normal.npy'}, 'unexpected query asset')
                audit_paths.add(name)

    sys.addaudithook(audit)
    check(torch.cuda.device_count() == 1, 'expected one visible device')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info, cfg, pack = (args.stage / f for f in ('experiment_inputs.json', 'config_inference.py', 'readout.npz'))
    identity = {info: INPUTS_SHA, cfg: CONFIG_SHA, pack: PACK_SHA, WEIGHT: WEIGHT_SHA,
                REPO / 'pointcept/models/default.py': HEAD_SHA}
    for path, expected in identity.items():
        check(file_sha(path) == expected, 'unexpected identity: ' + path.name)
    manifest = json.loads(info.read_bytes())
    rows = {r['scene']: r for r in manifest['scenes']}
    for scene in SCENES:
        for key, item in rows[scene]['geometry'].items():
            p = DATA / 'val' / scene / (key + '.npy')
            check(p.stat().st_size == item['bytes'] and file_sha(p) == item['sha256'], 'geometry changed')
    io = load_extractor()
    ex = io.FrozenExtractor(cfg, WEIGHT, device='cuda:0', seed=20261106)
    check(ex.data_root == DATA and ex.shot == 5 and ex.regis == 1, 'unexpected locked registration')
    ex._ensure_model()
    check(ex.sha256_model() == MODEL_SHA and not ex.model.training, 'unexpected student state')
    with np.load(pack, allow_pickle=False) as z:
        raw = z['weight']
        check(raw.shape == (256, 57) and raw.dtype == np.float64 and ex.class_names == z['vocabulary'].tolist(),
              'invalid SGCA readout')
        t, alpha = float(z['temperature']), float(z['alpha'])
        check(t == 0.06221638386260307 and alpha == 0.4, 'unexpected calibration')
        w = torch.as_tensor(raw, dtype=torch.float64, device='cuda:0')
    head = FoldedHead(ex.model, w) if args.arm in {'folded', 'folded_stream', 'parity'} else None
    return audit_paths, manifest, io, ex, head, w, t, alpha


@torch.no_grad()
def self_test():
    from types import SimpleNamespace

    torch.manual_seed(20261130)
    def head():
        return nn.Sequential(nn.Linear(16, 16, bias=False), nn.ReLU(inplace=True),
                             nn.Linear(16, 16, bias=False), nn.ReLU(inplace=True), nn.Linear(16, 1, bias=False)).eval()
    model = SimpleNamespace(base_proto=torch.randn(5, 16), novel_proto=torch.randn(7, 16),
                            classifier=head(), classifier_n=head())
    x = torch.randn(113, 16)
    w = torch.randn(16, 12, dtype=torch.float64)
    fold = FoldedHead(model, w)
    s1, s2 = fold.s1, fold.s2
    b = (x @ s1.T).unsqueeze(-1) * s1
    n = ((x - b.sum(1)) @ s2.T).unsqueeze(-1) * s2
    expected = torch.cat((model.classifier(b), model.classifier_n(n)), dim=1).squeeze(-1)
    z, g = fold.forward(x, stream=True)
    err = float((z - expected).abs().max())
    check(err < 1e-6 and torch.equal(z.argmax(1), expected.argmax(1)), 'synthetic fold mismatch')
    check(torch.allclose(g, x.double() @ w, atol=1e-13, rtol=0), 'synthetic fused scores mismatch')
    print(json.dumps({'self_test': 'pass', 'synthetic_logits_max_abs': err}))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--stage', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    check(args.stage and args.out and args.arm, 'missing measured run parameters')
    args.out.mkdir()
    audit, manifest, io, ex, head, w, t, alpha = setup(args)
    rows = []
    if args.arm == 'parity':
        schedule = [(1, s) for s in SCENES]
    else:
        run_scene(io, ex, head, w, t, alpha, SCENES[1], args.arm)
        schedule = [(rep, s) for rep, order in ((1, SCENES), (2, SCENES[::-1])) for s in order]
    for rep, scene in schedule:
        outcome, labels = run_scene(io, ex, head, w, t, alpha, scene, args.arm)
        outcome['repeat'] = rep
        if args.arm == 'parity':
            ref = manifest['references'][scene]
            outcome['archive_labels_exact'] = all(outcome[k + '_reference_label_sha256'] == ref['labels'][b]
                                                  for k, b in (('source', 'source'), ('sgca', 'fp64')))
            outcome['archive_probs_exact'] = all(outcome[k + '_reference_probability_sha256'] == ref['probabilities'][b]
                                                 for k, b in (('source', 'source'), ('sgca', 'fp64')))
        with (args.out / f'{scene}_{rep}.bin').open('xb') as f:
            f.write(labels.tobytes())
        print(json.dumps(dict(arm=args.arm, **outcome), allow_nan=False), flush=True)
        rows.append(outcome)
    check(len(audit) == 9 and ex.sha256_model() == MODEL_SHA, 'label-free geometry or model-state contract changed')
    emit(args.out / 'measurements.json', dict(arm=args.arm, rooms=rows, uuid=GPU, reservation_id=int(RESERVATION),
                                              device=torch.cuda.get_device_name(0), torch=torch.__version__,
                                              cuda=torch.version.cuda, seed=ex.seed, warmup_room=SCENES[1],
                                              query_gt_read=False, isolation='separate network namespace',
                                              checkpoint_sha256=WEIGHT_SHA, frozen_state_sha256=MODEL_SHA))


if __name__ == '__main__':
    main()
