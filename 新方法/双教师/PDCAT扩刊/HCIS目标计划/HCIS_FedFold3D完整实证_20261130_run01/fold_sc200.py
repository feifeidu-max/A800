#!/usr/bin/env python3
"""ScanNet200 fold replay, allocator-cap checks and synthetic head scaling."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time


SEED = 20261106
N_ROOMS, N_POINTS = 312, 49540568
FOLD_SHA = '3c12082b0b96f02abd8be312dbeab322c12ebf7958c573260b94730574a71232'
FALLBACK = 'stream needs the reference fallback for degenerate readout rows'


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def load_fold(path):
    need(hashlib.sha256(path.read_bytes()).hexdigest() == FOLD_SHA, 'unexpected fold engine code')
    spec = importlib.util.spec_from_file_location('hcis_three_room_fold_engine', path)
    fold = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fold)
    return fold


def cover(manifest, io, ex):
    names = [r['scene'] for r in manifest['scenes']]
    need(all(re.fullmatch(r'scene[0-9]{4}_[0-9]{2}', s) for s in names), 'invalid room ID')
    need(len(names) == len(set(names)) == N_ROOMS and set(names) == set(ex._dataset('val').scene_to_idx),
         'official validation membership changed')
    need(sum(x['points'] for x in manifest['scenes']) == N_POINTS and
         set(names) == set(manifest['references']) and manifest['seed'] == SEED, 'frozen room plan changed')
    return {r['scene']: r for r in manifest['scenes']}


def verify_geometry(fold, planned):
    scene, geometry = planned['scene'], planned['geometry']
    need(set(geometry) == {'coord', 'color', 'normal'}, 'no non-geometry inputs permitted')
    for name, item in geometry.items():
        target = fold.DATA / 'val' / scene / (name + '.npy')
        need(target.is_file() and target.stat().st_size == item['bytes'] and
             fold.file_sha(target) == item['sha256'], f'{scene}: changed {name}')


def write_new(path, payload):
    with path.open('xb') as handle:
        handle.write(payload)


def validation(fold, args):
    torch = fold.torch
    audit, manifest, io, ex, head, w, t, alpha = fold.setup(args)
    planned = cover(manifest, io, ex)
    args.out.mkdir()
    (args.out / 'predictions').mkdir()
    with (args.out / 'run_rows.jsonl').open('x', encoding='utf-8') as log:
        started, records = time.perf_counter(), {}
        for i, scene in enumerate((*fold.SCENES, *(s for s in planned if s not in fold.SCENES)), 1):
            verify_geometry(fold, planned[scene])
            used_fallback = False
            try:
                row, pred = fold.run_scene(io, ex, head, w, t, alpha, scene, 'folded_stream')
            except RuntimeError as err:
                if str(err) != FALLBACK:
                    raise
                torch.cuda.empty_cache()
                row, pred = fold.run_scene(io, ex, None, w, t, alpha, scene, 'native_sgca')
                used_fallback = True
            n = planned[scene]['points']
            need(row['points'] == n and pred.shape == (n,) and pred.dtype == 'uint8' and int(pred.max()) < 57,
                 f'{scene}: unexpected point or label axis')
            sha = hashlib.sha256(pred).hexdigest()
            ref = manifest['references'][scene]
            need(ref['points'] == n and sha == row['labels_sha256'], 'prediction metadata mismatch')
            row.update(sha256=sha, archived_sgca_label_equal=(sha == ref['labels']['fp64']),
                       native_fallback_for_degenerate_scores=used_fallback)
            write_new(args.out / 'predictions' / (scene + '.bin'), pred.tobytes())
            records[scene] = row
            log.write(json.dumps(row, allow_nan=False) + '\n')
            log.flush()
            if i <= 3:
                need(row['archived_sgca_label_equal'] and not used_fallback, 'three-room frozen parity failed')
            if i in (1, 2, 3) or i % 10 == 0:
                print(f'ROOMS {i}/{N_ROOMS}; matched {sum(r["archived_sgca_label_equal"] for r in records.values())}; '
                      f'wall={time.perf_counter()-started:.1f}s', flush=True)
    need(len(audit) == N_ROOMS * 3 and ex.sha256_model() == fold.MODEL_SHA, 'model or query-boundary violation')
    need(len(records) == N_ROOMS, 'cannot seal partial predictions')
    for scene, row in records.items():
        path = args.out / 'predictions' / (scene + '.bin')
        need(path.stat().st_size == row['points'] and fold.file_sha(path) == row['sha256'], 'pre-seal bytes changed')
    manifest_sha = fold.file_sha(args.stage / 'experiment_inputs.json')
    need(manifest_sha == fold.INPUTS_SHA, 'verified manifest changed before sealing')
    fold.emit(args.out / 'prediction_seal.json', {
        'schema': 'hcis_fold_sc200_prediction_seal_v1', 'status': 'sealed', 'seed': SEED,
        'manifest_sha256': manifest_sha, 'query_labels_read': False, 'evaluation_performed': False,
        'checkpoint_sha256': fold.WEIGHT_SHA, 'model_state_sha256': fold.MODEL_SHA,
        'arm': 'folded_stream', 'point_order': 'original raw NPY rows; uint8 local vocabulary',
        'rows': [records[s] for s in planned], 'wall_seconds': time.perf_counter() - started,
        'device': torch.cuda.get_device_name(0), 'gpu_uuid': fold.GPU, 'reservation_id': 36,
        'network_isolated': True, 'geometry_paths_verified': len(audit),
    })


def cap(fold, args):
    torch = fold.torch
    need(os.environ.get('CUDA_VISIBLE_DEVICES') == fold.GPU and
         os.environ.get('HCIS_GPU_RESERVATION_ID') == '36' and
         os.getuid() == int(os.environ.get('HCIS_OWNER_UID', '-1')), 'allocator cap requires the reserved GPU7 launcher')
    limit = args.cap_gib * 2**30
    total = torch.cuda.get_device_properties(0).total_memory
    need(0 < limit < total, 'invalid allocator budget')
    torch.cuda.set_per_process_memory_fraction(limit / total, 0)
    audit, manifest, io, ex, head, w, t, alpha = fold.setup(args)
    planned = cover(manifest, io, ex)
    args.out.mkdir()
    records = []
    with (args.out / 'run_rows.jsonl').open('x', encoding='utf-8') as log:
        for i, (scene, item) in enumerate(planned.items(), 1):
            verify_geometry(fold, item)
            try:
                row, _ = fold.run_scene(io, ex, head, w, t, alpha, scene, args.arm)
                need(row['points'] == item['points'], f'{scene}: wrong raw point count')
                key = 'fp64' if args.arm == 'folded_stream' else 'source'
                row.update(status='ok', archived_labels_equal=(row['labels_sha256'] == manifest['references'][scene]['labels'][key]))
            except torch.cuda.OutOfMemoryError:
                row = {'scene': scene, 'points': item['points'], 'status': 'allocator_oom'}
            except RuntimeError as err:
                if str(err) != FALLBACK:
                    raise
                row = {'scene': scene, 'points': item['points'], 'status': 'degenerate_requires_reference_fallback'}
            if row['status'] != 'ok':
                torch.cuda.empty_cache()
            records.append(row)
            log.write(json.dumps(row, allow_nan=False) + '\n')
            log.flush()
            if i % 10 == 0:
                print(f'CAP {args.cap_gib} GiB {args.arm}: {i}/{N_ROOMS}', flush=True)
    need(len(audit) == N_ROOMS * 3 and ex.sha256_model() == fold.MODEL_SHA, 'model or query-boundary violation')
    fold.emit(args.out / 'cap_result.json', {
        'schema': 'hcis_fold_sc200_allocator_cap_v1', 'arm': args.arm, 'requested_budget_bytes': limit,
        'gpu_total_bytes': total, 'rooms': len(records), 'query_labels_read': False,
        'scope': 'A800 PyTorch caching allocator cap, not a physical edge device RAM limit',
        'statuses': {k: sum(r['status'] == k for r in records) for k in sorted({r['status'] for r in records})},
        'successful_archive_label_parity': sum(r.get('archived_labels_equal', False) for r in records),
    })


def simulated_head(fold, model, vectors):
    torch = fold.torch
    s1 = torch.nn.functional.normalize(model.base_proto, dim=-1)
    s2 = torch.nn.functional.normalize(model.novel_proto, dim=-1)
    b = (vectors @ s1.T).unsqueeze(-1) * s1
    residual = vectors[:, None, :] - b.sum(1, keepdim=True)
    n = (residual.squeeze(1) @ s2.T).unsqueeze(-1) * s2
    bg = residual - n.sum(1, keepdim=True)
    zb = model.classifier(b).squeeze(-1)
    zn = model.classifier_n(torch.cat((bg, n), dim=1)).squeeze(-1)[:, 1:]
    return torch.cat((zb, zn), dim=1)


def scaling(fold, args):
    from types import SimpleNamespace
    torch = fold.torch
    audit, _, _, ex, _, _, _, _ = fold.setup(args)
    args.out.mkdir()
    # New prototypes only for operator stress. No validation samples or learned 500-class model.
    torch.manual_seed(SEED)
    with torch.no_grad():
        rows = []
        total = torch.cuda.get_device_properties(0).total_memory
        limit = min(48 * 2**30, 0.58 * total)
        torch.cuda.set_per_process_memory_fraction(limit / total, 0)
        for classes in (30, 57, 100, 200, 500):
            src = ex.model
            model = SimpleNamespace(classifier=src.classifier, classifier_n=src.classifier_n,
                                    base_proto=src.base_proto,
                                    novel_proto=torch.randn(classes - src.num_base, 256, device='cuda:0'))
            x = torch.randn(102400, 256, device='cuda:0')
            w = torch.zeros(256, classes, dtype=torch.float64, device='cuda:0')
            head = fold.FoldedHead(model, w)
            original = simulated_head(fold, model, x[:97])
            probe, _ = head.forward(x[:97])
            small_max_error = float((original - probe).abs().max())
            for mode in ('original', 'folded'):
                result = {'classes': classes, 'points': len(x), 'mode': mode,
                          'literal_base_plus_novel_component_bytes': len(x) * 256 * classes * 4,
                          'paired_small_probe_max_logit_abs': small_max_error}
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                begin = time.perf_counter()
                try:
                    y = simulated_head(fold, model, x) if mode == 'original' else head.forward(x)[0]
                    torch.cuda.synchronize()
                    result.update(status='ok', wall_seconds=time.perf_counter() - begin)
                    del y
                except torch.cuda.OutOfMemoryError:
                    result['status'] = 'allocator_oom'
                result.update(allocated_bytes=torch.cuda.max_memory_allocated(),
                              reserved_bytes=torch.cuda.max_memory_reserved())
                rows.append(result)
                print(json.dumps(result), flush=True)
            del x, w, head, original, probe
    need(len(audit) == 9 and ex.sha256_model() == fold.MODEL_SHA, 'source identity changed')
    fold.emit(args.out / 'scaling.json', {
        'schema': 'hcis_fold_class_scaling_v1', 'scope': 'synthetic 256-D head operator stress only',
        'requested_allocator_ceiling_bytes': int(limit), 'rows': rows, 'query_labels_read': False,
    })


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with -I -B')
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--profile', choices=('validation', 'cap', 'scale'), required=True)
    ap.add_argument('--arm', choices=('native', 'folded_stream'), default='folded_stream')
    ap.add_argument('--cap-gib', type=int, choices=(4, 8, 12))
    a = ap.parse_args()
    need(not a.out.exists(), 'fresh output required')
    fold = load_fold(a.stage / 'fold_probe.py')
    if a.profile == 'validation':
        a.arm = 'folded_stream'
        return validation(fold, a)
    if a.profile == 'cap':
        need(a.cap_gib is not None, 'cap mode requires a fixed budget')
        return cap(fold, a)
    a.arm = 'folded_stream'
    return scaling(fold, a)


if __name__ == '__main__':
    main()
