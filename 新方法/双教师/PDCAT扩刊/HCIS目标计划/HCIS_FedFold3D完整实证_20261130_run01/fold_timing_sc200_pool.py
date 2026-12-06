#!/usr/bin/env python3
"""Independent four-arm timing on fixed ScanNet200 point-count deciles."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys


CORE_SHA = '655715041edb07e6bc01ddd5f32c03199b16969a645d60e6c8248e3c70cd6904'
ARMS = ('native', 'native_sgca', 'folded', 'folded_stream')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--arm', required=True, choices=ARMS)
    args = ap.parse_args()
    if not sys.flags.isolated or not sys.dont_write_bytecode or args.out.exists():
        raise RuntimeError('isolated interpreter and fresh output required')
    core_path = args.stage / 'fold_sc200_pool.py'
    if hashlib.sha256(core_path.read_bytes()).hexdigest() != CORE_SHA:
        raise RuntimeError('full engine digest mismatch')
    spec = importlib.util.spec_from_file_location('hcis_fold_sc200_core', core_path)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    fold = core.load_fold(args.stage / 'fold_probe_pool.py')
    audit, manifest, io, ex, head, w, t, alpha = fold.setup(args)
    all_rooms = core.cover(manifest, io, ex)
    sorted_rooms = sorted(all_rooms, key=lambda s: (all_rooms[s]['points'], s))
    n = len(sorted_rooms)
    scenes = [sorted_rooms[(2 * i + 1) * n // 20] for i in range(10)]
    for scene in set(scenes) | set(fold.SCENES):
        core.verify_geometry(fold, all_rooms[scene])
    args.out.mkdir()
    fold.run_scene(io, ex, head, w, t, alpha, scenes[4], args.arm)
    measured = []
    for repeat, order in enumerate((scenes, scenes[::-1], scenes[4:] + scenes[:4]), 1):
        for scene in order:
            row, _ = fold.run_scene(io, ex, head, w, t, alpha, scene, args.arm)
            core.need(row['points'] == all_rooms[scene]['points'], 'point axis changed')
            reference = 'fp64' if args.arm in {'native_sgca', 'folded_stream'} else 'source'
            row.update(repeat=repeat, archived_labels_equal=row['labels_sha256'] == manifest['references'][scene]['labels'][reference])
            measured.append(row)
            print(f"{args.arm}: {repeat}/3 {scene} {row['seconds']:.4f} seconds", flush=True)
    core.need(len(audit) == 3 * len(set(scenes) | set(fold.SCENES)) and ex.sha256_model() == fold.MODEL_SHA,
              'geometry/model integrity contract changed')
    fold.emit(args.out / 'measurements.json', {'schema': 'hcis_fold_sc200_decile_timing_v1', 'arm': args.arm,
                                              'selection': 'midpoint rank of 10 equal-size raw validation point-count bins',
                                              'scenes': scenes, 'warmup_scene': scenes[4], 'repetitions': 3,
                                              'query_labels_read': False, 'rooms': measured})


if __name__ == '__main__':
    main()
