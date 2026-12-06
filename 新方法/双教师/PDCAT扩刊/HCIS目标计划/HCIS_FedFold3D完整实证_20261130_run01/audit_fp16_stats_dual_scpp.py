"""Run the sealed E2 FP16 transport audit on one ScanNet++ dual-teacher support seal."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[key] = '2'

import numpy as np

AUDIT_SHA = '6ad60903a2bfc71eb881e96cf89fdee6187a890d48682004d9188f4bb56ab14c'
SUPPORT_SHA = 'b3c7b0de871a8a3cc9080b718bc119adb2e413060363f5c98308c027093b3e4b'
HEX = re.compile('[0-9a-f]{64}')


def need(ok, what):
    if not ok:
        raise ValueError(what)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned_module(filename, digest):
    path = Path(__file__).resolve().with_name(filename)
    need(file_sha(path) == digest, f'wrong CPU dependency: {path}')
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    need(file_sha(path) == digest, f'CPU dependency changed during load: {path}')
    return m


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode, 'use python -I -B')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--support-dir', required=True, type=Path)
    p.add_argument('--support-seal-sha256', required=True)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    need(HEX.fullmatch(args.support_seal_sha256) is not None, 'expected a SHA-256 support seal')
    out = args.out.resolve()
    support = args.support_dir.resolve(strict=True)
    need(not out.exists() and out.parent.is_dir() and not out.is_relative_to(support), 'write a new JSON outside the support seal')
    ops = pinned_module('audit_fp16_stats.py', AUDIT_SHA)
    loader = pinned_module('support_dual_scpp.py', SUPPORT_SHA)
    base = ops.baselines()
    bank, ident, _ = loader.load_e2_support(support, args.support_seal_sha256)
    x, y, rooms, _, k = base.validate(bank)
    r = ident['registration']
    name = f'dualteacher_scpp_k5_r{r}'
    n_rooms = len(np.unique(rooms))
    need(out.name == f'e2_fp16_stats_{name}.json', 'output name must match the scope in the support seal')
    need(ident['source_model'] == base.DUAL_SOURCE and ident['dataset'] == 'ScanNet++' and ident['shot'] == 5
         and ident['role'] == 'train_support' and ident['row_alignment_and_whitelist_verified'] is True
         and ident['seal_sha256'] == args.support_seal_sha256 and k == 30 and x.shape[1] == 256
         and (len(x), n_rooms) == loader.PINS[r][-2:], 'unexpected support role or dimensions')
    kept = base.split_rooms(y, rooms, k, base.TEST_SEED, 2)
    train, test = np.flatnonzero(kept), np.flatnonzero(~kept)
    need(len(np.intersect1d(rooms[train], rooms[test])) == 0, 'holdout overlaps training rooms')
    held, _, _ = ops.evaluate_fit(x[train], y[train], rooms[train], k, base, heldout=(x[test], y[test]))
    full, _, _ = ops.evaluate_fit(x, y, rooms, k, base)
    evidence = {'scope': name, 'source_authority': ident, 'classes': k,
                'common_E2_room_holdout': {'train': base.split_info(y[train], rooms[train], train),
                                           'test': base.split_info(y[test], rooms[test], test),
                                           'room_overlap': 0, 'seed': base.TEST_SEED, 'min_train_rooms_per_class': 2,
                                           'scope': 'new sealed support only; same E2 split rule, not compared to a prior FP64 matrix row',
                                           'FP64_predictions_match_same_support_central_oracle': True, 'query_metric': False},
                'outer_fit': held, 'full_support_fit': full}
    report = {'schema': 'e2_class_room_stats_fp16_audit_v1', 'status': 'completed', 'family': 'dualteacher',
              'scope_count': 1, 'registrations': [evidence], 'source_support_seal_sha256': args.support_seal_sha256,
              'software': {'wrapper_sha256': file_sha(Path(__file__)), 'original_FP16_audit_sha256': AUDIT_SHA,
                           'support_dual_scpp_loader_sha256': SUPPORT_SHA, 'verified_E2_loader_sha256': ops.BASE_SHA,
                           'python': sys.version.split()[0], 'numpy': np.__version__, 'requested_BLAS_threads': 2,
                           'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES']},
              'recipe': {'solver': 'original evaluate_fit: FP64 class-room means, direct IEEE binary16 cast, FP64 decode and reduction',
                         'objective': '1/(K*R_c*n_cr) per point, gamma=.01 and trace-relative ridge; no clipping, rescaling or PSD repair',
                         'comparison': 'pure top1 on identical authorized support holdout; not query HM'},
              'wire': {'one_packet_per_simulated_physical_room': True,
                       'layout': '6-byte tag and class count; each class has u16 ID + u32 point count + Gram upper triangle + RHS mean',
                       'downlink': 'no fit downlink; optional final FP64 W counted separately',
                       'dense_size_caution': '30-class 81152 B and 57-class 94976 B are single float payloads without headers, not federation totals',
                       'actual_serialization_not_network_measurement': True},
              'limits': {'cpu_only': True, 'query_or_GT_read': False, 'model_training_run': False, 'new_INT8_execution': False,
                         'raw_support_or_W_persisted': False, 'previous_15_rerun': False, 'old_E2_modified': False}}
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(f'{name}: {len(x)} rows, {k} classes, {n_rooms} rooms; SHA-256 {file_sha(out)}', flush=True)


if __name__ == '__main__':
    main()
