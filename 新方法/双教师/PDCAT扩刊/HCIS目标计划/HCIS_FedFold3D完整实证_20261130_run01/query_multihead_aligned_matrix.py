#!/usr/bin/env python3
"""Native query for the 15 sealed blueprint registrations, or read-only CPU preflight."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import struct
import sys

import numpy as np


ALIGNED_SHA = 'd14f74a09c09225a8bc5fcaae2b13fb7f07579bf5c0194fc5e81b7bcea816f06'


def load_aligned():
    path = Path(__file__).resolve().with_name('query_multihead_dual_scpp_aligned.py')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ALIGNED_SHA:
        raise RuntimeError('aligned reader differs from the frozen worker')
    spec = importlib.util.spec_from_file_location('hcis_blueprint_aligned_reader', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    return module


A = load_aligned()
M, C, need = A.M, A.C, A.need
BLUEPRINT_ROOT = C.ROOT / 'HCIS_fedfold3d_blueprint_merge_20261130.Jv3fd71J/blueprint_extra_15scopes'
BATCH_SHA = '551914a8c99b9aeae7fb137a535b68a1768893ab5576db97b261f862ad0f92a5'
EXTRA_AXIS_SHA = 'c4ba575e14264ff5d329e57d1533ed7264e04ed246fe9c030aa553d85a6936a3'
SPECTRAL = tuple(f'e4__eps{eps}__spectral_damping' for eps in ('inf', '0p5', '1', '2', '5', '10'))
EXTRAS = A.E3 + A.SITE_E5 + SPECTRAL + ('e2__loso__scalar_calibrated',)
EXTRA_LEGAL = re.compile('|'.join(map(re.escape, EXTRAS)))
GROUPS = {'E3': 16, 'E5_site': 36, 'E4_spectral': 6, 'E2_LOSO': 1}
PROFILE_SCHEMA = 'hcis_fedfold_multihead_matrix_profile_v1'


def read_directory(path):
    need(path.is_absolute() and C.ROOT in path.parents and path.resolve(strict=True) == path and path.is_dir(),
         f'not a canonical authorized work-disk directory: {path}')
    return path


def load_batch(root):
    path = root / 'batch_seal.json'
    seal = M.bound_json(path, BATCH_SHA)
    need((seal['schema'], seal['status'], seal['scope_count'], seal['head_count'], seal['branch_order_sha256']) ==
         (A.SCHEMA + '_blueprint_merge_batch_v1', 'complete', len(M.SCOPES), len(M.SCOPES) * len(EXTRAS), EXTRA_AXIS_SHA)
         and EXTRA_AXIS_SHA == A.ordered_branch_sha256(EXTRAS)
         and all(seal[k] is False for k in ('query_accessed', 'raw_data_accessed_or_copied', 'original_queues_modified')),
         'unrecognized or modified blueprint batch seal')
    records = seal['records']
    need(tuple(row['scope'] for row in records) == M.SCOPES, 'incomplete or reordered blueprint scope inventory')
    for row in records:
        name = row['scope']
        need(row['path'] == f'{name}/readouts.npz' and row['branch_order_sha256'] == EXTRA_AXIS_SHA
             and row['shape'] == [len(EXTRAS), C.D, M.DATASETS[name.split('_')[1]][1]]
             and type(row['npz_bytes']) is int and 0 < row['npz_bytes'] <= A.MAX_BYTES
             and all(C.DIGEST.fullmatch(row[k]) for k in ('npz_sha256', 'seal_sha256')),
             f'{name}: invalid blueprint batch record')
    return {row['scope']: row for row in records}


@contextmanager
def blueprint_names():
    # The sealed batch predates the PP prefix. Permit only these exact six e4__ extra names.
    old = A.SPECTRAL, A.NAMED_EXTRA
    try:
        A.SPECTRAL, A.NAMED_EXTRA = 'e4__', EXTRA_LEGAL
        yield
    finally:
        A.SPECTRAL, A.NAMED_EXTRA = old


def head_sha(w, bias, valid, temperature, alpha):
    return C.sha(struct.pack('<4sHHdd', b'E35H', *w.shape, temperature, alpha) +
                 np.packbits(valid, bitorder='little').tobytes() + w.tobytes(order='C') + bias.tobytes(order='C'))


def add_blueprint(scope, root, row):
    npz_path = root / scope.name / 'readouts.npz'
    seal_path = npz_path.with_name('seal.json')
    seal = M.bound_json(seal_path, row['seal_sha256'])
    meta, heads = seal['scope'], seal['heads']
    need(seal['schema'] == A.SCHEMA + '_blueprint_merge_seal_v1' and seal['status'] == 'complete'
         and all(seal[k] == row[k] for k in ('npz_sha256', 'npz_bytes', 'shape', 'branch_order_sha256'))
         and C.regular(npz_path).stat().st_size == row['npz_bytes']
         and tuple(meta['branches']) == tuple(h['name'] for h in heads) == EXTRAS
         and meta['branch_order_sha256'] == EXTRA_AXIS_SHA and meta['heads_by_source'] == GROUPS
         and seal['sources'] == meta['sources'] and set(seal['sources']) == set(GROUPS),
         f'{scope.name}: blueprint scope seal disagrees with the batch or branch axis')
    want = {'scope': scope.name, 'dataset': M.DATASETS[scope.ds][0], 'shot': 5, 'registration': scope.registration,
            'encoder_sha256': scope.checkpoint_sha, 'model_state_sha256': scope.state_sha,
            'support_seal_sha256': scope.support_seal_sha, 'local_classes': scope.classes, 'native_base_classes': 12,
            'source_model': M.FAMILY[scope.family], 'class_order': 'frozen checkpoint native local indices [0,K)'}
    need(all(meta.get(k) == v for k, v in want.items()) and meta['support_only'] is True
         and all(meta[k] is False for k in ('query_accessed', 'query_labels_read', 'old_queue_inputs_modified'))
         and meta['W_layout'] == '[head,feature,class] for raw_feat @ W; no transpose',
         f'{scope.name}: blueprint parent, model or native class identity differs')
    with blueprint_names():
        A.add_aligned_extra_heads(scope, npz_path, row['npz_sha256'])
    need(tuple(scope.readouts.extra) == EXTRAS, 'merged NPZ names differ from the scope seal')
    # Check the receipt itself as well as the independent NPZ digest and decoded candidate bytes.
    with np.load(io.BytesIO(C.bound_bytes(npz_path, row['npz_sha256'])), allow_pickle=False, max_header_size=4096) as z:
        need(json.loads(z['metadata'].item()) == meta, f'{scope.name}: NPZ metadata differs from its seal')
    for h, (name, head) in zip(heads, scope.readouts.extra.items()):
        need(h['name'] == name and h['W_sha256_fp64_le'] == C.sha(head[0].tobytes(order='C'))
             and h['head_sha256'] == head_sha(*head), f'{scope.name}: coefficient digest differs: {name}')
    for path, digest in ((root / 'batch_seal.json', BATCH_SHA), (seal_path, row['seal_sha256'])):
        scope.assets[path] = digest
        scope.readouts.asset_sha256[str(path)] = digest


def prepare(args, name, record):
    scope = M.scope_inputs(name, args.candidate_dir, args.frozen_stage, args.e4_hop_root)
    C.bound_file(scope.config, scope.config_sha)
    C.bound_file(scope.support, scope.support_sha)
    C.regular(scope.checkpoint)  # The native worker verifies checkpoint bytes before loading any tensors.
    add_blueprint(scope, args.blueprint_root, record)
    rows, manifest, manifest_sha = M.axis_for(scope, args.frozen_stage)
    return scope, rows, manifest, manifest_sha


def describe(scope, rows, manifest_sha, record):
    branches = scope.readouts.branches
    return dict(scope=scope.name, model_family=scope.family, dataset_key=scope.ds, dataset=M.DATASETS[scope.ds][0],
                shot=5, registration=scope.registration, num_classes=scope.classes, checkpoint_sha256=scope.checkpoint_sha,
                config_sha256=scope.config_sha, model_state_sha256=scope.state_sha, registration_sha256=scope.support_sha,
                support_seal_sha256=scope.support_seal_sha, manifest_sha256=manifest_sha,
                source_ledger_sha256=M.HOP_LEDGER_SHA, geometry_inventory_sha256=M.DATASETS[scope.ds][-1],
                axes_sha256=A.ordered_branch_sha256([(r['scene'], r['points']) for r in rows]),
                scenes=len(rows), points=sum(r['points'] for r in rows), branches_count=len(branches),
                branch_order_sha256=A.ordered_branch_sha256(branches), extra_branch_order_sha256=EXTRA_AXIS_SHA,
                merged_scope_seal_sha256=record['seal_sha256'], merged_readouts_sha256=record['npz_sha256'])


def main(argv=None):
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with Python -I -B')
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--scope', choices=('all', *M.SCOPES), default='all')
    parser.add_argument('--candidate-dir', type=Path, help='default: --stage')
    parser.add_argument('--frozen-stage', type=Path, default=C.DEFAULT_FROZEN)
    parser.add_argument('--e4-hop-root', type=Path, default=M.HOP_E4)
    parser.add_argument('--blueprint-root', type=Path, default=BLUEPRINT_ROOT)
    parser.add_argument('--profile-only', action='store_true', help='print only scorer profile bytes in CPU preflight')
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--out', type=Path, help='fresh launcher-owned result directory for a single scope')
    modes.add_argument('--check-inputs-only', action='store_true', help='check real sealed inputs and axes without query I/O')
    args = parser.parse_args(argv)
    if args.out is not None:
        if args.scope == 'all' or args.profile_only:
            parser.error('native inference takes one scope and no --profile-only')
        C.safe_directories(args.stage, args.frozen_stage, args.out)
        C.check_launcher()
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    args.candidate_dir = args.candidate_dir or args.stage
    for root in (args.stage, args.candidate_dir, args.frozen_stage, args.e4_hop_root, args.blueprint_root):
        read_directory(root)
    batch = load_batch(args.blueprint_root)
    if args.out is not None:
        scope, rows, manifest, manifest_sha = prepare(args, args.scope, batch[args.scope])
        path = Path(__file__).resolve(strict=True)
        scope.assets[path] = digest = C.file_sha(path)
        scope.readouts.asset_sha256[str(path)] = digest
        with blueprint_names(), A.aligned_matrix_hooks(M):
            M.run(args, scope, rows, manifest, manifest_sha)
        return
    scopes, reports = {}, []
    for name in (M.SCOPES if args.scope == 'all' else (args.scope,)):
        scope, rows, _, manifest_sha = prepare(args, name, batch[name])
        reports.append(describe(scope, rows, manifest_sha, batch[name]))
        scopes[name] = dict(checkpoint_sha256=scope.checkpoint_sha, branches=list(scope.readouts.branches))
        del scope, rows
    profile = dict(schema=PROFILE_SCHEMA, scopes=scopes)
    payload = C.json_bytes(profile)
    if args.profile_only:
        sys.stdout.buffer.write(payload)
    else:
        print(json.dumps(dict(status='checked', engine='native', query_accessed=False, query_labels_read=False,
                              checkpoint_tensors_loaded=False, blueprint_batch_seal_sha256=BATCH_SHA,
                              aligned_reader_sha256=ALIGNED_SHA, matrix_worker_sha256=C.file_sha(Path(M.__file__)),
                              profile_sha256=C.sha(payload), matrix_profile=profile, scopes=reports), allow_nan=False))


if __name__ == '__main__':
    main()
