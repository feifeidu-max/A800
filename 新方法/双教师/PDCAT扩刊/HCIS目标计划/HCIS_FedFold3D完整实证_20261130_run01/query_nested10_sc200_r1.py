#!/usr/bin/env python3
"""Five nested ScanNet200 r1 readouts on one frozen dual-teacher query pass."""
import argparse
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import socket
import sys
from types import SimpleNamespace
import zipfile

import numpy as np


E6_SHA = 'd78c7f6545a1e7cf0cd0edccd9f8eafe6262dc6962ae75fa350a256c314ba5ef'
ENTRY = Path(__file__).resolve()


def load_e6():
    path = ENTRY.with_name('query_e6_paired_pure.py')
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != E6_SHA:
        raise RuntimeError('unexpected frozen E6 backbone-only worker')
    spec = importlib.util.spec_from_file_location('hcis_nested10_frozen_e6', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    exec(compile(blob, str(path), 'exec'), mod.__dict__)
    return mod


Q = load_e6()
M, C, need = Q.M, Q.C, Q.need
SHOTS = (1, 2, 3, 5, 10)
BRANCHES = tuple(f'e3__nested10_prefix_{p:02d}' for p in SHOTS)
SHAPE = (len(SHOTS), C.D, C.K)
KEY = 'sc200_nested10_r1'
SCOPE = 'dualteacher_sc200_nested10_r1'
SCHEMA = 'hcis_fedfold_nested10_sc200_r1_prediction_seal_v1'
FIT_SCHEMA = 'hcis_nested10_sc200_cpu_fit_v1'
HEAD_SCHEMA = 'hcis_nested10_sc200_raw_readouts_v1'
FIT_PRODUCER = {
    '7503e581be3f8372cfdf05ab3d1a5138c154fd4b19eb935b0fb568d0ac863424':
        '7960dd1baf48c58c2d96b3b1898b67b6dd15418b72e5abd197012b3551267627',
    'df1d982dc417ffdafd24d786d3ee2e69d60ff7fa87de0a0f2313df36294b15fa':
        'c9f9baf46cb7e09c08840ba1046d39d384aaca1add27f40a2e9c02bad94e1f36',
}
TABLE_SHA = '3d9b617098a59d239933a4668e5ed5793b6b12b648d64bea097f626621bd2aed'
AUDIT_SHA = '81c0475ef6441964e08a9e2f9c2ec729f7a431eba729b49a303c73d85de0d12b'
BASE_SEAL_SHA = 'd7cbb97e71d539c2912af5071e156bd6639f7297fc06e7f7ce6d881a903f13a7'
SUPPORT_CFG_SHA = 'ec04b54a1868fc071566143451197c736290c2ec220a7702a5c1e8ded440b8aa'
SUPPORT_RECIPE_SHA = 'ff954c363d99a8cef3dda0ec83daf706177599d57edade08df1d247ad164d1b4'
NAMES_SHA = '99847a46765901f1793b1104aeac076ad3198c4209fa8d3e12e52c6971aacfe7'
PAIRS_SHA = '4a5877f1b60c146019c744280fa33d025f39f663af6d82cc935614ebe58125cb'
POOL_SHA = '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559'
BOOKS = {'35': (5, 'GPU-a9259000-9518-f407-b46e-d1331b8d7018'),
         '57': (6, 'GPU-08c18383-d265-e4b2-8b59-0a3b4b7e836e'),
         '36': (7, 'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f')}
BASE_ROWS, NOVEL_CLASSES, MAX_SUPPORT = 1536, 45, 1536 + 450 * 16
SUPPORT_FILES = {'bank.npz', 'prefix_index.npz', 'plan.json', 'support_manifest.json', 'runtime.json'}
MAX_JSON, MAX_NPZ = 8 * 1024**2, 2 * 1024**2


def input_args(parser):
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--frozen-stage', type=Path, default=C.DEFAULT_FROZEN)
    parser.add_argument('--fit-dir', type=Path, required=True)
    parser.add_argument('--fit-seal-sha256', required=True, help='externally pinned SHA-256 of the fit seal.json')
    parser.add_argument('--support-dir', type=Path, required=True, help='parent nested10 support seal; no bank arrays are read')


def bound(path, digest, limit):
    need(isinstance(digest, str) and C.DIGEST.fullmatch(digest)
         and 0 < C.regular(path).stat().st_size <= limit, f'invalid input SHA-256 or size: {path.name}')
    return C.bound_bytes(path, digest)


def archive(raw, identity):
    layouts = {'schema': ((), 'U'), 'name': ((5,), 'U'), 'novel_shots': ((5,), '<i2'),
               'W': (SHAPE, '<f8'), 'class_valid': ((5, C.K), '?'), 'metadata': ((), 'U')}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        entries = z.infolist()
        need(len(entries) == len(layouts) and set(z.namelist()) == {k + '.npy' for k in layouts}
             and sum(i.file_size for i in entries) <= MAX_NPZ, 'unexpected nested10 archive members')
        for k, (wanted_shape, wanted_dtype) in layouts.items():
            item = z.getinfo(k + '.npy')
            with z.open(item) as stream:
                version = np.lib.format.read_magic(stream)
                header = {(1, 0): np.lib.format.read_array_header_1_0,
                          (2, 0): np.lib.format.read_array_header_2_0}.get(version)
                need(header is not None, 'unexpected numeric NPY version')
                shape, fortran, dtype = header(stream, max_header_size=4096)
                need(shape == wanted_shape and not fortran and not dtype.hasobject
                     and (dtype.kind == 'U' if wanted_dtype == 'U' else dtype == np.dtype(wanted_dtype))
                     and stream.tell() + math.prod(shape) * dtype.itemsize == item.file_size,
                     f'invalid nested10 NPY header: {k}')
    with np.load(io.BytesIO(raw), allow_pickle=False, max_header_size=4096) as p:
        meta = json.loads(p['metadata'].item())
        need(p['schema'].item() == HEAD_SCHEMA and tuple(p['name'].tolist()) == BRANCHES
             and tuple(p['novel_shots'].tolist()) == SHOTS and p['class_valid'].all()
             and meta == dict(schema=HEAD_SCHEMA, scope=identity, novel_shots=list(SHOTS), branches=list(BRANCHES),
                              score='raw_features @ W[i]', class_valid='all 57', bias=0,
                              no_P0_or_fusion=True, synthetic_only=False), 'wrong real pure nested10 readout contract')
        weights = p['W']
    need(np.isfinite(weights).all(), 'nonfinite nested10 FP64 coefficient')
    return weights


def load_fit(fit_dir, support_dir, fit_digest):
    seal_path = fit_dir / 'seal.json'
    seal = json.loads(bound(seal_path, fit_digest, MAX_JSON))
    files = seal['files']
    need(seal['schema'] == FIT_SCHEMA + '_seal' and seal['status'] == 'complete'
         and set(files) == {'readouts.npz', 'evidence.json'}, 'not a complete nested10 fit seal')
    evidence_path, pack_path = fit_dir / 'evidence.json', fit_dir / 'readouts.npz'
    evidence = json.loads(bound(evidence_path, files['evidence.json'], MAX_JSON))
    runtime, identity = evidence['runtime'], evidence['support']
    fit_sha, support_sha = runtime['script_sha256'], seal['support_seal_sha256']
    need(evidence['schema'] == FIT_SCHEMA and evidence['status'] == 'completed_real_support_only'
         and evidence['persisted_support_rows_or_predictions'] is False and evidence['query_metrics'] is None
         and runtime['isolated'] is True and runtime['no_bytecode'] is True and runtime['CUDA_VISIBLE_DEVICES'] == ''
         and fit_sha in FIT_PRODUCER, 'not an approved frozen CPU fit')
    need(all(identity.get(k) == v for k, v in dict(
        key=KEY, dataset='ScanNet200', registration=1, source_model_trained_shot=5,
        encoder_sha256=C.CHECKPOINT_SHA, model_state_sha256=C.STATE_SHA, table_sha256=TABLE_SHA,
        support_seal_sha256=support_sha, base_archive_seal_sha256=BASE_SEAL_SHA,
        base_rows_identical_to_pinned_archive_and_all_five_prefixes=BASE_ROWS,
        class_order='native base-first indices').items()) and identity['support_only'] is True
         and identity['query_accessed'] is False and identity['source_probability_present_in_nested_bank'] is False
         and C.DIGEST.fullmatch(identity['base_bytes_sha256'])
         and C.sha(C.json_bytes(identity['class_names'])) == NAMES_SHA,
         'fit support differs from the authorized native r1 nested10 experiment')
    parent_path = support_dir / 'seal.json'
    parent = json.loads(bound(parent_path, support_sha, MAX_JSON))
    inp, ext, members = parent['inputs'], parent['extra'], parent['files']
    need(tuple(parent[k] for k in ('schema_version', 'status', 'stage', 'key', 'seed')) == (1, 'complete', 'support', KEY, C.SEED)
         and set(members) == SUPPORT_FILES and all(C.DIGEST.fullmatch(d) for d in members.values())
         and all(inp.get(k) == v for k, v in dict(dataset='sc200', registration=1, source_model_trained_shot=5,
             nested_novel_shots=list(SHOTS), table_sha256=TABLE_SHA, registration_audit_sha256=AUDIT_SHA,
             checkpoint_sha256=C.CHECKPOINT_SHA, model_state_sha256=C.STATE_SHA, config_sha256=SUPPORT_CFG_SHA,
             geometry_recipe_config_sha256=SUPPORT_RECIPE_SHA, worker_sha256=FIT_PRODUCER[fit_sha]).items())
         and inp['base']['seal_sha256'] == BASE_SEAL_SHA
         and tuple(ext[k] for k in ('rows', 'feature_dim', 'class_order', 'num_base', 'num_classes', 'novel_scene_passes',
                                    'base_scene_passes', 'training_updates')) == (identity['rows'], C.D, 'base_first', 12, C.K, 450, 0, 0)
         and all(ext[k] is False for k in ('source_head_used', 'query_data_read', 'query_gt_read'))
         and all(ext[k] is True for k in ('original_row_id', 'prefixes_share_one_feature_array', 'shots_are_scan_counts_not_physical_room_counts')),
         'support seal does not match the approved fitter/producer pair, frozen model or 10-shot table')
    bind = {'plan_sha256': 'plan.json', 'manifest_sha256': 'support_manifest.json',
            'bank_sha256': 'bank.npz', 'prefix_index_sha256': 'prefix_index.npz'}
    need(all(identity[k] == members[f] for k, f in bind.items()), 'fit used different support files')
    plan_path, manifest_path = support_dir / 'plan.json', support_dir / 'support_manifest.json'
    plan = json.loads(bound(plan_path, members['plan.json'], MAX_JSON))
    support = json.loads(bound(manifest_path, members['support_manifest.json'], MAX_JSON))
    limits = plan['audited_prefix_plan']
    need(plan['class_names'] == identity['class_names'] and len(plan['native_to_raw_label_ids']) == C.K
         and C.sha(C.json_bytes(list(zip(plan['class_names'], plan['native_to_raw_label_ids'])))) == PAIRS_SHA
         and limits['protocol'] == 'ordered_per_class_prefixes_of_single_exact_10shot_source_v1'
         and limits['dataset_key'] == 'sc200' and limits['registration'] == 1
         and limits['source_10shot']['sha256'] == TABLE_SHA
         and tuple(x['shots_per_novel_class'] for x in limits['stages']) == SHOTS
         and support['query_data_read'] is False and support['query_gt_read'] is False,
         'support metadata does not bind the 10-shot prefixes and native labels')
    readouts = evidence['readouts']
    payload = bound(pack_path, files['readouts.npz'], MAX_NPZ)
    need(readouts == dict(file='readouts.npz', sha256=files['readouts.npz'], bytes=len(payload), shape=list(SHAPE)),
         'fit coefficient receipt differs')
    weights = archive(payload, identity)
    stages, support_stages = evidence['stages'], support['stages']
    need(len(stages) == len(support_stages) == len(SHOTS), 'expected all five nested stages')
    before, previous, hashes = 0, 0, []
    for i, (shot, name, stage, source) in enumerate(zip(SHOTS, BRANCHES, stages, support_stages)):
        end = stage['rows']
        base = BASE_ROWS if not i else 0
        additions = NOVEL_CLASSES * (shot - previous)
        digest = C.sha(weights[i].tobytes(order='C'))
        need(tuple(stage[k] for k in ('novel_shots_per_class', 'name', 'base_rows_shared', 'added_rows')) ==
             (shot, name, BASE_ROWS, end - before)
             and tuple(source[k] for k in ('novel_shots_per_class', 'end_exclusive', 'base_rows', 'novel_rows', 'active_physical_rooms')) ==
             (shot, end, BASE_ROWS, end - BASE_ROWS, stage['active_physical_rooms'])
             and base + additions <= end - before <= base + 16 * additions
             and len(stage['R_c']) == C.K and min(stage['R_c']) > 0
             and stage['fit']['W_sha256_fp64_le'] == digest
             and all(0 <= stage['fit']['central_relative_fro'][k] <= 1e-10 for k in ('G', 'H', 'W')),
             f'{name}: wrong prefix rows, coefficient digest or FP64 central parity')
        before, previous = end, shot
        hashes.append(digest)
    need(before == identity['rows'] <= MAX_SUPPORT, 'nested10 prefix union does not equal the sealed support')
    assets = {seal_path: fit_digest, evidence_path: files['evidence.json'], pack_path: files['readouts.npz'],
              parent_path: support_sha, plan_path: members['plan.json'], manifest_path: members['support_manifest.json']}
    receipt = dict(fit_seal_sha256=fit_digest, fit_script_sha256=fit_sha, support_seal_sha256=support_sha,
                   support_producer_sha256=FIT_PRODUCER[fit_sha], authorized_10shot_table_sha256=TABLE_SHA,
                   support_audit_sha256=AUDIT_SHA, fit_evidence_sha256=files['evidence.json'],
                   readouts_npz_sha256=files['readouts.npz'], W_sha256_fp64_le=hashes,
                   support_bank_sha256=identity['bank_sha256'], prefix_index_sha256=identity['prefix_index_sha256'],
                   fixed_base_archive_seal_sha256=BASE_SEAL_SHA, fixed_base_rows=BASE_ROWS,
                   novel_shots_per_class=list(SHOTS), source_model_trained_shot=5,
                   shot_unit='authorized training scans per novel class', prefix_rows=[r['rows'] for r in stages])
    return {name: w for name, w in zip(BRANCHES, weights)}, receipt, assets


def validate_launch(env, receipt, uid, worker_sha):
    rid = env.get('HCIS_GPU_RESERVATION_ID')
    need(rid in BOOKS, 'unapproved nested10 query reservation')
    index, uuid = BOOKS[rid]
    book = receipt['book']
    need(tuple(book[k] for k in ('id', 'gpu', 'uuid')) == (int(rid), index, uuid)
         and receipt['worker_sha256'] == worker_sha and env.get('HCIS_GPU_INDEX') == str(index)
         and env.get('CUDA_VISIBLE_DEVICES') == uuid and env.get('HCIS_OWNER_UID') == str(uid)
         and env.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID', 'GPU env does not match the real launch_pool receipt')
    samples = receipt['guarded_samples']
    need(len(samples) == 2 and all(r['gpu'] == index and r['uuid'] == uuid and r['used_mib'] <= 1024
                                 and r['free_mib'] >= 24000 for r in samples), 'missing locked device checks')
    return dict(reservation_id=int(rid), gpu_index=index, gpu_uuid=uuid, network_isolated=True)


def check_launch(args):
    C.safe_directories(args.stage, args.frozen_stage, args.out)
    need(args.out.name == 'result' and args.out.parent.parent == args.stage == ENTRY.parent
         and all(p.stat().st_uid == os.getuid() and p.stat().st_mode & 0o077 == 0 for p in (args.stage, args.out.parent)),
         'expected a private launch_pool result directory')
    C.bound_file(args.stage / 'launch_pool.py', POOL_SHA)
    notice = C.regular(args.out.parent / 'launch_identity.json')
    need(notice.stat().st_uid == os.getuid() and 0 < notice.stat().st_size <= 65536, 'invalid private launcher record')
    raw = notice.read_bytes()
    runtime = validate_launch(os.environ, json.loads(raw), os.getuid(), C.file_sha(ENTRY))
    netns = os.environ.get('HCIS_ORIGINAL_NETNS')
    need(netns and os.readlink('/proc/self/ns/net') != netns
         and {name for _, name in socket.if_nameindex()} <= {'lo', 'tunl0'}
         and not Path('/proc/net/route').read_text().splitlines()[1:], 'isolated no-network namespace required')
    return dict(runtime, launch_receipt_sha256=C.sha(raw), launch_pool_sha256=POOL_SHA)


def frozen_scope(args):
    cfg = args.frozen_stage / 'config_inference.py'
    support = C.DATA / 'sc200_regis_5_10.txt'  # Backbone registration, not the nested fitting table.
    entry = M.bound_json(M.HOP_LEDGER, M.HOP_LEDGER_SHA)['entries']['sc200_k5_r1']
    scope = SimpleNamespace(name=SCOPE, family='dualteacher', ds='sc200', registration=1, data_root=C.DATA,
                            support=support, readouts=SimpleNamespace(branches=BRANCHES), geometry=entry['query_geometry'])
    rows, manifest, digest = M.axis_for(scope, args.frozen_stage)
    pins = {cfg: C.CONFIG_SHA, support: C.SUPPORT_SHA, manifest: digest, M.HOP_LEDGER: M.HOP_LEDGER_SHA,
            C.EXTRACTOR: C.EXTRACTOR_SHA, **{C.REPO / name: sha for name, sha in {
                **entry['source_sha256'], **M.BACKBONE}.items()}}
    return scope, rows, cfg, digest, pins


def predict(args, weights, fit, fit_assets, frozen, launcher):
    scope, rows, cfg, manifest_sha, pins = frozen
    audit = M.ReadAudit(scope)
    sys.addaudithook(audit)
    assets = {**pins, **fit_assets, C.CHECKPOINT: C.CHECKPOINT_SHA,
              args.out.parent / 'launch_identity.json': launcher['launch_receipt_sha256']}
    stamps = {p: C.bound_file(p, digest) for p, digest in assets.items()}
    fio = C.load_bound_module(C.EXTRACTOR, C.EXTRACTOR_SHA, 'hcis_nested10_query_io')
    fio._find_root = lambda _: C.REPO
    import torch
    need(torch.cuda.device_count() == 1, 'expected one launcher-visible GPU')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ex = fio.FrozenExtractor(cfg, C.CHECKPOINT, device='cuda:0', seed=C.SEED)
    need(ex.data_root == C.DATA and ex.shot == 5 and ex.regis == 1 and ex.num_classes == C.K
         and C.sha(C.json_bytes(ex.class_names)) == NAMES_SHA
         and C.sha(C.json_bytes(list(zip(ex.class_names, ex.raw_class_ids)))) == PAIRS_SHA,
         'wrong frozen SC200 encoder configuration or native columns')
    ex._ensure_model()
    from pointcept.datasets.utils import collate_fn
    from pointcept.models.default import Point, RegisTrainSegmentor
    need(type(ex.model) is RegisTrainSegmentor and ex.sha256_model() == C.STATE_SHA and not ex.model.training
         and all(not p.requires_grad for p in ex.model.parameters()), 'wrong frozen backbone/model state')
    ds = ex._dataset('val')
    need(set(ds.scene_to_idx) == {r['scene'] for r in rows}, 'official validation membership differs')

    def infer(row):
        paths = {C.DATA / 'val' / row['scene'] / (k + '.npy'): v for k, v in row['geometry'].items()}
        audit.current = set(paths)
        try:
            verified = C.verify_geometry(paths)
            raw, inverse, info = Q.fragment_features(torch, fio, ex, ds, collate_fn, Point, row)
            need(inverse is None and all(C.sid(p) == old and audit.opens.get(p, 0) >= 2 for p, old in verified.items()),
                 'geometry changed or raw rows were remapped')
            return Q.pure_labels(raw, weights, BRANCHES), info
        finally:
            audit.current.clear()

    def final_meta():
        need(len(audit.opens) == C.N_SCENES * 3 and ex.sha256_model() == C.STATE_SHA and not ex.model.training
             and all(C.sid(p) == saved for p, saved in stamps.items()), 'frozen state or input geometry changed')
        return dict(fit=fit, script_sha256=C.file_sha(ENTRY), backbone_path_worker_sha256=E6_SHA,
                    checkpoint_sha256=C.CHECKPOINT_SHA, model_state_sha256=C.STATE_SHA, config_sha256=C.CONFIG_SHA,
                    manifest_sha256=manifest_sha, geometry_inventory_sha256=M.DATASETS['sc200'][-1],
                    geometry_paths_verified=len(audit.opens), backbone_only=True, score_rule=Q.PURE,
                    inverse_rule='identity', class_names=ex.class_names, raw_class_ids=ex.raw_class_ids, runtime=launcher)

    old_schema = M.SCHEMA
    try:
        M.SCHEMA = SCHEMA
        M.write_set(args.out, scope, rows, infer, final_meta)
    finally:
        M.SCHEMA = old_schema


def main(argv=None):
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with Python -I -B')
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    input_args(p)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--out', type=Path)
    mode.add_argument('--check-inputs-only', action='store_true')
    args = p.parse_args(argv)
    launch = None
    if args.out is None:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    else:
        launch = check_launch(args)
    weights, fit, assets = load_fit(Q.work_path(args.fit_dir), Q.work_path(args.support_dir), args.fit_seal_sha256)
    frozen = frozen_scope(args)
    if args.check_inputs_only:
        C.bound_file(frozen[2], C.CONFIG_SHA)
        print(json.dumps(dict(status='checked', query_accessed=False, query_labels_read=False,
                              support_arrays_read=False, scenes=len(frozen[1]), points=C.N_POINTS,
                              branches=list(BRANCHES), fit=fit), allow_nan=False))
        return
    predict(args, weights, fit, assets, frozen, launch)


if __name__ == '__main__':
    main()
