#!/usr/bin/env python3
"""GPU6 #57 only: parameterized SC200 dual-teacher 101-head CUDA grouped readout."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import time


ENTRY = Path(__file__).resolve()
ACCEL_SHA = 'cddd9a3ae089a78912934d7ac3a8df7bf2835b6797aae7648c84c488a8e620f8'
POOL_SHA = '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559'
GPU_UUID = 'GPU-08c18383-d265-e4b2-8b59-0a3b4b7e836e'
AXIS = {}


def load_accel():
    path = ENTRY.with_name('query_multihead_aligned_accel.py')
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != ACCEL_SHA:
        raise RuntimeError('unexpected frozen accelerator')
    spec = importlib.util.spec_from_file_location('hcis_gpu6_sc200_accel', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(blob, str(path), 'exec'), module.__dict__)
    return module


ACC = load_accel()
V2, A, M, C, need = ACC.V2, ACC.A, ACC.M, ACC.C, ACC.need


def validate_receipt(env, record, uid, worker_sha):
    need(tuple(env.get(k) for k in ('HCIS_GPU_RESERVATION_ID', 'HCIS_GPU_INDEX', 'CUDA_VISIBLE_DEVICES',
                                    'CUDA_DEVICE_ORDER', 'HCIS_OWNER_UID')) == ('57', '6', GPU_UUID, 'PCI_BUS_ID', str(uid)),
         'actual GPU6 #57 launch_pool environment required')
    book, samples = record['book'], record['guarded_samples']
    need((book['id'], book['gpu'], book['uuid']) == (57, 6, GPU_UUID) and record['worker_sha256'] == worker_sha
         and len(samples) == 2 and all((s['gpu'], s['uuid']) == (6, GPU_UUID) and 0 <= s['used_mib'] <= 1024
                                        and s['free_mib'] >= 24000 for s in samples),
         'GPU6 receipt has wrong booking, worker, or locked-device thresholds')


def check_launch(stage, out):
    need(os.environ.get('HCIS_GPU_RESERVATION_ID') == '57' and os.environ.get('HCIS_GPU_INDEX') == '6'
         and os.environ.get('CUDA_VISIBLE_DEVICES') == GPU_UUID, 'actual GPU6 #57 launch_pool environment required')
    C.safe_directories(stage, C.DEFAULT_FROZEN, out)
    uid = os.getuid()
    need(stage == ENTRY.parent == out.parent.parent and out.name == 'result'
         and all(p.stat().st_uid == uid and p.stat().st_mode & 0o077 == 0 for p in (stage, out.parent)),
         'expected private launch_pool stage and result directory')
    C.bound_file(stage / 'launch_pool.py', POOL_SHA)
    path = C.regular(out.parent / 'launch_identity.json')
    need(path.stat().st_uid == uid and 0 < path.stat().st_size <= 65536, 'invalid launcher receipt path')
    raw = path.read_bytes()
    worker_sha = C.file_sha(ENTRY)
    validate_receipt(os.environ, json.loads(raw), uid, worker_sha)
    ns = os.environ.get('HCIS_ORIGINAL_NETNS')
    need(ns and os.readlink('/proc/self/ns/net') != ns and {n for _, n in socket.if_nameindex()} <= {'lo', 'tunl0'}
         and not Path('/proc/net/route').read_text().splitlines()[1:], 'isolated no-network namespace required')
    return dict(reservation_id=57, gpu_index=6, gpu_uuid=GPU_UUID, network_isolated=True,
                launch_pool_sha256=POOL_SHA, launch_receipt_sha256=C.sha(raw), launch_worker_sha256=worker_sha)


def run_aligned(args, scope, rows, manifest, manifest_sha):
    launch = check_launch(args.stage, args.out)
    need(scope.name == AXIS['scope'] and scope.family == 'dualteacher' and scope.ds == 'sc200'
         and scope.registration in (1, 2, 3, 4, 5) and scope.classes == C.K
         and len(scope.readouts.branches) == AXIS['branches']
         and A.ordered_branch_sha256(scope.readouts.branches) == AXIS['sha'],
         'GPU6 entry only accepts the preregistered aligned SC200 axis')
    audit = M.ReadAudit(scope)
    sys.addaudithook(audit)
    scope.readouts.asset_sha256[str(ENTRY)] = launch['launch_worker_sha256']
    assets = {**scope.assets, scope.config: scope.config_sha, scope.checkpoint: scope.checkpoint_sha,
              scope.support: scope.support_sha, manifest: manifest_sha, C.EXTRACTOR: C.EXTRACTOR_SHA,
              ENTRY: launch['launch_worker_sha256'], args.stage / 'launch_pool.py': POOL_SHA,
              args.out.parent / 'launch_identity.json': launch['launch_receipt_sha256'],
              **{C.REPO / name: digest for name, digest in scope.source_hashes.items()}}
    stamps = {p: C.bound_file(p, digest) for p, digest in assets.items()}
    fio = C.load_bound_module(C.EXTRACTOR, C.EXTRACTOR_SHA, 'hcis_gpu6_frozen_extractor')
    fio._find_root = lambda _: C.REPO
    import torch
    need(torch.cuda.device_count() == 1 and torch.cuda.current_device() == 0, 'one launcher CUDA device required')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ex = fio.FrozenExtractor(scope.config, scope.checkpoint, device='cuda:0', seed=C.SEED)
    need(ex.shot == 5 and ex.regis == scope.registration and ex.data_root == scope.data_root and ex.num_base == 12
         and ex.num_classes == C.K and ex.config_sha256 == scope.config_sha and ex.checkpoint_sha256 == scope.checkpoint_sha,
         'frozen SC200 extractor identity changed')
    ex._ensure_model()
    need(ex.sha256_model() == scope.state_sha and not ex.model.training
         and not any(p.requires_grad for p in ex.model.parameters()), 'unexpected frozen model state')
    from pointcept.datasets.utils import collate_fn
    dataset = ex._dataset('val')
    need(set(dataset.scene_to_idx) == {r['scene'] for r in rows}, 'official validation membership changed')

    def infer(row):
        start = time.perf_counter()
        scene = row['scene']
        paths = {scope.data_root / 'val' / scene / (k + '.npy'): v for k, v in row['geometry'].items()}
        audit.current = set(paths)
        try:
            geom = C.verify_geometry(paths)
            ready = time.perf_counter()
            raw, p0, info = C.extract_room(torch, fio, ex, dataset, collate_fn, scene, row['points'])
            extracted = time.perf_counter()
            need(all(C.sid(p) == old and audit.opens.get(p, 0) >= 2 for p, old in geom.items()),
                 'verified geometry changed or was not used')
            labels = M.representative_predictions(raw, p0, scope.readouts)
            del raw, p0
            info.update(geometry_seconds=ready-start, extract_seconds=extracted-ready,
                        readout_seconds=time.perf_counter()-extracted)
            return labels, info
        finally:
            audit.current.clear()

    def final_meta():
        need(len(audit.opens) == len(rows) * len(C.GEOMETRY) and ex.sha256_model() == scope.state_sha
             and not ex.model.training and all(C.sid(p) == old for p, old in stamps.items()),
             'frozen assets, model or query read inventory changed')
        calibrations = lambda heads: {k: {'temperature': v[-2], 'alpha': v[-1]} for k, v in heads.items()}
        return dict(manifest_sha256=manifest_sha, source_ledger_sha256=M.HOP_LEDGER_SHA,
                    geometry_inventory_sha256=M.DATASETS['sc200'][-1], geometry_paths_verified=len(audit.opens),
                    checkpoint_sha256=scope.checkpoint_sha, model_state_sha256=scope.state_sha, config_sha256=scope.config_sha,
                    extractor_sha256=C.EXTRACTOR_SHA, registration_sha256=scope.support_sha, support_seal_sha256=scope.support_seal_sha,
                    class_names=ex.class_names, raw_class_ids=ex.raw_class_ids, class_order_sha256=C.sha(C.json_bytes(ex.class_names)),
                    input_candidate_sha256=scope.readouts.asset_sha256, script_sha256=launch['launch_worker_sha256'],
                    core_script_sha256=C.file_sha(Path(C.__file__)), frozen_matrix_sha256=C.file_sha(Path(M.__file__)),
                    source_rule='native per-fragment FP32 softmax sum then row normalization; argmax',
                    e2_rule='FP64 affine + class mask + support temperature + recorded P0 fusion; degenerate fallback',
                    e4_rule='pure FP64 raw feature @ W argmax; no fitting or fusion',
                    e2_branch_parameters=calibrations(scope.readouts.e2), extra_branch_parameters=calibrations(scope.readouts.extra),
                    inverse_rule='identity', runtime=dict(torch=str(torch.__version__), numpy=M.np.__version__,
                                                        device=torch.cuda.get_device_name(0), **launch))

    M.write_set(args.out, scope, rows, infer, final_meta)


def main(argv=None):
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with Python -I -B')
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--stage', type=Path, required=True)
    p.add_argument('--candidate-dir', type=Path, default=C.DEFAULT_FROZEN)
    p.add_argument('--scope', required=True)
    p.add_argument('--expected-branches', type=int)
    p.add_argument('--expected-branch-sha')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-inputs-only', action='store_true')
    mode.add_argument('--out', type=Path)
    args = p.parse_args(argv)
    core_args = ['--stage', str(args.stage), '--candidate-dir', str(args.candidate_dir), '--scope', args.scope]
    if args.check_inputs_only:
        return V2.main([*core_args, '--check-inputs-only'])
    need(args.expected_branches is not None and args.expected_branch_sha is not None, 'write mode needs the bound axis')
    AXIS.update(scope=args.scope, branches=args.expected_branches, sha=args.expected_branch_sha)
    old_guard, old_run = C.check_launcher, M.run
    try:
        C.check_launcher = lambda: check_launch(args.stage, args.out)
        M.run = run_aligned
        with ACC.accel_hooks():
            V2.main([*core_args, '--out', str(args.out)])
    finally:
        C.check_launcher, M.run = old_guard, old_run


if __name__ == '__main__':
    main()
