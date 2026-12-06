#!/usr/bin/env python3
"""Single-process readout microbenchmark for the sealed SC200 r1 101-head axis."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace
import zipfile

import numpy as np


ENTRY = Path(__file__).resolve()
ACCEL_SHA = 'cddd9a3ae089a78912934d7ac3a8df7bf2835b6797aae7648c84c488a8e620f8'
POOL_SHA = '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559'
GPU_UUID = 'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f'
SCOPE = 'dualteacher_sc200_k5_r1'
AXIS_SHA = '8a39eb6edcf41c0a44b368ca6edb284542b921263aed3e82bd52aaad59d86cf8'
WARMUP, REPEATS = 1, 3


def load_accel():
    path = ENTRY.with_name('query_multihead_aligned_accel.py')
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != ACCEL_SHA:
        raise RuntimeError('unexpected frozen grouped readout implementation')
    spec = importlib.util.spec_from_file_location('hcis_sc200_grouped_bench_accel', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    exec(compile(blob, str(path), 'exec'), mod.__dict__)
    return mod


ACC = load_accel()
V2, B, A, M, C, need = ACC.V2, ACC.B, ACC.A, ACC.M, ACC.C, ACC.need
SUPPORT = C.ROOT / 'work2_anchor_readout_20261111_v1/runs/sc200_k5_r1_support_s20261106_a5'
SUPPORT_SEAL = 'd7cbb97e71d539c2912af5071e156bd6639f7297fc06e7f7ce6d881a903f13a7'
BANK_SHA = '38b7d9405fefe20bc1aa1cdaf78239e23b95746cd553c8a7ad154942c4cf25db'
SUPPORT_ROWS = 7142


def check_guard(stage, out):
    env = os.environ
    need(env.get('HCIS_GPU_RESERVATION_ID') == '36' and env.get('HCIS_GPU_INDEX') == '7'
         and env.get('CUDA_VISIBLE_DEVICES') == GPU_UUID and env.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID',
         'this benchmark requires the actual launch_pool GPU7 #36 environment')
    C.safe_directories(stage, C.DEFAULT_FROZEN, out)
    uid = os.getuid()
    need(env.get('HCIS_OWNER_UID') == str(uid) and stage == ENTRY.parent and out.name == 'result'
         and out.parent.parent == stage and all(p.stat().st_uid == uid and p.stat().st_mode & 0o077 == 0
                                              for p in (stage, out.parent)), 'not a private launcher-owned result path')
    C.bound_file(stage / 'launch_pool.py', POOL_SHA)
    receipt_path = C.regular(out.parent / 'launch_identity.json')
    need(receipt_path.stat().st_uid == uid and receipt_path.stat().st_size <= 65536, 'invalid launcher receipt')
    raw = receipt_path.read_bytes()
    receipt = json.loads(raw)
    book, samples = receipt['book'], receipt['guarded_samples']
    need((book['id'], book['gpu'], book['uuid']) == (36, 7, GPU_UUID)
         and receipt['worker_sha256'] == C.file_sha(ENTRY) and len(samples) == 2
         and all(s['gpu'] == 7 and s['uuid'] == GPU_UUID and s['used_mib'] <= 1024 and s['free_mib'] >= 24000
                 for s in samples), 'GPU7 booking or locked-device receipt does not match this entry')
    ns = env.get('HCIS_ORIGINAL_NETNS')
    need(ns and os.readlink('/proc/self/ns/net') != ns and {n for _, n in socket.if_nameindex()} <= {'lo', 'tunl0'}
         and not Path('/proc/net/route').read_text().splitlines()[1:], 'isolated no-network namespace required')
    return dict(reservation_id=36, gpu_index=7, gpu_uuid=GPU_UUID, network_isolated=True,
                launch_pool_sha256=POOL_SHA, launch_receipt_sha256=C.sha(raw))


def support_block():
    seal = M.bound_json(SUPPORT / 'seal.json', SUPPORT_SEAL)
    need(tuple(seal[key] for key in ('status', 'stage', 'key', 'seed')) == ('complete', 'support', 'sc200_k5_r1', C.SEED)
         and seal['inputs']['checkpoint_sha256'] == C.CHECKPOINT_SHA and seal['extra']['model_state_sha256'] == C.STATE_SHA
         and seal['files']['bank.npz'] == BANK_SHA and seal['extra']['support_points'] == SUPPORT_ROWS,
         'unexpected sealed, same-backbone training support')
    path = C.regular(SUPPORT / 'bank.npz')
    need(0 < path.stat().st_size <= 16 * 1024**2, 'training support archive size exceeds microbenchmark bound')
    stamp = C.bound_file(path, BANK_SHA)  # Opaque bank digest only; never open the label member.
    arrays = {}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        need(len(names) == len(set(names)) and {'feat.npy', 'p0.npy'} <= set(names), 'missing or ambiguous benchmark inputs')
        for name, width in (('feat', C.D), ('p0', C.K)):
            item = archive.getinfo(name + '.npy')
            with archive.open(item) as stream:
                version = np.lib.format.read_magic(stream)
                header = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}.get(version)
                need(header is not None, 'unsupported benchmark NPY header')
                shape, fortran, dtype = header(stream, max_header_size=4096)
                need(shape == (SUPPORT_ROWS, width) and not fortran and dtype == np.dtype('<f4')
                     and stream.tell() + SUPPORT_ROWS * width * dtype.itemsize == item.file_size,
                     f'bad sealed feature or P0 header: {name}')
            with archive.open(item) as stream:
                arrays[name] = np.lib.format.read_array(stream, allow_pickle=False, max_header_size=4096)
    need(C.sid(path) == stamp, 'sealed training support changed while being read')
    idx = np.arange(C.BLOCK) % SUPPORT_ROWS
    return arrays['feat'][idx], arrays['p0'][idx], dict(
        origin='sealed training support, not validation features', seal_sha256=SUPPORT_SEAL, bank_sha256=BANK_SHA,
        source_rows=SUPPORT_ROWS, block_rule='original row order repeated modulo 7142 then truncated',
        decoded_members=['feat.npy', 'p0.npy'])


def r1_pack(candidate_dir):
    B.read_directory(candidate_dir)
    row = B.load_batch(B.BLUEPRINT_ROOT)[SCOPE]
    scope = M.scope_inputs(SCOPE, candidate_dir, C.DEFAULT_FROZEN, M.HOP_E4)
    B.add_blueprint(scope, B.BLUEPRINT_ROOT, row)
    V2.append_fedavg(scope, SimpleNamespace(blueprint_root=B.BLUEPRINT_ROOT), row, V2.load_batches()[SCOPE])
    return scope.readouts, dict(blueprint_batch_sha256=B.BATCH_SHA, blueprint_readouts_sha256=row['npz_sha256'],
                                dp_fedavg_v2=scope.dp_fedavg_v2)


def measure(torch, device, pack, raw, p0):
    need(len(pack.branches) == 101 and A.ordered_branch_sha256(pack.branches) == AXIS_SHA, 'wrong r1 branch axis')
    sync = (lambda: torch.cuda.synchronize(0)) if device == 'cuda:0' else (lambda: None)

    def timed(fn):
        sync()
        start = perf_counter()
        value = fn()
        sync()
        return value, perf_counter() - start

    with torch.no_grad(), B.blueprint_names():
        engine, setup_seconds = timed(lambda: ACC.GroupedFP64(torch, device, pack))
        base = M.representative_predictions
        ref = lambda: A.score_aligned(base, raw, p0, pack, C.BLOCK)
        grouped = lambda: engine.score(raw, p0, base, C.BLOCK)
        samples, base_sha = [], None
        for i in range(WARMUP + REPEATS):
            wanted, cpu_seconds = timed(ref)
            (actual, counts), candidate_seconds = timed(grouped)
            need(actual.shape == wanted.shape == (101, len(raw)) and actual.dtype == wanted.dtype == np.uint8,
                 'wrong benchmark label layout')
            diffs = int(np.count_nonzero(actual != wanted))
            need(diffs == 0, f'microbenchmark label mismatch in repeat {i}: {diffs}')
            digest = C.sha(actual)
            need(base_sha is None or digest == base_sha, 'labels differ across same-input repeats')
            base_sha = digest
            if i >= WARMUP:
                samples.append(dict(cpu_reference_seconds=cpu_seconds, grouped_seconds=candidate_seconds, **counts))
    return dict(candidate_device=device, grouped_setup_upload_seconds=setup_seconds, warmups=WARMUP,
                block_points=len(raw), branches=101, branch_order_sha256=AXIS_SHA,
                raw_block_sha256=C.sha(raw), p0_block_sha256=C.sha(p0), labels_sha256=base_sha,
                labels_match_every_repeat=True, repeats=samples,
                median_cpu_reference_seconds=median(r['cpu_reference_seconds'] for r in samples),
                median_grouped_seconds=median(r['grouped_seconds'] for r in samples),
                timing='same process, input copies and fallback included; no pipeline or cross-process speed claim')


def self_test():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng(302)
    def head(i):
        return (rng.normal(0, .1, (C.D, C.K)), np.zeros(C.K), np.arange(C.K) % 3 != 0, .5 + i / 100., (i % 5) / 4.)

    e2 = {name: head(i) for i, name in enumerate(C.E2_NAMES)}
    e4 = {name: head(i)[0] for i, name in enumerate(C.E4_NAMES)}
    e4[C.E4_NAMES[0]].fill(0)
    extra = {name: head(i) for i, name in enumerate((*B.EXTRAS, *V2.BRANCHES))}
    pack = A.AlignedReadouts(e2, e4, {}, extra, A.ordered_branch_sha256(extra), None)
    raw = rng.standard_normal((257, C.D)).astype(np.float32)
    raw[0] = 0
    p0 = rng.dirichlet(np.ones(C.K), len(raw)).astype(np.float32)
    report = measure(torch, 'cpu', pack, raw, p0)
    need(all(r['cpu_reference_head_blocks'] > 0 for r in report['repeats']), 'synthetic near-tie fallback was not exercised')
    print(json.dumps(dict(report, scope='synthetic CPU only', gpu_used=False, real_input_accessed=False)))


def main(argv=None):
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with Python -I -B')
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--stage', type=Path)
    parser.add_argument('--candidate-dir', type=Path, default=C.DEFAULT_FROZEN)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--out', type=Path, help='injected by launch_pool for actual GPU7 #36 only')
    mode.add_argument('--self-test', action='store_true', help='fabricated CPU-only inputs; writes nothing')
    args = parser.parse_args(argv)
    if args.self_test:
        need(args.stage is None and args.candidate_dir == C.DEFAULT_FROZEN, '--self-test takes no real input options')
        return self_test()
    need(args.stage is not None, 'actual launcher mode also requires --stage')
    launch = check_guard(args.stage, args.out)
    raw, p0, origin = support_block()
    pack, lineage = r1_pack(args.candidate_dir)
    import torch
    need(torch.cuda.device_count() == 1 and torch.cuda.current_device() == 0, 'expected one launcher-bound CUDA GPU')
    torch.set_num_threads(4)
    report = dict(measure(torch, 'cuda:0', pack, raw, p0), scope=SCOPE, input=origin, weight_lineage=lineage,
                  launcher=launch, accel_sha256=ACCEL_SHA, benchmark_sha256=C.file_sha(ENTRY),
                  torch_version=str(torch.__version__), numpy_version=np.__version__, gpu_name=torch.cuda.get_device_name(0),
                  query_accessed=False, gt_read=False, benchmark_only=True)
    args.out.mkdir(mode=0o700, exist_ok=False)
    with (args.out / 'benchmark.json').open('xb') as f:
        f.write(C.json_bytes(report))
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
