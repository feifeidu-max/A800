#!/usr/bin/env python3
"""Run one frozen HOP3D 100-branch CUDA-FP64 scope under GPU5 booking #74."""
import argparse
import ast
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


ENTRY = Path(__file__).resolve()
ACCEL_SHA = 'cddd9a3ae089a78912934d7ac3a8df7bf2835b6797aae7648c84c488a8e620f8'
MATRIX_SHA = 'ce878fcaa905d2ccccf467b198f7dbfacf71e6c05b658d7a2cbc04f89e3f1048'
LAUNCHER = 'launch_pool_res74.py'
LAUNCHER_SHA = '694838e2f5a78a9a0f172ed23bb96da0be345f9bbee5436db312bedc448c2d4d'
RID, GPU = 74, 5
UUID = 'GPU-a9259000-9518-f407-b46e-d1331b8d7018'
START, END = '2026-12-01 19:00', '2026-12-02 03:00'
UTC8 = timezone(timedelta(hours=8))
SCOPES = tuple(f'hop3d_{ds}_k5_r{r}' for ds in ('sc200', 'scpp') for r in range(1, 6))


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def load_accel():
    path = ENTRY.with_name('query_multihead_aligned_accel.py')
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == ACCEL_SHA, 'unexpected frozen grouped accelerator')
    spec = importlib.util.spec_from_file_location('hcis_p1_res74_accel', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    return module


def run_with_res74(M, C):
    path = Path(M.__file__).resolve(strict=True)
    source = ast.parse(C.bound_bytes(path, MATRIX_SHA), filename=str(path))
    run, = (node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
    assignment, = (node for node in run.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == 'gpu_index' for target in node.targets))
    table = assignment.value.value
    need(isinstance(table, ast.Dict) and ast.literal_eval(table) == {35: '5', 57: '6'}, 'unexpected frozen GPU table')
    # Specialize just the verified run function in memory; do not change its scientific operations.
    table.keys.append(ast.Constant(RID))
    table.values.append(ast.Constant(str(GPU)))
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[run], type_ignores=[])), str(path), 'exec'),
         vars(M), namespace)
    return namespace['run']


def validate_receipt(record, worker_sha, locks, now):
    book, samples = record['book'], record['guarded_samples']
    need((book['id'], book['gpu'], book['uuid'], book['starts_utc8'], book['ends_utc8']) ==
         (RID, GPU, UUID, START, END) and 'version' in book and record['worker_sha256'] == worker_sha
         and record['locks'] == list(locks), 'launcher receipt booking, worker identity or lock paths differ')
    need(isinstance(samples, list) and len(samples) == 2 and all(
         (s['gpu'], s['uuid']) == (GPU, UUID) and type(s['used_mib']) is int and 0 <= s['used_mib'] <= 1024
         and type(s['free_mib']) is int and s['free_mib'] >= 24000 for s in samples),
         'two locked GPU5 memory/UUID samples required')
    parse = lambda stamp: datetime.strptime(stamp, '%Y-%m-%d %H:%M').replace(tzinfo=UTC8)
    start, end, verified = map(parse, (START, END, book['verified_utc8']))
    seconds = record['maximum_seconds']
    need(type(seconds) is int and 60 <= seconds <= 7200 and start <= verified <= now < end
         and (end - verified).total_seconds() >= seconds + 180, 'launch receipt outside the authorized bounded window')


def launch_assets(args, C):
    import pwd

    C.safe_directories(args.stage, args.frozen_stage, args.out)
    uid = os.getuid()
    env = os.environ
    need(tuple(env.get(k) for k in ('HCIS_GPU_RESERVATION_ID', 'HCIS_GPU_INDEX', 'CUDA_VISIBLE_DEVICES',
                                    'CUDA_DEVICE_ORDER', 'HCIS_OWNER_UID')) ==
         (str(RID), str(GPU), UUID, 'PCI_BUS_ID', str(uid)) and pwd.getpwuid(uid).pw_name == 'duqifei',
         'requires the actual GPU5 #74 launcher environment and owner')
    job = args.out.parent
    need(args.stage == ENTRY.parent == job.parent and args.out.name == 'result'
         and all(p.stat().st_uid == uid and p.stat().st_mode & 0o077 == 0 for p in (args.stage, job)),
         'expected a private launcher-owned stage and result path')
    launcher = args.stage / LAUNCHER
    need(args.launcher_sha256 == LAUNCHER_SHA, 'expected the pinned SHA-256 of the #74 launcher')
    C.bound_file(launcher, args.launcher_sha256)
    receipt = C.regular(job / 'launch_identity.json')
    need(receipt.stat().st_uid == uid and 0 < receipt.stat().st_size <= 65536, 'invalid launcher receipt path')
    receipt_stamp = C.sid(receipt)
    raw = receipt.read_bytes()
    need(C.sid(receipt) == receipt_stamp, 'launcher receipt changed while reading')
    worker_sha, receipt_sha = C.file_sha(ENTRY), C.sha(raw)
    recovery = C.ROOT / 'work2_recovery_20261118_v1'
    locks = (recovery / 'resource_locks/gpu5.lock',
             recovery / 'repo/dual_teacher_v4/work2_joint_20261106/runs/gpu5.lock',
             C.ROOT / '.duqifei_work2_gpu5_20261112.lock')
    validate_receipt(json.loads(raw), worker_sha, tuple(map(str, locks)), datetime.now(UTC8))
    return {ENTRY: worker_sha, launcher: args.launcher_sha256, receipt: receipt_sha}, dict(
        launch_worker_sha256=worker_sha, launch_pool_sha256=args.launcher_sha256, launch_receipt_sha256=receipt_sha)


def main(argv=None):
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with Python -I -B')
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--scope', choices=SCOPES, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--launcher-sha256', required=True)
    parser.add_argument('--candidate-dir', type=Path)
    args = parser.parse_args(argv)

    acc = load_accel()
    M, C = acc.M, acc.C
    args.frozen_stage = C.DEFAULT_FROZEN
    assets, provenance = launch_assets(args, C)
    frozen_run = run_with_res74(M, C)
    old_uuid, old_check, old_run = C.GPU_UUID, C.check_launcher, M.run

    def check():
        launcher = old_check()
        need((launcher['reservation_id'], launcher['gpu_uuid']) == (RID, UUID), 'changed #74 launcher identity')
        return dict(launcher, **provenance)

    def run(native_args, scope, rows, manifest, manifest_sha):
        branches = scope.readouts.branches
        need(scope.name == args.scope and len(branches) == 100 and 'e2__loso__scalar_calibrated' in branches
             and branches[-len(acc.V2.BRANCHES):] == acc.V2.BRANCHES, 'expected the formal HOP3D 100-branch axis')
        scope.assets.update(assets)
        scope.readouts.asset_sha256.update({str(path): digest for path, digest in assets.items()})
        return frozen_run(native_args, scope, rows, manifest, manifest_sha)

    try:
        C.GPU_UUID = {**old_uuid, str(RID): UUID}
        C.check_launcher, M.run = check, run
        acc.main(['--stage', str(args.stage), '--candidate-dir', str(args.candidate_dir or args.stage),
                  '--scope', args.scope, '--out', str(args.out), '--readout-backend', 'cuda-fp64'])
    finally:
        C.GPU_UUID, C.check_launcher, M.run = old_uuid, old_check, old_run


if __name__ == '__main__':
    main()
