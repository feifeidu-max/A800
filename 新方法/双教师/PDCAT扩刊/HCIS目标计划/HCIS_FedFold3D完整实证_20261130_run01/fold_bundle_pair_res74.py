#!/usr/bin/env python3
"""E7 same-context diagnostic on GPU5 reservation #74; two fresh arms, no GT."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from types import ModuleType


USER = Path('/chencen005/users/duqifei')
FROZEN = USER / 'hcis_fedfold_full_20261130_run01.k27jyP'
BASE_NAME = 'fold_bundle_replay_gpu7.py'
BASE_SHA = 'a5dcf8860dbed333d0575050a49b899ef16f5abc4c36223a13b7953f5ec42279'
LAUNCHER = 'launch_pool_res74.py'
LAUNCHER_SHA = '694838e2f5a78a9a0f172ed23bb96da0be345f9bbee5436db312bedc448c2d4d'
ORIGINAL = USER / 'HCIS_light_replay_20261130_run01'
ORIGINAL_FILES = (ORIGINAL / 'result/student_model_only.pt',
                  ORIGINAL / 'evidence/query_bundle_01/config_inference.py',
                  ORIGINAL / 'evidence/query_bundle_01/readout.npz')
BOOK, GPU, UUID = 74, 5, 'GPU-a9259000-9518-f407-b46e-d1331b8d7018'
START, END = '2026-12-01 19:00', '2026-12-02 03:00'
ARM_LIMIT = 240
ARM_SCHEMA = 'hcis_e7_same_context_arm_v1'
ROOMS = ('scene0552_01', 'scene0088_01', 'scene0549_01')
POINTS = (91978, 145650, 200947)


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def booking_ok(booking, now, limit):
    if ((booking['id'], booking['gpu'], booking['uuid']) != (BOOK, GPU, UUID)
            or (booking['starts_utc8'], booking['ends_utc8']) != (START, END)
            or type(limit) is not int or not 60 <= limit <= ARM_LIMIT):
        return False
    start, verified, end = (datetime.strptime(booking[k], '%Y-%m-%d %H:%M')
                            for k in ('starts_utc8', 'verified_utc8', 'ends_utc8'))
    return (start <= verified <= now < end and now - verified < timedelta(minutes=5)
            and end - verified >= timedelta(seconds=limit + 180) and end - now >= timedelta(seconds=limit))


def load_base(path):
    need(path.resolve(strict=True) == path and path.is_file(), 'expected the regular GPU7 replay dependency')
    data = path.read_bytes()
    need(hashlib.sha256(data).hexdigest() == BASE_SHA, 'wrong frozen GPU7 replay dependency')
    module = ModuleType('_e7_res74_base')
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    # Reuse only the pinned science helpers; its GPU7 launch path is never called.
    exec(compile(data, str(path), 'exec'), module.__dict__)
    return module


def locks_for(base):
    return [str(base.RECOVERY / 'resource_locks/gpu5.lock'),
            str(base.REPO / 'dual_teacher_v4/work2_joint_20261106/runs/gpu5.lock'),
            str(USER / '.duqifei_work2_gpu5_20261112.lock')]


def evidence_ok(base, launch, worker_sha, now):
    samples = launch['guarded_samples']
    return (booking_ok(launch['book'], now, launch['maximum_seconds']) and launch['worker_sha256'] == worker_sha
            and launch['locks'] == locks_for(base) and len(samples) == 2
            and all((s['gpu'], s['uuid']) == (GPU, UUID) and type(s['used_mib']) is int
                    and type(s['free_mib']) is int and 0 <= s['used_mib'] <= 1024 and s['free_mib'] >= 24000
                    for s in samples))


def guard(base, out):
    entry = base.regular(Path(__file__).absolute())
    stage = entry.parent
    need(stage == Path.cwd() and stage.parent == USER and stage.name.startswith('hcis_fedfold_full_')
         and out is not None and out.is_absolute() and out.name == 'result' and out.parent.parent == stage
         and out.resolve() == out and not out.exists() and not out.is_symlink()
         and out.parent.stat().st_uid == os.getuid(), 'only a fresh launch_pool_res74 job under its stage is allowed')
    base.pinned_bytes(stage / LAUNCHER, LAUNCHER_SHA)
    launch = json.loads(base.regular(out.parent / 'launch_identity.json').read_bytes())
    now = datetime.now(timezone(timedelta(hours=8))).replace(tzinfo=None)
    required_env = dict(HCIS_GPU_RESERVATION_ID=str(BOOK), HCIS_GPU_INDEX=str(GPU), CUDA_VISIBLE_DEVICES=UUID,
                        CUDA_DEVICE_ORDER='PCI_BUS_ID', HCIS_OWNER_UID=str(os.getuid()))
    worker_sha = base.sha(entry.read_bytes())
    need(evidence_ok(base, launch, worker_sha, now) and all(os.environ.get(k) == v for k, v in required_env.items()),
         'GPU5 reservation #74, worker, owner, time limit or guard evidence differs')
    original, netns = os.environ.get('HCIS_ORIGINAL_NETNS'), os.readlink('/proc/self/ns/net')
    interfaces = sorted(name for _, name in socket.if_nameindex())
    v6 = Path('/proc/net/ipv6_route')
    need(original and original != netns and set(interfaces) <= {'lo', 'tunl0'}
         and not Path('/proc/net/route').read_text(encoding='ascii').splitlines()[1:]
         and not (v6.is_file() and any(line.split()[-1] != 'lo' for line in v6.read_text().splitlines() if line.strip())),
         'network namespace is not disconnected')
    cache = out.parent / 'cache'
    need(cache.is_dir() and cache.resolve() == cache and os.environ.get('TMPDIR') == str(cache / 'tmp'),
         'expected private launch_pool_res74 cache')
    return worker_sha, cache, dict(job=str(out.parent), pid=os.getpid(), netns=netns, interfaces=interfaces,
                                   network_isolated=True)


def start_arm(base, deployment, fold, arm, device):
    if arm == 'cold':
        p = deployment.load_bundle(base.BUNDLE, base.MANIFEST_SHA)
        head = p.head.to(device)
        return p.backbone.to(device), head, head.readout, p.temperature, p.alpha, p.class_names, p.config_path
    need(arm == 'original', 'unknown comparison arm')
    cfg, w_path = (deployment.ORIGINAL / k for k in (deployment.CONFIG, deployment.READOUT))
    for path in (cfg, w_path):
        expected = deployment.PINS[path.name]
        need(deployment.identity(base.regular(path)) == expected, f'original asset changed: {path.name}')
    student = deployment.make_model(deployment.model_config(cfg), base.REPO, backbone_only=False)
    source = deployment.read_weights(base.regular(deployment.STUDENT_SNAPSHOT), deployment.HISTORICAL_STUDENT)
    need(isinstance(source, dict) and set(source) == {'state_dict'}, 'wrong original student container')
    state = source['state_dict']
    deployment.check_layout(state, student)
    student.load_state_dict(state, strict=True)
    need(deployment.state_record(student.state_dict())['state_sha256'] == base.STATE_SHA, 'frozen student state differs')
    del source, state
    w, temp, alpha, names = deployment.decision(w_path)
    w = w.to(device)
    # Match the historical GPU FoldedHead path, not the literal native inference arm.
    student.to(device)
    with fold.torch.no_grad():
        head = fold.FoldedHead(student, w)
    return student.backbone, head, w, temp, alpha, names, cfg


def run(arm, out):
    base_path = FROZEN / BASE_NAME
    base = load_base(base_path)
    worker_sha, cache, runtime = guard(base, out)
    inputs = [base.BUNDLE / name for name in base.BUNDLE_FILES] if arm == 'cold' else ORIGINAL_FILES
    report = out / 'pair_arm.json'
    allowed = [*inputs, Path(__file__).absolute(), base_path, base.INPUTS, base.SEAL, base.FIO, base.FOLD, base.LOADER,
               *base.PIPELINE]
    audit = base.ReadFence(allowed, cache, report)
    sys.addaudithook(audit)
    plan, archive = base.sealed_three()
    deployment = base.load_module(base.LOADER, base.LOADER_SHA, '_e7_pair_loader')
    for path, digest in base.PIPELINE.items():
        base.pinned_bytes(path, digest)
    fio = base.load_module(base.FIO, base.FIO_SHA, '_e7_pair_fio')
    fold = base.load_module(base.FOLD, base.FOLD_SHA, '_e7_pair_fold')
    torch = fold.torch
    torch.set_num_threads(4)
    need(torch.cuda.device_count() == 1 and tuple(base.ROOMS.items()) == tuple(zip(ROOMS, POINTS)),
         'wrong device visibility or room sequence')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = 'cuda:0'
    backbone, head, w, temp, alpha, names, recipe = start_arm(base, deployment, fold, arm, device)
    need(tuple(names) == fio.CLASS_NAMES, 'vocabulary mismatch')
    ex = base.geometry_extractor(fio, torch, base.load_recipe(recipe), backbone, device)
    ex._dataset('val')
    rows = []
    for scene, n in zip(ROOMS, POINTS):
        paths = {base.DATA / 'val' / scene / (name + '.npy'): meta for name, meta in plan[scene]['geometry'].items()}
        with audit.room(paths):
            before = base.checked_geometry(paths)
            row, pred = fold.run_scene(fio, ex, head, w, temp, alpha, scene, 'folded_stream')
            need(all(base.stamp(base.regular(p).stat()) == s and audit.geometry_opens[p] >= 2 for p, s in before.items()),
                 f'{scene}: geometry changed or was not consumed')
            rows.append(base.compare_prediction(fold.np, scene, n, archive[scene]['sha256'], row, pred))
            del pred
    need(len(audit.geometry_opens) == 9, 'expected exactly nine geometry files')
    context = dict(worker_sha256=worker_sha, gpu=GPU, booking=BOOK, gpu_uuid=UUID, torch=str(torch.__version__),
                   cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), tf32=False, seed=base.SEED,
                   room_order=list(ROOMS), warmup_rooms=[], dataset_preinitialized=True,
                   inputs_sha256=base.INPUTS_SHA, loop_sha256=base.FOLD_SHA, historical_gpu5_seal_sha256=base.SEAL_SHA,
                   bundle_manifest_sha256_from_pin=base.MANIFEST_SHA, shared_student_state_sha256=base.STATE_SHA,
                   shared_readout_sha256=deployment.PINS[deployment.READOUT]['sha256'])
    asset = {'type': 'full_student_with_gpu_runtime_fold', 'sha256': deployment.HISTORICAL_STUDENT['sha256']} \
        if arm == 'original' else {'type': 'packed_backbone_and_fp64_fold', 'manifest_sha256': base.MANIFEST_SHA}
    doc = dict(schema=ARM_SCHEMA, arm=arm, status='comparison_input_only', context=context, runtime=runtime, asset=asset,
               query_labels_read=False, historical_prediction_bytes_read=False, native_fallback_used=False,
               legacy_gate_changed=False, rows=rows)
    out.mkdir(mode=0o700)
    with report.open('x', encoding='utf-8', newline='\n') as fh:
        json.dump(doc, fh, indent=2, allow_nan=False)
        fh.write('\n')
    print(json.dumps(dict(arm=arm, report=str(report), status=doc['status'])), flush=True)
    return 0


def compare(a, b):
    need(a['context'] == b['context'] and a['context']['room_order'] == list(ROOMS)
         and (a['context']['booking'], a['context']['gpu'], a['context']['gpu_uuid']) == (BOOK, GPU, UUID)
         and a['runtime']['job'] != b['runtime']['job'] and a['runtime']['pid'] != b['runtime']['pid'],
         'not a fresh pair under a common measured context')
    for receipt, arm in ((a, 'original'), (b, 'cold')):
        need(receipt['arm'] == arm and receipt['schema'] == ARM_SCHEMA and receipt['status'] == 'comparison_input_only'
             and receipt['runtime']['network_isolated'] is True and receipt['query_labels_read'] is False
             and receipt['historical_prediction_bytes_read'] is False and receipt['native_fallback_used'] is False
             and receipt['legacy_gate_changed'] is False
             and tuple((r['scene'], r['points']) for r in receipt['rows']) == tuple(zip(ROOMS, POINTS)),
             'wrong or incomplete comparison receipt')
    rows = []
    for old, cold in zip(a['rows'], b['rows']):
        for x in (old, cold):
            need(len(x['sha256']) == 64 and set(x['sha256']) <= set('0123456789abcdef')
                 and x['prediction_bytes'] == x['points'], 'wrong prediction digest or raw axis')
        stats = ('visits', 'fragments', 'largest_fragment')
        need(tuple(old[k] for k in stats) == tuple(cold[k] for k in stats), 'fragment statistics differ across arms')
        match = old['sha256'] == cold['sha256']
        rows.append(dict(scene=old['scene'], points=old['points'], original_sha256=old['sha256'],
                         cold_sha256=cold['sha256'], exact_sha=match))
    return dict(status='pair_match' if all(r['exact_sha'] for r in rows) else 'pair_mismatch',
                exact_rooms=sum(r['exact_sha'] for r in rows), legacy_gate_changed=False,
                historical_gate_acceptance_claimed=False, raw_point_flip_count_measured=False, rows=rows)


def read_receipt(path):
    path = path.absolute()
    need(path.name == 'pair_arm.json' and path.resolve(strict=True) == path and path.is_file()
         and path.stat().st_size <= 32768, 'expected a small regular pair_arm.json receipt')
    return json.loads(path.read_bytes())


def self_test():
    here = Path(__file__).resolve().parent
    base_path = here / BASE_NAME
    base = load_base(base_path if base_path.is_file() else FROZEN / BASE_NAME)
    base.pinned_bytes(here / LAUNCHER, LAUNCHER_SHA)
    need(tuple(base.ROOMS.items()) == tuple(zip(ROOMS, POINTS)), 'room order differs from the sealed dependency')

    def rejects(call, *args):
        try:
            call(*args)
        except RuntimeError:
            return
        raise RuntimeError(f'synthetic rejection failed: {call.__name__}')

    def receipt(arm, pid):
        return dict(schema=ARM_SCHEMA, status='comparison_input_only', arm=arm,
                    context=dict(room_order=list(ROOMS), booking=BOOK, gpu=GPU, gpu_uuid=UUID),
                    runtime=dict(job=arm, pid=pid, network_isolated=True), query_labels_read=False,
                    historical_prediction_bytes_read=False, native_fallback_used=False, legacy_gate_changed=False,
                    rows=[dict(scene=s, points=n, prediction_bytes=n, sha256='1' * 64, visits=n, fragments=1,
                               largest_fragment=n) for s, n in zip(ROOMS, POINTS)])

    a, b = receipt('original', 100), receipt('cold', 200)
    need(compare(a, b)['exact_rooms'] == 3, 'synthetic equality failed')
    b['rows'][0]['sha256'] = '2' * 64
    mismatch = compare(a, b)
    need(mismatch['exact_rooms'] == 2 and mismatch['status'] == 'pair_mismatch', 'synthetic mismatch failed')
    rejects(compare, a, dict(b, query_labels_read=True))
    rejects(compare, a, dict(b, runtime=dict(b['runtime'], pid=a['runtime']['pid'])))
    rejects(read_receipt, here / 'segment200.npy')

    now = datetime(2026, 12, 2, 0, 1)
    book = dict(id=BOOK, gpu=GPU, uuid=UUID, starts_utc8=START, verified_utc8='2026-12-02 00:00', ends_utc8=END)
    sample = dict(gpu=GPU, uuid=UUID, used_mib=1024, free_mib=24000)
    worker_sha = 'a' * 64
    evidence = dict(book=book, guarded_samples=[sample, sample], locks=locks_for(base),
                    worker_sha256=worker_sha, maximum_seconds=ARM_LIMIT)
    need(evidence_ok(base, evidence, worker_sha, now), 'synthetic launch did not pass')
    for bad in (dict(evidence, book=dict(book, id=73)), dict(evidence, book=dict(book, id=75, gpu=6)),
                dict(evidence, book=dict(book, ends_utc8='2026-12-02 04:00')), dict(evidence, maximum_seconds=241),
                dict(evidence, locks=evidence['locks'][:2]), dict(evidence, guarded_samples=[sample]),
                dict(evidence, guarded_samples=[sample, dict(sample, used_mib=1025)]),
                dict(evidence, guarded_samples=[sample, dict(sample, free_mib=23999)])):
        need(not evidence_ok(base, bad, worker_sha, now), 'synthetic bad launch passed')
    need(booking_ok(dict(book, verified_utc8=START), datetime(2026, 12, 1, 19), ARM_LIMIT)
         and not booking_ok(dict(book, verified_utc8='2026-12-01 18:59'), datetime(2026, 12, 1, 18, 59), ARM_LIMIT)
         and not booking_ok(book, datetime(2026, 12, 2, 0, 5), ARM_LIMIT)
         and booking_ok(dict(book, verified_utc8='2026-12-02 02:53'), datetime(2026, 12, 2, 2, 53), ARM_LIMIT)
         and not booking_ok(dict(book, verified_utc8='2026-12-02 02:54'), datetime(2026, 12, 2, 2, 54), ARM_LIMIT)
         and not booking_ok(dict(book, verified_utc8=END), datetime(2026, 12, 2, 3), ARM_LIMIT),
         'synthetic time guard failed')

    root = here / '_e7_res74_synthetic_only'
    fence = base.ReadFence([], root / 'cache', root / 'pair_arm.json')
    fence.protected += (root,)
    coord = root / 'val' / ROOMS[0] / 'coord.npy'
    with fence.room([coord]):
        fence('open', (str(coord), 'r', os.O_RDONLY))
        rejects(fence, 'open', (str(coord.with_name('segment200.npy')), 'r', os.O_RDONLY))
        rejects(fence, 'open', (str(root / 'historical_prediction.bin'), 'r', os.O_RDONLY))
    rejects(fence, 'open', (str(coord), 'r', os.O_RDONLY))
    need(fence.geometry_opens == {coord: 1}, 'synthetic geometry accounting failed')
    print(json.dumps(dict(status='synthetic_cpu_pass', same_context_comparison_checked=True,
                          guard_fields_checked=True, no_gt_fence_checked=True, gpu_run=False, query_read=False)), flush=True)


def main():
    need(sys.flags.isolated and sys.flags.dont_write_bytecode, 'invoke with -I -B')
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--arm', choices=('original', 'cold'))
    modes.add_argument('--compare', nargs=2, type=Path, metavar=('ORIGINAL_RECEIPT', 'COLD_RECEIPT'))
    modes.add_argument('--self-test', action='store_true')
    p.add_argument('--out', type=Path, help='injected by launch_pool_res74.py for each arm')
    args = p.parse_args()
    if args.arm:
        return run(args.arm, args.out)
    need(args.out is None, 'non-launcher modes do not write a result directory')
    if args.self_test:
        self_test()
        return 0
    result = compare(*(read_receipt(path) for path in args.compare))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['status'] == 'pair_match' else 2


if __name__ == '__main__':
    sys.exit(main())
