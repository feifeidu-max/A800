#!/usr/bin/env python3
"""Manual, fail-closed E6 ScanNet200 night-window entry; never launches a job itself."""

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile
import time
import types


USER = Path('/chencen005/users/duqifei')
STAGE = USER / 'hcis_fedfold_full_20261130_run01.k27jyP'
DUAL_STAGE = USER / 'hcis_fedfold_full_e6_sc200_gemini.t5pNi17o'
CPU_STAGE = USER / 'hcis_e6_20261130_gemini_classwise.zPkN7luF'
RECOVERED = USER / 'work2_recovery_20261118_v1/envs/pointcept/bin/python'
ENTRY_NAME = 'e6_sc200_night.py'
ENTRY = STAGE / ENTRY_NAME
REGS = (2, 3, 4, 5)
ALL = (1,) + REGS
HEX = re.compile(r'[0-9a-f]{64}')
TAG = re.compile(r'e6sc200[a-z0-9_]{1,21}')
# GPU index, UUID, UTC+8 lease, and immutable launcher bytes.
LEASE = {
    74: ('5', 'GPU-a9259000-9518-f407-b46e-d1331b8d7018', '2026-12-01 19:00', '2026-12-02 03:00',
         '694838e2f5a78a9a0f172ed23bb96da0be345f9bbee5436db312bedc448c2d4d'),
    75: ('6', 'GPU-08c18383-d265-e4b2-8b59-0a3b4b7e836e', '2026-12-01 20:00', '2026-12-02 04:00',
         'ba72bc66cb55c899fe0f3a52aa7460aa90bc3766c35ed3e47e1eebd7f1237312'),
}
UNION_SHA = '21583db58f43969c225b1a4b25f7c8570f846a8f65db7b518319be016eb8f74d'
DUAL_SHA = 'e08db94d1cf934e692be19717e7e6a37975b6f0891e7329111ecc0e1ca75a243'
PHASE1_QUERY_SHA = 'f57c2ebfe1b90cf5aac5663ed006cab34f358ab9b1a71948cef7f1727412f7a7'
R1_QUERY_SHA = 'd78c7f6545a1e7cf0cd0edccd9f8eafe6262dc6962ae75fa350a256c314ba5ef'
FOUNDATION_SHA = '2df9d101357588b2367b5be860b4ea4cffb0cc5975da703232e8908fb3f8b7bd'
PHASE1_EVAL_SHA = '7ba20b4c5bc53605fcd39b0901b3620d87c4056ef67ece00f8247d757201f486'
R1_EVAL_SHA = 'be7bf69736936006474d1d253500ff8ade758b2292989100bb43a32550c570d7'
GPU_STEPS = ('phase1-support', 'dual-support', 'phase1-query', 'r1-query')
CPU_STEPS = ('plan', 'preflight', 'selftest', 'handoff-test', 'cpu-fit', 'cpu-score')
CLOCK = '%Y-%m-%d %H:%M'


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def verified_bytes(path, digest=None, limit=16 * 1024**2):
    need(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(), 'unsafe input: ' + str(path))
    with path.open('rb') as handle:
        blob = handle.read(limit + 1)
    need(0 < len(blob) <= limit and (digest is None or sha(blob) == digest), 'bad file size or SHA-256: ' + str(path))
    return blob


def launcher(rid):
    return STAGE / f'launch_pool_res{rid}.py'


def job(tag, step, r=None, encoder=None):
    suffix = {'phase1-support': 'p1support', 'dual-support': f'dual_r{r}',
              'phase1-query': 'p1query', 'r1-query': f'r1_{encoder}'}[step]
    return STAGE / (tag + '_' + suffix)


def fit_dir(tag):
    return STAGE / (tag + '_fits')


def score_dir(tag):
    return STAGE / (tag + '_evaluation')


def limits(step):
    return {'phase1-support': 2400, 'dual-support': 3600, 'phase1-query': 5400, 'r1-query': 5400}[step]


def latest_start(rid, step):
    end = datetime.strptime(LEASE[rid][3], CLOCK)
    return end - timedelta(seconds=limits(step) + 180)


def cpu_command(step, tag):
    return ['env', 'CUDA_VISIBLE_DEVICES=', 'OPENBLAS_NUM_THREADS=2', 'OMP_NUM_THREADS=2',
            'MKL_NUM_THREADS=2', str(RECOVERED), '-I', '-B', str(ENTRY), '--step', step, '--tag', tag]


def gpu_command(step, tag, worker, rid, r=None, encoder=None):
    cmd = ['/usr/bin/python3', '-I', '-B', str(launcher(rid)), '--stage', str(STAGE),
           '--job', job(tag, step, r, encoder).name, '--entry', ENTRY_NAME, '--entry-sha256', worker,
           '--reservation-id', str(rid), '--limit-seconds', str(limits(step)), '--wait-seconds', '0',
           '--', '--step', step, '--tag', tag]
    if r is not None:
        cmd += ['--regis', str(r)]
    if encoder is not None:
        cmd += ['--encoder', encoder]
    return cmd


def plan(tag, worker):
    # This is a list of manual commands, not an executable queue or an occupancy check.
    checked = STAGE.is_dir()
    if checked:
        for rid, pin in LEASE.items():
            verified_bytes(launcher(rid), pin[4])
        if ENTRY.exists() or ENTRY.is_symlink():
            verified_bytes(ENTRY, worker)
    steps = []

    def add(name, args, after=(), rid=None):
        row = dict(name=name, after=list(after), reservation_id=rid, argv=args, shell=shlex.join(args))
        if rid is not None:
            step = args[args.index('--step') + 1]
            row.update(limit_seconds=limits(step), latest_start_utc8=latest_start(rid, step).strftime(CLOCK))
        steps.append(row)

    add('preflight', cpu_command('preflight', tag))
    p1 = 'phase1-support'
    add(p1, gpu_command(p1, tag, worker, 74), ('preflight',), 74)
    for r, rid in ((2, 74), (3, 74), (4, 75), (5, 75)):
        add(f'dual-support-r{r}', gpu_command('dual-support', tag, worker, rid, r=r), ('preflight',), rid)
    for role, rid in (('dual', 74), ('hop3d', 75)):
        add('r1-query-' + role, gpu_command('r1-query', tag, worker, rid, encoder=role), ('preflight',), rid)
    add('cpu-fit', cpu_command('cpu-fit', tag), (p1, *(f'dual-support-r{r}' for r in REGS)))
    add('phase1-query', gpu_command('phase1-query', tag, worker, 75), ('cpu-fit',), 75)
    add('cpu-score', cpu_command('cpu-score', tag), ('phase1-query', 'r1-query-dual', 'r1-query-hop3d'))
    return dict(status='manual_only', worker_sha256=worker, launcher_files_verified=checked,
                windows={k: dict(gpu=int(v[0]), start_utc8=v[2], end_utc8=v[3], sha256=v[4]) for k, v in LEASE.items()},
                historical_wall_seconds=dict(phase1_support_r1=447.0667534470558, dual_support_r2_r5=[2077, 2244, 2136, 2188],
                                             broad_dual_r1_query=6703.801700569689, broad_hop3d_r1_query=6395.092641226947),
                support_scene_passes=dict(phase1_union=621, dual_by_registration=[237, 235, 237, 237]),
                query_scenes_each=312, fits=str(fit_dir(tag)), evaluation=str(score_dir(tag)), steps=steps)


def load(path, digest, replacements=()):
    blob = verified_bytes(path, digest)
    for old, new in replacements:
        need(blob.count(old) == 1, 'unexpected frozen compatibility patch locus: ' + path.name)
        blob = blob.replace(old, new, 1)
    m = types.ModuleType('_night_' + path.stem)
    m.__file__ = str(path)
    sys.modules[m.__name__] = m
    exec(compile(blob, str(path), 'exec'), m.__dict__)
    return m


def components():
    five = load(STAGE / 'phase1_sc200_five.py', UNION_SHA)
    core = five.load_core()
    prod = load(DUAL_STAGE / 'support_dual_sc200_e6.py', DUAL_SHA)
    q = load(STAGE / 'phase1_sc200_five_reextract.py', PHASE1_QUERY_SHA)
    # Keep the true reservation numbers. The frozen driver/namespace/precision guard still runs.
    core.GPUS = {str(r): p[:2] for r, p in LEASE.items()}
    return core, five, prod, q


def r1_worker():
    # The frozen worker has one hard-coded reservation-index lookup in addition to its UUID guard.
    q = load(STAGE / 'query_e6_paired_pure.py', R1_QUERY_SHA,
             ((b"{35: '5', 57: '6'}[launch['reservation_id']]", b"{74: '5', 75: '6'}[launch['reservation_id']]"),))
    q.C.GPU_UUID = {str(r): p[1] for r, p in LEASE.items()}
    return q


def foundation():
    return load(CPU_STAGE / 'foundation_personalization.py', FOUNDATION_SHA, (
        (b'path.is_relative_to(USER_ROOT)', b'(path == USER_ROOT or USER_ROOT in path.parents)'),
        (b'ckpt.resolve().is_relative_to(USER_ROOT)', b'(ckpt.resolve() == USER_ROOT or USER_ROOT in ckpt.resolve().parents)'),
        (b'n.removesuffix(".npy")', b'(n[:-4] if n.endswith(".npy") else n)'),
    ))


def document(path, digest=None):
    blob = verified_bytes(path, digest)
    return json.loads(blob), sha(blob)


def private_dir(path):
    need(path.resolve(strict=True) == path and path.is_dir() and path.stat().st_uid == os.getuid()
         and path.stat().st_mode & 0o077 == 0, 'not an owned private directory: ' + str(path))
    return path


def booked(stamp, worker, step):
    book = stamp['book']
    rid = book['id']
    need(type(rid) is int and rid in LEASE, 'unknown night reservation')
    gpu, uuid, start, end, _ = LEASE[rid]
    need(type(book['gpu']) is int and str(book['gpu']) == gpu and book['uuid'] == uuid
         and book['starts_utc8'] == start and book['ends_utc8'] == end
         and stamp['worker_sha256'] == worker and stamp['maximum_seconds'] == limits(step),
         'night launcher identity or time bound differs')
    when = datetime.strptime(book['verified_utc8'], CLOCK)
    need(datetime.strptime(start, CLOCK) <= when <= latest_start(rid, step), 'launcher receipt outside hard cutoff')
    samples = stamp['guarded_samples']
    need(len(samples) == 2 and all(x['gpu'] == int(gpu) and x['uuid'] == uuid and x['used_mib'] <= 1024
                               and x['free_mib'] >= 24000 for x in samples), 'missing locked GPU double sample')
    return rid


def job_identity(where, worker, step, complete):
    private_dir(STAGE)
    need(where.parent == STAGE, 'unexpected night job location')
    private_dir(where)
    start, start_sha = document(where / 'launch_identity.json')
    rid = booked(start, worker, step)
    verified_bytes(launcher(rid), LEASE[rid][4])
    out = where / 'result'
    receipt = dict(reservation_id=rid, launch_identity_sha256=start_sha, launch_pool_sha256=LEASE[rid][4])
    if complete:
        end, end_sha = document(where / 'finished.json')
        need(end['armed'] is True and type(end['exit_code']) is int and end['exit_code'] == 0
             and end['gpu'] == int(LEASE[rid][0]) and end['reservation_id'] == rid
             and type(end['wall_seconds']) in (int, float) and 0 < end['wall_seconds'] <= limits(step),
             'night job did not finish successfully: ' + where.name)
        private_dir(out)
        receipt.update(finished_sha256=end_sha, wall_seconds=end['wall_seconds'])
    else:
        need(not os.path.lexists(out) and not os.path.lexists(where / 'finished.json')
             and os.environ.get('HCIS_GPU_RESERVATION_ID') == str(rid), 'missing live matched launcher identity')
    return out, start, receipt


def scoring_modules():
    p1 = load(STAGE / 'evaluate_phase1_sc200_reextract.py', PHASE1_EVAL_SHA)
    eng, core = p1.load_scorers()
    r1 = load(STAGE / 'evaluate_e6_paired_pure.py', R1_EVAL_SHA)
    return p1, r1, eng, core


def r1_args():
    return types.SimpleNamespace(stage=STAGE, frozen_stage=STAGE, dataset='sc200', registration=1,
                                 e6_summary=USER / 'hcis_e6_20261130_phase1.AjtICu/real_sc200_k5_r1_tri/e6_summary.json',
                                 e6_summary_sha256='1d52f5535d2b835dc46edd115864e58953747919f1748ba179483920348138dc',
                                 personalization=True)


class LabelBoundary:
    """Only cpu-score can enable the exact official files after all snapshots exist."""
    RAW = {'segment.npy', 'segment100.npy', 'segment200.npy', 'instance.npy', 'semantic.npy',
           'labels.npy', 'label.npy', 'label_ids.npy'}

    def __init__(self):
        self.allowed = set()
        self.opens = Counter()
        sys.addaudithook(self.audit)

    def audit(self, event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.path.abspath(os.fsdecode(args[0])))
        if path.name not in self.RAW:
            return
        writes = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
        need(path in self.allowed and not self.opens[path] and not args[2] & writes,
             'raw dataset label access blocked: ' + str(path))
        self.opens[path] += 1

    def arm(self, dataset, runs, staged):
        expected = {(i, row.filename) for i, run in enumerate(runs) for row in run.rows}
        need(not self.opens and not self.allowed and len(runs) == 7 and len(expected) == 7 * dataset.scene_count
             and staged == expected, 'cannot read GT before all seven full verified prediction sets')
        self.allowed = {dataset.root / 'val' / row.scene / dataset.label_file for row in runs[0].rows}
        need(len(self.allowed) == dataset.scene_count, 'wrong official GT axis')

    def close(self):
        allowed, self.allowed = self.allowed, set()
        need(self.opens == Counter({x: 1 for x in allowed}), 'GT was not opened exactly once per official scene')


def support_inputs(tag, worker, mods):
    core, five, prod, q = mods
    phase, _, phase_launch = job_identity(job(tag, 'phase1-support'), worker, 'phase1-support', True)
    summary, _ = document(phase / 'summary.json')
    need(summary['status'] == 'complete' and summary['phase'] == 'support' and summary['scene_passes'] == 621
         and set(summary['seals']) == {five.key(r) for r in REGS}, 'Phase1 support is not the complete r2-r5 union')
    phase_pins, dual_pins, dual_paths, dual_launch = {}, {}, {}, {}
    for r in REGS:
        name = five.key(r)
        phase_pins[r] = summary['seals'][name]
        need(HEX.fullmatch(phase_pins[r]), 'Phase1 support seal lacks a SHA-256')
        pseal, _ = document(phase / name / 'seal.json', phase_pins[r])
        pruntime, _ = document(phase / name / 'runtime.json', pseal['files']['runtime.json'])
        need(pruntime['worker_sha256'] == worker and pruntime['exact_extractor_sha256'] == five.CORE_SHA
             and pruntime['launch_pool_sha256'] == phase_launch['launch_pool_sha256']
             and pruntime['reservation_id'] == phase_launch['reservation_id']
             and pruntime['frozen_union_sha256'] == UNION_SHA, 'Phase1 support worker or extraction declares a different origin')
        d, _, dlaunch = job_identity(job(tag, 'dual-support', r), worker, 'dual-support', True)
        dseal, dual_pins[r] = document(d / 'seal.json')
        druntime, _ = document(d / 'runtime.json', dseal['files']['runtime.json'])
        need(druntime['worker_sha256'] == worker and druntime['launch_pool_sha256'] == dlaunch['launch_pool_sha256']
             and druntime['reservation_id'] == dlaunch['reservation_id'], 'dual support worker or launcher differs')
        dual_paths[r], dual_launch[r] = d, dlaunch
    q.PRODUCER_SHA = worker
    old_dual_bank = q.dual_bank

    def read_dual(core, five, prod, r, *args):
        prior = prod.GUARD_SHA
        prod.GUARD_SHA = dual_launch[r]['launch_pool_sha256']
        try:
            return old_dual_bank(core, five, prod, r, *args)
        finally:
            prod.GUARD_SHA = prior

    q.dual_bank = read_dual
    return phase, phase_pins, dual_paths, dual_pins, phase_launch, dual_launch


def support_fit(tag, worker, mods):
    core, five, prod, q = mods
    pbase, ppins, dpaths, dpins, pl, dl = support_inputs(tag, worker, mods)
    out = fit_dir(tag)
    need(not os.path.lexists(out), 'CPU-fit directory already exists; preserve failures and use a new campaign tag')
    f = foundation()
    refs = {r: five.reference(core, r) for r in ALL}
    pts, coords = q.verify_coordinates(core, five, refs)
    assets = {r: prod.frozen_assets(core, five, r) for r in REGS}
    _, evidence = q.paired_heads(core, five, prod, ALL, refs, assets, dpaths, dpins, pbase, pts, fit=True)
    need(all(evidence[r]['phase1_support_seal_sha256'] == ppins[r] for r in REGS), 'Phase1 support changed after the union seal')
    out.mkdir(mode=0o700)
    results = {}
    for r in REGS:
        banks, lineage, registration = {}, {}, None
        hdir = five.HOP / 'runs' / (five.key(r) + '_support_s20261106_a1')
        for role, path, state, digest in (('dual', dpaths[r], prod.MODEL_PINS[r], dpins[r]),
                                          ('hop3d', hdir, None, five.HOPS[r].seal),
                                          ('phase1', pbase / five.key(r), core.BACKBONE_SHA, ppins[r])):
            banks[role], lineage[role], info = f.load_support(path, 'sc200', 5, r, core.SEED, core.CLASSES, state)
            need(lineage[role]['seal_sha256'] == digest and (registration is None or info == registration),
                 'fit inputs differ from strict support receipts')
            registration = info
        started = time.monotonic()
        result, weights = f.run(banks, registration, None, None, True)
        pin = five.HOPS[r]
        need(result['status'] == 'complete' and set(weights) >= {k + '__global' for k in banks}
             and result['pairing']['identical_selected_key_sets'] is True and result['pairing']['matched_rows'] == pin.rows
             and result['pairing']['matched_key_sha256'] == pin.keys, 'three-backbone fit is not a completed exact roster')
        np = core.np
        need(all(v.shape == (core.D, core.CLASSES) and v.dtype == np.float64 and np.isfinite(v).all()
                 for v in weights.values()), 'invalid frozen FP64 candidate')
        dest = out / five.key(r)
        dest.mkdir(mode=0o700)
        core.save_npz(dest, 'e6_candidates.npz', weights)
        pack = dest / 'e6_candidates.npz'
        with np.load(pack, allow_pickle=False, max_header_size=4096) as z:
            need(set(z.files) == set(weights) and all(np.array_equal(z[k], v) for k, v in weights.items()),
                 'candidate archive readback differs')
        result.update(schema='hcis_e6_support_attribution_v1', source_evidence=lineage,
                      phase1={'status': 'paired_support_available'},
                      runtime=dict(device='cpu', script_sha256=worker, foundation_sha256=FOUNDATION_SHA,
                                   query_data_read=False, python=sys.version.split()[0], seconds=time.monotonic() - started),
                      candidate_archive=dict(server_path=str(pack), sha256=core.file_sha(pack), shape=[core.D, core.CLASSES],
                                             dtype='float64', keys=sorted(weights), alpha=1.0, temperature=1.0,
                                             state='full_matched_support_fit_not_OOF',
                                             backbone_model_sha256={n: v['model_state_sha256'] for n, v in lineage.items()}))
        f.save_json(dest / 'e6_summary.json', result)
        results[five.key(r)] = dict(phase1=ppins[r], dual=dpins[r], hop3d=pin.seal, key_sha256=pin.keys,
                                    summary_sha256=core.file_sha(dest / 'e6_summary.json'))
    final = dict(status='complete', schema='hcis_e6_sc200_night_fits_v1', worker_sha256=worker,
                 r1_preexisting_summary_sha256=r1_args().e6_summary_sha256, registrations=results,
                 input_launches=dict(phase1=pl, dual=dl), query_data_read=False, coordinates=coords)
    f.save_json(out / 'summary.json', final)
    print(json.dumps(dict(status='complete', output=str(out), fit_summary_sha256=core.file_sha(out / 'summary.json'))))


def packaged_phase1(core, five, summary, folder):
    archive = summary['candidate_archive']
    name = 'phase1__global'
    path = folder / 'e6_candidates.npz'
    need(archive['server_path'] == str(path) and archive['dtype'] == 'float64'
         and archive['shape'] == [core.D, core.CLASSES] and archive['alpha'] == archive['temperature'] == 1.0
         and archive['state'] == 'full_matched_support_fit_not_OOF' and name in archive['keys']
         and archive['backbone_model_sha256']['phase1'] == core.BACKBONE_SHA, 'wrong Phase1 candidate identity')
    w = five.arrays(verified_bytes(path, archive['sha256']), (name,))[name]
    need(w.shape == (core.D, core.CLASSES) and w.dtype == core.np.dtype('<f8') and core.np.isfinite(w).all(),
         'invalid Phase1 candidate shape, dtype or value')
    routing = summary['backbones']['phase1']['candidate_routing']
    fit = routing['global_fit']
    lam, err = fit['lambda_absolute'], fit['relative_solve_residual']
    need(routing['global'] == name and math.isfinite(lam) and lam > 0 and 0 <= err < 1e-8,
         'invalid Phase1 candidate solve receipt')
    return w, dict(ridge_relative=0.01, lambda_absolute=lam, relative_solve_residual=err,
                   score='raw feature mean @ W', fusion=False, intercept=False)


def check_global_head(core, candidate, check_fit, computed, stats):
    need(core.np.allclose(candidate, computed, rtol=1e-9, atol=1e-11)
         and math.isclose(check_fit['lambda_absolute'], stats['lambda_absolute'], rel_tol=1e-12),
         'sealed Phase1 candidate differs from the exact authorized-support solve')


def check_query_head(core, expected, stored):
    need(core.same_bytes(expected, stored), 'query W is not byte-identical to the sealed fitted head')


def bound_fits(tag, worker, mods, support):
    core, five, _, _ = mods
    pbase, ppins, dpaths, dpins, pl, dl = support
    path = private_dir(fit_dir(tag))
    receipt, digest = document(path / 'summary.json')
    need((receipt['schema'], receipt['status'], receipt['worker_sha256'], receipt['r1_preexisting_summary_sha256'],
          receipt['query_data_read']) == ('hcis_e6_sc200_night_fits_v1', 'complete', worker, r1_args().e6_summary_sha256, False)
         and set(receipt['registrations']) == {five.key(r) for r in REGS}
         and receipt['input_launches'] == dict(phase1=pl, dual={str(r): x for r, x in dl.items()}),
         'wrong or incomplete exact fit handoff')
    old = r1_args()
    r1_summary, _ = document(old.e6_summary, old.e6_summary_sha256)
    heads = {1: packaged_phase1(core, five, r1_summary, old.e6_summary.parent)}
    for r in REGS:
        k = five.key(r)
        p = receipt['registrations'][k]
        need((p['phase1'], p['dual'], p['hop3d'], p['key_sha256']) == (ppins[r], dpins[r], five.HOPS[r].seal, five.HOPS[r].keys),
             'fit parent support pins changed')
        s, _ = document(path / k / 'e6_summary.json', p['summary_sha256'])
        need(s['status'] == 'complete' and s['runtime']['query_data_read'] is False
             and s['runtime']['foundation_sha256'] == FOUNDATION_SHA
             and s['pairing']['identical_selected_key_sets'] is True and s['pairing']['matched_key_sha256'] == five.HOPS[r].keys
             and s['pairing']['matched_rows'] == five.HOPS[r].rows and set(s['source_evidence']) == {'dual', 'hop3d', 'phase1'}
             and all(s['source_evidence'][role]['seal_sha256'] == p[role] for role in s['source_evidence']),
             'invalid three-backbone fit result')
        heads[r] = packaged_phase1(core, five, s, path / k)
    return digest, heads


def run_gpu(a, worker, mods):
    core, five, prod, q = mods
    out, _, launch = job_identity(job(a.tag, a.step, a.regis, a.encoder), worker, a.step, False)
    need(a.out == out and ENTRY == Path(__file__).resolve(strict=True), 'worker must run at its guarded stage path')
    if a.step == 'dual-support':
        r = a.regis
        asset, ref = prod.frozen_assets(core, five, r), five.reference(core, r)
        prod.GUARD_SHA = launch['launch_pool_sha256']
        return prod.run_support(core, five, out, r, asset, ref, worker)
    if a.step == 'r1-query':
        q1, args = r1_worker(), r1_args()
        args.out, args.encoder = out, a.encoder
        q1.C.safe_directories(STAGE, STAGE, out)
        q1.C.check_launcher()
        prepared = q1.prepare(args)
        core.gpu_guard()
        # q1's seal records the staged wrapper hash, not the source it reuses in memory.
        q1.__file__ = str(ENTRY)
        return q1.run(args, prepared)
    cfg, recipe = core.checked_recipe()
    if a.step == 'phase1-support':
        refs = {r: five.reference(core, r) for r in REGS}
        jobs = five.scene_jobs(refs)
        need(len(jobs) == 621, 'unexpected Phase1 union scope')
        five.geometry_only(core, 'train', jobs)
    else:
        support = support_inputs(a.tag, worker, mods)
        pbase, ppins, dpaths, dpins, _, _ = support
        fit_sha, heads = bound_fits(a.tag, worker, mods, support)
        refs = {r: five.reference(core, r) for r in ALL}
        pts, coords = q.verify_coordinates(core, five, refs)
        assets = {r: prod.frozen_assets(core, five, r) for r in REGS}
        w, ev = q.paired_heads(core, five, prod, ALL, refs, assets, dpaths, dpins, pbase, pts, fit=True)
        need(all(ev[r]['phase1_support_seal_sha256'] == ppins[r] for r in REGS), 'Phase1 support changed before query')
        for r, (pack_w, pack_fit) in heads.items():
            check_global_head(core, pack_w, pack_fit, w[r], ev[r]['raw_sgca'])
            w[r], ev[r]['raw_sgca'] = pack_w, pack_fit
        inventory = five.query_inventory(core, ALL)
        five.geometry_only(core, 'val', inventory)
    torch, runtime = core.gpu_guard()
    backbone = core.load_backbone(torch, cfg)
    need(core.backbone_sha(torch, backbone) == core.BACKBONE_SHA, 'Phase1 backbone state differs')
    runtime.update(worker_sha256=worker, exact_extractor_sha256=five.CORE_SHA,
                   launch_pool_sha256=launch['launch_pool_sha256'])
    ex = core.Extractor(torch, backbone, recipe)
    out.mkdir(mode=0o700)
    if a.step == 'phase1-support':
        runtime.update(source_classes=core.BASE, target_classes=core.CLASSES, source_head_used=False,
                       query_gt_loaded=False, train_segment_loaded=False, feature_union=True, frozen_union_sha256=UNION_SHA)
        result = five.extract_support(core, out, ex, refs, jobs, runtime)
    else:
        runtime.update(union_worker_sha256=worker, dual_reextract_producer_sha256=worker, fit_summary_sha256=fit_sha,
                       backbone_state_sha256=core.BACKBONE_SHA, only_geometry_files=list(core.GEOMETRY),
                       source_head_executed=False, query_gt_loaded=False, train_segment_loaded=False,
                       voxel_size_m=0.02, phase1_test_crop=None, source_classes=core.BASE, readout_task_classes=core.CLASSES,
                       **coords)
        result = q.run_query(core, five, out, ex, inventory, w, ev, runtime)
    core.save_json(out, 'summary.json', result)
    print(json.dumps(result, sort_keys=True), flush=True)


def independent_score(tag, worker, mods, gate):
    p1, r1, eng, scorer = scoring_modules()
    ds = replace(scorer.DATASETS['sc200'], gt_inventory_sha256='66aa1c8f6b2bcf72dab2ed86ff4002e0f820887b3cb73f1a0d976eb149b9ada2')
    p1.QUERY_SHA256 = p1.UNION_SHA256 = p1.DUAL_SHA256 = r1.QUERY_SHA = worker
    support = support_inputs(tag, worker, mods)
    pbase, ppins, dpaths, dpins, phase_launch, dual_launch = support
    fit_sha, heads = bound_fits(tag, worker, mods, support)
    out = score_dir(tag)
    need(not os.path.lexists(out), 'result directory already exists')
    qdir, _, qp = job_identity(job(tag, 'phase1-query'), worker, 'phase1-query', True)
    summary, qsha = document(qdir / 'summary.json')
    need(summary['status'] == 'complete' and summary['head_count'] == 5 and summary['scene_passes'] == 312
         and set(summary['seals']) == {p1.key(r) for r in ALL}, 'Phase1 query is not the full five-head run')
    cases = []
    for r in ALL:
        a = b = None
        if r in REGS:
            p1.DUAL_LAUNCH_SHA256 = dual_launch[r]['launch_pool_sha256']
            a = p1.support_receipt(eng, scorer, r, pbase / p1.key(r), ppins[r], dual=False)
            b = p1.support_receipt(eng, scorer, r, dpaths[r], dpins[r], dual=True)
            need((a.hop_bank, a.hop_plan, a.plan) == (b.hop_bank, b.hop_plan, b.plan), 'support plan identities differ')
        child = qdir / p1.key(r)
        case = p1.parse_query(eng, scorer, ds, r, child, summary['seals'][p1.key(r)], a, b)
        runtime = p1.read_json(eng, scorer, child / 'runtime.json', case.files['runtime.json'])
        query_stats = p1.read_json(eng, scorer, child / 'seal.json', case.run.seal_sha256)['extra']
        phase_w, phase_fit = heads[r]
        blob = eng.read_bound(scorer, child / 'raw_sgca.npz', case.files['raw_sgca.npz'], 256 * 57 * 8 + 8192)
        stored = mods[1].arrays(blob, ('W',))['W']
        check_query_head(mods[0], phase_w, stored)
        need(query_stats['raw_sgca'] == phase_fit, 'query solve receipt differs from the exported head')
        need(runtime['fit_summary_sha256'] == fit_sha and runtime['launch_pool_sha256'] == qp['launch_pool_sha256']
             and runtime['reservation_id'] == qp['reservation_id'] and query_stats['shared_backbone_head_count'] == 5
             and sum(row['fragments'] for row in query_stats['scenes']) == summary['feature_fragments'], 'query handoff or shared forward receipt differs')
        case.provenance.update(fit_summary_sha256=fit_sha, batch_summary_sha256=qsha, frozen_query_sha256=PHASE1_QUERY_SHA,
                               frozen_union_sha256=UNION_SHA, frozen_dual_extractor_sha256=DUAL_SHA,
                               query_launch=qp, phase1_support_launch=phase_launch if r in REGS else None,
                               dual_support_launch=dual_launch.get(r))
        cases.append(case)
    q1, arg = r1_worker(), r1_args()
    prepared = q1.prepare(arg)
    for role in q1.ROLES:
        root, _, launch = job_identity(job(tag, 'r1-query', encoder=role), worker, 'r1-query', True)
        seal, pin = document(root / 'prediction_seal.json')
        runtime = seal['runtime']
        need(runtime['reservation_id'] == launch['reservation_id'] and runtime['gpu_uuid'] == LEASE[launch['reservation_id']][1]
             and runtime['network_isolated'] is True, 'r1 query launcher identity differs')
        actual, case = r1.parse_case(eng, scorer, q1, arg, prepared, root, pin)
        need(actual == role, 'wrong strict r1 encoder in campaign job')
        case.provenance.update(query_launch=launch, worker_sha256=worker, frozen_query_sha256=R1_QUERY_SHA)
        cases.append(replace(case, run=replace(case.run, dataset=ds)))
    dirs = [c.run.directory for c in cases]
    eng.checked_locations(scorer, dirs, out, STAGE, scorer.DATASETS, None)
    runs = [c.run for c in cases]
    axis = [(x.scene, x.points) for x in runs[0].rows]
    need(all([(x.scene, x.points) for x in r.rows] == axis for r in runs), 'inconsistent raw 312-scene axis')
    with tempfile.TemporaryDirectory(prefix=tag + '_snapshots_', dir=STAGE) as private:
        snapshots = [Path(private) / str(i) for i in range(len(cases))]
        staged = set()
        for i, (c, dest) in enumerate(zip(cases, snapshots)):
            (p1.stage_query if i < 5 else lambda eng, core, case, p: r1.stage_predictions(core, case, p))(eng, scorer, c, dest)
            staged.update((i, x.name) for x in dest.iterdir())
        gate.arm(ds, runs, staged)
        print(json.dumps(dict(status='all_verified', prediction_files=len(staged), gt_files_opened=0)), flush=True)
        try:
            coverage, matrices = scorer.score_verified(runs, snapshots)
        except BaseException:
            gate.allowed.clear()
            raise
        gate.close()
    digest = eng.publish(scorer, out, cases, coverage, matrices, 'hcis_e6_sc200_night_evaluation_v1',
                         {ENTRY_NAME: worker, 'evaluate_phase1_sc200_reextract.py': PHASE1_EVAL_SHA,
                          'evaluate_e6_paired_pure.py': R1_EVAL_SHA, 'evaluate_phase1_matrix.py': p1.ENGINE_SHA256,
                          'evaluate_multihead_matrix.py': eng.CORE_SHA256}, None)
    print(json.dumps(dict(status='complete', output=str(out), evaluation_seal_sha256=digest, gt_files_opened=sum(gate.opens.values()))))


def preflight(mods, gate):
    core, five, prod, q = mods
    refs = {r: five.reference(core, r) for r in ALL}
    cfg, _ = core.checked_recipe()
    need(cfg and core.file_sha(core.CHECKPOINT) == core.CHECKPOINT_SHA, 'Phase1 config or checkpoint bytes changed')
    _, coordinates = q.verify_coordinates(core, five, refs)
    q1, args = r1_worker(), r1_args()
    prepared = q1.prepare(args)
    inventory = five.query_inventory(core, ALL)
    need([(s, r['points']) for s, r in inventory.items()] == [(x['scene'], x['points']) for x in prepared[4]],
         'Phase1 and r1 workers do not share the same official axes')
    import torch
    torch.set_num_threads(2)
    need(not torch.cuda.is_initialized(), 'CPU preflight unexpectedly initialized CUDA')
    states = {}
    for r in REGS:
        asset = prod.frozen_assets(core, five, r)
        prod.checked_state(core, torch, asset)
        states[five.key(r)] = dict(checkpoint_sha256=asset['checkpoint_sha256'], model_state_sha256=prod.MODEL_PINS[r])
    bank, r1sha = five.phase1_support(core, None, 1)
    dual, _ = five.dual_reference(core, 1)
    _, trio = five.strict_pair(bank, dual)
    need(trio['identical_selected_key_sets'] and trio['matched_rows'] == five.HOPS[1].rows
         and trio['matched_key_sha256'] == five.HOPS[1].keys and not torch.cuda.is_initialized() and not gate.opens,
         'strict preflight pair or device differs')
    f = foundation()
    legacy = prepared[0]['source_evidence']
    legacy_banks = {}
    for role, ref in legacy.items():
        legacy_banks[role], evidence, _ = f.load_support(Path(ref['path']), 'sc200', 5, 1, core.SEED, core.CLASSES,
                                                       ref['model_state_sha256'])
        need(evidence['seal_sha256'] == ref['seal_sha256'], 'existing r1 fit ancestor changed')
    _, _, _, pairing = f.align(legacy_banks, core.CLASSES)
    p1, _, _, scorer = scoring_modules()
    need(pairing['identical_selected_key_sets'] is True and pairing['matched_key_sha256'] == five.HOPS[1].keys
         and scorer.axes_sha([(s, r['points']) for s, r in inventory.items()]) == scorer.DATASETS['sc200'].axes_sha256
         and all(p1.ROSTERS[r].keys == five.HOPS[r].keys for r in ALL), 'independent scorer or CPU-fit roster differs')
    print(json.dumps(dict(status='preflight_passed', python=sys.version.split()[0], numpy=core.np.__version__,
                          phase1_support_r1_sha256=r1sha, r1_fit_summary_sha256=args.e6_summary_sha256,
                          dual_checkpoint_states=states, phase1_union_scenes=len(five.scene_jobs({r: refs[r] for r in REGS})),
                          r1_branches={role: list(prepared[3][role][1]) for role in q1.ROLES}, query_scenes=len(inventory),
                          gt_files_opened=0, cuda_initialized=False, **coordinates), sort_keys=True))


def handoff_test(mods, gate):
    import io

    core, five, _, _ = mods
    np = core.np
    args = r1_args()
    summary, _ = document(args.e6_summary, args.e6_summary_sha256)
    candidate, fit = packaged_phase1(core, five, summary, args.e6_summary.parent)
    bank, _ = five.phase1_support(core, None, 1)
    w, stats = core.fit_raw_sgca(bank)
    check_global_head(core, candidate, fit, w, stats)
    x = bank['feat'][:32]
    got = five.shared_labels(x, {1: candidate})[1]
    need(np.array_equal(got, (x.astype(np.float64) @ candidate).argmax(axis=1)), 'packed head argmax does not follow raw scoring')
    pack = io.BytesIO()
    np.savez(pack, W=candidate)
    check_query_head(core, candidate, five.arrays(pack.getvalue(), ('W',))['W'])
    modified = candidate.copy()
    modified[0, 0] += 0.01
    for fn, reason in ((lambda: check_global_head(core, modified, fit, w, stats), 'authorized-support solve'),
                       (lambda: check_query_head(core, candidate, modified), 'byte-identical')):
        try:
            fn()
        except ValueError as error:
            need(reason in str(error), 'wrong head rejection')
        else:
            raise ValueError('altered head was accepted')
    cutoffs = {}
    for rid, (gpu, uuid, start, end, digest) in LEASE.items():
        module = load(launcher(rid), digest)
        need(module.APPROVED == {rid: (int(gpu), uuid, start, end)}, 'night launcher lease constants differ')
        mine = dict(ok=True, reservations=[dict(id=rid, user='duqifei', gpus=[int(gpu)], status='active',
                                                 start=start, end=end, version=1)])
        earliest = datetime.strptime(start, CLOCK)
        cutoffs[rid] = {}
        for step in GPU_STEPS[:3]:  # r1 and Phase1 queries have the same time bound.
            cutoff = latest_start(rid, step)
            cutoffs[rid][step] = cutoff.strftime(CLOCK)
            for when, expect in ((earliest - timedelta(minutes=1), False), (earliest, True),
                                 (cutoff, True), (cutoff + timedelta(minutes=1), False)):
                clock = dict(ok=True, stale=False, sampled_at=when.strftime(CLOCK))
                module.grab = lambda *argv: json.dumps(clock if argv[-1] == 'gpus' else mine)
                try:
                    receipt = module.lease(rid, 'duqifei', limits(step))
                except RuntimeError as exc:
                    need(not expect and 'entire bounded stage' in str(exc), 'wrong hard-cutoff rejection')
                else:
                    need(expect and receipt['verified_utc8'] == clock['sampled_at'], 'hard cutoff accepted a late launch')
    need(not gate.opens, 'handoff test opened GT')
    print(json.dumps(dict(status='handoff_and_cutoffs_passed', r1_fitted_head_sha256=sha(candidate.tobytes()),
                          r1_max_abs_difference=float(np.max(np.abs(candidate - w))),
                          altered_heads_rejected=2, launcher_clock_checks=24, latest_start_utc8=cutoffs,
                          gt_files_opened=0), sort_keys=True))


def selftest(mods, gate, worker):
    core, five, prod, q = mods
    checks = []

    def reject(name, expect, call):
        try:
            call()
        except ValueError as e:
            need(expect in str(e), 'wrong rejection: ' + str(e))
            checks.append(name)
        else:
            raise ValueError('accepted invalid ' + name)

    gpu, uuid, start, end, _ = LEASE[74]
    book = dict(id=74, gpu=int(gpu), uuid=uuid, starts_utc8=start, ends_utc8=end, verified_utc8=start)
    stamp = dict(book=book, worker_sha256=worker, maximum_seconds=limits('phase1-support'),
                 guarded_samples=[dict(gpu=int(gpu), uuid=uuid, used_mib=8, free_mib=81200)] * 2)
    need(booked(stamp, worker, 'phase1-support') == 74, 'valid launcher receipt rejected')
    reject('old_reservation', 'unknown night reservation', lambda: booked(dict(stamp, book=dict(book, id=35)), worker, 'phase1-support'))
    reject('wrong_worker_sha', 'launcher identity', lambda: booked(stamp, '0' * 64, 'phase1-support'))
    reject('wrong_gpu_uuid', 'launcher identity', lambda: booked(dict(stamp, book=dict(book, uuid='wrong')), worker, 'phase1-support'))
    reject('bad_frozen_source_sha', 'SHA-256', lambda: verified_bytes(launcher(74), '0' * 64))
    reject('early_gt', 'label access blocked', lambda: (STAGE / '__nonexistent_selftest__' / 'segment200.npy').open('rb'))
    reject('partial_query_barrier', 'all seven', lambda: gate.arm(None, [], set()))
    # Keep negative pairing and coverage fixtures in RAM on server read-only preflight.
    five.selftest(core)
    prod.selftest(core, five)
    res = foundation().selftest()
    need(res['selftest'] == 'passed' and not gate.opens, 'CPU contract selftest did not complete query-blind')
    print(json.dumps(dict(status='selftest_passed', rejected=checks, gt_files_opened=0)))


def main(argv=None, *, streamed_sha=None):
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with Python -I -B')
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--step', required=True, choices=CPU_STEPS + GPU_STEPS)
    parser.add_argument('--tag', default='e6sc200n01')
    parser.add_argument('--regis', type=int, choices=REGS)
    parser.add_argument('--encoder', choices=('dual', 'hop3d'))
    parser.add_argument('--out', type=Path, help='GPU-only fresh result supplied by the pinned launcher')
    a = parser.parse_args(argv)
    need(TAG.fullmatch(a.tag) and (a.regis is not None) == (a.step == 'dual-support')
         and (a.encoder is not None) == (a.step == 'r1-query') and (a.out is not None) == (a.step in GPU_STEPS),
         'wrong step, campaign tag, registration, encoder, or launcher result argument')
    worker = streamed_sha if streamed_sha is not None else sha(verified_bytes(Path(__file__).resolve()))
    need(HEX.fullmatch(worker), 'invalid worker digest')
    if a.step == 'plan':
        print(json.dumps(plan(a.tag, worker), indent=2, allow_nan=False))
        return
    for rid, pin in LEASE.items():
        verified_bytes(launcher(rid), pin[4])
    if a.step in CPU_STEPS:
        need(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU steps require CUDA_VISIBLE_DEVICES empty')
    if a.step in GPU_STEPS or a.step in ('cpu-fit', 'cpu-score'):
        need(streamed_sha is None and Path(__file__).resolve(strict=True) == ENTRY,
             'producing steps require the fresh staged entry, not stdin or a substituted path')
    gate = LabelBoundary()
    mods = components()
    if a.step == 'preflight':
        preflight(mods, gate)
    elif a.step == 'selftest':
        selftest(mods, gate, worker)
    elif a.step == 'handoff-test':
        handoff_test(mods, gate)
    elif a.step == 'cpu-fit':
        support_fit(a.tag, worker, mods)
    elif a.step == 'cpu-score':
        independent_score(a.tag, worker, mods, gate)
    else:
        run_gpu(a, worker, mods)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        sys.exit('E6 SC200 night rejected: ' + str(exc))
