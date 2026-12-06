#!/usr/bin/env python3
"""Preflight or predict only source_p0 and six DP-FedAvg v2 heads for dual-teacher SC++."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


ENTRY = Path(__file__).resolve()
ROOT = Path('/chencen005/users/duqifei')
STAGE = ROOT / 'hcis_fedfold_full_20261130_run01.k27jyP'
FED = ROOT / 'HCIS_fedfold3d_dp_fedavg_scpp_20261130_run01.4lk0vLO0'
SCOPES = tuple(f'dualteacher_scpp_k5_r{r}' for r in range(1, 6))
HEADS = tuple(f'e4__dp_fedavg_v2__eps{x}' for x in ('0p5', '1', '2', '5', '10', 'inf'))
BRANCHES = ('source_p0', *HEADS)
PROFILE_SCHEMA = 'hcis_fedfold_dual_scpp_dp_fedavg_v2_supplement_profile_v1'
ACCEL_NAME = 'query_multihead_aligned_accel.py'
ACCEL_SHA = 'cddd9a3ae089a78912934d7ac3a8df7bf2835b6797aae7648c84c488a8e620f8'
ALIGNED_NAME = 'query_multihead_dual_scpp_aligned.py'
ALIGNED_SHA = 'd14f74a09c09225a8bc5fcaae2b13fb7f07579bf5c0194fc5e81b7bcea816f06'
LAUNCHER_SHA = '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559'
UUID57 = 'GPU-08c18383-d265-e4b2-8b59-0a3b4b7e836e'
WINDOW57 = ('2026-12-01 00:00', '2026-12-01 20:00')
UTC8 = timezone(timedelta(hours=8))
AXES_SHA = '6ead7c0129f5ea675e8c2f8a8cf0f8af376a7f7237654e5a255d57df0539b157'
INVERSE_SHA = 'cb2fd29348fce8141a261c62546a9819f7e0bab8ea5899f703fc6ccba1cd5ba0'
GEOMETRY_SHA = 'f01e5eb4d33654d94ddee806a6d1edce778bce6150659e5abfbf193887017172'
SCORE = dict(score_contract='FP64 raw_feat @ W, native class axis, no intercept/fusion',
             fit_partition='full_authorized_support', draw_index=0,
             fixed_rng_internal_experiment_not_DP_release=True)
PIN_NAMES = ('support_seal_sha256', 'p0_aligned_fit_sha256', 'p0_e4_summary_sha256', 'p0_e4_spectral_summary_sha256',
             'dp_seal_sha256', 'dp_npz_sha256', 'dp_reference_e4_summary_sha256',
             'dp_reference_e4_spectral_summary_sha256', 'support_v2_sha256', 'holdout_positions_sha256')
PINS = dict(zip(SCOPES, (
    ('ec4a433fba54ae93902a449e9766bba2181d67be82685f404594b5b4644ed925',
     'cfa06c84d1f6f54ea1105aef3cf203f48c21486fbf8923565c2312d335b1db74',
     '302904ebf5c006c8868ba0e6577f873818c817ba5dd16f93842875c034b0b980',
     'acea3ccc73a5b94b000d192243272eec3ca571ff29e002eb15119508d2ae178e',
     '9d660ba272b0e075c59f72ad63bd828a2049b025c7d250e8b9d6bbf5505377f2',
     '594416b3ac4c2bf2d65b134d3b827aa67b132aff73d399234b38ba2411e9af17',
     '302904ebf5c006c8868ba0e6577f873818c817ba5dd16f93842875c034b0b980',
     'acea3ccc73a5b94b000d192243272eec3ca571ff29e002eb15119508d2ae178e',
     'ac3d056d6e1b00c4d21616d463f06e66feade9d67f52734918443bcfea354deb',
     'd41f95bc55550d4ec6dcaa4f5da5955c16767f8d46f4dc5015767d427738b4d1'),
    ('e418808fb2e751a6e81ee94cad09203396fcd86b7d9fb99114a8b29ec6f283a2',
     'abcf89e365e76ed18fc4c7b14fadb4b8a6b17c6e28a1df018e141ef86afe4852',
     '7fd26e1d759ff3a6c9e9517c26ba487da755bda538c4316943607199497ae8ff',
     '1dd2502fde60ecd11d0d5b7624cd1be65ed9bc8f8a3da3338320067de68d79c4',
     'cf7e0899aaa9f2c076624a078baab1e9c70457ebbc9d0270021188030a407d33',
     '679afb066834eeb667a9dbc46fdc3e92529fa9460673da0f91e1b7be73cbf31f',
     'f182e350561c8f4af68e99a8a3bd9745a26e47fc53a47c6a390ef092dbdb05a1',
     '665021fa7ed0aec0ae2c7f8a0745b8e5581ba37da28e9744d264b34d1c94dacf',
     'd94c8df8b00b41d4b523658c24ef10176a9ef5d59b0dcbb63ebf1e77b06f4689',
     'fd678a394b501de82f374821f09a562424e7ffae1eab7f85c6c9a8b12f419baf'),
    ('a10a9f5ddf1e639a18ad6cb0979d9251fef7ab8d2d4cc39fe6d3357c420de863',
     '0f0fe4b41c47b24da23650f4e0ff0cb223b76c0ef3fa8d8990b6b5e034a4b70e',
     'f50bdd91415d2f4abec31fcccd8efbf7b2bd566dfea0ba145c0d3c4a0344282f',
     'a078599746240fb87490054adc8e4aa617c93752a861d04486048d26ddd72f95',
     '03d648afeea697abb77d266f7bbcefaf5ac617e5e5e9f810eecbce69c38cbc14',
     '2825d7d38aa72aeacba8515924483c2747abce98368f7bc00104d2c252397fec',
     '53b5e3bed71f25526147f6d640a70b7619c01872f624981d6e0021276fab8d76',
     '19f1cc57d5f3b657fbca03a4ffce93c3e20a2b13c057077db3a32bd76caa7342',
     'd866e0a21218fdd66fc2ad9f5a128b03f386eece2fb2cc1f6f5432765781b3ef',
     'a9311667edaceb246e9f0d3eae7dbe7242ac2fc04db3af9e80898e32b25768ff'),
    ('ba6c7db734830bdb8c59c4234249f14c012242a2e97301dfe318fefb049d2d05',
     '53073e85845d087ba9c315c8560707a5ff41b74ad6c970ed6033ea0e2cca8998',
     '2f098f35b46ea5377d1f2c0456dc98088eb9d06a6385053ad6181cda34566b57',
     '6defbd3344eea82681a87b1ca37050889743dc51042b824a70bb0497c0a7f91e',
     '6bc76ee141765f1df8995efc10be435e6df80c2197d4ad7b0905a63c0fb773a3',
     'd1df3eb2fb7ccca61da1dd8498d43649de4cbdb0b2fd59d934de37bb0b013541',
     'dadfc30447aad15ca6e3316abb0b6a11f6d95d28a9b9bd33333700d747b8549e',
     '9d46427de14a9d5f09d8ccdbf4cfdde11c380502633716181ae687921cb77d03',
     '9d3ca016b26bcb01cf2a055d3617f7a3c48aca96505ddfc2727003210989498b',
     'e6baf5adef15af5efa2907a97b1c4b0c81030c01ed77b873823263260e9148d7'),
    ('98e199c5fe7c7c8cf75a0af0eb8df1915c17c935fdb28ee7546c4ba55d50692c',
     '0e04f41cff06da46655dc77376997c6f76d84b31a56e6067fca762812c2c7d33',
     '6726386bfb7bd51fe3887899ea242f1515bdded88df5f49d027d0f5904572b6f',
     '739a311badde88c24979852bbc3b7ed0810cbcf653116cd3c63300908c32b18b',
     'edf88cf376112f929cbc4db4c8c9c8d456dab4f13002702c3fe83186c119dce8',
     'bd9a39cb1613c7b0ec2189010ecfeb8e0b574ac506236968accaf07f9b93dec9',
     '932c66a96bab657f5393f28de324f07f458fdc9d9dd78e91d719eba70682951a',
     'd0ad5db11cd87d9c190cd27552b55d089fe4982ec49798be567f3565fc925ea4',
     '3f77eb0159b8f78faf66a15a2d036ca46d6f8132920829feec12fe7ed69498c0',
     '3c4e8a8ce0917d5300214993b84afb1329e603897ee306e7f7aa34c96ec8a16f'),
)))
R1_REFERENCE = ('dd4983961308094d88d4b687661bb8b6806695b1ffbeedfb9aebd1def73fe20b',
                '7a1bf1e2040afa19c711e46b38ace9e2fbed28000f0b3e5ad0b47539537a072e')
SPECTRAL_SHA = 'a3e76e1c05bda4afad5c804b71e3b547b02a55d00fe2ac83b55b36230d506985'


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def ordered_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, separators=(',', ':')).encode('ascii')).hexdigest()


def profile_header():
    return dict(schema=PROFILE_SCHEMA, branches=list(BRANCHES), branch_order_sha256=ordered_sha(BRANCHES),
                axes_sha256=AXES_SHA, inverse_axes_sha256=INVERSE_SHA, geometry_inventory_sha256=GEOMETRY_SHA, **SCORE)


def scope_key(scope):
    prefix = 'dualteacher_'
    need(scope in PINS and scope.startswith(prefix), 'unknown dual-teacher SC++ scope')
    return scope[len(prefix):]


def checked_pin_map(scope):
    values = PINS[scope]
    need(len(PIN_NAMES) == len(values), 'wrong length for fixed scope pins')
    return dict(zip(PIN_NAMES, values))


def profile_entry(scope, cfg, ckpt, registration_sha, state):
    r = int(scope[-1])
    return dict(checked_pin_map(scope), config_sha256=cfg, checkpoint_sha256=ckpt,
                registration_sha256=registration_sha, model_state_sha256=state,
                fit_rows=(3682, 3724, 3688, 3728, 3709)[r-1], formal_rounds=96 if r == 1 else 72,
                e4_reference_mode='existing_real_e4' if r == 1 else 'fresh_same_bank_support_only_e4')


def profile_scopes(doc):
    header = profile_header()
    scopes = doc.get('scopes')
    need(set(doc) == {*header, 'scopes'} and all(doc[k] == v for k, v in header.items())
         and type(doc['draw_index']) is int and doc['fixed_rng_internal_experiment_not_DP_release'] is True
         and isinstance(scopes, dict) and (len(scopes) == 1 or tuple(scopes) == SCOPES)
         and all(s in PINS for s in scopes), 'profile must pin exactly seven heads and one or all five registrations')
    return scopes


def load_locked(path, digest, name):
    need(path.resolve(strict=True) == path and path.is_file(), f'redirected frozen input: {path}')
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == digest, f'changed frozen source: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(raw, str(path), 'exec'), vars(module))
    return module


def evidence_paths(scope):
    key = scope_key(scope)
    r = int(scope[-1])
    aligned = STAGE / 'scpp_dual_fit_aligned_a1' / key / 'aligned_seal.json'
    support = STAGE / (key + '_dual_support') / 'result'
    evidence = FED / f'evidence_r{r}' / 'support_v2.json'
    return aligned, support, evidence, evidence.parent / scope


def verify_dp_meta(V2, meta, evidence, original, spectral, support, scope, pin):
    r = scope.registration
    expected = dict(schema=V2.SCHEMA, status='complete', scope=scope.name, family='dual',
                    key=scope_key(scope.name), dataset='ScanNet++', shot=5, registration=r,
                    encoder_sha256=scope.checkpoint_sha, model_state_sha256=scope.state_sha,
                    support_seal_sha256=scope.support_seal_sha, support_file_sha256={'bank': support['files']['bank.npz']},
                    support_whitelist_sha256=support['files']['support_manifest.json'], shape=[256, 30], dtype='<f8',
                    fit_partition=SCORE['fit_partition'], fit_rows=pin['fit_rows'], matrix_script_sha256=V2.MATRIX_SHA,
                    version=V2.VERSION, formal_rounds=pin['formal_rounds'], feature_clip_l2=4,
                    noise_seed=2026113012, noise_scope_id=110+r, score_contract=SCORE['score_contract'],
                    npz_sha256=pin['dp_npz_sha256'], v2_support_sha256=pin['support_v2_sha256'],
                    outer_holdout_positions_sha256_for_v2_evidence_only=pin['holdout_positions_sha256'])
    need(all(meta.get(k) == v for k, v in expected.items()) and meta['support_only'] is True
         and meta['query_accessed'] is False and meta['e4_parity_verified'] is True
         and meta['fixed_rng_internal_experiment_not_DP_release'] is True,
         'DP v2 support bank, full fit, scorer or fixed RNG identity differs')
    V2.verify_axis(meta, scope)
    link = dict(mode=pin['e4_reference_mode'], e4_original_summary_sha256=pin['dp_reference_e4_summary_sha256'],
                e4_spectral_summary_sha256=pin['dp_reference_e4_spectral_summary_sha256'])
    if r == 1:
        link.update(zip(('original_fit_seal_sha256', 'aligned_seal_sha256'), R1_REFERENCE))
    else:
        link['spectral_code_sha256'] = SPECTRAL_SHA
    split = evidence['holdout_split']
    need(evidence['schema'] == 'hcis_e4_dp_fedavg_dual_scpp_v2_single' and evidence['status'] == 'completed'
         and evidence['scope'] == scope.name and evidence['support_seal_sha256'] == scope.support_seal_sha
         and evidence['support_rows'] == pin['fit_rows'] and evidence['formal_rounds'] == pin['formal_rounds']
         and evidence['query_accessed'] is False and evidence['gpu_used'] is False and evidence['E4_binding'] == link
         and all(meta.get(k) == v for k, v in link.items()) and split == original['holdout_split'] == spectral['holdout_split']
         and split['held_out_position_sha256'] == pin['holdout_positions_sha256'] and split['query_labels_used'] is False
         and split['training_points'] + split['held_out_points'] == pin['fit_rows'] and split['train_test_room_overlap'] == 0
         and all((pin['p0_e4_' + label] == pin['dp_reference_e4_' + label]) == (r == 1)
                 for label in ('summary_sha256', 'spectral_summary_sha256')),
         'original and DP reference E4 lineage or support-only holdout differs')


def prepare(acc, name):
    A, M, C, V2 = acc.A, acc.M, acc.C, acc.V2
    DUAL = A.DUAL
    aligned, support, evidence, pack = evidence_paths(name)
    pins = checked_pin_map(name)
    prior = DUAL.bound_report(aligned, pins['p0_aligned_fit_sha256'])
    flags = ('--scope', '--dual-support', '--dual-support-sha256', '--e2-report', '--e2-report-sha256',
             '--e4-summary', '--e4-summary-sha256', '--extra-heads', '--extra-heads-sha256')
    argv = prior['query_argv']
    need(tuple(argv[::2]) == flags and len(argv) == 2*len(flags), 'bad frozen aligned input axis')
    cli = dict(zip(flags, argv[1::2]))
    meta = prior['scope']
    orig = Path(cli['--e4-summary'])
    spectral = aligned.with_name('e4_spectral.json')
    spectral_id = prior['evidence']['spectral']
    need(prior['schema'] == 'hcis_fedfold_dual_scpp_aligned_seal_v1' and prior['status'] == 'complete'
         and prior['support_only'] is True and prior['query_accessed'] is False and len(meta['branches']) == 62
         and cli['--scope'] == meta['scope'] == name and Path(cli['--dual-support']) == support
         and cli['--dual-support-sha256'] == prior['parent_support_sha256'] == pins['support_seal_sha256']
         and cli['--e4-summary-sha256'] == pins['p0_e4_summary_sha256'] and STAGE in orig.parents
         and (spectral_id['path'], spectral_id['sha256']) == (str(spectral), pins['p0_e4_spectral_summary_sha256']),
         'P0 aligned fit, support or original E4 path differs')
    e2 = Path(cli['--e2-report'])
    need(STAGE in e2.parents, 'P0 E2 report outside the fixed stage')
    scope = DUAL.preflight(SimpleNamespace(scope=name, dual_support=support, dual_support_sha256=pins['support_seal_sha256'],
                                          e2_report=e2, e2_report_sha256=cli['--e2-report-sha256'], e4_summary=orig,
                                          e4_summary_sha256=pins['p0_e4_summary_sha256'], extra_heads=None))
    entry = profile_entry(name, scope.config_sha, scope.checkpoint_sha, scope.support_sha, scope.state_sha)
    need(meta['encoder_sha256'] == scope.checkpoint_sha and meta['model_state_sha256'] == scope.state_sha
         and meta['support_seal_sha256'] == scope.support_seal_sha and tuple(V2.BRANCHES) == HEADS
         and V2.SCORE_CONTRACT == SCORE['score_contract'], 'different frozen scope or v2 readout contract')
    C.bound_file(scope.config, scope.config_sha)
    C.bound_file(scope.support, scope.support_sha)
    C.regular(scope.checkpoint)
    original = DUAL.bound_report(orig, pins['p0_e4_summary_sha256'])
    original_spectral = DUAL.bound_report(spectral, pins['p0_e4_spectral_summary_sha256'])
    support_doc = DUAL.bound_report(support / 'seal.json', scope.support_seal_sha)
    dp_doc = DUAL.bound_report(pack / 'seal.json', pins['dp_seal_sha256'])
    dp_evidence = DUAL.bound_report(evidence, pins['support_v2_sha256'])
    verify_dp_meta(V2, dp_doc, dp_evidence, original, original_spectral, support_doc, scope, entry)
    heads = V2.read_weights(pack / 'readouts.npz', dp_doc)
    scope.assets.update({aligned: pins['p0_aligned_fit_sha256'], spectral: pins['p0_e4_spectral_summary_sha256'],
                         pack / 'seal.json': pins['dp_seal_sha256'], pack / 'readouts.npz': pins['dp_npz_sha256'],
                         evidence: pins['support_v2_sha256'], ENTRY.with_name(ACCEL_NAME): ACCEL_SHA,
                         ENTRY.with_name(ALIGNED_NAME): ALIGNED_SHA})
    scope.readouts = A.AlignedReadouts({}, {}, {str(p): d for p, d in scope.assets.items()}, heads, ordered_sha(HEADS), None)
    rows, manifest, manifest_sha = M.axis_for(scope, STAGE)
    need(scope.readouts.branches == BRANCHES and ordered_sha([(x['scene'], x['points']) for x in rows]) == AXES_SHA,
         'ordered 7-head or original point axis differs')
    return scope, rows, manifest, manifest_sha, entry


def verify_launch_receipt(meta, worker_sha, now):
    book, samples = meta['book'], meta['guarded_samples']
    recovery = ROOT / 'work2_recovery_20261118_v1'
    locks = (recovery / 'resource_locks/gpu6.lock',
             recovery / 'repo/dual_teacher_v4/work2_joint_20261106/runs/gpu6.lock', ROOT / '.duqifei_work2_gpu6_20261112.lock')
    need(tuple(book[k] for k in ('id', 'gpu', 'uuid', 'starts_utc8', 'ends_utc8')) == (57, 6, UUID57, *WINDOW57)
         and 'version' in book and meta['worker_sha256'] == worker_sha and meta['locks'] == list(map(str, locks))
         and len(samples) == 2 and all(s['gpu'] == 6 and s['uuid'] == UUID57 and type(s['used_mib']) is int
             and 0 <= s['used_mib'] <= 1024 and type(s['free_mib']) is int and s['free_mib'] >= 24000 for s in samples),
         'requires actual #57 GPU6 receipt and two locked memory samples')
    parse = lambda s: datetime.strptime(s, '%Y-%m-%d %H:%M').replace(tzinfo=UTC8)
    start, end = map(parse, WINDOW57)
    verified, limit = parse(book['verified_utc8']), meta['maximum_seconds']
    need(start <= verified <= now < end and type(limit) is int and 60 <= limit <= 7200
         and (end - verified).total_seconds() >= limit + 180, 'booking #57 cannot contain the full bounded work')


def check_launch(C, args):
    import pwd

    C.safe_directories(STAGE, STAGE, args.out)
    launch = C.check_launcher()  # Preserve the frozen isolated network and UUID checks.
    env, uid = os.environ, os.getuid()
    job = args.out.parent
    need(launch['reservation_id'] == 57 and launch['gpu_uuid'] == UUID57
         and (env.get('HCIS_GPU_INDEX'), env.get('CUDA_DEVICE_ORDER')) == ('6', 'PCI_BUS_ID')
         and pwd.getpwuid(uid).pw_name == 'duqifei' and STAGE == ENTRY.parent == job.parent and args.out.name == 'result'
         and all(p.stat().st_uid == uid and p.stat().st_mode & 0o077 == 0 for p in (STAGE, job)),
         'actual private #57 GPU6 launcher environment required')
    worker_sha, launcher = C.file_sha(ENTRY), STAGE / 'launch_pool.py'
    C.bound_file(launcher, LAUNCHER_SHA)
    receipt = C.regular(job / 'launch_identity.json')
    need(receipt.stat().st_uid == uid and 0 < receipt.stat().st_size <= 65536, 'invalid actual launch receipt path')
    stamp = C.sid(receipt)
    raw = receipt.read_bytes()
    need(C.sid(receipt) == stamp, 'launch receipt changed while reading')
    verify_launch_receipt(json.loads(raw), worker_sha, datetime.now(UTC8))
    return {ENTRY: worker_sha, launcher: LAUNCHER_SHA, receipt: C.sha(raw)}, dict(
        launch_worker_sha256=worker_sha, launch_pool_sha256=LAUNCHER_SHA, launch_receipt_sha256=C.sha(raw))


@contextmanager
def grouped_supplement(acc, entry, profile_sha, launch):
    A, M = acc.A, acc.M
    base_score = M.representative_predictions
    # The frozen scorer routes all e4__ names through the pure affine head path.
    with acc.B.blueprint_names(), acc.accel_hooks():
        grouped_write = M.write_set

        def write(out, scope, rows, infer, final_meta):
            inv = []

            def checked_infer(row):
                result, report = infer(row)
                inv.append((row['scene'], row['points'], report['representatives'], report['inverse_sha256_le_int64']))
                return result, report

            def metadata():
                need(ordered_sha(inv) == INVERSE_SHA, 'original 1 cm inverse axis differs; no seal')
                report = final_meta()
                return dict(report, runtime=dict(report['runtime'], **launch), branch_order_sha256=ordered_sha(BRANCHES),
                            inverse_axes_sha256=INVERSE_SHA, matrix_profile_sha256=profile_sha,
                            dp_fedavg_v2_supplement=dict(entry, **SCORE))

            return grouped_write(out, scope, rows, checked_infer, metadata)

        try:
            M.representative_predictions = lambda raw, p0, ro: A.score_aligned(base_score, raw, p0, ro)
            M.write_set = write
            yield
        finally:
            M.representative_predictions, M.write_set = base_score, grouped_write


def main(argv=None):
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with Python -I -B')
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--scope', choices=(*SCOPES, 'all'), required=True)
    parser.add_argument('--profile-only', action='store_true')
    parser.add_argument('--matrix-profile', nargs=2, metavar=('FILE', 'SHA256'))
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--out', type=Path)
    modes.add_argument('--check-inputs-only', action='store_true')
    args = parser.parse_args(argv)
    if (args.out is not None and (args.scope == 'all' or args.profile_only or args.matrix_profile is None)
            or args.check_inputs_only and args.matrix_profile is not None):
        parser.error('prediction needs one scope and a preflight --matrix-profile; --profile-only is for CPU preflight')
    if args.check_inputs_only:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    need(args.stage == STAGE and args.stage.resolve(strict=True) == STAGE, 'use the canonical frozen original stage')
    acc = load_locked(ENTRY.with_name(ACCEL_NAME), ACCEL_SHA, '_hcis_dual_scpp_supplement_accel')
    C = acc.C
    if args.check_inputs_only:
        names = SCOPES if args.scope == 'all' else (args.scope,)
        entries = {s: prepare(acc, s)[-1] for s in names}
        payload = C.json_bytes(dict(profile_header(), scopes=entries))
        if args.profile_only:
            sys.stdout.buffer.write(payload)
        else:
            print(json.dumps(dict(status='checked', scopes=list(entries), branches=list(BRANCHES), scenes=50,
                                  points=75624966, profile_sha256=C.sha(payload), mode='CPU preflight',
                                  checkpoint_tensors_loaded=False, query_accessed=False, query_labels_read=False)))
        return
    assets, launch = check_launch(C, args)
    profile, profile_digest = Path(args.matrix_profile[0]), args.matrix_profile[1]
    need(profile.is_absolute() and STAGE in profile.parents and args.out.parent not in profile.parents
         and 0 < C.regular(profile).stat().st_size <= 65536, 'independent preflight profile under stage required')
    raw = C.bound_bytes(profile, profile_digest)
    doc = json.loads(raw)
    need(raw == C.json_bytes(doc), 'preflight profile bytes must not be rewritten')
    entries = profile_scopes(doc)
    scope, rows, manifest, manifest_sha, entry = prepare(acc, args.scope)
    need(entries.get(args.scope) == entry, 'profile does not match this registration and sealed candidates')
    scope.assets.update({profile: profile_digest, **assets})
    scope.readouts.asset_sha256.update({str(p): d for p, d in scope.assets.items()})
    args.frozen_stage = STAGE
    with acc.A.DUAL.source_environment(), grouped_supplement(acc, entry, profile_digest, launch):
        acc.M.run(args, scope, rows, manifest, manifest_sha)


if __name__ == '__main__':
    main()
