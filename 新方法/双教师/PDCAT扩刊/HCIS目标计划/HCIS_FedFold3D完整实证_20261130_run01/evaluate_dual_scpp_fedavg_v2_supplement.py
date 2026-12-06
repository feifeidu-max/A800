#!/usr/bin/env python3
"""Independently score only sealed dual-teacher SC++ DP-FedAvg v2 supplements."""
import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import sys
import zipfile
import zlib


ENTRY = Path(__file__).resolve()
WORKER = 'query_dual_scpp_fedavg_v2_supplement.py'
WORKER_SHA = 'b14e37a72b1d3669ded30924379a2e5eaf9358f543eeaee8b92498d8d9d9871f'
OLD = 'evaluate_multihead_dual_scpp.py'
OLD_SHA = '01555982bcb7f9b0d02f59af3801f85fd658642a098f4639e8905e8083f4be47'
V2_SHA = 'c14d0871de91efaa516d785a77f5b0012d2e881351f3df61f8d4f2562a48ad08'
EVAL_SCHEMA = 'hcis_fedfold_dual_scpp_dp_fedavg_v2_supplement_evaluation_v1'
BLOCK, HEADS_PER_GROUP = 16384, 8
STATS = ('grouped_gemms', 'cpu_reference_head_blocks', 'cpu_replaced_labels')


def load_pinned(name, digest):
    path = ENTRY.with_name(name)
    if path.resolve(strict=True) != path or not path.is_file():
        raise RuntimeError(f'redirected locked dependency: {path}')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError(f'changed locked dependency: {path}')
    spec = importlib.util.spec_from_file_location('_hcis_supplement_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(raw, str(path), 'exec'), vars(module))
    return module


def load_components():
    if not (sys.flags.isolated and sys.dont_write_bytecode):
        raise RuntimeError('Invoke with Python -I -B.')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    old = load_pinned(OLD, OLD_SHA)
    # The pinned new worker module provides only declarative pins here; no model or accelerator is loaded.
    contract = load_pinned(WORKER, WORKER_SHA)
    engine = old.load_engine()
    return old, engine, engine.load_core(), contract


def load_profile(old, engine, core, contract, profile):
    payload = engine.read_bound(core, *profile, 65536)
    doc = core.decode_seal(payload)
    core.need(payload == core.json_bytes(doc), 'profile must be the original preflight bytes')
    scopes = contract.profile_scopes(doc)
    for scope, entry in scopes.items():
        core.need(entry == contract.profile_entry(scope, *old.PINS[scope]),
                  f'{scope}: preflight identity is not the registered supplement')
    return scopes


def check_acceleration(core, contract, doc, axes):
    report = doc.get('readout_acceleration')
    core.need(isinstance(report, dict) and report.get('backend') == 'cuda-fp64'
              and report.get('entry_sha256') == contract.ACCEL_SHA and report.get('v2_core_sha256') == V2_SHA
              and report.get('original_block') == BLOCK and report.get('heads_per_group') == HEADS_PER_GROUP
              and report.get('arbitrary_bitwise_equivalence_claimed') is False, 'frozen grouped FP64 backend required')
    gates = report.get('same_input_cpu_room_gate')
    core.need(isinstance(gates, dict) and len(axes) >= 3 and tuple(gates) == tuple(s for s, _ in axes[:3]),
              'three distinct frozen CPU reference rooms required')
    counts, inverse = dict.fromkeys(STATS, 0), []
    for (scene, points), row in zip(axes, doc['rows']):
        reps, sha, stats = row.get('representatives'), row.get('inverse_sha256_le_int64'), row.get('readout_accel')
        core.need(type(reps) is int and 0 < reps <= points and core.is_sha(sha) and isinstance(stats, dict)
                  and set(stats) == {*STATS, 'cpu_gate'} and stats['cpu_gate'] is (scene in gates)
                  and all(type(stats[k]) is int and stats[k] >= 0 for k in STATS), f'{scene}: malformed grouped receipt')
        groups = (reps + BLOCK - 1) // BLOCK
        core.need(stats['grouped_gemms'] == groups and stats['cpu_reference_head_blocks'] <= groups * len(contract.HEADS)
                  and stats['cpu_replaced_labels'] <= reps * len(contract.HEADS), f'{scene}: wrong grouped dimensions')
        if scene in gates:
            got = gates[scene]
            core.need(isinstance(got, dict) and all(type(v) is int for v in got.values())
                      and got == dict(points=reps, labels=reps * len(contract.BRANCHES), disagreements=0),
                      f'{scene}: nonzero or incomplete CPU label comparison')
        for k in counts:
            counts[k] += stats[k]
        inverse.append((scene, points, reps, sha))
    core.need(all(type(report.get(k)) is int and report[k] == v for k, v in counts.items()), 'wrong grouped totals')
    core.need(contract.ordered_sha(inverse) == contract.INVERSE_SHA == doc.get('inverse_axes_sha256'),
              'original 1 cm inverse axis differs')


def check_assets(engine, core, t, doc, directory, profile, scope, pin):
    assets, run = doc.get('input_candidate_sha256'), doc.get('runtime')
    core.need(isinstance(assets, dict) and all(core.is_sha(v) for v in assets.values()) and isinstance(run, dict),
              'missing asset or runtime receipts')
    core.need(run.get('readout_device') == 'CUDA FP64 grouped; CPU reference fallback'
              and run.get('network_isolated') is True and run.get('gpu_index') == 6 and run.get('reservation_id') == 57
              and run.get('gpu_uuid') == t.UUID57 and run.get('launch_worker_sha256') == WORKER_SHA
              and run.get('launch_pool_sha256') == t.LAUNCHER_SHA and core.is_sha(run.get('launch_receipt_sha256')),
              'prediction did not use the frozen #57 GPU6 launcher')
    aligned, support, evidence, pack = t.evidence_paths(scope)
    pins = {t.STAGE / WORKER: WORKER_SHA, t.STAGE / t.ALIGNED_NAME: t.ALIGNED_SHA,
            t.STAGE / t.ACCEL_NAME: t.ACCEL_SHA, t.STAGE / 'launch_pool.py': t.LAUNCHER_SHA,
            aligned: pin['p0_aligned_fit_sha256'], aligned.with_name('e4_spectral.json'): pin['p0_e4_spectral_summary_sha256'],
            support / 'seal.json': pin['support_seal_sha256'], pack / 'seal.json': pin['dp_seal_sha256'],
            pack / 'readouts.npz': pin['dp_npz_sha256'], evidence: pin['support_v2_sha256'], profile[0]: profile[1],
            t.STAGE / directory.parent.name / 'launch_identity.json': run['launch_receipt_sha256']}
    core.need(all(assets.get(str(p)) == d for p, d in pins.items()), 'sealed support, profile or launcher assets differ')
    originals = [v for p, v in assets.items() if PurePosixPath(t.STAGE.as_posix()) in PurePosixPath(p).parents
                 and PurePosixPath(p).parts[-3:] == (scope.removeprefix('dualteacher_'), 'e4', 'summary.json')]
    core.need(originals == [pin['p0_e4_summary_sha256']], 'missing or ambiguous P0 E4 summary')
    receipt = core.decode_seal(engine.read_bound(core, directory.parent / 'launch_identity.json',
                                                 run['launch_receipt_sha256'], 65536))
    verified = datetime.strptime(receipt['book']['verified_utc8'], '%Y-%m-%d %H:%M').replace(tzinfo=t.UTC8)
    t.verify_launch_receipt(receipt, WORKER_SHA, verified)


def parse_query(old, engine, core, t, directory, digest, dataset, profile, entries):
    filename = 'prediction_seal.json'
    doc = core.decode_seal(engine.read_bound(core, directory / filename, digest, core.SEAL_LIMIT))
    scope = doc.get('scope')
    core.need(isinstance(scope, str) and scope in entries, 'scope missing from independent seven-head profile')
    pin = entries[scope]
    cfg, ckpt, reg_sha, state = old.PINS[scope]
    r = int(scope[-1])
    expected = dict(schema=core.MATRIX_SEAL, status='sealed', dataset=dataset.name, dataset_key='scpp',
                    model_family='dualteacher', scope=scope, config_sha256=cfg, checkpoint_sha256=ckpt,
                    registration_sha256=reg_sha, model_state_sha256=state, support_seal_sha256=pin['support_seal_sha256'],
                    source_ledger_sha256=old.DUAL_LEDGER_SHA256, extractor_sha256=old.EXTRACTOR_SHA256,
                    manifest_sha256=core.SCPP_REPORT, geometry_inventory_sha256=t.GEOMETRY_SHA,
                    script_sha256=old.MATRIX_WORKER_SHA256, core_script_sha256=core.SC200_WORKER,
                    axes_sha256=dataset.axes_sha256, branches=list(t.BRANCHES),
                    branch_order_sha256=t.ordered_sha(t.BRANCHES), matrix_profile_sha256=profile[1],
                    class_order_sha256=core.sha(core.json_bytes(dataset.class_names)),
                    layout='uint8 C-order B x N', point_order='original raw NPY rows', inverse_rule='official inverse on labels only',
                    dp_fedavg_v2_supplement=dict(pin, **t.SCORE), e2_branch_parameters={},
                    extra_branch_parameters={head: dict(temperature=1., alpha=1.) for head in t.HEADS})
    sizes = dict(shot=5, seed=core.SEED, registration=r, num_classes=dataset.classes, total_points=dataset.points,
                 geometry_paths_verified=3*dataset.scene_count, prediction_bytes=len(t.BRANCHES)*dataset.points)
    core.need(all(doc.get(k) == v for k, v in expected.items())
              and all(type(doc.get(k)) is int and doc[k] == v for k, v in sizes.items())
              and all(doc.get(k) is False for k in ('query_labels_read', 'evaluation_performed', 'features_or_scores_written')),
              f'{scope}: not the original identity, axes and seven-head supplement contract')
    core.check_taxonomy(doc, dataset)
    axes = core.checked_axes(dataset, doc.get('rows'))
    check_acceleration(core, t, doc, axes)
    check_assets(engine, core, t, doc, directory, profile, scope, pin)
    rows = []
    for (scene, points), row in zip(axes, doc['rows']):
        core.need(core.is_sha(row.get('sha256')), f'{scene}: missing prediction SHA-256')
        rows.append(core.Prediction(scene, points, scene + '.bin', row['sha256'], points * len(t.BRANCHES)))
    return engine.Case(core.Run(directory, filename, digest, core.MATRIX_SEAL, scope, dataset, 'dualteacher', r,
                                ckpt, state, t.BRANCHES, tuple(rows)),
                       dict(worker_sha256=WORKER_SHA, inverse_axes_sha256=t.INVERSE_SHA,
                            dp_fedavg_v2_supplement=dict(pin, **t.SCORE)), {})


def evaluate(old, engine, core, t, inputs, out, scratch, profile, *, datasets=None):
    engine.isolated()
    datasets = core.DATASETS if datasets is None else datasets
    dirs, out, scratch, profile = engine.checked_locations(core, [p for p, _ in inputs], out, scratch, datasets, profile)
    core.need(profile is not None, 'independent --matrix-profile FILE SHA256 is required')
    entries = load_profile(old, engine, core, t, profile)
    digests = [d for _, d in inputs]
    core.need(len(digests) == len(set(digests)) == len(entries) and all(core.is_sha(d) for d in digests),
              'supply distinct trusted seals for exactly the scopes in the preflight profile')
    cases = [parse_query(old, engine, core, t, p, d, datasets['scpp'], profile, entries) for p, d in zip(dirs, digests)]
    by_scope = {case.run.scope: case for case in cases}
    core.need(set(by_scope) == set(entries), 'missing or duplicated scope')
    sources = {ENTRY.name: core.sha(ENTRY.read_bytes()), WORKER: WORKER_SHA, OLD: OLD_SHA,
               'evaluate_phase1_matrix.py': old.ENGINE_SHA256, 'evaluate_multihead_matrix.py': engine.CORE_SHA256}
    # run_adapted stages and verifies every prediction before the only GT-consuming call.
    return engine.run_adapted(core, [by_scope[s] for s in entries], old.stage_query, out, scratch, EVAL_SCHEMA, sources, profile[1])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--pred', nargs=2, action='append', required=True, metavar=('DIR', 'SEAL_SHA256'),
                   help='one seal for single-scope preflight, or repeat five times for all scopes')
    p.add_argument('--matrix-profile', nargs=2, required=True, metavar=('FILE', 'SHA256'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--scratch-dir', type=Path)
    args = p.parse_args(argv)
    try:
        result = evaluate(*load_components(), args.pred, args.out, args.scratch_dir, args.matrix_profile)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
        print(f'Dual SC++ DP-FedAvg v2 supplement evaluation failed: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(dict(output=str(args.out), evaluation_seal_sha256=result)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
