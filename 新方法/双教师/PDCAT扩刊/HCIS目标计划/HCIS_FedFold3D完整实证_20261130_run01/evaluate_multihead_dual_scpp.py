#!/usr/bin/env python3
"""CPU adapter for the five formal dual-teacher ScanNet++ matrix scopes."""

import sys

if __name__ == '__main__' and not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit('Invoke with Python -I -B.')

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import zipfile
import zlib


ENTRY = Path(__file__).resolve()
ENGINE_SHA256 = '56a5181852dce8851f41f5d3b0519701bb8839a5742b692e3f12b4f4c2a4d2d9'
MATRIX_WORKER_SHA256 = 'ce878fcaa905d2ccccf467b198f7dbfacf71e6c05b658d7a2cbc04f89e3f1048'
DUAL_WORKER_SHA256 = 'f88b4d59e5b53586f6459f3b1ed697465d2ef5089f53583329e215a75e657855'
DUAL_LEDGER_SHA256 = 'bae05dafa62dbb7d277896c86f48583182da48274c7a620de64904a7c039d471'
EXTRACTOR_SHA256 = '759cd0ed999708274fa906b631c514dc67190c66860e84ad6ed244911b609f63'
PROFILE_SCHEMA = 'hcis_fedfold_dual_scpp_matrix_profile_v1'
EVALUATION = 'hcis_fedfold_dual_scpp_matrix_evaluation_v1'

# Fixed dual-teacher SCPP source ledger and query wrapper: config, checkpoint, registration text, model state.
PINS = {f'dualteacher_scpp_k5_r{r}': values for r, values in enumerate((
    ('d379c398298b742ccfaf37f55e8832232fe4b6314ae944cd9243bb4a777e0ba8',
     'eb87de929c9733c1a054d7669d19f688d8e65ddcd2a206e4f4dab2f00d84e707',
     '943d325783f4f789b825b8cdf997996949f8ecca31b39bfe9fe815675eb23986',
     'bd0a29eddaa99e35c1abc6f819d60538f04ae6909c352cb7c9743841261c71ac'),
    ('5a4a1332e2f2510d1a511dda6c54c4f437a92ee07764c045f1357d2216a053f6',
     'e8826f394bbbd60e6da88cc6a1bb439713370d299df45127662417bace3dea35',
     'e81722c7404d0df2e4747929649051f68e8aa159a7629042b3e842baef06af6b',
     '24fca9bfd6d0838e9005e69513fe36c7b13a17f5ad83d8fe20aa40094272b0f3'),
    ('cc650ada938f8a9de163a8310372d4f1e7c418d62baf71d10fabb50a2b27b119',
     'c060683be14bb8fafdcee77a777a7b7c6838eb9c8b90077e06fc65be3ab5e2ac',
     '4f8719c28b6de044ffbc15df4844561231c3fe39f2585f8f610644ec6177d997',
     '5814b4eb362332f9fbba645826925a9d71136a5f479f7aac72bc2ef21effbfe6'),
    ('cfc657cd2dfa110e5e00524044e6773e6a289aaec3296ca649af9589d7c73e0e',
     'cd085176ee87241f8d0476e2e2a43fb6012d9de03bd8aac737313a64e80bd1b8',
     '76eeb8346cbe330e86a63d0c8bcd38cafce223b4d5702d2fd252d8003d96e14b',
     'cea3078877ffefd36d099c4f60b43c06895d8224d192b0c09498050c24b9e0ad'),
    ('8c0ce8fd05fba0bcd3ecf874e34df710fb8e6ee9e06315586e132b2e1950493e',
     '9d58d2c21ea84872f6f5e2472cb2c84397428b0b6c92badd99fb5ccac6bdc8b1',
     'efff02801473ceda65e89d5ea21c22c5e5f0412c611377fa96c6e56fa01341aa',
     '56ce8cf8f1c6fd51833c4788536ebf36232cb3a773126b6d6fcb1dc4c56920c0'),
), 1)}


def load_engine():
    if not (sys.flags.isolated and sys.dont_write_bytecode):
        raise ValueError('Invoke with Python -I -B.')
    path = ENTRY.with_name('evaluate_phase1_matrix.py')
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f'Redirected shared CPU adapter: {path}')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != ENGINE_SHA256:
        raise ValueError(f'Locked shared CPU adapter SHA-256 mismatch: {path}')
    spec = importlib.util.spec_from_file_location('_hcis_pinned_scoring_adapter', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(payload, str(path), 'exec'), module.__dict__)
    return module


def load_profile(engine, core, path, digest):
    doc = core.decode_seal(engine.read_bound(core, path, digest, core.SEAL_LIMIT))
    scopes = doc.get('scopes')
    core.need(set(doc) == {'schema', 'scopes'} and doc['schema'] == PROFILE_SCHEMA and isinstance(scopes, dict) and scopes,
              'invalid independent dual SCPP matrix profile')
    base = list(core.MATRIX_BRANCHES)
    for scope, entry in scopes.items():
        core.need(scope in PINS and isinstance(entry, dict)
                  and set(entry) == {'config_sha256', 'checkpoint_sha256', 'support_seal_sha256', 'branches'},
                  f'{scope}: unknown or incomplete profile entry')
        config, checkpoint = PINS[scope][:2]
        branches = entry['branches']
        core.need(entry['config_sha256'] == config and entry['checkpoint_sha256'] == checkpoint
                  and core.is_sha(entry['support_seal_sha256']) and engine.checked_branches(core, branches)
                  and len(base) + 2 <= len(branches) <= 128 and branches[:len(base)] == base
                  and {s.split('__', 1)[0] for s in branches[len(base):]} == {'e3', 'e5'}
                  and all(s.startswith(('e3__', 'e5__')) and len(s) > 4 for s in branches[len(base):]),
                  f'{scope}: wrong frozen config, checkpoint, support SHA or E2/E4/E3/E5 branch profile')
    return scopes


def parse_query(engine, core, directory, seal_sha, dataset, profiles):
    filename = 'prediction_seal.json'
    doc = core.decode_seal(engine.read_bound(core, directory / filename, seal_sha, core.SEAL_LIMIT))
    scope = doc.get('scope')
    core.need(isinstance(scope, str) and scope in profiles, 'dual SCPP scope missing from independent profile')
    cfg, ckpt, registration_sha, state = PINS[scope]
    profile = profiles[scope]
    reg, branches = int(scope[-1]), profile['branches']
    expected = dict(schema=core.MATRIX_SEAL, status='sealed', model_family='dualteacher', dataset=dataset.name,
                    dataset_key='scpp', checkpoint_sha256=ckpt, config_sha256=cfg, registration_sha256=registration_sha,
                    model_state_sha256=state, support_seal_sha256=profile['support_seal_sha256'],
                    source_ledger_sha256=DUAL_LEDGER_SHA256, manifest_sha256=core.SCPP_REPORT,
                    geometry_inventory_sha256=core.SCPP_GEOMETRY, extractor_sha256=EXTRACTOR_SHA256,
                    script_sha256=MATRIX_WORKER_SHA256, core_script_sha256=core.SC200_WORKER,
                    class_order_sha256=core.sha(core.json_bytes(dataset.class_names)), axes_sha256=dataset.axes_sha256,
                    branches=branches, layout='uint8 C-order B x N', point_order='original raw NPY rows',
                    inverse_rule='official inverse on labels only')
    ints = dict(shot=5, seed=core.SEED, registration=reg, num_classes=dataset.classes,
                total_points=dataset.points, prediction_bytes=len(branches) * dataset.points,
                geometry_paths_verified=dataset.scene_count * 3)
    core.need(all(doc.get(k) == v for k, v in expected.items())
              and all(type(doc.get(k)) is int and doc[k] == v for k, v in ints.items())
              and all(doc.get(k) is False for k in ('features_or_scores_written', 'query_labels_read', 'evaluation_performed')),
              f'{scope}: dual SCPP seal checkpoint, config, support, ordered branches or scope differs')
    extras = doc.get('extra_branch_parameters')
    assets, runtime = doc.get('input_candidate_sha256'), doc.get('runtime')
    core.need(isinstance(extras, dict) and set(extras) == set(branches[len(core.MATRIX_BRANCHES):])
              and isinstance(assets, dict) and all(core.is_sha(d) for d in assets.values())
              and [v for k, v in assets.items() if PurePosixPath(k).name == 'query_multihead_dual_scpp.py'] == [DUAL_WORKER_SHA256]
              and isinstance(runtime, dict) and runtime.get('readout_device') == 'CPU FP64'
              and runtime.get('network_isolated') is True, f'{scope}: wrapper, extension or runtime binding differs')
    core.check_taxonomy(doc, dataset)
    rows = []
    axes = core.checked_axes(dataset, doc.get('rows'))
    for (scene, points), row in zip(axes, doc['rows']):
        core.need(core.is_sha(row.get('sha256')) and core.is_sha(row.get('inverse_sha256_le_int64'))
                  and type(row.get('representatives')) is int and 0 < row['representatives'] <= points,
                  f'{scene}: invalid dual SCPP prediction or inverse receipt')
        rows.append(core.Prediction(scene, points, scene + '.bin', row['sha256'], points * len(branches)))
    run = core.Run(directory, filename, seal_sha, core.MATRIX_SEAL, scope, dataset, 'dualteacher', reg,
                   ckpt, state, tuple(branches), tuple(rows))
    return engine.Case(run, dict(config_sha256=cfg, registration_sha256=registration_sha,
                                 support_seal_sha256=profile['support_seal_sha256'], worker_sha256=MATRIX_WORKER_SHA256,
                                 wrapper_sha256=DUAL_WORKER_SHA256), {})


def stage_query(core, case, dest):
    core.snapshot_predictions(case.run, dest)


def evaluate(engine, core, inputs, out, scratch=None, *, profile, datasets=None):
    engine.isolated()
    datasets = core.DATASETS if datasets is None else datasets
    items = list(inputs)
    dirs, out, scratch, profile = engine.checked_locations(core, [p for p, _ in items], out, scratch, datasets, profile)
    core.need(profile is not None, 'provide --matrix-profile FILE SHA256')
    digests = [d for _, d in items]
    core.need(len(set(digests)) == len(digests) and all(core.is_sha(d) for d in digests), 'provide distinct seal SHA-256')
    profiles = load_profile(engine, core, *profile)
    cases = [parse_query(engine, core, p, d, datasets['scpp'], profiles) for p, d in zip(dirs, digests)]
    return engine.run_adapted(core, cases, stage_query, out, scratch, EVALUATION,
                              {ENTRY.name: core.sha(ENTRY.read_bytes()), 'evaluate_phase1_matrix.py': ENGINE_SHA256,
                               'evaluate_multihead_matrix.py': engine.CORE_SHA256}, profile[1])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--pred', nargs=2, action='append', metavar=('DIR', 'SEAL_SHA256'), required=True)
    parser.add_argument('--matrix-profile', nargs=2, metavar=('FILE', 'SHA256'), required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--scratch-dir', type=Path)
    args = parser.parse_args(argv)
    try:
        engine = load_engine()
        digest = evaluate(engine, engine.load_core(), args.pred, args.out, args.scratch_dir, profile=args.matrix_profile)
    except (ValueError, OSError, RuntimeError, TypeError, EOFError, OverflowError, zipfile.BadZipFile, zlib.error) as exc:
        print(f'Dual SCPP matrix evaluation failed: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(dict(output=str(args.out), evaluation_seal_sha256=digest)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
