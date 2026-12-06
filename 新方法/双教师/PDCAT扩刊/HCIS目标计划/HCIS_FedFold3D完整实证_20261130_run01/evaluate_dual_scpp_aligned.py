#!/usr/bin/env python3
"""CPU scorer for aligned dual-teacher ScanNet++ query seals (five-scope matrix by default)."""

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
OLD_SCORER = 'evaluate_multihead_dual_scpp.py'
OLD_SCORER_SHA256 = '01555982bcb7f9b0d02f59af3801f85fd658642a098f4639e8905e8083f4be47'
QUERY_WORKER_SHA256 = 'd14f74a09c09225a8bc5fcaae2b13fb7f07579bf5c0194fc5e81b7bcea816f06'
PROFILE_SCHEMA = 'hcis_fedfold_dual_scpp_aligned_eval_profile_v1'
EVALUATION_SCHEMA = 'hcis_fedfold_dual_scpp_aligned_evaluation_v1'
SCOPES = tuple(f'dualteacher_scpp_k5_r{r}' for r in range(1, 6))
E3 = tuple(f'e3__batch_{b:02d}' for b in range(1, 11)) + tuple(
    f'e3__{phase}_{pct}' for pct in (10, 20, 40) for phase in ('withdraw', 'rejoin'))
SITE_E5 = tuple(f'e5__site__{case}__{method}' for case in (
    'clean', *(f'{mode}__p{pct}' for mode in ('semantic_near', 'uniform_label') for pct in (10, 20, 30, 40)))
    for method in ('raw_sgca', 'median_psd', 'trimmed_psd', 'loso_ce_mad'))
SPECTRAL = tuple('e4__spectral__eps' + eps for eps in ('inf', '0p5', '1', '2', '5', '10'))
LOSO = tuple('e2__loso__' + t for t in ('one_room', 'iid', 'dirichlet_b01', 'dirichlet_b05'))
REQUIRED_EXTRAS = E3 + SITE_E5 + SPECTRAL
SPECTRAL_RULE = 'pure FP64 raw feature @ W argmax; no intercept or fusion'


def isolated():
    if not (sys.flags.isolated and sys.dont_write_bytecode):
        raise ValueError('Invoke with Python -I -B.')


def load_scorers():
    isolated()
    path = ENTRY.with_name(OLD_SCORER)
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f'Redirected locked scorer: {path}')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != OLD_SCORER_SHA256:
        raise ValueError(f'Locked scorer SHA-256 mismatch: {path}')
    spec = importlib.util.spec_from_file_location('_hcis_locked_dual_scpp_scorer', path)
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    exec(compile(payload, str(path), 'exec'), old.__dict__)
    engine = old.load_engine()
    return old, engine, engine.load_core()


def order_sha(core, branches):
    return core.sha(json.dumps(list(branches), ensure_ascii=True, separators=(',', ':')).encode('ascii'))


def load_profile(old, engine, core, path, digest, expected_scopes):
    doc = core.decode_seal(engine.read_bound(core, path, digest, core.SEAL_LIMIT))
    scopes, branches = doc.get('scopes'), doc.get('branches')
    core.need(set(doc) == {'schema', 'branches', 'branch_order_sha256', 'scopes'}
              and doc['schema'] == PROFILE_SCHEMA and isinstance(scopes, dict) and set(scopes) == set(expected_scopes),
              f'profile must contain exactly these scopes: {", ".join(expected_scopes)}')
    core.need(engine.checked_branches(core, branches), 'invalid or duplicate branch names in profile')
    base, branches = tuple(core.MATRIX_BRANCHES), tuple(branches)
    extras = branches[len(base):]
    # The formal fitter exports E3, site E5, spectral E4, then the non-deduplicated LOSO heads.
    expected_extras = REQUIRED_EXTRAS + tuple(b for b in LOSO if b in extras)
    core.need(branches[:len(base)] == base and extras == expected_extras and len(branches) <= 128,
              'invalid aligned branch prefix, name, count or canonical order')
    branch_sha = order_sha(core, branches)
    core.need(doc['branch_order_sha256'] == branch_sha, 'profile branch_order_sha256 differs from ordered branches')
    pin_fields = ('support_seal_sha256', 'parent_fit_seal_sha256', 'aligned_readouts_sha256')
    for scope, value in scopes.items():
        cfg, checkpoint = old.PINS[scope][:2]
        core.need(isinstance(value, dict) and set(value) == {'config_sha256', 'checkpoint_sha256', *pin_fields}
                  and value['config_sha256'] == cfg and value['checkpoint_sha256'] == checkpoint
                  and all(core.is_sha(value[k]) for k in pin_fields), f'{scope}: incorrect config, checkpoint or parent SHA')
    core.need(all(len({v[key] for v in scopes.values()}) == len(expected_scopes) for key in pin_fields),
              'each registration must pin its own support, fit and aligned readouts')
    profiles = {scope: dict(pin, branches=list(branches)) for scope, pin in scopes.items()}
    return profiles, branch_sha, order_sha(core, extras)


def parse_query(old, engine, core, path, digest, dataset, profiles, branch_sha, extra_sha):
    # Reuse the locked parser's original identity checks; its old profile policy is not invoked.
    case = old.parse_query(engine, core, path, digest, dataset, profiles)
    doc = core.decode_seal(engine.read_bound(core, path / case.run.seal_filename, digest, core.SEAL_LIMIT))
    scope = case.run.scope
    profile = profiles[scope]
    core.need(doc.get('branch_order_sha256') == branch_sha == order_sha(core, doc['branches'])
              and doc.get('extra_branch_order_sha256') == extra_sha
              == order_sha(core, doc['branches'][len(core.MATRIX_BRANCHES):]), f'{scope}: seal branch order digest mismatch')
    core.need(doc.get('parent_fit_seal_sha256') == profile['parent_fit_seal_sha256']
              and doc.get('spectral_rule') == SPECTRAL_RULE, f'{scope}: parent fit or spectral inference rule differs')
    for name in SPECTRAL:
        params = doc['extra_branch_parameters'][name]
        core.need(isinstance(params, dict) and set(params) == {'temperature', 'alpha'}
                  and all(type(params[k]) in (int, float) and params[k] == 1.0 for k in ('temperature', 'alpha')),
                  f'{scope}: invalid spectral parameter receipt: {name}')
    assets = doc['input_candidate_sha256']
    pins = {'query_multihead_dual_scpp_aligned.py': QUERY_WORKER_SHA256, 'seal.json': profile['support_seal_sha256'],
            'aligned_readouts.npz': profile['aligned_readouts_sha256']}
    for name, want in pins.items():
        found = [value for asset, value in assets.items() if PurePosixPath(asset).name == name]
        core.need(found == [want], f'{scope}: missing, duplicated or incorrect aligned asset: {name}')
    provenance = dict(case.provenance, aligned_worker_sha256=QUERY_WORKER_SHA256, branch_order_sha256=branch_sha,
                      extra_branch_order_sha256=extra_sha, parent_fit_seal_sha256=profile['parent_fit_seal_sha256'],
                      aligned_readouts_sha256=profile['aligned_readouts_sha256'])
    return engine.Case(case.run, provenance, case.files)


def evaluate(old, engine, core, inputs, out, scratch=None, *, profile, single_scope=None, datasets=None):
    isolated()
    datasets = core.DATASETS if datasets is None else datasets
    items = list(inputs)
    if single_scope is None:
        expected_scopes = SCOPES
        core.need(len(items) == len(SCOPES), 'provide exactly five prediction directories, one per registration')
    else:
        core.need(single_scope in SCOPES and len(items) == 1, 'single-scope mode requires one valid scope and one --pred')
        expected_scopes = (single_scope,)
    digests = [d for _, d in items]
    core.need(all(core.is_sha(d) for d in digests) and len(set(digests)) == len(expected_scopes),
              'distinct external prediction seal SHA-256 values are required')
    dirs, out, scratch, profile = engine.checked_locations(core, [p for p, _ in items], out, scratch, datasets, profile)
    core.need(profile is not None, 'provide --matrix-profile FILE SHA256')
    profiles, branch_sha, extra_sha = load_profile(old, engine, core, *profile, expected_scopes)
    cases = [parse_query(old, engine, core, p, d, datasets['scpp'], profiles, branch_sha, extra_sha)
             for p, d in zip(dirs, digests)]
    by_scope = {c.run.scope: c for c in cases}
    core.need(set(by_scope) == set(expected_scopes), 'the five seals must have distinct scopes r1 through r5')
    # Snapshot the complete scoped input(s) before the existing scorer can read labels.
    return engine.run_adapted(core, [by_scope[s] for s in expected_scopes], old.stage_query, out, scratch, EVALUATION_SCHEMA,
                              {ENTRY.name: core.sha(ENTRY.read_bytes()), OLD_SCORER: OLD_SCORER_SHA256,
                               'evaluate_phase1_matrix.py': old.ENGINE_SHA256,
                               'evaluate_multihead_matrix.py': engine.CORE_SHA256}, profile[1])


def main(argv=None):
    isolated()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--pred', nargs=2, action='append', metavar=('DIR', 'SEAL_SHA256'), required=True,
                        help='repeat five times in matrix mode; once with --single-scope')
    parser.add_argument('--single-scope', choices=SCOPES, help='explicitly score one registration with its own profile')
    parser.add_argument('--matrix-profile', nargs=2, metavar=('FILE', 'SHA256'), required=True,
                        help='independently pin ordered branches and source/fit identities')
    parser.add_argument('--out', required=True, type=Path, help='new evaluation directory')
    parser.add_argument('--scratch-dir', type=Path, help='private snapshot parent; defaults to the output parent')
    args = parser.parse_args(argv)
    try:
        old, engine, core = load_scorers()
        digest = evaluate(old, engine, core, args.pred, args.out, args.scratch_dir,
                          profile=args.matrix_profile, single_scope=args.single_scope)
    except (OSError, ValueError, RuntimeError, TypeError, EOFError, OverflowError, zipfile.BadZipFile, zlib.error) as exc:
        print(f'Aligned dual SCPP evaluation failed: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(dict(output=str(args.out), evaluation_seal_sha256=digest)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
