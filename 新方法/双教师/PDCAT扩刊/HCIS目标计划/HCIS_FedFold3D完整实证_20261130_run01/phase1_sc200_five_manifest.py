#!/usr/bin/env python3
"""SC200 shared query using a SHA-bound, authorized intersection manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import types

import numpy as np


FROZEN = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
UNION_SHA = '21583db58f43969c225b1a4b25f7c8570f846a8f65db7b518319be016eb8f74d'
SCHEMA = 'hcis_sc200_strict_intersection_v1'
ENCODING = 'sha256_ascii_compact_json_triple_v1'


def load_union():
    path = Path(__file__).resolve().with_name('phase1_sc200_five.py')
    if not path.is_file():
        path = FROZEN / 'phase1_sc200_five.py'
    if path.resolve(strict=True) != path:
        raise ValueError('immutable union worker path redirected')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != UNION_SHA:
        raise ValueError('immutable union worker hash changed')
    mod = types.ModuleType('_hcis_sc200_phase1_union')
    mod.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), mod.__dict__)
    return mod


def unique_object(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError('duplicate intersection manifest field')
    return out


def selected_indices(base, bank, digests, digest, classes):
    triples = base.keys(bank)
    index = {base.canonical_sha(k): i for i, k in enumerate(triples)}
    base.need(len(index) == len(triples), 'ambiguous HOP/Phase1 key or digest collision')
    base.need(isinstance(digests, list) and len(digests) > 0 and
              all(isinstance(k, str) and base.HEX.fullmatch(k) for k in digests) and
              len(set(digests)) == len(digests), 'malformed or repeated intersection key digest')
    base.need(all(k in index for k in digests), 'intersection contains key outside the exact HOP whitelist')
    selected = sorted((index[k] for k in digests), key=triples.__getitem__)
    ix = np.array(selected, dtype=np.int64)
    base.need(base.canonical_sha([triples[i] for i in selected]) == digest,
              'matched raw-triple checksum does not agree with membership')
    base.need(np.array_equal(np.unique(bank['label'][ix]), np.arange(classes)),
              'strict intersection misses target classes; refusing to pad or refit on a superset')
    return ix


def load_manifest(base, path, digest, regs):
    base.need(path is not None and isinstance(digest, str) and base.HEX.fullmatch(digest),
              'intersection manifest and its producer-authorized SHA-256 are both required')
    data = json.loads(base.bound(base.under_root(path), digest), object_pairs_hook=unique_object)
    base.need((data['schema'], data['dataset'], data['shot'], data['seed'], data['key_hash_encoding']) ==
              (SCHEMA, 'sc200', 5, base.SEED, ENCODING), 'wrong strict-intersection manifest envelope')
    items = data['registrations']
    base.need(isinstance(items, dict) and {base.key(r) for r in regs} <= set(items) <=
              {base.key(r) for r in base.HOPS}, 'bad manifest registration inventory')
    return items


def pairing(base, core, r, bank, row):
    pin = base.HOPS[r]
    dv, dn = (core.DUAL_SEAL, pin.rows) if r == 1 else base.DUALS[r]
    digests = row['matched_key_hashes']
    n = row['matched_rows']
    base.need((row['registration_sha256'], row['hop_selected_key_sha256'], row['hop_support_seal_sha256'],
               row['dual_support_seal_sha256'], row['hop_rows'], row['dual_rows']) ==
              (pin.registration, pin.keys, pin.seal, dv, pin.rows, dn) and
              isinstance(digests, list) and type(n) is int and 0 < n == len(digests) <= min(pin.rows, dn),
              'manifest is not bound to the audited support banks')
    evidence = dict(hop_phase1_rows=pin.rows, dual_rows=dn, matched_rows=n,
                    hop_phase1_only=pin.rows - n, dual_only=dn - n, matched_classes=base.CLASSES,
                    matched_key_sha256=row['matched_key_sha256'], identical_selected_key_sets=pin.rows == dn == n)
    ix = selected_indices(base, bank, digests, row['matched_key_sha256'], base.CLASSES)
    if r == 1:
        base.need(n == pin.rows and row['matched_key_sha256'] == pin.keys, 'r1 must match the verified full pair')
    return ix, evidence


def selftest(base):
    y = np.array([1, 0, 0, 2], dtype=np.int64)
    b = dict(scene=np.repeat('scene0001_00', 4), room=np.repeat('scene0001', 4),
             point_id=np.array([7, 1, 2, 3]), label=y)
    rows = base.keys(b)
    chosen = [rows[i] for i in (0, 1, 3)]
    digests = [base.canonical_sha(k) for k in chosen]
    fingerprint = base.canonical_sha(sorted(chosen))
    base.need(selected_indices(base, b, digests[::-1], fingerprint, 3).tolist() == [1, 3, 0],
              'canonical matched order is not independent of manifest order')
    for sample, digest, reason in ((digests + digests[:1], fingerprint, 'repeated'),
                                   (digests[:2] + ['0' * 64], fingerprint, 'outside'),
                                   (digests, '0' * 64, 'checksum'),
                                   (digests[:2], base.canonical_sha(sorted(chosen[:2])), 'misses target classes')):
        try:
            selected_indices(base, b, sample, digest, 3)
        except ValueError as exc:
            base.need(reason in str(exc), 'unexpected manifest rejection')
        else:
            raise AssertionError('bad intersection manifest was accepted')
    print('SC200 intersection manifest selftest: passed')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase', required=True, choices=('query', 'verify', 'selftest'))
    ap.add_argument('--regis', default='all', help='all or a comma-separated subset of 1,2,3,4,5')
    ap.add_argument('--support', type=Path, help='completed SC200 Phase1 union support result; old r1 is reusable')
    ap.add_argument('--intersection-manifest', type=Path, help='authorized work-disk intersection manifest')
    ap.add_argument('--intersection-manifest-sha256', help='expected digest supplied by the audited producer')
    ap.add_argument('--out', type=Path, help='fresh result set by launch_pool.py')
    a = ap.parse_args()
    base = load_union()
    base.need(sys.flags.isolated and sys.flags.dont_write_bytecode, 'requires python -I -B')
    if a.phase == 'selftest':
        base.need(a.out is None and a.support is None and a.intersection_manifest is None and
                  a.intersection_manifest_sha256 is None, 'selftest uses no assets or output')
        selftest(base)
        return
    core = base.load_core()
    base.need(a.regis == 'all' or re.fullmatch('[1-5](,[1-5])*', a.regis), 'invalid registration subset')
    regs = tuple(base.HOPS) if a.regis == 'all' else tuple(sorted(map(int, a.regis.split(','))))
    base.need(len(regs) == len(set(regs)), 'duplicate registration')
    base.need(a.phase != 'verify' or a.out is None, 'verify is read-only')
    m = load_manifest(base, a.intersection_manifest, a.intersection_manifest_sha256, regs)
    weights, lineage = {}, {}
    evidence = {}
    for r in regs:
        if a.phase == 'query' or a.support is not None:
            bank, phase_seal = base.phase1_support(core, a.support, r)
        else:
            bank, _, reference = base.reference(core, r)
            phase_seal = None
        ix, match = pairing(base, core, r, bank, m[base.key(r)])
        evidence[base.key(r)] = match
        if phase_seal is not None:
            weights[r], stats = core.fit_raw_sgca({k: bank[k][ix] for k in ('feat', 'label', 'room')})
            lineage[r] = dict(strict_pairing=match, raw_sgca=stats, phase1_support_seal_sha256=phase_seal,
                              hop3d_support_seal_sha256=base.HOPS[r].seal,
                              dual_support_seal_sha256=m[base.key(r)]['dual_support_seal_sha256'],
                              intersection_manifest_sha256=a.intersection_manifest_sha256)
    if a.phase == 'verify':
        print(json.dumps(dict(status='verified', pairs=evidence, heads_checked=len(weights),
                              query_data_opened=False), sort_keys=True), flush=True)
        return
    cfg, recipe = core.checked_recipe()
    inventory = base.query_inventory(core, regs)
    # Bind the launcher receipt to this entry while keeping the verified implementation immutable.
    base.__file__ = str(Path(__file__).resolve(strict=True))
    worker = base.validate_launch(core, a.out)
    base.geometry_only(core, 'val', inventory)
    torch, runtime = core.gpu_guard()
    backbone = core.load_backbone(torch, cfg)
    base.need(core.backbone_sha(torch, backbone) == core.BACKBONE_SHA, 'wrong Phase1 backbone')
    runtime.update(worker_sha256=worker, exact_extractor_sha256=base.CORE_SHA, union_worker_sha256=UNION_SHA,
                   intersection_manifest_sha256=a.intersection_manifest_sha256, source_head_used=False,
                   query_gt_loaded=False, train_segment_loaded=False)
    ex = core.Extractor(torch, backbone, recipe)
    a.out.mkdir(mode=0o700)
    result = base.infer_query(core, a.out, ex, inventory, weights, lineage, runtime)
    core.save_json(a.out, 'summary.json', result)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
