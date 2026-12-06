#!/usr/bin/env python3
"""N9 finite saved-residual description; no geometry, fitting, gates or predictions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def describe(values):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not x.size:
        return dict(count=0, minimum=None, mean=None, quantiles_m={})
    levels = (0, .01, .05, .1, .25, .5, .75, .9, .95, .99, 1)
    return dict(count=int(x.size), minimum=float(x.min()), mean=float(x.mean()),
                quantiles_m={str(q): float(v) for q, v in zip(levels, np.quantile(x, levels))})


def summarize(args):
    root, candidate = Path(args.probe_dir), Path(args.candidate_dir)
    load = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
    seal, cseal = load(root/'prediction_seal.json'), load(candidate/'candidate_seal.json')
    hashes = {str(p): sha(p) for p in (root/'prediction_seal.json', candidate/'candidate_seal.json',
                                      root/'pair_receipts.npz', candidate/'candidates.npz', Path(args.bank))}
    require(hashes[str(candidate/'candidate_seal.json')]==seal['candidate_seal_sha256'], 'candidate seal changed')
    require(hashes[str(candidate/'candidates.npz')]==cseal['files']['candidates.npz'], 'candidate changed')
    require(hashes[str(root/'pair_receipts.npz')]==seal['files']['pair_receipts.npz'], 'pair receipt changed')
    require(hashes[str(Path(args.bank))]==seal['bank_sha256'], 'authorized bank changed')
    with np.load(root/'pair_receipts.npz', allow_pickle=False) as data:
        r, eligible, passed, ids = (data[k] for k in ('validation_max_residual','eligible','main_pass','candidate_row'))
    with np.load(candidate/'candidates.npz', allow_pickle=False) as data:
        require(np.array_equal(ids, data['candidate_row']), 'pair/candidate identity mismatch')
        scene, point_id = data['scene'], data['point_id']
        require(np.array_equal(data['query_row'], np.arange(7135)), 'query order mismatch')
    with np.load(args.bank, allow_pickle=False) as bank:
        require(np.array_equal(scene, bank['scene']) and np.array_equal(point_id, bank['point_id']), 'bank identity mismatch')
        labels = bank['label']  # Authorized support labels, post-hoc only; not a new query set.
    require(r.shape==eligible.shape==passed.shape==ids.shape==(7135,8), 'pair axes mismatch')
    require(eligible.dtype==passed.dtype==bool and ids.dtype==np.int64 and np.all((ids>=0)&(ids<7135)), 'pair dtype/range')
    require(labels.shape==(7135,) and np.all((labels>=0)&(labels<57)), 'authorized label range')
    require(np.all(np.isfinite(r)|np.isnan(r)) and np.all(r[np.isfinite(r)]>=0), 'invalid residuals')
    require(np.array_equal(np.isfinite(r),eligible) and not passed.any(), 'unexpected finite/eligible/pass state')
    rooms = np.asarray([str(s)[:9] for s in scene])
    require(np.all(rooms[ids]!=rooms[:,None]), 'same physical room candidate')
    same = labels[ids]==labels[:,None]
    def query_min(mask):
        values = np.where(mask,r,np.inf).min(axis=1)
        values[~np.isfinite(values)] = np.nan
        return values
    qmin, smin, dmin = query_min(eligible), query_min(eligible&same), query_min(eligible&~same)
    both = np.isfinite(smin)&np.isfinite(dmin)
    groups = {}
    for name, mask in (('same_class',same),('different_class',~same)):
        groups[name] = dict(candidate_pairs=int(mask.sum()), eligible_pairs=int((eligible&mask).sum()),
            ineligible_pairs=int((~eligible&mask).sum()), finite_max_residual_m=describe(r[eligible&mask]),
            query_min_residual_m=describe(query_min(eligible&mask)))
    return dict(scope='One finite saved-artifact description; not an independent audit or primary metric recomputation',
        input_sha256=hashes, script_sha256=sha(__file__), total_pairs=int(r.size), eligible_pairs=int(eligible.sum()),
        passed_pairs=int(passed.sum()), residual_definition='Maximum of the three saved verification residuals, meters',
        finite_max_residual_m=describe(r[np.isfinite(r)]), class_groups=groups,
        query_min_residual_m=describe(qmin), queries_without_finite_pair=int(np.isnan(qmin).sum()),
        paired_query_description=dict(queries_with_both_groups=int(both.sum()),
            same_min_lower=int((smin[both]<dmin[both]).sum()), equal_min=int((smin[both]==dmin[both]).sum()),
            different_min_lower=int((smin[both]>dmin[both]).sum()),
            same_minus_different_min_m=describe(smin[both]-dmin[both])),
        limitations=['Pairs share query/support patches and are not independent samples.',
            'Same/different class is assigned only post-hoc using existing authorized support labels.',
            'Residuals combine descriptor matching, sampling, surroundings and cross-instance shape mismatch; no cause is isolated.',
            'No threshold selection, oracle prediction, geometry recomputation, fitting, new query or primary metric recomputation.',
            'descriptor_all remains the original control; its gain is not a rigid-transform contribution.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('probe-dir','candidate-dir','bank','output-json'):
        parser.add_argument('--'+key, required=True)
    args = parser.parse_args()
    require(not Path(args.output_json).exists(), 'fresh output JSON required')
    started = time.monotonic()
    timer = threading.Timer(30, lambda: os._exit(124)); timer.daemon=True; timer.start()
    try:
        result = summarize(args)
        result['elapsed_seconds'] = time.monotonic()-started
        require(result['elapsed_seconds']<30, 'CPU30 budget exceeded')
        with Path(args.output_json).open('x',encoding='utf-8') as stream:
            json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
        print(json.dumps(result,ensure_ascii=False,allow_nan=False))
    finally:
        timer.cancel()


if __name__=='__main__':
    main()
