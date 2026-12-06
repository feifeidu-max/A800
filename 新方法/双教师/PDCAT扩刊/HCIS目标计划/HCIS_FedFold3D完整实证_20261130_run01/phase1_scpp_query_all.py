#!/usr/bin/env python3
"""Exact ScanNet++ Phase1 query: one native forward shared by five raw SGCA heads."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import types

import numpy as np


ROOT = Path('/chencen005/users/duqifei')
FROZEN = ROOT / 'hcis_fedfold_full_20261130_run01.k27jyP'
CORE_SHA = '2c7355ff03ba570e30412638e2dc4ada8ed99df97e16f95928f5d95517654340'


def load_core():
    path = Path(__file__).resolve().with_name('phase1_scpp.py')
    if not path.is_file():
        path = FROZEN / 'phase1_scpp.py'
    if path.resolve(strict=True) != path:
        raise ValueError('immutable extractor path redirected')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CORE_SHA:
        raise ValueError('immutable ScanNet++ extractor hash mismatch')
    module = types.ModuleType('_hcis_scpp_phase1_shared_query_core')
    module.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    return module


def query_inventory(core):
    shared = core.query_inventory(1)
    for r in tuple(core.PINS)[1:]:
        current = core.query_inventory(r)
        core.need(list(current) == list(shared) and current == shared, 'different query geometry across registrations')
    return shared


def fit_heads(core, support):
    weights, provenance = {}, {}
    for r in core.PINS:
        bank, seal = core.read_phase1_support(support / core.key(r), r, None)
        weights[r], stats = core.fit_raw_sgca(bank)
        provenance[r] = dict(support_seal_sha256=seal, selected_key_sha256=core.PINS[r].keys,
                             selected_rows=len(bank['label']), raw_sgca=stats,
                             support_scope='registration-specific HOP3D whitelist; no dual pairing claimed')
    return weights, provenance


def shared_labels(core, features, inverse, heads, block=8192):
    compact = {r: np.empty(len(features), dtype=np.uint8) for r in heads}
    for i in range(0, len(features), block):
        sl = slice(i, i + block)
        x = features[sl].astype(np.float64)
        for r, w in heads.items():
            scores = x @ w
            core.need(np.isfinite(scores).all(), 'nonfinite raw SGCA score')
            compact[r][sl] = scores.argmax(axis=1)
    return {r: p[inverse] for r, p in compact.items()}


def predict_scene(core, ex, scene, meta, heads):
    arrays = core.geometry('val', scene, meta=meta)
    features, inverse, evidence = ex.scene(arrays, core.stable_seed('val', scene))
    return shared_labels(core, features, inverse, heads), evidence


def run_query(core, out, ex, inventory, heads, source, classes, runtime, allowed, reads):
    records, folders = [], {}
    names = {r: [] for r in heads}
    for r in heads:
        folders[r] = out / core.key(r) / 'predictions'
        folders[r].mkdir(mode=0o700, parents=True)
    fragments = 0
    for i, (scene, meta) in enumerate(inventory.items(), 1):
        start = time.monotonic()
        labels, evidence = predict_scene(core, ex, scene, meta, heads)
        for r, values in labels.items():
            core.need(len(values) == evidence['raw_points'], 'prediction not on the original point axis')
            path = folders[r] / (scene + '.npy')
            with path.open('xb') as f:
                np.save(f, values, allow_pickle=False)
            names[r].append('predictions/' + path.name)
        fragments += evidence['fragments']
        records.append(dict(scene=scene, points=evidence['raw_points'], seconds=time.monotonic() - start, **evidence))
        if i % 5 == 0 or i == len(inventory):
            print(f'QUERY {i}/{len(inventory)} shared scenes', flush=True)
    core.need(len(records) == core.N_QUERY and set(reads) == allowed and all(n == 1 for n in reads.values()),
              'incomplete query or unauthorized geometry access')
    core.need(core.model_sha(ex.torch, ex.model) == core.MODEL_SHA, 'frozen backbone changed')
    seals = {}
    for r, w in heads.items():
        dst = folders[r].parent
        core.write_npz(dst, 'raw_sgca.npz', {'W': w})
        core.write_json(dst, 'runtime.json', runtime)
        tags = dict(**core.tags_for(r), **source[r], query_inventory_sha256=core.QUERY_SHA,
                    source_ledger_sha256=core.LEDGER_SHA, exact_extractor_sha256=CORE_SHA)
        extra = dict(model_state_sha256=core.MODEL_SHA, source_head_used=False, query_gt_loaded=False,
                     train_segment_loaded=False, class_order='base_first', class_names=classes,
                     raw_class_ids=core.RAW_CLASS_IDS, label_dtype='uint8', full_query_inventory=True,
                     reconstruction='native 1 cm inverse only', shared_head_count=len(heads),
                     raw_sgca=source[r]['raw_sgca'], scenes=records)
        seals[core.key(r)] = core.complete(dst, 'query', r, tags, ('runtime.json', 'raw_sgca.npz', *names[r]), extra)
    return dict(status='complete', model_state_sha256=core.MODEL_SHA, scene_passes=len(records),
                feature_fragments=fragments, head_count=len(heads), seals=seals)


def selftest(core):
    features = np.eye(4, core.D, dtype=np.float32)
    inverse = np.array([3, 3, 1, 0, 1, 2], dtype=np.int64)
    heads = {r: np.roll(np.eye(core.D, core.CLASSES), r, axis=1) for r in core.PINS}
    calls = []
    fake_core = types.SimpleNamespace(need=core.need, stable_seed=core.stable_seed,
                                     geometry=lambda *a, **kw: None)

    def scene(arrays, seed):
        calls.append(seed)
        return features, inverse, {'raw_points': len(inverse), 'fragments': 2}

    pred, evidence = predict_scene(fake_core, types.SimpleNamespace(scene=scene), 'abcdef0123', None, heads)
    core.need(calls == [core.stable_seed('val', 'abcdef0123')] and evidence['fragments'] == 2 and
              all(np.array_equal(pred[r], core.readout_labels(features, inverse, w)) for r, w in heads.items()),
              'shared query violates one extraction or raw point order')
    print('ScanNet++ five-head shared query selftest: passed')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase', required=True, choices=('query', 'verify', 'selftest'))
    ap.add_argument('--regis', choices=('all',), default='all')
    ap.add_argument('--support', type=Path, help='Phase1 support result containing scpp_k5_r1 through r5')
    ap.add_argument('--out', type=Path, help='fresh launch_pool result')
    a = ap.parse_args()
    core = load_core()
    core.need(sys.flags.isolated and sys.flags.dont_write_bytecode, 'requires python -I -B')
    if a.phase == 'selftest':
        core.need(a.out is None and a.support is None, 'selftest uses no real inputs or output')
        selftest(core)
        return
    cfg, test, classes = core.recipe()
    inv = query_inventory(core)
    if a.support is not None:
        heads, source = fit_heads(core, a.support)
    if a.phase == 'verify':
        core.need(a.out is None and core.file_sha(core.CHECKPOINT) == core.CHECKPOINT_SHA, 'verify must be CPU and read-only')
        print(json.dumps(dict(status='verified', scene_count=len(inv), model_state_sha256=core.MODEL_SHA,
                              query_data_opened=False, support_heads_checked=(len(heads) if a.support else 0))))
        return
    core.need(a.support is not None, 'query requires a completed five-bank Phase1 result')
    # The launcher receipt belongs to this entry, not the immutable imported implementation.
    core.__file__ = str(Path(__file__).resolve(strict=True))
    allowed, opens = core.install_geometry_audit('val', inv)
    torch, runtime = core.guarded_runtime(a.out)
    runtime.update(exact_extractor_sha256=CORE_SHA, shared_head_count=len(heads))
    ex = core.Extractor(torch, core.load_backbone(torch, cfg), test)
    a.out.mkdir(mode=0o700)
    result = run_query(core, a.out, ex, inv, heads, source, classes, runtime, allowed, opens)
    core.write_json(a.out, 'summary.json', result)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
