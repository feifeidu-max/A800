#!/usr/bin/env python3
"""N9 saved-output audit only: no producer import, model, geometry, or raw GT."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
sys.dont_write_bytecode = True
import numpy as np

BANK = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
MANIFEST = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
SOURCE = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
CANDIDATE = '5c89e4206e321a269958e3b191d172ba33dee191edcf07d4c891615ef161382d'
CANDIDATE_SEAL = 'b2a058d59137481067846e15b13f42c5ef905e5aa023e8a6f5acdaaeb2e3c989'
PRODUCER = 'f6e46802e6733e41a05d199eef68079158a2abbee407f52b18a4d2133d6bbb1c'
RIGID = '5fedc44b75ba4941f410f61810f6049f426f87e859c8d6a18148897dcd3d0ea3'
BRANCHES = ('source', 'descriptor_all', 'descriptor_qualified', 'rigid_main')
FILES = {'predictions.npz', 'pair_receipts.npz', 'pair_summary.json'}


def need(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1048576), b''):
            h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def npz(path, keys):
    with np.load(path, allow_pickle=False) as archive:
        need(len(archive.files) == len(keys) and set(archive.files) == set(keys), 'NPZ schema: ' + str(path))
        return {key: archive[key] for key in keys}


def same(a, b, name):
    need(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), 'byte identity: ' + name)


def compare(saved, expected, path='metrics'):
    if isinstance(expected, dict):
        need(isinstance(saved, dict) and set(saved) == set(expected), path + ' fields')
        for key, value in expected.items():
            compare(saved[key], value, path + '.' + key)
    elif isinstance(expected, list):
        need(isinstance(saved, list) and len(saved) == len(expected), path + ' length')
        for i, value in enumerate(expected):
            compare(saved[i], value, path + '[' + str(i) + ']')
    elif isinstance(expected, bool):
        need(type(saved) is bool and saved is expected, path + ' boolean')
    elif isinstance(expected, float):
        need(type(saved) in (int, float) and np.isfinite(saved) and abs(saved - expected) <= 1e-10, path + ' numeric')
    else:
        need(type(saved) is type(expected) and saved == expected, path + ' exact')


def receipts(pair, summary, ids):
    same(pair['candidate_row'], ids, 'candidate row copy')
    eligible, passed, maximum = (pair[k] for k in ('eligible', 'main_pass', 'validation_max_residual'))
    need(eligible.dtype == passed.dtype == np.dtype(bool) and eligible.shape == passed.shape == maximum.shape == ids.shape
         and maximum.dtype == np.float64, 'pair flag/max schema')
    finite = np.isfinite(maximum)
    need(np.all(finite | np.isnan(maximum)) and np.all(maximum[finite] >= 0), 'invalid saved residual')
    need(np.all(~eligible | finite) and np.array_equal(passed, eligible & finite & (maximum <= .04)),
         'pass/eligibility/finite residual threshold contradiction')
    compare(summary['eligible_pairs'], int(eligible.sum()), 'eligible count')
    compare(summary['passed_pairs'], int(passed.sum()), 'passed count')
    compare(summary['residual_mean'], float(maximum[finite].mean()) if finite.any() else None, 'residual mean')
    reasons = summary['reason_counts']
    need(isinstance(reasons, dict) and all(type(v) is int and v >= 0 for v in reasons.values())
         and sum(reasons.values()) == ids.size and reasons.get('passed', 0) == int(passed.sum()), 'pair reason inventory')
    return eligible, passed


def recompute(labels, rooms, pred, passed):
    n = len(labels)
    need(labels.dtype.kind in 'iu' and labels.shape == rooms.shape == (n,) and rooms.dtype.kind == 'U'
         and np.array_equal(np.unique(labels), np.arange(57)) and pred.shape == (4, n), 'evaluation labels/rooms')
    group, inverse = np.unique(np.asarray([str(c) + '|' + str(r) for c, r in zip(labels, rooms)]), return_inverse=True)
    group_class = np.asarray([int(s.split('|', 1)[0]) for s in group])
    counts = np.bincount(inverse)
    results = {}
    for branch, name in enumerate(BRANCHES):
        hit = np.bincount(inverse, weights=(pred[branch] == labels).astype(float), minlength=len(group)) / counts
        acc = [float(hit[group_class == c].mean()) for c in range(57)]
        b, novel = float(np.mean(acc[:12]) * 100), float(np.mean(acc[12:]) * 100)
        results[name] = dict(B_A=b, N_A=novel, H_A=2*b*novel/(b+novel) if b+novel else 0., class_accuracy=acc)
    best = min((1, 2), key=lambda i: (-results[BRANCHES[i]]['H_A'], i))
    comparisons = {}
    for ref in (0, best):
        corrected = int(np.count_nonzero((pred[3] == labels) & (pred[ref] != labels)))
        damaged = int(np.count_nonzero((pred[3] != labels) & (pred[ref] == labels)))
        comparisons[BRANCHES[ref]] = dict(corrected=corrected, damaged=damaged, net_corrected=corrected-damaged)
    main, source, control = results['rigid_main'], results['source'], results[BRANCHES[best]]
    gates = dict(novel_gain=main['N_A']-source['N_A'] >= .5, harmonic_gain=main['H_A']-source['H_A'] >= .5,
        base_safe=main['B_A']-source['B_A'] >= -.3, versus_best_descriptor=main['H_A']-control['H_A'] >= .3,
        net_source=comparisons['source']['net_corrected'] > 0, net_control=comparisons[BRANCHES[best]]['net_corrected'] > 0,
        cross_room_pass=bool(passed.any()), differs_from_best=bool(np.any(pred[3] != pred[best])))
    return dict(results=results, best_control=BRANCHES[best], comparisons=comparisons, performance_gates=gates,
                performance_gates_passed=all(gates.values()), decision='continue_conditional' if all(gates.values()) else 'stop')


def bound_input(seal, digest, name):
    originals = [Path(p) for p, value in seal['input_sha256'].items() if value == digest]
    need(len(originals) == 1, 'candidate fixed input binding: ' + name)
    local = Path(__file__).resolve().parents[1] / '实验记录/20261106_selective_d1/bank_snapshot' / name
    remote = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/bank') / name
    for path in originals + [local, remote]:
        if path.is_file() and sha(path) == digest:
            return path
    raise ValueError('fixed local bank/manifest unavailable: ' + name)


def audit(out, summary_sha, seal_sha, candidate_dir):
    hashes = {}
    def bind(path, expected=None):
        value = sha(path)
        need(expected is None or value == expected, 'SHA mismatch: ' + str(path))
        hashes[str(Path(path).resolve())] = value
        return value
    for digest in (summary_sha, seal_sha):
        need(re.fullmatch('[0-9a-f]{64}', digest) is not None, 'explicit SHA256 required')
    bind(out/'summary.json', summary_sha); bind(out/'prediction_seal.json', seal_sha)
    summary, seal = read(out/'summary.json'), read(out/'prediction_seal.json')
    need(seal['status'] == 'sealed' and seal['predictions_before_query_label_evaluation'] is True
         and set(seal['files']) == FILES and seal['bank_sha256'] == BANK and seal['manifest_sha256'] == MANIFEST
         and seal['source_sha256'] == PRODUCER and seal['rigid_sha256'] == RIGID, 'prediction seal contract')
    for name, digest in seal['files'].items():
        need(not (out/name).is_symlink(), 'sealed file symlink')
        bind(out/name, digest)
    bind(candidate_dir/'candidate_seal.json', CANDIDATE_SEAL); bind(candidate_dir/'candidates.npz', CANDIDATE)
    cs = read(candidate_dir/'candidate_seal.json')
    need(cs['status'] == 'sealed' and cs['labels_read'] is False and cs['k'] == 8 and cs['files'] == {'candidates.npz': CANDIDATE}
         and set(cs['input_sha256'].values()) == {BANK, MANIFEST, SOURCE} and seal['candidate_seal_sha256'] == CANDIDATE_SEAL, 'candidate seal binding')
    bank, manifest = bound_input(cs, BANK, 'control_memory.npz'), bound_input(cs, MANIFEST, 'manifest.json')
    bind(bank, BANK); bind(manifest, MANIFEST); meta = read(manifest)
    with np.load(bank, allow_pickle=False) as archive:
        identity = {key: archive[key] for key in ('scene', 'point_id', 'coord')}  # Never bank label/raw GT.
    cand = npz(candidate_dir/'candidates.npz', ('query_row','candidate_row','sim','source_p0','source_feat','scene','point_id','coord'))
    p = npz(out/'predictions.npz', ('branch','prob','pred','query_row','scene','point_id','coord'))
    pair = npz(out/'pair_receipts.npz', ('candidate_row','eligible','main_pass','validation_max_residual'))
    e = npz(out/'evaluation.npz', ('label','pred','room')); bind(out/'evaluation.npz')
    n, rooms = 7135, np.asarray([str(s)[:9] for s in identity['scene']])
    need(len(rooms) == n and len(np.unique(rooms)) == 191 and len(np.unique(identity['scene'])) == 237, 'support inventory')
    need(tuple(p['branch'].tolist()) == BRANCHES, 'branch order')
    for key in identity:
        same(cand[key], identity[key], 'candidate-bank ' + key); same(p[key], identity[key], 'prediction-bank ' + key)
    same(p['query_row'], cand['query_row'], 'query row copy')
    need(p['query_row'].dtype == np.int64 and np.array_equal(p['query_row'], np.arange(n)), 'query row order')
    ids, prob, pred = cand['candidate_row'], p['prob'], p['pred']
    need(ids.dtype == np.int64 and ids.shape == (n,8) and np.all((ids >= 0) & (ids < n))
         and np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0) and np.all(rooms[ids] != rooms[:,None]), 'candidate room exclusion')
    need(prob.dtype == np.float32 and prob.shape == (4,n,57) and np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1))
         and np.allclose(prob.sum(2), 1, rtol=0, atol=1e-5) and pred.dtype == np.int64
         and pred.shape == (4,n) and np.array_equal(pred, prob.argmax(2)), 'probability/prediction contract')
    same(prob[0], cand['source_p0'], 'source p0'); same(e['pred'], pred, 'saved evaluation prediction'); same(e['room'], rooms, 'saved room')
    eligible, passed = receipts(pair, read(out/'pair_summary.json'), ids)
    for branch, active in ((2, eligible.any(1)), (3, passed.any(1))):
        same(prob[branch, ~active], cand['source_p0'][~active], 'known-flag no-evidence source fallback')
    need(e['label'].shape == (n,) and e['label'].dtype.kind in 'iu' and np.all((e['label'] >= 0) & (e['label'] < 57)), 'saved label range')
    for scene in np.unique(identity['scene']):
        need(set(e['label'][identity['scene'] == scene].tolist()).issubset(meta['allowed_labels_by_scene'][str(scene)]), 'saved label authorization')
    computed = recompute(e['label'], rooms, pred, passed)
    for key, value in computed.items():
        compare(summary[key], value, key)
    need(summary['status'] == 'completed' and summary['completed'] is True and summary['prediction_seal_sha256'] == seal_sha
         and summary['gpu_used'] is False and summary['query_labels_used_for_inference'] is False
         and summary['query_labels_scored_after_seal'] is True and summary['method_success'] is False, 'completed summary contract')
    for name in ('run.json', 'progress.json'):
        record = read(out/name); bind(out/name)
        need(record['status'] == 'completed' and record['completed'] is True and record['decision'] == computed['decision'], 'terminal consistency')
    for path, digest in hashes.items():
        need(sha(path) == digest, 'input changed during saved audit')
    return dict(passed=True, compute_complete=True, summary_sha256=summary_sha, prediction_seal_sha256=seal_sha,
        out_dir=str(out), candidate_dir=str(candidate_dir), candidate_seal_sha256=CANDIDATE_SEAL, verified_sha256=hashes,
        independently_recomputed=computed, eligible_pairs=int(eligible.sum()), passed_pairs=int(passed.sum()),
        known_flag_no_evidence_rows=dict(descriptor_qualified=int((~eligible.any(1)).sum()), rigid_main=int((~passed.any(1)).sum())),
        model_executed=False, geometry_recomputed=False, raw_GT_read=False, cpu_threads=4,
        limitations=['Pair receipts store only maximum residual; three individual residuals, transforms and eligibility geometry were not recomputed.',
            'No evidence is inferred only from stored flags; unrecorded S values and descriptor fusion were not reconstructed.',
            'Saved evaluation labels are permission-checked, not independently verified against bank labels or raw GT.',
            'Evaluation lies outside prediction seal; its current SHA is frozen in this audit, not proof of historical access/order.',
            'Passing an audit of scientific stop does not establish method effectiveness; accuracies are support class-room diagnostics, not scene IoU/HM.'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('out-dir','summary-sha256','seal-sha256','candidate-dir','output-json'):
        parser.add_argument('--'+flag, required=True)
    a = parser.parse_args(argv)
    out, candidate, output = (Path(v).resolve() for v in (a.out_dir, a.candidate_dir, a.output_json))
    need(not output.exists() and out not in output.parents and candidate not in output.parents
         and output not in (out,candidate), 'fresh audit output must be outside input directories')
    started = time.monotonic()
    try:
        result = audit(out, a.summary_sha256, a.seal_sha256, candidate)
    except Exception as error:
        result = dict(passed=False, out_dir=str(out), summary_sha256=a.summary_sha256, prediction_seal_sha256=a.seal_sha256,
                      error=type(error).__name__+': '+str(error), model_executed=False, geometry_recomputed=False, raw_GT_read=False)
    result.update(verifier_sha256=sha(__file__), elapsed_seconds=time.monotonic()-started)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
