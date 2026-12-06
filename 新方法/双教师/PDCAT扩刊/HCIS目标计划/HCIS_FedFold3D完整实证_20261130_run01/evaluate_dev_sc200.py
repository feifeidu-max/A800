#!/usr/bin/env python3
"""Independent CPU evaluation of sealed, fixed D12 development predictions."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys


EVAL_SHA = 'cd717860f744e367d3fc11d374ecf0a1740da32784fcbb3564f3e30b7de17311'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
SCHEMA = 'hcis_fedfold_sc200_d12_prediction_seal_v1'


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def evaluator():
    path = Path(__file__).with_name('evaluate_fold_sc200.py')
    need(sha(path.read_bytes()) == EVAL_SHA, 'independent mapping code differs')
    spec = importlib.util.spec_from_file_location('sealed_sc200_mapping', path)
    mapping = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mapping)
    return mapping


def preflight(mapping, pred, seal_sha, plan, axes_sha):
    seal_bytes = mapping.read_regular(pred / 'prediction_seal.json', 2 * 1024 * 1024)
    need(sha(seal_bytes) == seal_sha, 'prediction seal digest mismatch')
    doc = mapping.decode_json(seal_bytes, 'prediction seal')
    need(doc['schema'] == SCHEMA and doc['status'] == 'sealed' and doc['query_labels_read'] is False and
         doc['checkpoint_sha256'] == CHECKPOINT_SHA, 'prediction seal scope mismatch')
    branches = doc['branches']
    need(isinstance(branches, list) and 2 <= len(branches) <= 128 and
         all(isinstance(b, str) and re.fullmatch(r'[a-zA-Z0-9_.-]{1,160}', b) for b in branches) and
         len(set(branches)) == len(branches), 'unexpected readout branches')
    rows = doc['rows']
    need(isinstance(rows, list) and len(rows) == 12, 'expected fixed 12-cache development replay')
    scene_points = {scene: n for scene, n, _ in plan}
    names = [r['scene'] for r in rows]
    need(len(set(names)) == 12 and all(s in scene_points and mapping.SCENE_NAME.fullmatch(s) for s in names),
         'development scene axes are not a unique subset of fixed validation')
    encoded = json.dumps([(s, scene_points[s]) for s in names], separators=(',', ':')).encode('ascii')
    need(sha(encoded) == axes_sha, 'scene axes do not match the pinned D12 cache')
    expected = {s + '.bin' for s in names}
    pdir = pred / 'predictions'
    need(not pdir.is_symlink() and pdir.is_dir() and {p.name for p in pdir.iterdir()} == expected,
         'prediction file inventory differs from seal')
    verified = []
    for r in rows:
        n = r['points']
        need(type(n) is int and n == scene_points[r['scene']] and mapping.is_digest(r['sha256']),
             'unexpected development axis')
        count = len(branches) * n
        buf = mapping.read_regular(pdir / (r['scene'] + '.bin'), count + 1)
        need(len(buf) == count and sha(buf) == r['sha256'], 'incomplete or corrupted prediction: ' + r['scene'])
        pred_array = mapping.np.frombuffer(buf, dtype=mapping.np.uint8).reshape(len(branches), n)
        need(int(pred_array.max()) < mapping.CLASSES, 'prediction outside frozen label space')
        verified.append((r['scene'], pred_array))
    return branches, verified


def score(mapping, branches, verified):
    np, classes = mapping.np, mapping.CLASSES
    cms = np.zeros((len(branches), classes, classes), dtype=np.int64)
    total = valid = 0
    per_scene = []
    for scene, labels in verified:
        n = labels.shape[1]
        target, raw_ignore, identity = mapping.read_target(scene, n)
        ok = target >= 0
        offset = target[ok].astype(np.int64) * classes
        count = int(ok.sum())
        for i, row in enumerate(labels):
            cms[i] += np.bincount(offset + row[ok], minlength=classes ** 2).reshape(classes, classes)
        total += n
        valid += count
        per_scene.append({'scene': scene, 'points': n, 'valid_points': count, 'raw_ignore_points': raw_ignore,
                          'target_from_independent_evaluator': identity})
    need(np.all(cms.sum((1, 2)) == valid), 'inconsistent independent confusion counts')
    metrics = {name: mapping.summarize(cms[i])[0] for i, name in enumerate(branches)}
    return {'scope': 'fixed 12-scan development cache; not full validation or a parameter-selection set here',
            'scenes': len(verified), 'points': total, 'valid_points': valid, 'ignored_points': total - valid,
            'branches': branches, 'scores': metrics, 'per_scene': per_scene,
            'confusions': {name: cm.tolist() for name, cm in zip(branches, cms)}}


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with -I -B')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--pred', type=Path, required=True)
    p.add_argument('--seal-sha256', required=True)
    p.add_argument('--axes-sha256', required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    m = evaluator()
    dataset = m.GT_ROOT.parent.resolve()
    for path in (a.manifest, a.pred, a.out):
        instance = path.resolve()
        need(instance != dataset and dataset not in instance.parents, 'artifacts must be outside the dataset')
    need(not a.out.exists() and not a.out.is_symlink() and m.is_digest(a.seal_sha256) and m.is_digest(a.axes_sha256),
         'invalid new output or input hash')
    plan, plan_sha = m.load_plan(a.manifest)
    branches, verified = preflight(m, a.pred, a.seal_sha256, plan, a.axes_sha256)
    a.out.mkdir(mode=0o700)
    output = score(m, branches, verified)
    output.update(status='completed', schema='hcis_fedfold_sc200_d12_evaluation_v1', query_gt_reads=12,
                  manifest_sha256=plan_sha, prediction_seal_sha256=a.seal_sha256,
                  predictions_fully_verified_before_target_read=True)
    buf = m.json_bytes(output)
    m.write_exclusive(a.out / 'dev_eval.json', buf)
    m.write_exclusive(a.out / 'evaluation_seal.json', m.json_bytes({
        'schema': 'hcis_fedfold_sc200_d12_evaluation_seal_v1', 'status': 'sealed',
        'query_gt_reads': 12, 'prediction_seal_sha256': a.seal_sha256, 'dev_eval_sha256': sha(buf),
        'evaluator_sha256': sha(Path(__file__).read_bytes()),
    }))


if __name__ == '__main__':
    main()
