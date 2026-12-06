"""Independent CPU replay of the archived anchor selection rules.

The historical vlm_top1_prob array is treated as a stored gate score, not as
proof of a maximum softmax probability. This tool never reads ground truth
and never overwrites teacher evidence or an anchor bank.
"""

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def select_consensus(region, instance, calibration, bf2canonical, canonical2bf,
                     scene_class_cap=4096, instance_cap=2048, class_gate=True):
    for value in (scene_class_cap, instance_cap):
        require(type(value) is int and value > 0, 'positive integer caps required')
    forward, backward = (np.asarray(m, dtype=np.int64) for m in (bf2canonical, canonical2bf))
    k = len(forward)
    require(forward.shape == backward.shape == (k,) and np.array_equal(np.sort(forward), np.arange(k))
            and np.array_equal(backward[forward], np.arange(k)), 'class maps are not inverse permutations')
    idx = np.asarray(region['point_index'], dtype=np.int64).reshape(-1)
    sem = np.asarray(region['orig_ai'], dtype=np.int32).reshape(-1)
    score = np.asarray(region['vlm_top1_prob'], dtype=np.float32).reshape(-1)
    margin = np.asarray(region['vlm_margin'], dtype=np.float32).reshape(-1)
    pred = np.asarray(instance['top1'], dtype=np.int32).reshape(-1)
    conf = np.asarray(instance['conf'], dtype=np.float32).reshape(-1)
    valid = np.asarray(instance['valid'], dtype=bool).reshape(-1)
    identities = np.asarray(instance['instance_fc'], dtype=np.int64).reshape(-1)
    n = len(pred)
    require(len(conf) == len(valid) == len(identities) == n, 'instance field length mismatch')
    require(len(idx) == len(sem) == len(score) == len(margin), 'semantic field length mismatch')
    require(not len(idx) or (idx.min() >= 0 and idx.max() < n), 'semantic point index outside the vertex inventory')
    require(np.all((sem >= -1) & (sem < k)) and np.all((pred >= -1) & (pred < k)), 'invalid prediction ID')
    require(np.isfinite(conf).all() and np.isfinite(score).all() and np.isfinite(margin).all(), 'nonfinite evidence')
    labels = np.full(sem.shape, -1, dtype=np.int32)
    good = sem >= 0
    labels[good] = forward[sem[good]]
    allowed = np.asarray(sorted(int(i) for i in calibration['allowed_novel_ids']), dtype=np.int32)
    require(np.all((allowed >= 0) & (allowed < k)) and np.all(backward[allowed] >= 12), 'allowed set includes a base/invalid class')
    thresholds = {int(c): float(v) for c, v in calibration['min_open3dis_conf_by_class'].items()}
    require(all(str(int(c)) in calibration['min_open3dis_conf_by_class'] for c in allowed), 'missing class threshold')
    require(all(np.isfinite(v) and 0 <= v <= 1 for v in thresholds.values()), 'invalid class threshold')
    require(calibration['class_space'] in ('gfs57_interleaved', 'gfs30_interleaved'), 'unexpected calibration space')
    cutoff = np.asarray([thresholds.get(int(c), np.inf) for c in labels], dtype=np.float32)
    candidate = (np.isin(labels, allowed) & valid[idx] & (labels == pred[idx])
                 & (score >= float(calibration['min_regionplc_prob']))
                 & (margin >= float(calibration['min_regionplc_margin'])))
    if class_gate:
        candidate &= conf[idx] >= cutoff
    rows = np.flatnonzero(candidate)
    ranking = conf[idx[rows]] + 0.20 * score[rows] + 0.02 * np.clip(margin[rows], 0, 1)
    rows = rows[np.argsort(-ranking, kind='mergesort')]
    anchor = np.full(n, -1, dtype=np.int16)
    classes, instances = Counter(), Counter()
    duplicate, capped = 0, 0
    for row in rows:
        point, label = int(idx[row]), int(labels[row])
        identity = label, int(identities[point])
        if anchor[point] >= 0:
            duplicate += 1
        elif classes[label] >= scene_class_cap or instances[identity] >= instance_cap:
            capped += 1
        else:
            anchor[point] = int(backward[label])
            classes[label] += 1
            instances[identity] += 1
    return anchor, {'region_records': len(idx), 'eligible_records': int(candidate.sum()),
                    'accepted_points': int((anchor >= 12).sum()),
                    'class_counts': {str(c): v for c, v in sorted(classes.items())},
                    'duplicate_records_skipped': duplicate, 'budget_records_skipped': capped,
                    'class_gate': class_gate, 'stored_semantic_score_reinterpreted': False}


def load_fields(path, fields):
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in fields}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', choices=('regis1', 'regis2', 'regis3', 'regis4', 'regis5'), default='regis2')
    parser.add_argument('--shot', type=int, choices=(1, 5), default=5)
    parser.add_argument('--scene', default='scene0000_00')
    parser.add_argument('--disable-class-gate', action='store_true')
    args = parser.parse_args()
    require(args.scene.startswith('scene') and '/' not in args.scene and '..' not in args.scene, 'invalid scene')
    root = Path('/chencen005/users/duqifei')
    cache = root / 'open3dis_cache/dual_teacher_v4'
    bank = cache / ('f2_anchor_isb_' + args.registration + ('_v2c' if args.shot == 5 else '_v2c_k1calib'))
    manifest = json.loads((bank / 'manifest.json').read_bytes())
    calibration = json.loads(Path(manifest['calibration_json']).read_bytes())
    point_source = Path(calibration['provenance']['evidence_dir'])
    require((root / 'open3dis_cache').resolve() in point_source.resolve().parents, 'unexpected instance source')
    cls_path = root / 'pdcat_ext_train_v1/repo/dual_teacher_v4/gfs_class_space_v4.py'
    wanted = ('GFS57_INTERLEAVED', 'BASE_NAMES')
    values = {s.targets[0].id: ast.literal_eval(s.value) for s in ast.parse(cls_path.read_text()).body
              if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name) and s.targets[0].id in wanted}
    canonical, base = (values[k] for k in wanted)
    signature = hashlib.sha256(('\n'.join(canonical) + '##' + ','.join(base)).encode()).hexdigest()
    require(signature == manifest['class_space']['table_sha256'], 'original class table signature mismatch')
    bf = base + [name for name in canonical if name not in base]
    fwd = np.asarray([canonical.index(name) for name in bf]);back = np.argsort(fwd)
    name = args.scene + '.npz'
    sem_path = root / 'regionplc_train_evidence/v1' / args.registration / name
    region = load_fields(sem_path, ('point_index', 'orig_ai', 'vlm_top1_prob', 'vlm_margin'))
    ins_path = point_source / name
    instance = load_fields(ins_path, ('top1', 'conf', 'valid', 'instance_fc'))
    params = manifest['parameters']
    rebuilt, stats = select_consensus(region, instance, calibration, fwd, back,
        scene_class_cap=int(params['max_points_per_scene_class']), instance_cap=int(params['max_points_per_instance']),
        class_gate=not args.disable_class_gate)
    original = load_fields(bank / name, ('anchor',))['anchor'].astype(np.int16).reshape(-1)
    row = next(x for x in manifest['scenes'] if x['scene'] == args.scene)
    expected = row['anchor_sha256']
    original_sha = hashlib.sha256(original.tobytes()).hexdigest()
    require(original_sha == expected and original.shape == rebuilt.shape, 'original artifact hash/length mismatch')
    result = {'scope': 'read_only_original_rule_replay_not_student_training', 'scene': args.scene,
              'registration': args.registration, 'shot': args.shot, 'semantic_source': str(sem_path),
              'instance_source': str(ins_path), 'calibration_source': manifest['calibration_json'],
              'old_anchor_sha256': original_sha, 'rebuilt_anchor_sha256': hashlib.sha256(rebuilt.tobytes()).hexdigest(),
              'mismatched_labels': int((original != rebuilt).sum()), 'stats': stats,
              'purpose': 'CSR_off_counterfactual' if args.disable_class_gate else 'original_rule_identity_check'}
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
