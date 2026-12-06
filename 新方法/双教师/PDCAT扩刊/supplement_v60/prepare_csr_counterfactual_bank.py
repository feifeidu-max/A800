"""Rebuild a CSR-off consensus bank only after reproducing every original label.

Reads prediction caches and frozen calibration tables only. It never reads GT
or changes the original bank. A partial output has no valid manifest.
"""

import argparse
import ast
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from replay_legacy_anchor_rules import load_fields, require, select_consensus

ROOT = Path('/chencen005/users/duqifei')
SUPPLEMENT = ROOT / 'pdcat_ext_train_v1/supplement_v60'
TZ = timezone(timedelta(hours=8))
SCHEMA = 'dualteach_f2_anchor_target_v1'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def calibrated_confidence(anchor, raw_conf, calibration, forward, dtype):
    result = np.zeros(anchor.shape, dtype=np.float32)
    for bf in np.unique(anchor[anchor >= 12]):
        at = anchor == bf
        table = calibration['isotonic_tables'].get(str(int(forward[int(bf)])))
        if table is None:
            result[at] = raw_conf[at]
        else:
            edges, values = np.asarray(table['edges']), np.asarray(table['values'])
            require(len(values) == len(edges) + 1, 'invalid original calibration bins')
            result[at] = values[np.digitize(raw_conf[at], edges)]
    return result.astype(dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=int, choices=(1, 5), required=True)
    parser.add_argument('--registration', choices=('regis2',), default='regis2')
    args = parser.parse_args()
    suffix = '_v2c' if args.shot == 5 else '_v2c_k1calib'
    bank = ROOT / 'open3dis_cache/dual_teacher_v4' / ('f2_anchor_isb_' + args.registration + suffix)
    parent_manifest = bank / 'manifest.json'
    source = json.loads(parent_manifest.read_bytes())
    calibration_path = Path(source['calibration_json'])
    require(digest(calibration_path) == source['calibration_sha256'], 'frozen calibration digest changed')
    calibration = json.loads(calibration_path.read_bytes())
    instance_root = Path(calibration['provenance']['evidence_dir'])
    semantic_root = ROOT / 'regionplc_train_evidence/v1' / args.registration
    require((ROOT / 'open3dis_cache').resolve() in instance_root.resolve().parents, 'instance cache escapes original namespace')
    class_module = ROOT / 'pdcat_ext_train_v1/repo/dual_teacher_v4/gfs_class_space_v4.py'
    names = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(class_module.read_text()).body
             if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
             and n.targets[0].id in ('GFS57_INTERLEAVED', 'BASE_NAMES')}
    canonical, base = names['GFS57_INTERLEAVED'], names['BASE_NAMES']
    signature = hashlib.sha256(('\n'.join(canonical) + '##' + ','.join(base)).encode()).hexdigest()
    require(signature == source['class_space']['table_sha256'], 'class identity changed')
    bf_names = base + [n for n in canonical if n not in base]
    forward = np.asarray([canonical.index(n) for n in bf_names]); backward = np.argsort(forward)
    output = SUPPLEMENT / 'banks' / ('csr_off_sc200_k%d_r2_v1' % args.shot)
    output.mkdir(parents=True, exist_ok=False)
    progress_path = output / 'progress.json'
    scenes = sorted(source['scenes'], key=lambda row: row['scene'])
    require(len(scenes) == source['n_scenes'] == 1201, 'unexpected original inventory')
    state = {'schema': 'pdcat_v60_CSR_off_preparation_v1', 'status': 'running', 'complete': False,
             'pid': os.getpid(), 'shot': args.shot, 'scenes_done': 0, 'scenes_total': len(scenes),
             'labels_exact_scenes': 0, 'confidence_exact_scenes': 0, 'new_anchor_points': 0,
             'old_anchor_points': 0, 'started_at': datetime.now(TZ).isoformat(),
             'parent_manifest_sha256': digest(parent_manifest), 'query_or_val_gt_used': False}
    save_json(progress_path, state)
    rows = []
    started = time.monotonic()
    try:
        for i, row in enumerate(scenes):
            scene = row['scene'];filename = scene + '.npz'
            region_path, instance_path = semantic_root / filename, instance_root / filename
            region = load_fields(region_path, ('point_index', 'orig_ai', 'vlm_top1_prob', 'vlm_margin'))
            instance = load_fields(instance_path, ('top1', 'conf', 'valid', 'instance_fc'))
            params = source['parameters']
            arguments = dict(scene_class_cap=int(params['max_points_per_scene_class']),
                             instance_cap=int(params['max_points_per_instance']))
            reconstructed, on_stats = select_consensus(region, instance, calibration, forward, backward, **arguments)
            with np.load(bank / filename, allow_pickle=False) as arrays:
                original = np.asarray(arrays['anchor'], dtype=np.int16).reshape(-1)
                old_conf = arrays['anchor_conf'] if 'anchor_conf' in arrays.files else None
            require(len(original) == row['n_points'], 'original scene length changed: ' + scene)
            old_sha = hashlib.sha256(original.tobytes()).hexdigest()
            require(old_sha == row['anchor_sha256'] and np.array_equal(original, reconstructed),
                    'original label replay mismatch: ' + scene)
            state['labels_exact_scenes'] += 1
            if old_conf is not None:
                replay_conf = calibrated_confidence(original, instance['conf'], calibration, forward, old_conf.dtype)
                require(np.array_equal(replay_conf[original >= 12], old_conf[original >= 12]),
                        'original calibrated confidence replay mismatch: ' + scene)
                state['confidence_exact_scenes'] += 1
            counterfactual, stats = select_consensus(region, instance, calibration, forward, backward,
                                                    class_gate=False, **arguments)
            payload = dict(schema=np.array(SCHEMA), scene_id=np.array(scene), anchor=counterfactual)
            new_row = {'scene': scene, 'n_points': len(counterfactual),
                       'anchor_sha256': hashlib.sha256(counterfactual.tobytes()).hexdigest(),
                       'source_semantic_file_sha256': digest(region_path),
                       'source_instance_file_sha256': digest(instance_path), **stats}
            if old_conf is not None:
                confidence = calibrated_confidence(counterfactual, instance['conf'], calibration, forward, old_conf.dtype)
                payload['anchor_conf'] = confidence
                new_row['conf_mean'] = round(float(confidence[counterfactual >= 12].astype(np.float64).mean()), 4) if stats['accepted_points'] else 0.0
            np.savez_compressed(str(output / filename), **payload)
            new_row['npz_sha256'] = digest(output / filename)
            rows.append(new_row)
            state['scenes_done'] = i + 1
            state['old_anchor_points'] += on_stats['accepted_points']
            state['new_anchor_points'] += stats['accepted_points']
            if (i + 1) % 25 == 0 or i + 1 == len(scenes):
                elapsed = time.monotonic() - started
                state.update(updated_at=datetime.now(TZ).isoformat(), elapsed_seconds=elapsed,
                             eta_seconds=elapsed * (len(scenes) - i - 1) / (i + 1))
                save_json(progress_path, state)
                print('Scannet200 %d-shot CSR-off: %d/%d 场景，原标签精确复现 %d，预计剩余约 %.1f 分' %
                      (args.shot, i + 1, len(scenes), state['labels_exact_scenes'], state['eta_seconds'] / 60), flush=True)
        require(state['old_anchor_points'] == source['anchor_points'], 'original totals do not reconcile')
        require(sum(row['n_points'] for row in rows) == source['total_points'], 'point inventory differs')
        manifest = {key: source[key] for key in ('schema', 'target_mode', 'split', 'label_provenance', 'scene_root',
                    'scene_set_sha256', 'n_scenes', 'calibration_json', 'calibration_sha256', 'class_space', 'parameters')}
        manifest.update(anchor_points=state['new_anchor_points'], total_points=source['total_points'],
                        anchor_coverage=state['new_anchor_points'] / source['total_points'], scenes=rows,
                        supplement={'experiment': 'E2_CSR_by_RAR', 'class_gate_enabled': False,
                                    'online_noise_suppression_must_be_disabled_separately': True,
                                    'confidence_calibration_held_fixed': True,
                                    'missing_calibration_table_fallback': 'raw_instance_confidence',
                                    'same_as_original_calibration_fit': True,
                                    'original_confidence_field_absent': state['confidence_exact_scenes'] == 0,
                                    'original_all_labels_exact': True,
                                    'parent_manifest': str(parent_manifest),
                                    'parent_manifest_sha256': state['parent_manifest_sha256'],
                                    'selection_code_sha256': digest(Path(__file__).with_name('replay_legacy_anchor_rules.py')),
                                    'builder_code_sha256': digest(Path(__file__)),
                                    'calibration_annotation_scope': 'original full support-scene GT; not strict K-shot',
                                    'stored_semantic_score_reinterpreted': False,
                                    'ground_truth_read_by_this_builder': False,
                                    'student_training_started': False})
        save_json(output / 'manifest.json', manifest)
        state.update(status='completed', complete=True, finished_at=datetime.now(TZ).isoformat())
        save_json(progress_path, state)
    except BaseException as exc:
        state.update(status='failed', error=type(exc).__name__ + ': ' + str(exc), updated_at=datetime.now(TZ).isoformat())
        save_json(progress_path, state)
        raise


if __name__ == '__main__':
    main()
