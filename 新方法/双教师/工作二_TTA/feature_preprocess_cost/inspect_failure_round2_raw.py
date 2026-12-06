#!/usr/bin/env python3
"""Inspect a failed owned cost run without reading query labels or restarting it."""
import hashlib
import json
from pathlib import Path
import numpy as np

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_feature_preprocess_cost_20261108'
NAME = 'cost_round2_raw_attempt1'
OUT = ROOT / 'runs' / NAME
REF = BASE / 'work2_feature_preprocess_full_20261108/runs/full_seed20261106_attempt1'
REF_SHA = 'f8fa7fb9642b21a702251ee0e99ba51879292ddc73108c82f55af3abd686c3ee'
SCENE = 'scene0552_01'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    job = read(ROOT / 'jobs' / (NAME + '.json'))
    summary = read(OUT / 'summary.json')
    failure = read(OUT / 'failure_cost.json')
    assert job['status'] == summary['status'] == 'failed' and job['returncode'] != 0
    assert summary['query_labels_read'] is False
    seal_path = REF / 'prediction_seal.json'
    assert sha(seal_path) == REF_SHA
    seal = read(seal_path)
    record = next(row for row in seal['scene_predictions'] if row['scene'] == SCENE)
    ref_path = REF / record['paths']['prediction']
    assert sha(ref_path) == record['sha256']['prediction']
    with np.load(ref_path, allow_pickle=False) as data:
        ref_ids, ref_pred, branches = data['point_id'].copy(), data['pred'].copy(), data['branches'].copy()
    failed_path = OUT / ('predictions_' + SCENE + '.npz')
    with np.load(failed_path, allow_pickle=False) as data:
        assert set(data.files) == {'scene', 'point_id', 'pred', 'arm'}
        ids, pred = data['point_id'].copy(), data['pred'].copy()
        assert str(data['scene']) == SCENE and str(data['arm']) == 'raw'
    assert ids.dtype == np.int64 and np.array_equal(ids, ref_ids)
    assert pred.dtype == np.uint8 and pred.shape == (91978,) and np.all(pred < 57)
    index = list(branches).index('original_linear')
    different = np.flatnonzero(pred != ref_pred[index])
    transitions = {}
    for old, new in zip(ref_pred[index, different].tolist(), pred[different].tolist()):
        key = '{}->{}'.format(old, new)
        transitions[key] = transitions.get(key, 0) + 1
    checks_path = REF / record['paths']['checks']
    assert sha(checks_path) == record['sha256']['checks']
    reference_checks = read(checks_path)
    active = failure.get('active_scene', {})
    manifest = read(ROOT / 'plans_v1/code_manifest_v1.json')
    code = {
        'worker': sha(ROOT / 'code_v1/run.py') == manifest['worker_sha256'],
        'dispatcher': sha(ROOT / 'code_dispatch_v1/dispatch.py') == manifest['dispatcher_sha256'],
        'supervisor': sha(ROOT / 'supervision_v1/supervise.py') == manifest['supervisor_sha256'],
        'protocol': sha(ROOT / 'protocol_v1.md') == manifest['protocol_sha256'],
    }
    selection_path = BASE / 'work2_feature_preprocess_20261108/runs/select_attempt1/selection_seal.json'
    assert sha(selection_path) == '9c0de884c63a433cba0a17ccee0bedb8fbdc6e69c1d178153f38f802fd35dcfa'
    selected = read(selection_path)
    selected_files = {name: sha(selection_path.parent / name) == selected['files'][name]
                      for name in ('selection.json', 'models.npz')}
    plan = read(ROOT / 'plans_v1/scene_plan.json')
    geometry_row = next(row for row in plan['scenes'] if row['scene'] == SCENE)
    geometry = {key: sha(Path(row['path'])) == row['sha256'] for key, row in geometry_row['geometry'].items()}
    log_path = ROOT / 'logs' / (NAME + '.log')
    result = dict(status='failed_cost_inspected', run_name=NAME, job=job, summary=summary,
        failure_cost=failure, files={p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in OUT.iterdir() if p.is_file()},
        reference_prediction_seal=REF_SHA, scene=SCENE, raw_points=len(ids),
        prediction_mismatch_count=len(different), first_mismatch_rows=different[:32].tolist(),
        changed_label_pairs=transitions,
        failed_full_probability_sha256=active.get('probability_sha256'),
        reference_full_probability_sha256=reference_checks['probability_sha256']['original_linear'],
        reference_probability_sample_exists_in_failure=(OUT / ('sample_' + SCENE + '.npz')).exists(),
        code_matches_manifest=code, selected_files_match_seal=selected_files, geometry_matches_plan=geometry,
        cost_seal_present=(OUT / 'cost_seal.json').exists(),
        log_excerpt=log_path.read_text(encoding='utf-8', errors='replace')[-10000:],
        query_labels_read=False, model_loaded_by_inspection=False, new_forward_executed=False,
        restart_performed=False, later_cost_arm_started=False)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
