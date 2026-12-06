#!/usr/bin/env python3
"""Inspect one failed cost prediction against its sealed reference without GT."""
import hashlib
import json
from pathlib import Path
import numpy as np

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
COST = BASE / 'work2_score_cost_20261108'
FULL = BASE / 'work2_score_full_20261108/runs/full_seed20261106_attempt1'
SCENE = 'scene0552_01'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    failed = COST / 'runs/cost_round1_source_with_features_attempt1'
    probability_only = COST / 'runs/cost_round1_source_probability_attempt1'
    pred_file = 'predictions_' + SCENE + '.npz'
    with np.load(failed / pred_file, allow_pickle=False) as data:
        ids, current = data['point_id'], data['pred']
    with np.load(FULL / pred_file, allow_pickle=False) as data:
        ref_ids, reference = data['point_id'], data['pred'][0]
    if not np.array_equal(ids, ref_ids):
        raise ValueError('point axes differ')
    changed = np.flatnonzero(current != reference)
    reference_checks = json.loads((FULL / ('checks_' + SCENE + '.json')).read_text())
    completed_checks = json.loads((probability_only / ('checks_' + SCENE + '.json')).read_text())
    failure = json.loads((failed / 'failure_cost.json').read_text())
    full_cost = json.loads((FULL / 'cost.json').read_text())
    original = next(item for item in full_cost['scenes'] if item['scene'] == SCENE)
    result = dict(scene=SCENE, points=len(ids), changed_prediction_points=len(changed),
        changed_fraction=float(len(changed) / len(ids)), first_changed_ids=changed[:30].tolist(),
        reference_probability_sha256=reference_checks['probability_sha256']['source'],
        probability_only_probability_sha256=completed_checks['probability_sha256'],
        with_features_probability_sha256=failure['active_scene'].get('probability_sha256'),
        source_extraction_reference=reference_checks['source_extraction'],
        source_extraction_probability_only=completed_checks['source_extraction'],
        source_extraction_with_features=failure['active_scene'].get('source_extraction_checks'),
        reference_extract_timing=original['extractor_timings'],
        reference_runtime=json.loads((FULL / 'runtime.json').read_text()),
        probability_only_runtime=json.loads((probability_only / 'runtime.json').read_text()),
        failed_prediction_sha256=sha(failed / pred_file),
        reference_prediction_sha256=sha(FULL / pred_file),
        query_gt_read=False, experiments_restarted=False)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
