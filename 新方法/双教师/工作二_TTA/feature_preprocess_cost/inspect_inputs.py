#!/usr/bin/env python3
"""Verify the fixed cost helper and selected reference members without target access."""
import hashlib
import json
from pathlib import Path

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_feature_preprocess_full_20261108/runs/full_seed20261106_attempt1'
REFERENCE = 'f8fa7fb9642b21a702251ee0e99ba51879292ddc73108c82f55af3abd686c3ee'
FEE = BASE / 'work2_score_cost_v2_20261108/code_v1/run.py'
FEE_SHA = '5c59abffa34994f8e3be3b2fcaa3320321afb3adf93eb7cc62335e359b790f67'
SCENES = ('scene0552_01', 'scene0088_01', 'scene0549_01')
POINTS = (91978, 145650, 200947)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    assert FEE.is_file() and not FEE.is_symlink() and sha(FEE) == FEE_SHA
    seal_path = ROOT / 'prediction_seal.json'
    assert sha(seal_path) == REFERENCE
    seal = read(seal_path)
    assert seal['status'] == 'sealed' and seal['stage'] == 'full' and seal['seed'] == 20261106
    assert seal['query_labels_read'] is False and seal['evaluation_performed'] is False
    assert seal['inputs']['selection_seal'] == '9c0de884c63a433cba0a17ccee0bedb8fbdc6e69c1d178153f38f802fd35dcfa'
    assert seal['inputs']['worker'] == '4f0ea92fa9cb7fa044d98a933529ed9ccac5e3a089e9c6fb43585c984d15b66f'
    records = {row['scene']: row for row in seal['scene_predictions']}
    selected = {scene: records[scene] for scene in SCENES}
    members = ['input_identity.json', 'runtime.json', 'cost.json']
    for scene, n in zip(SCENES, POINTS):
        assert selected[scene]['points'] == n
        members += list(selected[scene]['paths'].values())
    for member in members:
        path = ROOT / member
        assert path.is_file() and not path.is_symlink() and sha(path) == seal['files'][member]
    for scene in SCENES:
        checks = read(ROOT / selected[scene]['paths']['checks'])
        hashes = checks['probability_sha256']
        assert hashes['cl2_linear'] == hashes['support_selected']
        assert checks['query_labels_read'] is False and checks['source_model_forward_executed'] is True
    print(json.dumps(dict(status='cost_reference_members_verified', fee_reference_sha256=FEE_SHA,
                         reference_prediction_seal=REFERENCE, selected_scene_records=selected,
                         reference_members_content_checked=len(members),
                         full_939_audit_repeated=False, query_labels_read=False, source_forward_executed=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
