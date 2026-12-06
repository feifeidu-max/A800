#!/usr/bin/env python3
"""Verify live full-validation inputs without opening query labels or checkpoints."""
import hashlib
import json
from pathlib import Path
import subprocess

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_feature_preprocess_full_20261108'
SELECT = BASE / 'work2_feature_preprocess_20261108/runs/select_attempt1'
SELECT_SHA = '9c0de884c63a433cba0a17ccee0bedb8fbdc6e69c1d178153f38f802fd35dcfa'
FILES = {
    BASE / 'work2_score_full_20261108/code_v1/run.py': 'dc5a446d9a3485c8dba7fa1db3c7402aacd26ddf87b0a01391411a133b481ae9',
    BASE / 'work2_score_full_20261108/plans_v1/scene_plan.json': 'ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23',
    BASE / 'work2_joint_20261106/code/feature_io.py': '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
    BASE / 'work2/cfg_regis1.py': '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2',
    Path('/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth'):
        '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65',
    BASE / 'work2_feature_preprocess_20261108/code_v1/operators.py': '19c9cbe3a2b6140ecbbf2de1d03009cc2dbab8a9218ea7c3ed86f278c7456b39',
    BASE / 'work2_feature_preprocess_20261108/code_v1/run.py': '38761951d0d88af698c7a83178b9a51d4526611f5a7239677b1cd2c052e042ea',
    BASE / 'work2_frozen_cache_20261108/code_v1/run.py': '6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
    BASE / 'work2_regis345_validation_20261108/gpu1_runtime_v1/cache_runtime.py': '72eb42a258fea277c58a41d2e72cc412672353e0e0e1828161e254aa6b4425d7',
}


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    for path, expected in FILES.items():
        assert path.is_file() and not path.is_symlink() and sha(path) == expected, 'fixed live input differs: ' + str(path)
    seal_path = SELECT / 'selection_seal.json'
    assert sha(seal_path) == SELECT_SHA
    seal = json.loads(seal_path.read_text(encoding='utf-8'))
    for name, expected in seal['files'].items():
        assert (SELECT / name).is_file() and not (SELECT / name).is_symlink() and sha(SELECT / name) == expected
    plan = json.loads((BASE / 'work2_score_full_20261108/plans_v1/scene_plan.json').read_text(encoding='utf-8'))
    index = Path(plan['official_index_path'])
    assert sha(index) == 'b95f473c29c62839a87c899faa19953d9d51c8e9b98c684a2909c4b18a809a28'
    scenes = [row['scene'] for row in plan['scenes']]
    assert scenes == sorted(index.read_text().split()) and len(scenes) == 312
    result = dict(status='fixed_full_inputs_verified', files_sha256_checked=len(FILES), selection_members_sha256_checked=len(seal['files']),
                  official_scans=len(scenes), physical_rooms=len(set(x[:9] for x in scenes)),
                  raw_points=sum(row['points'] for row in plan['scenes']), source_seeds=plan['source_seeds'],
                  new_root_exists=ROOT.exists(), checkpoint_bytes_hashed=True, checkpoint_loaded=False,
                  query_geometry_loaded=False, query_labels_read=False, forward_executed=False)
    gpu = subprocess.run(['nvidia-smi', '-i', '1', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu',
                          '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
    result['gpu1_resource_snapshot'] = gpu.stdout.strip() if gpu.returncode == 0 else None
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
