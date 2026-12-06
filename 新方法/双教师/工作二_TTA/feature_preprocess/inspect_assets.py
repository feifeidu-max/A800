#!/usr/bin/env python3
"""Inspect frozen support and producer roots without reading query labels."""
import hashlib
import json
from pathlib import Path
import subprocess

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_feature_preprocess_20261108'
SPECS = (
    ('support', BASE / 'work2_native_semantics_20261107/runs/source_cache_attempt1',
     'cache_seal.json', 'b3de2cce3dc5998c33d0533ec2efc82a3713d3d369aae4c2a3c97533a7ca3018'),
    ('selection', BASE / 'work2_score_calibration_20261108/runs/select_attempt1',
     'selection_seal.json', '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da'),
    ('dev12', BASE / 'work2_practical_adaptation_20261107/runs/cache_attempt1',
     'cache_seal.json', '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'),
    ('dev24', BASE / 'work2_sparse_confirmation_20261107/runs/cache_attempt1',
     'cache_seal.json', 'd11e1005fdc1243b9a9bfaba1f5a0c0e626786601b1de6f7089c86efcb946683'),
)
SUPPORT = {
    BASE / 'work2_native_semantics_20261107/runs/source_cache_attempt1/source_support.npz':
        '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920',
    BASE / 'work2_selective_20261106/runs/bank/control_memory.npz':
        '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
    BASE / 'work2_selective_20261106/runs/bank/manifest.json':
        'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    records = []
    for kind, root, filename, expected in SPECS:
        assert root.is_dir() and not root.is_symlink()
        target = root / filename
        assert not target.is_symlink() and sha(target) == expected, 'seal differs: ' + kind
        seal = json.loads(target.read_text(encoding='utf-8'))
        assert seal['schema_version'] == 1 and seal['status'] == 'sealed'
        assert not seal.get('query_labels_read', False) and not seal.get('query_gt_loaded', False)
        for relative in seal['files']:
            member = root / relative
            assert member.is_file() and not member.is_symlink() and root.resolve() in member.resolve().parents
        records.append(dict(kind=kind, seal_sha256=expected, members_present=len(seal['files'])))
    for path, expected in SUPPORT.items():
        assert path.is_file() and not path.is_symlink() and sha(path) == expected
    source_path = next(path for path in SUPPORT if path.name == 'source_support.npz')
    import numpy as np
    with np.load(source_path, allow_pickle=False) as data:
        rows = len(data['point_id'])
        scenes = data['scene'].copy()
        feat = data['feat'].copy()
    assert rows == 7135 and len(np.unique(scenes)) == 237
    assert len(set(str(x)[:9] for x in scenes)) == 191
    assert feat.dtype == np.float32 and feat.shape == (7135, 256) and np.isfinite(feat).all()
    result = dict(status='support_and_roots_verified', roots=records,
                  support_rows=rows, support_scans=len(np.unique(scenes)), support_physical_rooms=191,
                  source_forward_executed=False, query_arrays_opened=False, query_labels_read=False,
                  support_member_sha256_checked=True, query_member_content_sha256_checked=False,
                  experiment_root_exists=ROOT.exists())
    gpu = subprocess.run(['nvidia-smi', '-i', '1', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu',
                          '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
    result['gpu1_resource_snapshot'] = gpu.stdout.strip() if gpu.returncode == 0 else None
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
