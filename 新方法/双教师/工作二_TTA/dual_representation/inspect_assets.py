#!/usr/bin/env python3
"""Check current sealed source metadata and member presence without loading query arrays."""
import hashlib
import json
from pathlib import Path

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
SPECS = (
    ('selection', BASE / 'work2_score_calibration_20261108/runs/select_attempt1',
     'selection_seal.json', '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da'),
    ('dev12', BASE / 'work2_practical_adaptation_20261107/runs/cache_attempt1',
     'cache_seal.json', '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'),
    ('dev24', BASE / 'work2_sparse_confirmation_20261107/runs/cache_attempt1',
     'cache_seal.json', 'd11e1005fdc1243b9a9bfaba1f5a0c0e626786601b1de6f7089c86efcb946683'),
)
SOURCE = dict(checkpoint_sha256='9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65',
              config_sha256='4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2',
              model_state_sha256='a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b',
              registration_sha256='b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945',
              source_seed=20261106)


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def main():
    result = []
    for kind, root, filename, expected in SPECS:
        assert root.is_dir() and not root.is_symlink(), 'sealed root missing'
        path = root / filename
        assert path.is_file() and not path.is_symlink() and sha(path) == expected, 'external seal differs'
        seal = json.loads(path.read_text(encoding='utf-8'))
        assert seal['schema_version'] == 1 and seal['status'] == 'sealed', 'seal state differs'
        assert not seal.get('query_labels_read', False) and not seal.get('query_gt_loaded', False)
        total = 0
        for relative in seal['files']:
            target = root / relative
            assert not target.is_symlink() and target.is_file() and root.resolve() in target.resolve().parents
            total += target.stat().st_size
        if kind != 'selection':
            identity = seal['input_identity']
            assert all(identity.get(key) == value for key, value in SOURCE.items()), 'cache source differs'
            assert seal.get('scene_count') == (12 if kind == 'dev12' else 24)
            assert seal.get('model_state_before') == SOURCE['model_state_sha256'] == seal.get('model_state_after')
        result.append(dict(kind=kind, root=str(root), seal_sha256=expected,
                           members_present=len(seal['files']), recorded_member_bytes=total,
                           member_content_sha256_checked=False))
    print(json.dumps(dict(status='metadata_passed', assets=result, model_forward_executed=False,
                          query_arrays_opened=False, query_labels_read=False, fit_count=0), ensure_ascii=False))


if __name__ == '__main__':
    main()
