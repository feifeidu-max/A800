#!/usr/bin/env python
"""Verify a downloaded result archive without extracting or executing its files."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(str(out))
    expected, predictions = {}, {}
    members = []
    run = None
    bank_manifest = None
    bank_hash = None
    with tarfile.open(args.archive, 'r|gz') as archive:
        for item in archive:
            if not item.isfile():
                continue
            name = item.name
            if name.startswith('/') or '..' in Path(name).parts:
                raise ValueError('Unexpected archive path: ' + name)
            data = archive.extractfile(item).read()
            value = hashlib.sha256(data).hexdigest()
            members.append(dict(name=name, bytes=len(data), sha256=value))
            if name.startswith('test/scenes/') and name.endswith('.json'):
                row = json.loads(data)
                key = Path(row['prediction_path']).name
                assert key not in expected
                expected[key] = row['prediction_sha256']
            elif name.startswith('test/predictions/') and name.endswith('.npz'):
                key = Path(name).name
                assert key not in predictions
                predictions[key] = value
            elif name == 'test/run.json':
                run = json.loads(data)
            elif name == 'bank_k5r1/manifest.json':
                bank_manifest = json.loads(data)
            elif name == 'bank_k5r1/memory.npz':
                bank_hash = value
    assert run and run['status'] == 'completed' and run['records'] == 1872
    assert len(expected) == 1872 and predictions == expected
    assert bank_manifest and bank_hash == bank_manifest['memory_sha256']
    h = hashlib.sha256()
    with open(args.archive, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    result = dict(archive=Path(args.archive).name, archive_bytes=Path(args.archive).stat().st_size,
                  archive_sha256=h.hexdigest(), members=len(members),
                  prediction_files=len(predictions), scene_records=len(expected),
                  prediction_hashes_pass=True, bank_hash_pass=True, completed_run=True,
                  extracted_or_executed_files=False, member_manifest=members)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'member_manifest'}, indent=2))


if __name__ == '__main__':
    main()
