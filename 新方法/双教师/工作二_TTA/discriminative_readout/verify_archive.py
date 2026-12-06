#!/usr/bin/env python3
"""Verify an evidence archive by streaming members; never extract or execute it."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
        h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--folder', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    folder, out = Path(args.folder), Path(args.out)
    if out.exists():
        raise RuntimeError('Verification receipt already exists')
    manifest = json.loads((folder / 'archive_manifest.json').read_text(encoding='utf-8'))
    archive = folder / 'compact_evidence.tar.gz'
    with archive.open('rb') as stream:
        observed = digest(stream)
    assert observed == manifest['archive_sha256']
    assert archive.stat().st_size == manifest['archive_bytes']
    found = set()
    with tarfile.open(str(archive), 'r|gz') as source:
        for member in source:
            path = PurePosixPath(member.name)
            assert member.isfile() and not path.is_absolute() and '..' not in path.parts
            assert member.name not in found and member.name in manifest['files']
            expected = manifest['files'][member.name]
            assert member.size == expected['bytes']
            with source.extractfile(member) as stream:
                assert digest(stream) == expected['sha256']
            found.add(member.name)
    assert found == set(manifest['files'])
    result = dict(status='passed', archive_sha256=observed, archive_bytes=archive.stat().st_size,
                  files_verified=len(found), remote_scores_retained=len(manifest['large_score_files_retained_remote']),
                  extracted=False, executed=False)
    out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
