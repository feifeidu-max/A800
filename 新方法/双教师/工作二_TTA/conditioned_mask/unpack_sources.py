#!/usr/bin/env python3
"""Extract only fixed official source text, never import downloaded modules."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile

COMMIT = '25f4fd9675479f3c951e830771595855ff7ed466'
ZIP_SHA = 'f223675757d82c2b85c47815e84039be1d8be64c7f6c5f8b32240910b9b8a3b7'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if digest != ZIP_SHA:
        raise RuntimeError('Source archive SHA changed')
    args.out_dir.mkdir(parents=True, exist_ok=False)
    records, total = {}, 0
    with zipfile.ZipFile(args.archive) as archive:
        for item in archive.infolist():
            path = PurePosixPath(item.filename)
            if path.is_absolute() or '..' in path.parts or path.parts[0] != 'Point-SAM-'+COMMIT:
                raise RuntimeError('Unsafe archive path')
            if stat.S_ISLNK(item.external_attr >> 16):
                raise RuntimeError('Archive symlink rejected')
            if item.is_dir():
                continue
            relative = PurePosixPath(*path.parts[1:])
            if relative.suffix not in ('.py', '.yaml', '.yml', '.json', '.md', '.txt') and relative.name not in ('LICENSE', '.gitmodules'):
                continue
            if item.file_size > 2*1024*1024:
                raise RuntimeError('Source text member too large')
            data = archive.read(item)
            data.decode('utf-8')
            total += len(data)
            if total > 20*1024*1024:
                raise RuntimeError('Source text total too large')
            target = args.out_dir.joinpath(*relative.parts)
            if target.exists():
                raise RuntimeError('Duplicate archive target')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            records[str(relative)] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
    receipt = {'commit': COMMIT, 'archive_sha256': digest, 'files': records, 'text_bytes': total, 'executed': False}
    (args.out_dir/'source_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps({'files': len(records), 'text_bytes': total, 'archive_sha256': digest, 'executed': False}))


if __name__ == '__main__':
    main()
