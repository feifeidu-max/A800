#!/usr/bin/env python3
"""Extract pinned text sources as data for static review, without executing them."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

COMMIT = '18c09ff8d713494f78a8213792262b910977a65d'
SOURCE_SHA = '895f9b9c201f01be610c9adca2ef0b17eb8724b5a411cfb4205d251e42520006'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--archive', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    archive, out = Path(args.archive), Path(args.out)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SOURCE_SHA:
        raise RuntimeError('Pinned source archive changed')
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise RuntimeError('New empty directory required')
    hashes, total = {}, 0
    with zipfile.ZipFile(str(archive)) as source:
        for item in source.infolist():
            path = PurePosixPath(item.filename)
            if path.is_absolute() or '..' in path.parts or path.parts[0] != 'sonata-' + COMMIT:
                raise RuntimeError('Unexpected source member path')
            if ((item.external_attr >> 16) & 0o170000) == 0o120000:
                raise RuntimeError('Symlink forbidden')
            total += item.file_size
            if total > 300 * 1024 * 1024 or item.file_size > 50 * 1024 * 1024:
                raise RuntimeError('Archive member limit exceeded')
            if item.is_dir() or len(path.parts) < 2:
                continue
            relative = PurePosixPath(*path.parts[1:])
            if relative.suffix not in ('.py', '.json', '.md', '.txt', '.toml', '.yaml', '.yml') and relative.name not in ('LICENSE', 'LICENSE_MODEL'):
                continue
            target = out.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(item) as stream, target.open('xb') as output:
                output.write(stream.read())
            hashes[str(relative)] = hashlib.sha256(target.read_bytes()).hexdigest()
    (out / 'static_review_receipt.json').write_text(json.dumps(dict(status='completed', source_commit=COMMIT,
        archive_sha256=SOURCE_SHA, executed=False, files=hashes), indent=2), encoding='utf-8')
    print(json.dumps(dict(status='completed', source_files=len(hashes), executed=False)))


if __name__ == '__main__':
    main()
