#!/usr/bin/env python3
"""Archive compact N1 evidence, retaining large scores on the server by SHA."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root, out = Path(args.root).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'compact_evidence.tar.gz'
    if target.exists() or (out / 'archive_manifest.json').exists():
        raise RuntimeError('Evidence archive already exists; refusing overwrite')
    files = sorted(path for folder in (root / 'code', root / 'jobs', root / 'runs/N1', root / 'audits')
                   for path in folder.rglob('*') if path.is_file() and '__pycache__' not in path.parts
                   and path.suffix not in ('.pyc', '.tmp', '.lock') and not path.name.startswith('scores_'))
    records = {str(path.relative_to(root)): dict(bytes=path.stat().st_size, sha256=sha(path)) for path in files}
    with tarfile.open(str(target), 'x:gz', compresslevel=3) as archive:
        for path in files:
            archive.add(str(path), arcname=str(path.relative_to(root)), recursive=False)
    seal = json.loads((root / 'runs/N1/prediction_seal.json').read_text())
    omitted = {name: digest for name, digest in seal['artifacts'].items() if Path(name).name.startswith('scores_')}
    manifest = dict(status='completed', archive_sha256=sha(target), archive_bytes=target.stat().st_size,
                    files=records, large_score_files_retained_remote=omitted, remote_root=str(root))
    (out / 'archive_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(dict(status='completed', archive_bytes=manifest['archive_bytes'],
                          files=len(records), remote_scores=len(omitted), archive_sha256=manifest['archive_sha256'])))


if __name__ == '__main__':
    main()
