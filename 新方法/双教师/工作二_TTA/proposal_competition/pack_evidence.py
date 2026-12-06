#!/usr/bin/env python3
"""Archive N2 source, saved predictions, manifests and audits without prepared arrays."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    root, out = Path(args.root).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    archive_path = out / 'compact_evidence.tar.gz'
    if archive_path.exists() or (out / 'archive_manifest.json').exists():
        raise RuntimeError('Archive exists; refusing overwrite')
    folders = (root / 'code', root / 'jobs', root / 'runs/probe', root / 'runs/audits', root / 'audits', root / 'prepare_v1')
    files = sorted(path for folder in folders for path in folder.rglob('*') if path.is_file()
                   and '__pycache__' not in path.parts and path.suffix not in ('.pyc', '.tmp', '.lock'))
    files += sorted((root / 'runs/prepared').glob('*.json'))
    records = {str(path.relative_to(root)): dict(bytes=path.stat().st_size, sha256=sha(path)) for path in files}
    with tarfile.open(str(archive_path), 'x:gz', compresslevel=3) as archive:
        for path in files:
            archive.add(str(path), arcname=str(path.relative_to(root)), recursive=False)
    prepared = json.loads((root / 'runs/prepared/manifest.json').read_text())
    result = dict(status='completed', archive_sha256=sha(archive_path), archive_bytes=archive_path.stat().st_size,
                  files=records, large_score_files_retained_remote=prepared['output_sha256'], remote_root=str(root),
                  omitted_kind='prepared inputs, not scores', provenance_status='legacy_cache_provenance_partial')
    (out / 'archive_manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'archive_sha256', 'archive_bytes')}))


if __name__ == '__main__':
    main()
