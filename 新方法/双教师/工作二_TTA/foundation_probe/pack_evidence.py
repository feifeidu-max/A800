#!/usr/bin/env python3
"""Archive completed N3 evidence; preserve large feature/score tensors remotely by SHA."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    root, out = Path(args.root).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise RuntimeError('New empty archive directory required')
    folders = ('code', 'jobs', 'diagnostics', 'code_smoke_attempt1', 'code_cache_v1',
               'runs/smoke', 'runs/smoke_attempt2', 'runs/features', 'runs/readout', 'runs/audits')
    files, retained = [], {}
    for folder in folders:
        for path in (root/folder).rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts or path.suffix in ('.pyc', '.tmp', '.lock'):
                continue
            relative = path.relative_to(root).as_posix()
            if path.name == 'features.npz' or '/scores/' in relative or path.name.startswith('scores_'):
                retained[relative] = dict(bytes=path.stat().st_size, sha256=sha(path))
            else:
                files.append(path)
    records = {p.relative_to(root).as_posix():dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(files)}
    archive_path = out/'compact_evidence.tar.gz'
    with tarfile.open(str(archive_path), 'x:gz', compresslevel=3) as archive:
        for path in sorted(files):
            archive.add(str(path), arcname=path.relative_to(root).as_posix(), recursive=False)
    record = dict(status='completed', archive_sha256=sha(archive_path), archive_bytes=archive_path.stat().st_size,
                  files=records, large_score_files_retained_remote=retained, remote_root=str(root),
                  omitted_kind='grid features and raw model scores; per-file SHA retained')
    (out/'archive_manifest.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(dict(status='completed', files=len(records), retained=len(retained),
                         archive_bytes=record['archive_bytes'], archive_sha256=record['archive_sha256'])))


if __name__ == '__main__':
    main()
