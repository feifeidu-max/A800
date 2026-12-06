#!/usr/bin/env python3
"""Fetch pinned public Sonata assets as data; never import or execute downloaded code."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import time
import urllib.request
import zipfile

COMMIT = '18c09ff8d713494f78a8213792262b910977a65d'
REVISION = 'df99897472c09f91ba9288da0a034aacffc0b010'
MODEL_SHA = 'c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50'
ASSETS = (
    ('source.zip', 'https://codeload.github.com/facebookresearch/sonata/zip/' + COMMIT, None, 100 * 1024 * 1024),
    ('config.json', 'https://huggingface.co/facebook/sonata/resolve/' + REVISION + '/config.json', None, 1024 * 1024),
    ('sonata.pth', 'https://huggingface.co/facebook/sonata/resolve/' + REVISION + '/sonata.pth', MODEL_SHA, 435000000),
)


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise RuntimeError('New empty asset directory required')
    started = time.monotonic()
    record = dict(status='running', source_commit=COMMIT, hf_revision=REVISION,
                  public_model_sha256=MODEL_SHA, executed_external_code=False, gpu_used=False, files={})
    save(root / 'receipt.json', record)
    try:
        for name, url, expected, limit in ASSETS:
            path = root / name
            request = urllib.request.Request(url, headers={'User-Agent': 'ResearchAssetVerifier/1.0'})
            count = 0
            with urllib.request.urlopen(request, timeout=60) as response, path.open('xb') as output:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    count += len(block)
                    if count > limit:
                        raise RuntimeError('Asset exceeds declared bound: ' + name)
                    output.write(block)
            actual = sha(path)
            if expected and actual != expected:
                raise RuntimeError('Official SHA256 mismatch for ' + name)
            record['files'][name] = dict(url=url, bytes=count, sha256=actual, official_sha_match=actual == expected if expected else None)
            save(root / 'receipt.json', record)
            print(json.dumps(dict(asset=name, bytes=count, sha256=actual, verified=True)), flush=True)
        if (root / 'sonata.pth').stat().st_size != 434008287:
            raise RuntimeError('Unexpected model byte count')
        source = root / 'source'
        source.mkdir()
        extracted, total = {}, 0
        with zipfile.ZipFile(str(root / 'source.zip')) as archive:
            for item in archive.infolist():
                relative = PurePosixPath(item.filename)
                if relative.is_absolute() or '..' in relative.parts or not relative.parts:
                    raise RuntimeError('Unsafe archive path')
                if relative.parts[0] != 'sonata-' + COMMIT:
                    raise RuntimeError('Unexpected source prefix')
                if ((item.external_attr >> 16) & 0o170000) == 0o120000:
                    raise RuntimeError('Archive symlink rejected')
                total += item.file_size
                if total > 300 * 1024 * 1024 or item.file_size > 50 * 1024 * 1024:
                    raise RuntimeError('Source archive decompression bound exceeded')
                if item.is_dir() or len(relative.parts) < 2:
                    continue
                rel = PurePosixPath(*relative.parts[1:])
                if rel.suffix not in ('.py', '.toml', '.txt', '.md', '.json', '.yaml', '.yml') and rel.name not in ('LICENSE', 'LICENSE_MODEL'):
                    continue
                target = source.joinpath(*rel.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as stream, target.open('xb') as output:
                    output.write(stream.read())
                extracted[str(rel)] = sha(target)
        record.update(status='completed', source_file_sha256=extracted, elapsed_seconds=time.monotonic() - started)
        save(root / 'receipt.json', record)
        print(json.dumps(dict(status='completed', files=len(extracted), elapsed_seconds=record['elapsed_seconds'])), flush=True)
        return 0
    except Exception as error:
        record.update(status='failed', error=str(error), elapsed_seconds=time.monotonic() - started)
        save(root / 'receipt.json', record)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
