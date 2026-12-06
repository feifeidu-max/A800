#!/usr/bin/env python3
"""Download immutable public Point-SAM assets; verify before any later use."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

COMMIT = '25f4fd9675479f3c951e830771595855ff7ed466'
REVISION = 'fb2cd5cd8047e3681491d82fc41b880a9a914fc8'
MODEL_BYTES = 1244245632
MODEL_SHA = 'bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2'


def download(url, target, limit, deadline, expected_size=None, expected_sha=None):
    request = Request(url, headers={'User-Agent': 'fixed-public-research-asset/1.0'})
    digest, count = hashlib.sha256(), 0
    partial = target.with_suffix(target.suffix+'.partial')
    last = time.monotonic()
    with urlopen(request, timeout=60) as response, partial.open('xb') as stream:
        status = response.status
        content_length = response.headers.get('Content-Length')
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError('Asset wall budget exceeded')
            chunk = response.read(4*1024*1024)
            if not chunk:
                break
            count += len(chunk)
            if count > limit:
                raise RuntimeError('Asset size limit exceeded')
            digest.update(chunk)
            stream.write(chunk)
            if time.monotonic()-last > 20:
                print(json.dumps({'file': target.name, 'bytes': count, 'expected': expected_size}), flush=True)
                last = time.monotonic()
    actual = digest.hexdigest()
    record = dict(url=url, http_status=status, content_length=content_length, bytes=count, sha256=actual)
    if expected_size is not None and count != expected_size:
        raise RuntimeError('Asset size mismatch: '+json.dumps(record))
    if expected_sha is not None and actual != expected_sha:
        raise RuntimeError('Asset SHA mismatch: '+json.dumps(record))
    partial.rename(target)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    receipt = dict(started_utc=datetime.now(timezone.utc).isoformat(), status='running',
                   github_commit=COMMIT, hf_revision=REVISION, files={}, executed=False)
    try:
        url = 'https://huggingface.co/yuchen0187/Point-SAM/resolve/'+REVISION+'/model.safetensors'
        receipt['files']['model.safetensors'] = download(url, args.out_dir/'model.safetensors',
            MODEL_BYTES, started+900, MODEL_BYTES, MODEL_SHA)
        url = 'https://codeload.github.com/zyc00/Point-SAM/zip/'+COMMIT
        receipt['files']['source.zip'] = download(url, args.out_dir/'source.zip',
            100*1024*1024, started+900)
        receipt['status'] = 'completed'
    except Exception as error:
        receipt['status'] = 'failed'
        receipt['error'] = str(error)
        raise
    finally:
        receipt['elapsed_seconds'] = time.monotonic()-started
        (args.out_dir/'receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
        print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    main()
