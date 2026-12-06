#!/usr/bin/env python3
"""Freeze publicly referenced YOLOE assets for static inspection only."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

COMMIT = '40cd606cabdbe2b566d6f14a6b162c89206e9a1b'
REVISION = 'b584da188a198a2e6aa0e013d3fef6d55b212603'


def fetch(url, target, limit, size=None, expected=None):
    request = Request(url, headers={'User-Agent': 'fixed-public-semantic-probe/1.0'})
    digest, count = hashlib.sha256(), 0
    start = last = time.monotonic()
    partial = target.with_suffix(target.suffix+'.partial')
    with urlopen(request, timeout=45) as response, partial.open('xb') as stream:
        status, content_length = response.status, response.headers.get('Content-Length')
        while True:
            if time.monotonic()-start > 600:
                raise TimeoutError('Asset download exceeded budget')
            block = response.read(4*1024*1024)
            if not block:
                break
            count += len(block)
            if count > limit:
                raise RuntimeError('Asset exceeded size bound')
            stream.write(block)
            digest.update(block)
            if time.monotonic()-last > 20:
                print(json.dumps({'file': target.name, 'bytes': count, 'expected_bytes': size}), flush=True)
                last = time.monotonic()
    value = digest.hexdigest()
    if size is not None and count != size:
        raise RuntimeError('Size mismatch for '+target.name)
    if expected is not None and value != expected:
        raise RuntimeError('SHA mismatch for '+target.name)
    partial.rename(target)
    return {'url': url, 'bytes': count, 'sha256': value, 'http_status': status,
            'content_length': content_length, 'publisher_sha256_verified': expected is not None,
            'elapsed_seconds': time.monotonic()-start}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=Path, required=True)
    a = parser.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=False)
    result = {'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
              'github_commit': COMMIT, 'hf_revision': REVISION, 'files': {},
              'external_code_executed': False, 'pickle_loaded': False}
    try:
        meta_url = 'https://huggingface.co/api/models/jameslahm/yoloe/revision/'+REVISION+'?blobs=true'
        result['files']['hf_metadata.json'] = fetch(meta_url, a.out_dir/'hf_metadata.json', 4*1024*1024)
        meta = json.loads((a.out_dir/'hf_metadata.json').read_text())
        if meta['sha'] != REVISION or meta.get('gated') not in (False, None):
            raise RuntimeError('Unexpected revision or gated model')
        entries = [x for x in meta['siblings'] if x['rfilename'] == 'yoloe-11s-seg.pt']
        if len(entries) != 1:
            raise RuntimeError('Expected unique detector checkpoint')
        model = entries[0]
        expected = model.get('lfs', {}).get('sha256')
        if not expected or len(expected) != 64 or model.get('size') != 27803986:
            raise RuntimeError('Publisher detector identity unavailable')
        assets = (
            ('yoloe-11s-seg.pt', 'https://huggingface.co/jameslahm/yoloe/resolve/'+REVISION+'/yoloe-11s-seg.pt', 27803986, 27803986, expected),
            ('mobileclip_blt.pt', 'https://docs-assets.developer.apple.com/ml-research/datasets/mobileclip/mobileclip_blt.pt', 599214572, 599214572, None),
            ('source.zip', 'https://codeload.github.com/THU-MIG/yoloe/zip/'+COMMIT, 150*1024*1024, None, None),
        )
        for name, url, limit, size, expected_sha in assets:
            result['files'][name] = fetch(url, a.out_dir/name, limit, size, expected_sha)
        result['status'] = 'completed'
    except Exception as error:
        result['status'], result['error'] = 'failed', str(error)
        raise
    finally:
        (a.out_dir/'receipt.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
