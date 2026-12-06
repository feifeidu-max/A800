#!/usr/bin/env python3
"""Recover a truncated public weight into a new file and require the official SHA."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.request
import zipfile

SIZE = 434008287
EXPECTED = 'c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50'
URL = 'https://huggingface.co/facebook/sonata/resolve/df99897472c09f91ba9288da0a034aacffc0b010/sonata.pth'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--previous', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    old, out = Path(args.previous), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise RuntimeError('New empty recovery directory required')
    previous_sha, start = sha(old), old.stat().st_size
    if not 0 < start < SIZE:
        raise RuntimeError('Previous size is not a truncated model')
    record = dict(status='running', previous_sha256=previous_sha, previous_bytes=start,
                  expected_bytes=SIZE, expected_sha256=EXPECTED, model_loaded=False)
    target = out / 'sonata.pth'
    try:
        request = urllib.request.Request(URL, headers={'Range': 'bytes={}-'.format(start), 'Accept-Encoding': 'identity'})
        with urllib.request.urlopen(request, timeout=60) as response:
            status = response.status
            if status == 206:
                expected_range = 'bytes {}-{}/{}'.format(start, SIZE-1, SIZE)
                if response.headers.get('Content-Range') != expected_range:
                    raise RuntimeError('Unexpected byte-range response')
                shutil.copyfile(old, target)
                mode, record['mode'] = 'ab', 'range_recovery_into_new_copy'
            elif status == 200:
                mode, record['mode'] = 'xb', 'server_ignored_range_full_download_new_file'
            else:
                raise RuntimeError('Unexpected HTTP status')
            record['http_status'] = status
            with target.open(mode) as stream:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    stream.write(block)
                    if stream.tell() > SIZE:
                        raise RuntimeError('Oversized model response')
                stream.flush()
                os.fsync(stream.fileno())
        actual = sha(target)
        record.update(bytes=target.stat().st_size, sha256=actual)
        if target.stat().st_size != SIZE or actual != EXPECTED:
            raise RuntimeError('Recovered file does not match official size and SHA256')
        with zipfile.ZipFile(str(target)) as archive:
            if archive.testzip() is not None:
                raise RuntimeError('Model ZIP CRC mismatch')
            record['zip_members'] = len(archive.infolist())
        if sha(old) != previous_sha:
            raise RuntimeError('Previous failed download changed')
        record['status'] = 'completed'
    except Exception as error:
        record.update(status='failed', error=str(error))
    (out / 'receipt.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(record), flush=True)
    return 0 if record['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
