#!/usr/bin/env python3
"""Inspect a downloaded weight as a ZIP and public HTTP metadata, without unpickling."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request
import zipfile


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--file', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    path, out = Path(args.file), Path(args.out)
    if out.exists():
        raise RuntimeError('Existing receipt retained')
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    value = dict(bytes=path.stat().st_size, sha256=h.hexdigest(), loaded_model=False)
    try:
        with zipfile.ZipFile(str(path)) as source:
            value['zip_members'] = len(source.infolist())
            value['zip_crc_bad_member'] = source.testzip()
            value['pickle_entries'] = [dict(name=m.filename, bytes=m.file_size) for m in source.infolist() if m.filename.endswith('data.pkl')]
    except zipfile.BadZipFile as error:
        value['zip_error'] = str(error)
    url = 'https://huggingface.co/facebook/sonata/resolve/df99897472c09f91ba9288da0a034aacffc0b010/sonata.pth'
    try:
        request = urllib.request.Request(url, method='HEAD')
        with urllib.request.urlopen(request, timeout=45) as response:
            value['head'] = {key: response.headers.get(key) for key in ('Content-Length', 'ETag', 'X-Linked-Size', 'X-Linked-Etag', 'X-Repo-Commit')}
            value['final_host'] = urllib.parse.urlparse(response.geturl()).hostname
    except Exception as error:
        value['head_error'] = str(error).split('?')[0]
    out.write_text(json.dumps(value, indent=2), encoding='utf-8')
    print(json.dumps(value))


if __name__ == '__main__':
    main()
