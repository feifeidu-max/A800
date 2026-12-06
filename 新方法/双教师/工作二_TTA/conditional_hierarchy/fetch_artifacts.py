#!/usr/bin/env python3
"""Download pinned public N12 artifacts without importing their code."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

WHEEL_SHA = 'b7cf7c504d94bd6e4099ecd22ff7b20b1e6ea580f6e0761f3c1bd0b705b3a797'
MODEL_SHA = 'f5bae1d31181a1bb4ab8e97d2a5e62a504e856f23b4ea62c7fcc2f8eec4995b6'
REVISION = 'eaf789a9b25ee8486d6f48997ba076f850bbc30b'
MODEL_URL = 'https://huggingface.co/jingang/TabICL-clf/resolve/'+REVISION+'/tabicl-classifier-v1-0208.ckpt'


def fetch(url, path, expected):
    digest = hashlib.sha256(); size = 0
    with urllib.request.urlopen(url, timeout=45) as response, path.open('xb') as stream:
        for block in iter(lambda: response.read(1048576), b''):
            stream.write(block); digest.update(block); size += len(block)
    if digest.hexdigest() != expected: raise ValueError('Pinned artifact SHA mismatch')
    return dict(url=url, file=path.name, sha256=digest.hexdigest(), bytes=size)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--out-dir', required=True); args = parser.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=False)
    with urllib.request.urlopen('https://pypi.org/pypi/tabicl/0.1.3/json', timeout=30) as response:
        info = json.load(response)
    wheels = [item for item in info['urls'] if item['packagetype'] == 'bdist_wheel' and item['digests']['sha256'] == WHEEL_SHA]
    if len(wheels) != 1: raise ValueError('Expected unique official wheel')
    item = wheels[0]; records = [fetch(item['url'], out/item['filename'], WHEEL_SHA)]
    with zipfile.ZipFile(out/item['filename']) as archive:
        names = archive.namelist()
        if any(n.startswith('/') or '..' in Path(n).parts for n in names): raise ValueError('Unsafe wheel member')
        metadata = next(n for n in names if n.endswith('.dist-info/METADATA'))
        text = archive.read(metadata).decode('utf-8')
        with (out/'wheel_metadata.txt').open('x', encoding='utf-8') as stream: stream.write(text)
    records.append(fetch(MODEL_URL, out/'tabicl-classifier-v1-0208.ckpt', MODEL_SHA))
    result = dict(artifacts=records, package_version='0.1.3', source_commit='c4cd0d02feef7a8440bd7f656aa8f356a6ce0982',
        checkpoint_revision=REVISION, wheel_members=names, imports_executed=False, model_loaded=False)
    with (out/'download_receipt.json').open('x', encoding='utf-8') as stream: json.dump(result, stream, indent=2)
    print(json.dumps(records), flush=True)


if __name__ == '__main__': main()
