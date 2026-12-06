#!/usr/bin/env python3
"""Pin public Point-SAM metadata without importing or executing external code."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


def fetch(url):
    request = Request(url, headers={'User-Agent': 'public-research-metadata/1.0'})
    with urlopen(request, timeout=30) as response:
        payload = response.read(8*1024*1024 + 1)
    if len(payload) > 8*1024*1024:
        raise RuntimeError('Metadata size limit exceeded')
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    requests = {
        'github_commit': 'https://api.github.com/repos/zyc00/Point-SAM/commits/main',
        'hf_model': 'https://huggingface.co/api/models/yuchen0187/Point-SAM?blobs=true',
    }
    data, records = {}, {}
    for name, url in requests.items():
        payload = fetch(url)
        (args.out_dir/(name+'.json')).write_bytes(payload)
        data[name] = json.loads(payload)
        records[name] = {'url': url, 'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload)}
    commit = data['github_commit']['sha']
    revision = data['hf_model']['sha']
    if len(commit) != 40 or len(revision) != 40:
        raise RuntimeError('Expected immutable 40-character revisions')
    weights = [item for item in data['hf_model']['siblings'] if item['rfilename'] == 'model.safetensors']
    if len(weights) != 1:
        raise RuntimeError('Expected unique safetensors model')
    model = weights[0]
    record = {
        'fetched_utc': datetime.now(timezone.utc).isoformat(),
        'github_repo': 'https://github.com/zyc00/Point-SAM',
        'github_commit': commit,
        'github_commit_time': data['github_commit']['commit']['committer']['date'],
        'hf_model': 'yuchen0187/Point-SAM',
        'hf_revision': revision,
        'model_file': model,
        'model_license_metadata': data['hf_model'].get('cardData', {}).get('license'),
        'model_url': 'https://huggingface.co/yuchen0187/Point-SAM/resolve/'+revision+'/model.safetensors',
        'requests': records,
        'downloaded_weights': False,
        'external_code_executed': False,
    }
    (args.out_dir/'identity.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
