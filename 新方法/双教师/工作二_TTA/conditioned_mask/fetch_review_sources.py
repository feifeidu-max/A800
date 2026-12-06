#!/usr/bin/env python3
"""Fetch a fixed, bounded set of official text sources for static review only."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

COMMIT = '25f4fd9675479f3c951e830771595855ff7ed466'
FILES = (
    'README.md', 'LICENSE', '.gitmodules', 'setup.py',
    'configs/large.yaml', 'configs/model/default.yaml',
    'pc_sam/build_model.py', 'pc_sam/model/pc_sam.py',
    'pc_sam/model/prompt_encoder.py', 'pc_sam/model/mask_decoder.py',
    'pc_sam/model/pc_encoder.py', 'pc_sam/model/common.py',
    'pc_sam/model/transformer.py', 'pc_sam/utils/torch_utils.py',
    'demo/app.py',
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    records = {}
    for name in FILES:
        url = 'https://raw.githubusercontent.com/zyc00/Point-SAM/'+COMMIT+'/'+name
        try:
            request = Request(url, headers={'User-Agent': 'public-static-review/1.0'})
            with urlopen(request, timeout=20) as response:
                content = response.read(1024*1024 + 1)
            if len(content) > 1024*1024:
                raise RuntimeError('Text size limit exceeded')
            content.decode('utf-8')
            target = args.out_dir/name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            records[name] = {'status': 'downloaded', 'sha256': hashlib.sha256(content).hexdigest(),
                             'bytes': len(content), 'url': url}
        except HTTPError as error:
            if error.code != 404:
                raise
            records[name] = {'status': 'not_found', 'http_status': 404, 'url': url}
    result = {'commit': COMMIT, 'executed': False, 'files': records}
    (args.out_dir/'receipt.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
