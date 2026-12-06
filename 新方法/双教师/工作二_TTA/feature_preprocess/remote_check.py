#!/usr/bin/env python3
"""Run an explicitly supplied owned script on a800 using isolated Python."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--script', required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--timeout', type=int, default=60)
    parser.add_argument('--capture-json')
    args = parser.parse_args()
    source = Path(args.script).read_bytes()
    if hashlib.sha256(source).hexdigest() != args.sha256:
        raise ValueError('script differs from explicit expected SHA')
    command = 'env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 ' + shlex.quote(PYTHON) + ' -I -B -'
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', command],
                            input=source, capture_output=True, timeout=args.timeout)
    if args.capture_json:
        target = Path(args.capture_json)
        if target.exists():
            raise ValueError('fresh capture target required')
        value = dict(script_sha256=args.sha256, returncode=result.returncode,
                     stdout=result.stdout.decode('utf-8', errors='replace'),
                     stderr=result.stderr.decode('utf-8', errors='replace'))
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
    print(result.stdout.decode('utf-8', errors='replace'), end='')
    if result.stderr:
        print(result.stderr.decode('utf-8', errors='replace'), end='')
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
