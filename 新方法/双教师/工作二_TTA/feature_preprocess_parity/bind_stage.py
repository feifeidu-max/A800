#!/usr/bin/env python3
"""Bind one completed diagnostic probe without requiring a positive parity verdict."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_parity_20261108')


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    d = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            d.update(block)
    return d.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def bind(path, expected):
    need(re.fullmatch(r'[0-9a-f]{64}', expected or '') and sha(path) == expected, 'external SHA differs: ' + str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--previous-dir', required=True)
    parser.add_argument('--previous-seal-sha256', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    manifest_path, previous, out = Path(args.manifest), Path(args.previous_dir), Path(args.out)
    need(manifest_path.parent == out.parent == ROOT / 'plans_v1' and not manifest_path.is_symlink()
         and not out.exists() and not out.is_symlink(), 'fresh plans binding required')
    need(previous.parent == ROOT / 'runs' and previous.is_dir() and not previous.is_symlink()
         and re.fullmatch(r'probe1_attempt[1-9][0-9]*', previous.name), 'first completed probe directory required')
    bind(manifest_path, args.manifest_sha256)
    manifest = read(manifest_path)
    seal_path = previous / 'probe_seal.json'
    bind(seal_path, args.previous_seal_sha256)
    seal = read(seal_path)
    need(seal.get('status') == 'sealed' and seal.get('stage') == 'parity' and seal.get('probe') == 1
         and isinstance(seal.get('parity_passed'), bool) and seal.get('query_labels_read') is False
         and seal['inputs']['worker'] == manifest['worker_sha256']
         and seal['inputs']['protocol'] == manifest['protocol_sha256'] and len(seal['files']) == 7,
         'completed probe identity')
    for member, digest in seal['files'].items():
        need(re.fullmatch(r'[A-Za-z0-9_.-]+', member) and member not in ('.', '..'), 'unsafe probe member')
        path = previous / member
        need(path.is_file() and not path.is_symlink(), 'probe member missing')
        bind(path, digest)
    summary, job = read(previous / 'summary.json'), read(ROOT / 'jobs' / (previous.name + '.json'))
    need(summary.get('completed') is True and summary.get('engineering_passed') is True
         and summary.get('probe_seal_sha256') == args.previous_seal_sha256
         and job.get('status') == 'completed' and job.get('returncode') == 0
         and job.get('probe_seal_sha256') == args.previous_seal_sha256, 'probe program incomplete')
    bind(seal_path, args.previous_seal_sha256)
    result = dict(schema_version=1, manifest_sha256=args.manifest_sha256,
                  previous_dir=str(previous), previous_seal_sha256=args.previous_seal_sha256)
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(binding=str(out), binding_sha256=sha(out), automatic_launch=False)))


if __name__ == '__main__':
    main()
