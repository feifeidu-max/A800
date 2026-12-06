#!/usr/bin/env python3
"""Bind externally supplied completed preprocessing stages into a fresh phase file."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_shrinkage_discriminant_20261109')


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def bind(path, expected):
    need(re.fullmatch(r'[0-9a-f]{64}', expected or '') is not None and sha(path) == expected,
         'external SHA mismatch: ' + str(path))


def stage(root, name, expected, filename, manifest):
    need(root.parent == ROOT / 'runs' and re.fullmatch(re.escape(name) + r'_attempt[1-9][0-9]*', root.name),
         'unexpected predecessor directory')
    need(root.is_dir() and not root.is_symlink(), 'predecessor directory invalid')
    seal_path = root / filename
    bind(seal_path, expected)
    seal = read(seal_path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('stage') == name and seal.get('query_labels_read') is False,
         'predecessor seal identity')
    inputs = seal['inputs']
    need(inputs['core'] == manifest['core_sha256'] and inputs['worker'] == manifest['worker_sha256']
         and inputs['protocol'] == manifest['protocol_sha256'], 'predecessor code identity')
    for relative, digest in seal['files'].items():
        need(re.fullmatch(r'[A-Za-z0-9_.-]+', relative) and relative not in ('.', '..'), 'unsafe member')
        member = root / relative
        need(member.is_file() and not member.is_symlink(), 'invalid member')
        bind(member, digest)
    summary, job = read(root / 'summary.json'), read(ROOT / 'jobs' / (root.name + '.json'))
    key = filename.replace('.json', '_sha256')
    need(summary.get('completed') is True and summary.get('engineering_passed') is True
         and summary.get('stage') == name and summary.get(key) == expected,
         'predecessor completion identity')
    need(job.get('status') == 'completed' and job.get('returncode') == 0 and job.get(key) == expected,
         'predecessor job completion identity')
    bind(seal_path, expected)
    return seal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--selection-dir', required=True)
    parser.add_argument('--selection-seal-sha256', required=True)
    parser.add_argument('--prediction-dir')
    parser.add_argument('--prediction-seal-sha256')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    manifest_path, out = Path(args.manifest), Path(args.out)
    need(manifest_path.parent == out.parent == ROOT / 'plans_v1' and not manifest_path.is_symlink(),
         'plans_v1 paths required')
    need(not out.exists() and not out.is_symlink(), 'fresh phase binding required')
    bind(manifest_path, args.manifest_sha256)
    manifest = read(manifest_path)
    selected = stage(Path(args.selection_dir), 'select', args.selection_seal_sha256, 'selection_seal.json', manifest)
    result = dict(schema_version=1, manifest_sha256=args.manifest_sha256,
                  selection_dir=args.selection_dir, selection_seal_sha256=args.selection_seal_sha256)
    need(bool(args.prediction_dir) == bool(args.prediction_seal_sha256), 'prediction binding pair required')
    if args.prediction_dir:
        directory = Path(args.prediction_dir)
        name = directory.name.split('_attempt')[0]
        need(name in ('dev12', 'dev24'), 'development prediction stage required')
        prediction = stage(directory, name, args.prediction_seal_sha256, 'prediction_seal.json', manifest)
        need(prediction.get('selection_seal') == args.selection_seal_sha256
             and all(prediction['inputs'].get(k) == v for k, v in selected['inputs'].items()),
             'prediction selection identity')
        result.update(prediction_dir=args.prediction_dir, prediction_seal_sha256=args.prediction_seal_sha256)
    bind(manifest_path, args.manifest_sha256)
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(binding=str(out), binding_sha256=sha(out), automatic_launch=False)))


if __name__ == '__main__':
    main()
