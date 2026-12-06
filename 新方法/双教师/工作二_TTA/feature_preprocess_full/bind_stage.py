#!/usr/bin/env python3
"""Bind externally expected completed full-validation stages without launching."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_full_20261108')
SELECT = '9c0de884c63a433cba0a17ccee0bedb8fbdc6e69c1d178153f38f802fd35dcfa'


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def bind(path, expected):
    need(re.fullmatch(r'[0-9a-f]{64}', expected or '') is not None and sha(path) == expected,
         'external SHA mismatch: ' + str(path))


def predecessor(value, expected, stage, seed, manifest):
    path = Path(value)
    need(path.parent == ROOT / 'runs' and re.fullmatch(stage + '_seed' + str(seed) + r'_attempt[1-9][0-9]*', path.name)
         and path.is_dir() and not path.is_symlink(), 'unexpected predecessor path')
    seal_path = path / 'prediction_seal.json'
    bind(seal_path, expected)
    seal = read(seal_path)
    inputs = seal.get('inputs', {})
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('stage') == stage and seal.get('seed') == seed
         and seal.get('selection_seal') == SELECT and seal.get('query_labels_read') is False
         and seal.get('evaluation_performed') is False and seal.get('no_full_probability_saved') is True
         and inputs.get('worker') == manifest['worker_sha256']
         and inputs.get('protocol') == manifest['protocol_sha256']
         and inputs.get('plan') == manifest['plan_sha256']
         and inputs.get('core') == manifest['core_sha256'] and inputs.get('selection_seal') == SELECT,
         'predecessor scientific identity')
    for member, expected_sha in seal['files'].items():
        need(re.fullmatch(r'[A-Za-z0-9_.-]+', member) is not None and member not in ('.', '..'), 'unsafe member')
        target = path / member
        need(target.is_file() and not target.is_symlink(), 'invalid predecessor member')
        bind(target, expected_sha)
    summary, job = read(path / 'summary.json'), read(ROOT / 'jobs' / (path.name + '.json'))
    need(summary.get('completed') is True and summary.get('engineering_passed') is True
         and summary.get('stage') == stage and summary.get('seed') == seed
         and summary.get('source_model_forward_executed') is True
         and summary.get('fit_count') == summary.get('temperature_fit_count') == 0
         and summary.get('prediction_seal_sha256') == expected, 'predecessor summary identity')
    need(job.get('status') == 'completed' and job.get('returncode') == 0
         and job.get('prediction_seal_sha256') == expected, 'predecessor job identity')
    bind(seal_path, expected)
    return seal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('first', 'second', 'evaluate'))
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    for key in ('smoke-dir', 'smoke-seal-sha256', 'first-dir', 'first-seal-sha256', 'second-dir', 'second-seal-sha256'):
        parser.add_argument('--' + key)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    manifest_path, out = Path(args.manifest), Path(args.out)
    need(manifest_path.parent == out.parent == ROOT / 'plans_v1'
         and not manifest_path.is_symlink() and not out.exists() and not out.is_symlink(), 'fresh plans_v1 binding required')
    bind(manifest_path, args.manifest_sha256)
    manifest = read(manifest_path)
    result = dict(schema_version=1, manifest_sha256=args.manifest_sha256)
    if args.stage in ('first', 'second'):
        need(args.smoke_dir and args.smoke_seal_sha256, 'smoke predecessor required')
        predecessor(args.smoke_dir, args.smoke_seal_sha256, 'smoke', 20261106, manifest)
        result.update(smoke_dir=args.smoke_dir, smoke_seal_sha256=args.smoke_seal_sha256)
    else:
        need(not args.smoke_dir and not args.smoke_seal_sha256, 'evaluate does not take smoke')
    if args.stage in ('second', 'evaluate'):
        need(args.first_dir and args.first_seal_sha256, 'first full predecessor required')
        predecessor(args.first_dir, args.first_seal_sha256, 'full', 20261106, manifest)
        result.update(first_dir=args.first_dir, first_seal_sha256=args.first_seal_sha256)
    else:
        need(not args.first_dir and not args.first_seal_sha256, 'first phase does not take first full')
    if args.stage == 'evaluate':
        need(args.second_dir and args.second_seal_sha256, 'second full predecessor required')
        predecessor(args.second_dir, args.second_seal_sha256, 'full', 20261107, manifest)
        result.update(second_dir=args.second_dir, second_seal_sha256=args.second_seal_sha256)
    else:
        need(not args.second_dir and not args.second_seal_sha256, 'prediction phase does not take second full')
    bind(manifest_path, args.manifest_sha256)
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(binding=str(out), binding_sha256=sha(out), automatic_launch=False)))


if __name__ == '__main__':
    main()
