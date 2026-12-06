#!/usr/bin/env python3
"""Bind one completed cost arm by an external seal hash, without launching."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_cost_20261108')
ORDER = ((1, 'source_with_features'), (1, 'raw'), (1, 'cl2'), (2, 'cl2'), (2, 'raw'), (2, 'source_with_features'))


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
    return json.loads(path.read_text(encoding='utf-8'))


def bind(path, expected):
    need(re.fullmatch(r'[0-9a-f]{64}', expected or '') and sha(path) == expected,
         'external digest differs: ' + str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round', type=int, required=True, choices=(1, 2))
    parser.add_argument('--arm', required=True, choices=('source_with_features', 'raw', 'cl2'))
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--previous-dir', required=True)
    parser.add_argument('--previous-seal-sha256', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    position = ORDER.index((args.round, args.arm))
    need(position > 0, 'first cost arm needs no preceding binding')
    prior_round, prior_arm = ORDER[position - 1]
    manifest_path, previous, out = Path(args.manifest), Path(args.previous_dir), Path(args.out)
    need(manifest_path.parent == out.parent == ROOT / 'plans_v1' and not manifest_path.is_symlink()
         and not out.exists() and not out.is_symlink(), 'fresh plans binding required')
    need(previous.parent == ROOT / 'runs' and previous.is_dir() and not previous.is_symlink()
         and re.fullmatch('cost_round' + str(prior_round) + '_' + prior_arm + r'_attempt[1-9][0-9]*', previous.name),
         'wrong previous cost stage')
    bind(manifest_path, args.manifest_sha256)
    manifest = read(manifest_path)
    seal_path = previous / 'cost_seal.json'
    bind(seal_path, args.previous_seal_sha256)
    seal = read(seal_path)
    need(seal.get('status') == 'sealed' and seal.get('arm') == prior_arm and seal.get('round') == prior_round
         and seal.get('seed') == 20261106 and seal.get('query_labels_read') is False
         and seal['inputs']['worker'] == manifest['worker_sha256']
         and seal['inputs']['protocol'] == manifest['protocol_sha256'] and len(seal['files']) == 12,
         'previous cost identity')
    for name, expected in seal['files'].items():
        need(re.fullmatch(r'[A-Za-z0-9_.-]+', name) and name not in ('.', '..'), 'unsafe cost member')
        target = previous / name
        need(target.is_file() and not target.is_symlink(), 'cost member missing')
        bind(target, expected)
    summary, job = read(previous / 'summary.json'), read(ROOT / 'jobs' / (previous.name + '.json'))
    need(summary.get('completed') is True and summary.get('engineering_passed') is True
         and summary.get('cost_seal_sha256') == args.previous_seal_sha256
         and summary.get('source_model_forward_executed') is True
         and summary.get('fit_count') == summary.get('temperature_fit_count') == 0,
         'previous cost completion')
    need(job.get('status') == 'completed' and job.get('returncode') == 0
         and job.get('cost_seal_sha256') == args.previous_seal_sha256, 'previous cost job incomplete')
    bind(seal_path, args.previous_seal_sha256)
    bind(manifest_path, args.manifest_sha256)
    result = dict(schema_version=1, manifest_sha256=args.manifest_sha256,
                  previous_dir=str(previous), previous_seal_sha256=args.previous_seal_sha256)
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(binding=str(out), binding_sha256=sha(out), automatic_launch=False)))


if __name__ == '__main__':
    main()
