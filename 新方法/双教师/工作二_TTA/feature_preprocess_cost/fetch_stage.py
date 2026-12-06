#!/usr/bin/env python3
"""Fetch one externally bound cost result into a fresh isolated archive."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_cost_20261108'


def need(value, message):
    if not value:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--seal-sha256', required=True)
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    need(re.fullmatch(r'cost_round[12]_(?:source_with_features|raw|cl2)_attempt[1-9][0-9]*', args.run_name), 'unexpected run name')
    need(re.fullmatch(r'[0-9a-f]{64}', args.seal_sha256), 'external expected SHA required')
    out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh archive directory required')
    out.mkdir(parents=True, exist_ok=False)
    bundle = out / 'bundle.tar.gz'
    with bundle.open('xb') as stream:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800',
                                 'tar -czf - -C ' + ROOT + '/runs ' + args.run_name],
                                stdout=stream, stderr=subprocess.PIPE, timeout=120)
    if result.returncode:
        (out / 'transport_error.txt').write_bytes(result.stderr)
        raise RuntimeError('transport failed; partial archive preserved')
    need(bundle.stat().st_size <= 100_000_000, 'archive exceeds compressed bound')
    with tarfile.open(bundle, 'r:gz') as archive:
        members = {}
        for item in archive.getmembers():
            name = item.name.rstrip('/')
            if item.isdir() and name == args.run_name:
                continue
            parts = name.split('/')
            need(item.isfile() and len(parts) == 2 and parts[0] == args.run_name
                 and re.fullmatch(r'[A-Za-z0-9_.-]+', parts[1]) and parts[1] not in members
                 and item.size <= 50_000_000, 'unsafe archive member')
            members[parts[1]] = item
        need(len(members) <= 30 and sum(i.size for i in members.values()) <= 100_000_000, 'archive exceeds inventory bound')
        need('cost_seal.json' in members and 'summary.json' in members, 'completion missing')
        raw = archive.extractfile(members['cost_seal.json']).read()
        need(hashlib.sha256(raw).hexdigest() == args.seal_sha256, 'external seal differs')
        seal = json.loads(raw)
        summary = json.loads(archive.extractfile(members['summary.json']).read())
        need(seal.get('status') == 'sealed' and seal.get('query_labels_read') is False and len(seal['files']) == 12
             and summary.get('completed') is True and summary.get('engineering_passed') is True
             and summary.get('cost_seal_sha256') == args.seal_sha256, 'cost completion differs')
        files = seal['files']
        need(set(files) <= set(members) and set(members) <= set(files) | {'cost_seal.json', 'summary.json', 'run.json', 'progress.json'},
             'unexpected completed inventory')
        target = out / 'artifacts'
        target.mkdir(exist_ok=False)
        for name in sorted(members):
            data = archive.extractfile(members[name]).read()
            if name in files:
                need(hashlib.sha256(data).hexdigest() == files[name], 'member differs: ' + name)
            with (target / name).open('xb') as stream:
                stream.write(data)
    info = dict(run_name=args.run_name, cost_seal_sha256=args.seal_sha256, sealed_member_count=len(files),
                all_members_sha256_verified=True, query_labels_read=False, forward_executed_by_download=False)
    with (out / 'download.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(info, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
