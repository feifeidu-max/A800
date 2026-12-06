#!/usr/bin/env python3
"""Fetch a completed parity probe into a fresh directory using an external seal."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_parity_20261108'


def need(value, message):
    if not value:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=int, choices=(1, 2), required=True)
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--seal-sha256', required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    need(args.attempt > 0 and re.fullmatch(r'[0-9a-f]{64}', args.seal_sha256), 'invalid attempt or external seal')
    name = 'probe{}_attempt{}'.format(args.probe, args.attempt)
    out = args.out_dir.absolute()
    need(not out.exists(), 'fresh probe archive required')
    out.mkdir(parents=True, exist_ok=False)
    bundle = out / 'bundle.tar.gz'
    with bundle.open('xb') as stream:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800',
                                 'tar -czf - -C ' + ROOT + '/runs ' + name], stdout=stream, stderr=subprocess.PIPE, timeout=120)
    if result.returncode:
        (out / 'transport_error.txt').write_bytes(result.stderr)
        raise RuntimeError('probe transport failed; partial data preserved')
    need(bundle.stat().st_size <= 300_000_000, 'compressed probe exceeds bound')
    with tarfile.open(bundle, 'r:gz') as archive:
        members = {}
        for item in archive.getmembers():
            item_name = item.name.rstrip('/')
            if item.isdir() and item_name == name:
                continue
            parts = item_name.split('/')
            need(item.isfile() and len(parts) == 2 and parts[0] == name and re.fullmatch(r'[A-Za-z0-9_.-]+', parts[1])
                 and parts[1] not in members and item.size <= 180_000_000, 'unsafe probe archive member')
            members[parts[1]] = item
        need(len(members) <= 15 and sum(x.size for x in members.values()) <= 350_000_000, 'probe inventory exceeds bound')
        need('probe_seal.json' in members and 'summary.json' in members, 'probe completion metadata missing')
        raw = archive.extractfile(members['probe_seal.json']).read()
        need(hashlib.sha256(raw).hexdigest() == args.seal_sha256, 'external probe seal differs')
        seal = json.loads(raw)
        summary = json.loads(archive.extractfile(members['summary.json']).read())
        need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('probe') == args.probe
             and seal.get('stage') == 'parity' and seal.get('query_labels_read') is False
             and isinstance(seal.get('parity_passed'), bool) and summary.get('completed') is True
             and summary.get('engineering_passed') is True and summary.get('probe_seal_sha256') == args.seal_sha256,
             'probe identity or program completion differs')
        files = seal['files']
        need(set(files) == {'source.npz', 'raw.npz', 'final.npz', 'input_identity.json', 'runtime.json', 'trace.json', 'cost.json'}
             and set(files) <= set(members) and set(members) <= set(files) | {'probe_seal.json', 'summary.json', 'run.json', 'progress.json'},
             'probe file inventory differs')
        target = out / 'artifacts'
        target.mkdir(exist_ok=False)
        for member, info in sorted(members.items()):
            data = archive.extractfile(info).read()
            if member in files:
                need(hashlib.sha256(data).hexdigest() == files[member], 'probe member changed: ' + member)
            with (target / member).open('xb') as stream:
                stream.write(data)
    info = dict(probe=args.probe, run_name=name, probe_seal_sha256=args.seal_sha256, sealed_member_count=7,
                all_members_sha256_verified=True, parity_passed=seal['parity_passed'], query_labels_read=False,
                forward_executed_by_download=False)
    with (out / 'download.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(info, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
