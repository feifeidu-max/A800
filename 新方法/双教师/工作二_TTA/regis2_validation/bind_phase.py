#!/usr/bin/env python3
"""Create one immutable next-stage binding after checking the preceding seals."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_regis2_validation_20261108')
PROTOCOL_SHA = '014703f4e3237937b1e14c2fbc73610f69ac4be8c8ee69277a781222c6b6fa0d'
PLAN_SHA = '056ba3010b6755ace9be20628493c75c316bd2b0f274bd57a02bc20376cc334d'
WORKER_SHA = '6731dc125da576763bb05ff4e31352b6c6b3ba7a839739935346f6f6e6583816'
SUPPORT_WORKER_SHA = '7b10835075dfd94b5f142716cb5bf8d6a99fa0adf4c116b3337fa91190a79250'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def check_stage(directory, expected, name, stage):
    directory = Path(directory)
    require(directory.is_absolute() and not directory.is_symlink() and directory.resolve().parent == ROOT / 'runs',
            'expected direct non-symlink run directory')
    require(re.fullmatch(r'[0-9a-f]{64}', expected) is not None, 'explicit seal SHA required')
    path = directory / name
    require(not path.is_symlink() and sha(path) == expected, 'preceding stage seal differs from external expected SHA')
    seal, summary = read(path), read(directory / 'summary.json')
    require(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == stage
            and seal.get('query_labels_read') is False and summary.get('status') == 'completed'
            and summary.get('completed') is True and summary.get('engineering_passed') is True
            and summary.get(name.replace('.json', '_sha256')) == expected, 'preceding stage did not complete')
    for member, digest in seal['files'].items():
        require(re.fullmatch(r'[A-Za-z0-9_.-]+', member) is not None and not (directory / member).is_symlink(),
                'unsafe sealed member')
        require(sha(directory / member) == digest, 'preceding stage member changed: ' + member)
    require(sha(path) == expected, 'preceding seal changed during verification')
    return seal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('select', 'query'), required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--support-dir', required=True)
    parser.add_argument('--support-seal-sha256', required=True)
    parser.add_argument('--selection-dir')
    parser.add_argument('--selection-seal-sha256')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    require(not out.exists() and out.is_absolute() and ROOT in out.parents, 'fresh root-owned binding file required')
    require(sha(args.manifest) == args.manifest_sha256, 'manifest differs from explicit expected SHA')
    manifest = read(args.manifest)
    require(manifest.get('schema_version') == 1 and manifest.get('protocol_sha256') == PROTOCOL_SHA
            and manifest.get('plan_sha256') == PLAN_SHA and manifest.get('worker_sha256') == WORKER_SHA
            and manifest.get('support_worker_sha256') == SUPPORT_WORKER_SHA, 'code manifest identity')
    for path, digest in ((ROOT / 'code_v1/run.py', WORKER_SHA),
                         (ROOT / 'code_support_v1/build_support.py', SUPPORT_WORKER_SHA),
                         (ROOT / 'code_dispatch_v1/dispatch.py', manifest['dispatcher_sha256']),
                         (ROOT / 'protocol_v1.md', PROTOCOL_SHA), (ROOT / 'plans_v1/scene_plan.json', PLAN_SHA)):
        require(sha(path) == digest, 'fixed code or plan changed')
    support = check_stage(args.support_dir, args.support_seal_sha256, 'support_seal.json', 'full')
    require(support['inputs'].get('worker') == SUPPORT_WORKER_SHA
            and support['inputs'].get('protocol') == PROTOCOL_SHA and support.get('same_pass') is True,
            'support worker/protocol identity')
    value = dict(schema_version=1, next_stage=args.stage, manifest_sha256=args.manifest_sha256,
                 protocol_sha256=PROTOCOL_SHA, worker_sha256=WORKER_SHA, plan_sha256=PLAN_SHA,
                 support_dir=args.support_dir, support_seal_sha256=args.support_seal_sha256,
                 query_labels_read=False, model_forward_executed=False, fit_count=0)
    if args.stage == 'query':
        require(args.selection_dir is not None and args.selection_seal_sha256 is not None, 'query requires explicit selection')
        selection = check_stage(args.selection_dir, args.selection_seal_sha256, 'selection_seal.json', 'select')
        require(selection['inputs'].get('worker') == WORKER_SHA
                and selection['inputs'].get('protocol') == PROTOCOL_SHA
                and selection['inputs'].get('plan') == PLAN_SHA
                and selection['inputs'].get('support_seal') == args.support_seal_sha256, 'selection binding differs')
        value.update(selection_dir=args.selection_dir, selection_seal_sha256=args.selection_seal_sha256)
    else:
        require(args.selection_dir is None and args.selection_seal_sha256 is None, 'select cannot bind future selection')
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(binding=str(out), binding_sha256=sha(out), **value), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
