#!/usr/bin/env python3
"""Freeze one next-phase binding after externally rooted checks of saved stages."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_regis345_validation_20261108')


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def check_stage(directory, expected, name, stage, regis, inputs, seed=None):
    directory = Path(directory)
    need(directory.is_absolute() and not directory.is_symlink()
         and directory.resolve().parent == ROOT / 'runs'
         and directory.name.startswith('regis{}_'.format(regis)), 'unexpected run directory')
    need(re.fullmatch(r'[0-9a-f]{64}', expected) is not None, 'external seal digest required')
    path = directory / name
    need(not path.is_symlink() and sha(path) == expected, 'stage seal differs from external expected SHA')
    seal, summary = read(path), read(directory / 'summary.json')
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == stage
         and seal.get('query_labels_read') is False and summary.get('status') == 'completed'
         and summary.get('completed') is True and summary.get('engineering_passed') is True
         and summary.get('regis') == regis and summary.get(name.replace('.json', '_sha256')) == expected,
         'preceding stage did not complete')
    need(all(seal.get('inputs', {}).get(key) == value for key, value in inputs.items()), 'stage source identity differs')
    if seed is not None:
        need(seal.get('seed') == seed and summary.get('seed') == seed, 'stage inference seed differs')
    job = read(ROOT / 'jobs' / (directory.name + '.json'))
    need(job.get('status') == 'completed' and job.get('returncode') == 0, 'owned driver did not complete')
    for member, digest in seal['files'].items():
        need(re.fullmatch(r'[A-Za-z0-9_.-]+', member) is not None and not (directory / member).is_symlink(),
             'unsafe sealed member')
        need(sha(directory / member) == digest, 'sealed member differs: ' + member)
    need(sha(path) == expected, 'seal changed during verification')
    return seal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regis', type=int, choices=(3, 4, 5), required=True)
    parser.add_argument('--stage', choices=('select', 'query', 'evaluate'), required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--support-dir', required=True)
    parser.add_argument('--support-seal-sha256', required=True)
    parser.add_argument('--selection-dir')
    parser.add_argument('--selection-seal-sha256')
    parser.add_argument('--seed06-dir')
    parser.add_argument('--seed06-seal-sha256')
    parser.add_argument('--seed07-dir')
    parser.add_argument('--seed07-seal-sha256')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    need(out.is_absolute() and out.parent == ROOT / 'plans_v1' and not out.exists()
         and re.fullmatch(r'regis{}_binding_[A-Za-z0-9_-]+\.json'.format(args.regis), out.name) is not None,
         'fresh registration-specific binding required')
    need(sha(args.manifest) == args.manifest_sha256, 'manifest differs from external expected SHA')
    manifest = read(args.manifest)
    need(manifest.get('schema_version') == 1 and manifest.get('regis') == args.regis, 'manifest registration differs')
    ledger_path = ROOT / 'source_v1/source_ledger.json'
    need(sha(ledger_path) == manifest['source_ledger_sha256'], 'source ledger differs')
    ledger = read(ledger_path); entry = ledger['registrations'][str(args.regis)]
    need(ledger['protocol_sha256'] == manifest['protocol_sha256'] and entry['regis'] == args.regis
         and entry['shot'] == 5, 'source registration metadata differs')
    paths = {'protocol_sha256': ROOT / 'protocol_v1.md',
             'dispatcher_sha256': ROOT / 'code_dispatch_gpu1_v1/dispatch_gpu1.py',
             'supervisor_sha256': ROOT / 'supervision_gpu1_v1/supervise_gpu1.py',
             'support_worker_sha256': ROOT / 'gpu1_code_support_v1/build_support.py',
             'worker_sha256': ROOT / 'gpu1_code_v1/run.py',
             'plan_sha256': ROOT / 'plans_v1' / ('regis{}_scene_plan.json'.format(args.regis))}
    if args.stage == 'evaluate':
        paths['evaluator_sha256'] = ROOT / 'gpu1_code_evaluate_v1/evaluate.py'
    for key, path in paths.items():
        need(sha(path) == manifest[key], 'fixed code or plan differs: ' + key)
    support_inputs = dict(regis=args.regis, source_ledger=manifest['source_ledger_sha256'],
                          protocol=manifest['protocol_sha256'], worker=manifest['support_worker_sha256'],
                          config=entry['config_sha256'], checkpoint=entry['checkpoint_sha256'],
                          registration=entry['registration_sha256'])
    support = check_stage(args.support_dir, args.support_seal_sha256, 'support_seal.json', 'full',
                          args.regis, support_inputs)
    need(support.get('same_pass') is True, 'same-pass support required')
    value = dict(schema_version=1, regis=args.regis, next_stage=args.stage,
                 manifest_sha256=args.manifest_sha256, source_ledger_sha256=manifest['source_ledger_sha256'],
                 protocol_sha256=manifest['protocol_sha256'], plan_sha256=manifest['plan_sha256'],
                 worker_sha256=manifest['worker_sha256'], support_worker_sha256=manifest['support_worker_sha256'],
                 support_dir=args.support_dir, support_seal_sha256=args.support_seal_sha256,
                 query_labels_read=False, model_forward_executed=False, fit_count=0)
    selected_inputs = dict(regis=args.regis, source_ledger=value['source_ledger_sha256'], plan=value['plan_sha256'],
                           protocol=value['protocol_sha256'], worker=value['worker_sha256'],
                           support_seal=args.support_seal_sha256)
    if args.stage != 'select':
        need(args.selection_dir is not None and args.selection_seal_sha256 is not None, 'selection binding required')
        check_stage(args.selection_dir, args.selection_seal_sha256, 'selection_seal.json', 'select',
                    args.regis, selected_inputs, 20261106)
        value.update(selection_dir=args.selection_dir, selection_seal_sha256=args.selection_seal_sha256)
    else:
        need(args.selection_dir is None and args.selection_seal_sha256 is None, 'select cannot bind future selection')
    if args.stage == 'evaluate':
        pred_inputs = dict(selected_inputs, selection_seal=args.selection_seal_sha256)
        for prefix, seed in (('seed06', 20261106), ('seed07', 20261107)):
            directory, expected = getattr(args, prefix + '_dir'), getattr(args, prefix + '_seal_sha256')
            need(directory is not None and expected is not None, 'two full prediction bindings required')
            check_stage(directory, expected, 'prediction_seal.json', 'full', args.regis, pred_inputs, seed)
            value[prefix + '_dir'], value[prefix + '_seal_sha256'] = directory, expected
        value['evaluator_sha256'] = manifest['evaluator_sha256']
    else:
        need(all(getattr(args, key) is None for key in ('seed06_dir', 'seed07_dir', 'seed06_seal_sha256', 'seed07_seal_sha256')),
             'full prediction bindings are only allowed for evaluation')
    need(sha(args.manifest) == args.manifest_sha256 and sha(ledger_path) == manifest['source_ledger_sha256'],
         'manifest or ledger changed during binding')
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(binding=str(out), binding_sha256=sha(out), **value), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
