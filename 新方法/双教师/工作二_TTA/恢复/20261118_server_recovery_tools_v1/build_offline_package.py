"""Build a fresh, checksum-verified offline recovery package from trusted local copies."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def copy_member(source, target, members, expected=None, remote_target=None, kind='local_copy'):
    actual = digest(source)
    if expected is not None and actual != expected:
        raise RuntimeError('checksum mismatch: ' + str(source))
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as src, target.open('xb') as dst:
        shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
    if digest(target) != actual:
        raise RuntimeError('copied bytes mismatch: ' + str(target))
    members.append({'source': str(source), 'package_path': str(target),
                    'bytes': target.stat().st_size, 'sha256': actual,
                    'remote_target': remote_target, 'kind': kind})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    workspace = Path(args.workspace).resolve()
    out = Path(args.out).resolve()
    if out.exists():
        raise RuntimeError('refuse existing recovery output: ' + str(out))
    out.mkdir(parents=True)
    artifacts = workspace / '实验记录' / '20261109_scannetpp_audit' / 'predictions_attempt1' / 'artifacts'
    manifest_path = artifacts / 'plans_v1' / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    ledger_path = artifacts / 'plans_v1' / 'source_ledger.json'
    if digest(ledger_path) != manifest['ledger_sha256']:
        raise RuntimeError('ledger checksum mismatch')
    ledger = json.loads(ledger_path.read_text(encoding='utf-8'))
    original_root = manifest['root']
    members, missing, source_requirements = [], [], []
    payload = out / 'payload' / 'raw_four_settings'
    fallback_sources = {'scannetpp_raw/runtime.py': workspace / 'feature_preprocess_registered' / 'runtime.py'}
    for relative, expected in manifest['code'].items():
        source = workspace / relative
        if not source.is_file():
            source = fallback_sources.get(relative, source)
        if source.is_file():
            copy_member(source, payload / 'bundle_v1' / relative, members, expected,
                        original_root + '/bundle_v1/' + relative, 'sealed_bundle_bytes')
        else:
            missing.append({'kind': 'sealed_bundle', 'path': original_root + '/bundle_v1/' + relative,
                            'sha256': expected, 'local_candidate': str(source)})
    for name in ('manifest.json', 'source_ledger.json'):
        source = artifacts / 'plans_v1' / name
        copy_member(source, payload / 'plans_v1' / name, members,
                    remote_target=original_root + '/plans_v1/' + name, kind='sealed_plan_bytes')
    protocol = artifacts / 'protocol_v1.md'
    copy_member(protocol, payload / 'protocol_v1.md', members, manifest['protocol_sha256'],
                original_root + '/protocol_v1.md', 'sealed_protocol_bytes')

    for key, entry in sorted(ledger['entries'].items()):
        summary = {name: entry.get(name) for name in (
            'dataset', 'shot', 'registration', 'checkpoint_path', 'checkpoint_sha256',
            'checkpoint_bytes', 'config_path', 'config_sha256', 'original_config_path',
            'data_root', 'repo_root', 'support_path', 'support_sha256',
            'registration_path', 'registration_sha256', 'source_sha256') if name in entry}
        summary['key'] = key
        summary['query_scenes_count'] = len(entry.get('query_scenes', entry.get('query_geometry', {})))
        source_requirements.append(summary)

    candidates = list((workspace / '实验记录' / '20261109_scannetpp_raw' / 'source_readonly_attempt1').glob('cfg_*.py'))
    known_configs = {digest(path): path for path in candidates}
    config_found = []
    for key, entry in sorted(ledger['entries'].items()):
        expected = entry.get('config_sha256')
        if expected in known_configs:
            source = known_configs[expected]
            target = payload / 'source_v1' / Path(entry['config_path']).name
            copy_member(source, target, members, expected, entry['config_path'], 'sealed_config_bytes')
            config_found.append(key)
        elif entry.get('config_path'):
            missing.append({'kind': 'config', 'key': key, 'path': entry['config_path'],
                            'sha256': expected, 'original_config_path': entry.get('original_config_path')})

    copied_artifact_count = 0
    for source in sorted((artifacts / 'runs').rglob('*')):
        if not source.is_file() or source.is_symlink():
            continue
        if source.suffix not in ('.json', '.npz', '.jsonl', '.txt'):
            continue
        if source.stat().st_size > 20 * 1024 * 1024:
            continue
        relative = source.relative_to(artifacts)
        copy_member(source, payload / relative, members,
                    remote_target=original_root + '/' + relative.as_posix(), kind='archived_run_artifact')
        copied_artifact_count += 1

    code_names = ('pipeline_revisit_20261112', 'selector_20261112', 'anchor_readout_20261111',
                  'raw_new_story_20261111', 'readout_objective_20261112')
    for directory in code_names:
        root = workspace / directory
        if not root.is_dir():
            continue
        for source in sorted(root.rglob('*')):
            if not source.is_file() or source.is_symlink():
                continue
            if source.suffix not in ('.py', '.sh', '.json', '.md') or source.stat().st_size > 2 * 1024 * 1024:
                continue
            if any(part in ('__pycache__', '.git', 'node_modules') for part in source.relative_to(root).parts):
                continue
            relative = source.relative_to(workspace)
            copy_member(source, out / 'local_code_snapshots' / relative, members,
                        kind='current_local_code_not_remote_identity_proof')

    save_json(out / 'required_sources.json', {'schema_version': 1, 'entries': source_requirements})
    save_json(out / 'unresolved_original_bytes.json', {'schema_version': 1, 'missing': missing})
    save_json(out / 'members.json', {'schema_version': 1, 'members': members,
              'warning': 'No remote files inspected or restored. Archived run directories can be partial; original seals do not prove package completeness.'})
    summary = {'status': 'offline_preparation_only_remote_authentication_blocked',
               'sealed_bundle_present': len(manifest['code']) - sum(m['kind'] == 'sealed_bundle' for m in missing),
               'sealed_bundle_expected': len(manifest['code']), 'configs_copied': config_found,
               'source_entries': len(source_requirements), 'archived_run_artifacts': copied_artifact_count,
               'package_members': len(members), 'payload_bytes': sum(m['bytes'] for m in members),
               'remote_original_root': original_root,
               'checkpoints_in_package': 0, 'raw_datasets_in_package': 0,
               'support_banks_in_package': 0, 'full_scene_predictions_in_package': 0}
    save_json(out / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
