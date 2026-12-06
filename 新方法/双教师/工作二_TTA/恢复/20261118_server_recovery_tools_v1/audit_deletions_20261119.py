"""Read-only audit: compare sealed expectations with what currently exists.

Does not open query labels, execute configs, load models or start GPU work.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
ORIGINAL = ROOT / 'repo/dual_teacher_v4/work2_raw_four_settings_20261109'
PUBLIC = {'/datasets/public/ScanNet200': '/chencen005/server_management/datasets/public/ScanNet200',
          '/datasets/public/ScanNetpp': '/chencen005/server_management/datasets/public/ScanNetpp'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check(path, want_sha=None, want_bytes=None, do_hash=False):
    p = Path(path)
    row = {'path': str(p), 'exists': p.exists(), 'is_file': p.is_file()}
    if not row['is_file']:
        return row
    row['bytes'] = p.stat().st_size
    if want_bytes is not None:
        row['bytes_match'] = row['bytes'] == want_bytes
    if do_hash and want_sha:
        row['sha256_match'] = sha(p) == want_sha
    return row


def tree_counts(path, suffixes=('.npz', '.json')):
    p = Path(path)
    result = {'exists': p.is_dir()}
    if not p.is_dir():
        return result
    files = [x for x in p.rglob('*') if x.is_file()]
    result['files'] = len(files)
    result['bytes'] = sum(x.stat().st_size for x in files)
    for suffix in suffixes:
        result['count' + suffix] = sum(1 for x in files if x.suffix == suffix)
    return result


report = {'mode': 'read_only_deletion_audit', 'query_labels_opened': False,
          'checkpoints_hashed': 0, 'missing': [], 'warnings': []}
mapped = json.loads((ROOT / 'execution_v1/plans_v1/source_ledger.json').read_text())
original = json.loads((ORIGINAL / 'plans_v1/source_ledger.json').read_text())

report['sources'] = {}
for key, entry in sorted(mapped['entries'].items()):
    row = {'checkpoint': check(entry['checkpoint_path'], entry['checkpoint_sha256'],
                              entry['checkpoint_bytes'], do_hash=True),
           'config': check(entry['config_path'], entry['config_sha256'], do_hash=True),
           'original_config': check(entry['original_config_path'], entry['config_sha256'], do_hash=True),
           'support': check(entry['support_path'], entry['support_sha256'], do_hash=False),
           'training_split': {}}
    report['checkpoints_hashed'] += 1 if row['checkpoint'].get('sha256_match') else 0
    source_root = ROOT / 'repo'
    row['source_files'] = {rel: check(source_root / rel, digest, do_hash=False)
                           for rel, digest in entry['source_sha256'].items()}
    data = Path(PUBLIC.get(entry['data_root'], entry['data_root']))
    split = 'train' if entry['dataset'] == 'sc200' else 'train_grid1mm_chunk6x6_stride3x3'
    row['training_split'] = {'path': str(data / split), 'scenes': sum(
        1 for x in (data / split).iterdir() if x.is_dir()) if (data / split).is_dir() else 0}
    scene_ok = 0
    for scene in entry['query_scenes']:
        for kind in ('coord', 'color', 'normal'):
            ident = entry['query_geometry'][scene][kind]
            path = data / 'val' / scene / (kind + '.npy')
            if path.is_file() and path.stat().st_size == ident['bytes']:
                scene_ok += 1
    row['query_geometry_present'] = scene_ok
    row['query_geometry_expected'] = 3 * len(entry['query_scenes'])
    report['sources'][key] = row
    for name in ('checkpoint', 'config', 'original_config', 'support'):
        if not row[name]['is_file']:
            report['missing'].append({'kind': name, 'key': key, 'path': row[name]['path']})
        elif name in ('checkpoint', 'config', 'original_config') and not row[name].get('sha256_match'):
            report['missing'].append({'kind': name + '_sha_mismatch', 'key': key, 'path': row[name]['path']})

report['sealed_bundle'] = {'expected': len(json.loads((ORIGINAL / 'plans_v1/manifest.json').read_text())['code'])}
report['sealed_bundle']['present_hash_match'] = sum(
    1 for row in report['sources'].values() for item in row['source_files'].values()
    if item['is_file'] and item.get('exists'))
manifest = json.loads((ORIGINAL / 'plans_v1/manifest.json').read_text())
report['sealed_code_files'] = {rel: check(ORIGINAL / 'bundle_v1' / rel, digest, do_hash=True)
                               for rel, digest in manifest['code'].items()}
report['sealed_code_ok'] = sum(1 for x in report['sealed_code_files'].values() if x.get('sha256_match'))
for rel, row in report['sealed_code_files'].items():
    if not row.get('sha256_match'):
        report['missing'].append({'kind': 'sealed_code', 'path': str(ORIGINAL / 'bundle_v1' / rel)})

runs = ORIGINAL / 'runs'
run_dirs = sorted(x.name for x in runs.iterdir() if x.is_dir()) if runs.is_dir() else []
report['sealed_runs'] = {'count': len(run_dirs), 'names': run_dirs,
                         'with_predictions': 0, 'with_bank': 0, 'with_seal': 0}
if runs.is_dir():
    for name in run_dirs:
        d = runs / name
        report['sealed_runs']['with_predictions'] += 1 if (d / 'predictions').is_dir() else 0
        report['sealed_runs']['with_bank'] += 1 if (d / 'bank.npz').is_file() else 0
        report['sealed_runs']['with_seal'] += 1 if (d / 'seal.json').is_file() else 0

experiments = {}
for name in ('work2_anchor_readout_20261111_v1', 'work2_decision_repair_20261111_v2',
             'work2_selector_20261112_v1', 'work2_readout_objective_20261112_v1',
             'work2_pipeline_revisit_20261112_v1'):
    base = Path('/chencen005/users/duqifei') / name
    row = {'exists': base.is_dir(), 'children': sorted(x.name for x in base.iterdir()) if base.is_dir() else []}
    for folder in ('runs', 'dumps', 'features'):
        row[folder] = tree_counts(base / folder)
    experiments[name] = row
report['experiments'] = experiments

paths = {}
for path in ('/datasets/public', '/duqifei/duqifei/fewshot/HOP3D',
             '/duqifei/duqifei/.conda/envs/pointcept/bin/python', ROOT,
             ROOT / 'envs/pointcept/bin/python', ROOT / 'toolchains/cuda-11.8/bin/nvcc',
             Path('/chencen005/users/duqifei/from_home/fewshot/HOP3D'),
             Path('/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp')):
    p = Path(path)
    paths[str(p)] = {'exists': p.exists() or p.is_symlink(), 'is_symlink': p.is_symlink(),
                     'target': str(p.resolve()) if p.exists() else None}
report['paths'] = paths

reports = {}
for name in ('install_core_progress.json', 'install_core_done.json', 'strict_load_students_complete.json',
             'data_identity_verified.json', 'extension_assets_downloaded.json',
             'install_core_launch.json', 'strict_load_progress.json'):
    path = ROOT / 'reports' / name
    reports[name] = {'exists': path.is_file()}
    if path.is_file():
        value = json.loads(path.read_text())
        reports[name]['keys'] = list(value) if isinstance(value, dict) else 'list'
        reports[name]['tail'] = json.dumps(value, ensure_ascii=False)[-900:]
report['recovery_reports'] = reports

env = ROOT / 'envs/pointcept/lib/python3.8/site-packages'
report['env_packages'] = sorted(x.name for x in env.iterdir()
                                if x.name.endswith(('.dist-info', '.egg-info'))) if env.is_dir() else []
report['env_package_count'] = len(report['env_packages'])
backup = ROOT / 'backups/sc200_k5_original_archive_restore_v1'
report['sc200_backup'] = tree_counts(backup)
print(json.dumps(report, ensure_ascii=False, indent=2))
