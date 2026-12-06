"""Read-only remote inventory for the frozen inference experiment assets.

Run using python -I -B. This script does not import checkpoints, execute configs,
read query labels, repair paths, remove files, or start GPU computation.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inspect_file(path, expected_sha=None, expected_bytes=None, hash_file=False):
    path = Path(path)
    result = {'path': str(path), 'exists': path.exists(), 'symlink': path.is_symlink()}
    try:
        result['is_file'] = path.is_file()
        if not result['is_file']:
            result['status'] = 'missing_or_not_file'
            return result
        stat = path.stat()
        result.update(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        if expected_bytes is not None:
            result['expected_bytes'] = expected_bytes
            result['bytes_match'] = stat.st_size == expected_bytes
        if expected_sha:
            result['expected_sha256'] = expected_sha
        if hash_file:
            result['sha256'] = sha256(path)
            if expected_sha:
                result['sha256_match'] = result['sha256'] == expected_sha
        result['status'] = 'checked'
    except (OSError, RuntimeError) as error:
        result['status'] = 'error'
        result['error'] = str(error)
    return result


def npy_geometry_header(path):
    """Read just the NPY header; no array elements or labels are read."""
    import ast
    import struct
    with path.open('rb') as stream:
        magic = stream.read(8)
        if magic[:6] != b'\x93NUMPY':
            raise ValueError('not a NPY file')
        version = magic[6:]
        if version == b'\x01\x00':
            length = struct.unpack('<H', stream.read(2))[0]
            encoding = 'latin1'
        elif version in (b'\x02\x00', b'\x03\x00'):
            length = struct.unpack('<I', stream.read(4))[0]
            encoding = 'utf-8' if version == b'\x03\x00' else 'latin1'
        else:
            raise ValueError('unsupported NPY header version')
        if length > 65536:
            raise ValueError('oversized header')
        return ast.literal_eval(stream.read(length).decode(encoding))


def probe_command(command):
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                universal_newlines=True, timeout=20, check=False)
        return {'command': command, 'returncode': result.returncode,
                'stdout': result.stdout[:12000], 'stderr': result.stderr[:3000]}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'command': command, 'error': str(error)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ledger')
    parser.add_argument('--manifest')
    parser.add_argument('--hash', choices=('none', 'core', 'all-geometry'), default='core')
    parser.add_argument('--out', default='')
    args = parser.parse_args()
    if args.out and Path(args.out).exists():
        raise RuntimeError('refuse existing output')
    ledger_path, manifest_path = Path(args.ledger) if args.ledger else None, Path(args.manifest) if args.manifest else None
    if ledger_path is None or manifest_path is None:
        embedded = json.load(sys.stdin)
        ledger, manifest = embedded['ledger'], embedded['manifest']
        ledger_digest, manifest_digest = embedded.get('ledger_sha256'), embedded.get('manifest_sha256')
    else:
        ledger = json.loads(ledger_path.read_text(encoding='utf-8'))
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        ledger_digest, manifest_digest = sha256(ledger_path), sha256(manifest_path)
    original_root = manifest['root']
    report = {'schema_version': 1, 'mode': 'read_only_inventory',
              'hash_mode': args.hash, 'host': probe_command(['hostname']),
              'filesystem': probe_command(['df', '-h', '/duqifei', '/chencen005', '/datasets/public']),
              'mounts': probe_command(['findmnt', '-T', '/chencen005']),
              'manifest_sha256': manifest_digest,
              'ledger_sha256': ledger_digest,
              'ledger_hash_matches_manifest': ledger_digest == manifest['ledger_sha256'],
              'source_checkout_probe': {path: {'exists': Path(path).exists(), 'resolved': str(Path(path).resolve())}
                  for path in ('/duqifei/duqifei/fewshot/HOP3D', '/chencen005/users/duqifei/from_home/fewshot/HOP3D')},
              'core_files': [], 'source_entries': {}, 'datasets': {}, 'experiment_roots': {}}
    do_core_hash = args.hash != 'none'
    for relative, expected in sorted(manifest['code'].items()):
        report['core_files'].append(inspect_file(Path(original_root) / 'bundle_v1' / relative,
                                                expected, hash_file=do_core_hash))
    dataset_specs = {}
    for key, entry in sorted(ledger['entries'].items()):
        info = {}
        for field, hash_field, bytes_field in (
            ('checkpoint_path', 'checkpoint_sha256', 'checkpoint_bytes'),
            ('config_path', 'config_sha256', None),
            ('support_path', 'support_sha256', None),
            ('registration_path', 'registration_sha256', None)):
            if entry.get(field):
                info[field] = inspect_file(entry[field], entry.get(hash_field),
                                           entry.get(bytes_field) if bytes_field else None,
                                           hash_file=do_core_hash)
        if entry.get('original_config_path'):
            info['original_config_path'] = inspect_file(entry['original_config_path'], hash_file=False)
        # Other source files are identities recorded by the sealed ledger.
        config_file = Path(entry['config_path'])
        source_roots = [ancestor for ancestor in config_file.parents if (ancestor / 'pointcept').is_dir()]
        source_root = source_roots[0] if source_roots else config_file.parents[3]
        info['source_root_candidate'] = str(source_root)
        info['source_sha256'] = [inspect_file(source_root / relative, expected, hash_file=do_core_hash)
                                 for relative, expected in sorted(entry.get('source_sha256', {}).items())]
        if entry.get('already_completed'):
            info['already_completed_reference'] = entry.get('completed_reference', entry.get('completed_runs'))
        report['source_entries'][key] = info
        data_root = entry.get('data_root')
        if data_root and data_root not in dataset_specs:
            dataset_specs[data_root] = entry
    for data_root, entry in sorted(dataset_specs.items()):
        root = Path(data_root)
        value = {'path': str(root), 'exists': root.exists(), 'resolved': str(root.resolve()),
                 'splits': {}, 'query_geometry': [], 'label_presence': [], 'train_header_sample': []}
        for split in ('train', 'val'):
            path = root / split
            value['splits'][split] = {'exists': path.is_dir(),
                'directories': sum(child.is_dir() for child in path.iterdir()) if path.is_dir() else 0}
        for scene, kinds in sorted(entry.get('query_geometry', {}).items()):
            for kind, identity in sorted(kinds.items()):
                if kind not in ('coord', 'color', 'normal'):
                    continue
                value['query_geometry'].append(inspect_file(root / 'val' / scene / (kind + '.npy'),
                    identity.get('sha256'), identity.get('bytes'), hash_file=args.hash == 'all-geometry'))
            label = root / 'val' / scene / ('segment200.npy' if entry.get('dataset') == 'sc200' else 'segment.npy')
            # Labels are only stat'ed to test availability, never opened/read.
            value['label_presence'].append({'path': str(label), 'is_file': label.is_file()})
        train = root / 'train'
        if train.is_dir():
            for scene_path in sorted(path for path in train.iterdir() if path.is_dir())[:3]:
                path = scene_path / 'coord.npy'
                header = {'path': str(path), 'exists': path.is_file()}
                if path.is_file():
                    try:
                        header['header'] = npy_geometry_header(path)
                    except (OSError, ValueError, SyntaxError) as error:
                        header['error'] = str(error)
                value['train_header_sample'].append(header)
        report['datasets'][data_root] = value
    known_roots = [original_root,
        '/chencen005/users/duqifei/work2_pipeline_revisit_20261112_v1',
        '/chencen005/users/duqifei/work2_anchor_readout_20261111_v1',
        '/chencen005/users/duqifei/work2_selector_20261112_v1',
        '/chencen005/users/duqifei/work2_decision_repair_20261111_v2',
        '/duqifei/duqifei/.conda/envs/pointcept/bin/python']
    for raw_path in known_roots:
        path = Path(raw_path)
        info = {'exists': path.exists(), 'resolved': str(path.resolve()), 'is_dir': path.is_dir()}
        if path.is_dir():
            info['children'] = sorted(child.name for child in path.iterdir())[:100]
            runs = path / 'runs'
            if runs.is_dir():
                info['runs'] = []
                for run in sorted(child for child in runs.iterdir() if child.is_dir()):
                    run_info = {'name': run.name, 'seal_exists': (run / 'seal.json').is_file(),
                                'bank_exists': (run / 'bank.npz').is_file(),
                                'models_exists': (run / 'models.npz').is_file(),
                                'report_exists': (run / 'report.json').is_file()}
                    pred = run / 'predictions'
                    run_info['prediction_npz_count'] = sum(1 for _ in pred.glob('*.npz')) if pred.is_dir() else 0
                    info['runs'].append(run_info)
        report['experiment_roots'][raw_path] = info
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        with Path(args.out).open('x', encoding='utf-8') as stream:
            stream.write(text + '\n')
        print(json.dumps({'report': args.out, 'source_entries': len(report['source_entries']),
                          'core_files': len(report['core_files']), 'status': 'inventory_written'}))
    else:
        print(text)


if __name__ == '__main__':
    main()
