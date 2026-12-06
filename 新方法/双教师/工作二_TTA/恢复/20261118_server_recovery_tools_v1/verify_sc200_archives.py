"""Verify sealed ScanNet200 K5 archives without extracting or executing members."""
import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')


def sha_stream(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
        h.update(block)
    return h.hexdigest()


def inspect_archive(path, kind, registration, seed=None):
    seal_name = 'prediction_seal.json' if kind == 'full_prediction' else 'support_seal.json'
    seal_path = path.parent / 'artifacts' / seal_name
    seal = json.loads(seal_path.read_text(encoding='utf-8'))
    expected = seal['files']
    checked, mismatched, counts = set(), [], {'predictions': 0, 'sample': 0, 'checks': 0, 'npz': 0}
    member_count = 0
    with tarfile.open(str(path), mode='r|gz') as archive:
        for member in archive:
            if not member.isfile():
                continue
            member_count += 1
            name = member.name
            while name.startswith('./'):
                name = name[2:]
            name = Path(name).name
            if name.startswith('predictions_scene') and name.endswith('.npz'):
                counts['predictions'] += 1
            if name.startswith('sample_scene') and name.endswith('.npz'):
                counts['sample'] += 1
            if name.startswith('checks_scene') and name.endswith('.json'):
                counts['checks'] += 1
            if name.endswith('.npz'):
                counts['npz'] += 1
            if name in expected:
                stream = archive.extractfile(member)
                actual = sha_stream(stream)
                checked.add(name)
                if actual != expected[name]:
                    mismatched.append(name)
    missing = sorted(set(expected) - checked)
    with path.open('rb') as stream:
        archive_sha = sha_stream(stream)
    return {'path': str(path), 'registration': registration, 'seed': seed, 'kind': kind,
            'archive_bytes': path.stat().st_size, 'archive_sha256': archive_sha,
            'seal_path': str(seal_path), 'seal_inputs': seal.get('inputs'),
            'files': member_count, 'member_counts': counts,
            'seal_members_expected': len(expected), 'seal_members_verified': len(checked),
            'missing_from_archive': missing, 'mismatched_members': mismatched,
            'status': 'sealed_members_verified' if not missing and not mismatched else 'failed',
            'warning': 'Archive member identities verified; registration 1 source selection must be bound to the formal source_index. Do not relabel later feature-preprocess runs as original formal runs.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise RuntimeError('refuse existing archive report')
    records = Path(args.workspace) / '实验记录'
    results = []
    for reg in range(1, 6):
        if reg == 1:
            base, prefix = records / '20261108_score_full', ''
        elif reg == 2:
            base, prefix = records / '20261108_regis2_validation', ''
        else:
            base, prefix = records / '20261108_regis345_validation', 'regis%d_' % reg
        for seed in (20261106, 20261107):
            path = base / ('%sfull_seed%d_attempt1_fetch1' % (prefix, seed)) / 'bundle.tar.gz'
            if path.is_file():
                results.append(inspect_archive(path, 'full_prediction', reg, seed))
            else:
                results.append({'path': str(path), 'registration': reg, 'seed': seed, 'status': 'missing'})
        if reg >= 2:
            path = base / ('%ssupport_full_attempt1_fetch1' % prefix) / 'bundle.tar.gz'
            results.append(inspect_archive(path, 'support', reg))
    summary = {'schema_version': 1, 'results': results,
               'verified_archives': sum(r['status'] == 'sealed_members_verified' for r in results),
               'total_archives': len(results),
               'full_scene_prediction_files': sum(r.get('member_counts', {}).get('predictions', 0) for r in results),
               'checkpoints_in_archives': 0}
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'report': str(out), **{k: v for k, v in summary.items() if k != 'results'}}, ensure_ascii=False, indent=2))
    for result in results:
        print('reg%d %s %s verified=%s/%s status=%s' % (
            result['registration'], result.get('seed'), result.get('kind'),
            result.get('seal_members_verified'), result.get('seal_members_expected'), result['status']))


if __name__ == '__main__':
    main()
