"""Audit the committed cache manifest before head training, without target GT."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--code-root', required=True)
    parser.add_argument('--live', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root = Path(args.code_root)
    manifest, live = read(args.manifest), read(args.live)
    spec = read(root / 'execution_spec_gpu.json')
    reg = read(root / 'evidence/target_k5_trial1_manifest.json')
    identity = manifest['identity']
    expected = {e['relative_path']: e for e in reg['entries']}
    entries = manifest['entries']
    checks = dict(completed=manifest['status'] == 'complete',
        schema=manifest['schema'] == 'cross_domain_support_cache_v1',
        identity=digest(identity) == manifest['cache_identity_sha256'],
        exact_budget=len(entries) == 90 and len({e['entry_id'] for e in entries}) == 90,
        exact_entries={e['entry_id'] for e in entries} == set(expected),
        source=identity['source_checkpoint_sha256'] == spec['source_checkpoint_sha256'],
        protocol=identity['protocol_sha256'] == spec['protocol_sha256'],
        registration=identity['registration_manifest_sha256'] == digest(reg),
        execution_spec=identity['execution_spec_sha256'] == digest(spec),
        live_gate=live['gate_pass'] is True and all(live['checks'].values()),
        frozen=manifest['source_frozen_before'] == manifest['source_frozen_after'] == live['source']['state_sha256'],
        class_counts=Counter(e['authorized_class_id'] for e in entries) == Counter({k: 5 for k in range(12,30)}))
    for name, value in identity['implementation_sha256'].items():
        checks['code:' + name] = hashlib.sha256((root / name).read_bytes()).hexdigest() == value
    for entry in entries:
        official = expected[entry['entry_id']]
        stats = entry['statistics']
        budget = stats['budget']
        assert (entry['parent_scene'], entry['raw_class_id'], entry['authorized_class_id']) == (
            official['parent_scene'], official['raw_class_id'], official['internal_class_id'])
        assert stats['frozen_before'] == stats['frozen_after'] == manifest['source_frozen_before']
        assert 0 < stats['max_fragment_points'] <= 102400 and stats['contribution_min'] >= 1
        assert 0 < budget['cached_positive_points'] <= min(4096, budget['authorized_positive_points'])
        assert 0 <= budget['cached_unlabelled_points'] <= min(4096, budget['unlabelled_points'])
    checks['entry_metadata'] = True
    result = dict(pass_all=all(checks.values()), checks=checks, entries=len(entries),
        parent_scenes=len({e['parent_scene'] for e in entries}),
        cache_identity_sha256=manifest['cache_identity_sha256'],
        manifest_file_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        source_frozen_sha256=manifest['source_frozen_before'],
        fragments=sum(e['statistics']['fragment_count'] for e in entries),
        raw_points=sum(e['statistics']['raw_points'] for e in entries),
        cached_positive_points=sum(e['statistics']['budget']['cached_positive_points'] for e in entries),
        cached_unlabelled_points=sum(e['statistics']['budget']['cached_unlabelled_points'] for e in entries),
        min_positive_points=min(e['statistics']['budget']['cached_positive_points'] for e in entries),
        max_source_logit_error=max(e['statistics']['same_forward_logit_max_abs_error'] for e in entries),
        sessions=manifest['sessions'],
        limitation='Manifest audit; the production loader additionally checks every NPZ and tensor before training.')
    with Path(args.out).open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['pass_all'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
